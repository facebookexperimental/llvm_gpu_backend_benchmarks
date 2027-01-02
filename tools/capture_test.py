# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tests for the inductor-template capture hook in capture.py."""

import argparse
import contextlib
import inspect
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

try:
    from triton.benchmarks.tools.capture import (
        _compile_wrapper,
        _device_provenance,
        _launcher_wrapper,
        _run_wrapper,
        _store_launch,
        add_device_identity_arguments,
        amd_codegen_options,
        append_run_manifest,
        attach_plan_pointer_tables,
        attach_pointer_tables,
        buffer_record,
        CaptureSession,
        describe_compiled,
        GENERATED_JSON_VALUE,
        GENERATED_TOKEN,
        normalize_winner_config,
        require_device_identity,
        write_case,
    )
except ImportError:
    # Plain python3 (no buck packaging): the module lives next to this test.
    # pyrefly: ignore [missing-import]
    from capture import (
        _compile_wrapper,
        _device_provenance,
        _launcher_wrapper,
        _run_wrapper,
        _store_launch,
        add_device_identity_arguments,
        amd_codegen_options,
        append_run_manifest,
        attach_plan_pointer_tables,
        attach_pointer_tables,
        buffer_record,
        CaptureSession,
        describe_compiled,
        GENERATED_JSON_VALUE,
        GENERATED_TOKEN,
        normalize_winner_config,
        require_device_identity,
        write_case,
    )


class _FakeTensor:
    def __init__(self, shape=(4, 8)) -> None:
        self.shape = shape
        self.dtype = "float16"
        self.device = "cuda:0"
        self.data = [0.0]

    def stride(self):
        return [self.shape[1], 1]

    def data_ptr(self):
        return 0

    def element_size(self):
        return 2

    def numel(self):
        return self.shape[0] * self.shape[1]

    def detach(self):
        return self

    def reshape(self, *_args):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.data)

    def __getitem__(self, _key):
        return self


class _FakeParam:
    __slots__ = ("is_constexpr",)

    def __init__(self, is_constexpr: bool) -> None:
        self.is_constexpr = is_constexpr


class _FakeJitFn:
    arg_names = ["arg_A", "arg_B", "out_ptr0"]
    params = [_FakeParam(False)] * 3


class _FakeKernel:
    def __init__(self) -> None:
        self.name = "triton_tem_fused_mm_0"
        self.metadata = None
        self.asm = {"llir": "define void @k() {}"}


class _FakeTarget:
    __slots__ = ("backend", "arch")

    def __init__(self, backend: str, arch: str) -> None:
        self.backend = backend
        self.arch = arch

    def __repr__(self) -> str:
        return f"GPUTarget(backend={self.backend!r}, arch={self.arch!r})"


class _FakeMetadata:
    num_warps = 8
    num_ctas = 1
    num_stages = 2
    enable_fp_fusion = True
    llvm_cl_opts = (("amdgpu-use-amdgpu-trackers", "false"),)
    va_vdst_anti_hints = True
    mfma_vgpr_form = None

    def __init__(self, backend: str) -> None:
        self.target = _FakeTarget(backend, "gfx950")


class CodegenOptionsTest(unittest.TestCase):
    def test_hip_kernel_records_its_codegen_options(self) -> None:
        options = amd_codegen_options(_FakeMetadata("hip"))
        self.assertEqual(
            options,
            {
                "enable_fp_fusion": True,
                "llvm_cl_opts": [["amdgpu-use-amdgpu-trackers", "false"]],
                "va_vdst_anti_hints": True,
                "mfma_vgpr_form": None,
            },
        )

    def test_cuda_kernel_records_none(self) -> None:
        self.assertIsNone(amd_codegen_options(_FakeMetadata("cuda")))

    def test_describe_compiled_includes_options(self) -> None:
        kernel = _FakeKernel()
        kernel.metadata = _FakeMetadata("hip")
        desc = describe_compiled(kernel)
        self.assertEqual(
            desc["codegen_options"]["llvm_cl_opts"],
            [["amdgpu-use-amdgpu-trackers", "false"]],
        )

    def test_describe_compiled_drops_retired_compile_group(self) -> None:
        kernel = _FakeKernel()
        kernel.metadata = _FakeMetadata("hip")
        desc = describe_compiled(kernel)
        for field in (
            "name",
            "target",
            "num_warps",
            "num_ctas",
            "num_stages",
            "ctas_per_cga",
            "backend",
            "stages_present",
        ):
            self.assertNotIn(field, desc)
        self.assertEqual(desc["target_arch"], "gfx950")
        self.assertIn("codegen_options", desc)


def _provenance(arch="gfx942", **overrides):
    """Device provenance from a fake query; the identity is a test input."""
    hip = arch.startswith("gfx")
    query = {
        "part": "test part (not a real part)",
        "partition": "test partition (not a real partition)",
        "device": 0,
        "properties": types.SimpleNamespace(
            name="test GPU",
            gcnArchName=f"{arch}:xnack-",
            major=9,
            minor=0,
            # Torch's static budget, which the capacity must not come from.
            shared_mem_per_block=49152,
        ),
        "driver_properties": {
            "multiprocessor_count": 100,
            "max_shared_mem": 65536 if hip else 232448,
            "warpSize": 64 if arch in ("gfx942", "gfx950") else 32,
        },
        "target": types.SimpleNamespace(
            backend="hip" if hip else "cuda",
            arch=arch if hip else int(arch.removeprefix("sm")),
            warp_size=64 if arch in ("gfx942", "gfx950") else 32,
        ),
        "triton_version": "3.10.0",
    }
    query.update(overrides)
    return _device_provenance(arch, **query)


def _kernel(arch="gfx942"):
    kernel = _FakeKernel()
    kernel.metadata = types.SimpleNamespace(
        target=_FakeTarget("hip" if arch.startswith("gfx") else "cuda", arch)
    )
    return kernel


class DeviceProvenanceTest(unittest.TestCase):
    def test_numbers_come_from_the_driver_and_identity_from_the_caller(self) -> None:
        provenance = _provenance()
        self.assertEqual(provenance["shared_bytes_per_block"], 65536)
        self.assertEqual(provenance["reported_arch_id"], "gfx942:xnack-")
        self.assertNotIn("arch", provenance)
        self.assertNotIn("warp_size", provenance)
        nvidia = _provenance("sm90")
        # Opt-in shared memory, not torch's static 49152-byte budget.
        self.assertEqual(nvidia["shared_bytes_per_block"], 232448)
        self.assertEqual(nvidia["reported_arch_id"], "9.0")

    def test_a_device_for_another_arch_fails(self) -> None:
        with self.assertRaises(RuntimeError):
            _provenance(
                properties=types.SimpleNamespace(
                    name="test GPU", gcnArchName="gfx950", major=9, minor=0
                )
            )
        with self.assertRaises(RuntimeError):
            _provenance(driver_properties={"multiprocessor_count": 100})

    def test_a_live_caller_cant_declare_a_hardware_identity(self) -> None:
        # The attestation belongs with the caller. A live case gets a public
        # label, and the schema refuses the precise kind by shape.
        for overrides in (
            {"part": "AMD gfx1250 (PCI 1234:abcd)"},
            {"partition": "DPX/NPS2"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(RuntimeError):
                _provenance(**overrides)

    def test_live_identity_has_no_default(self) -> None:
        parser = argparse.ArgumentParser()
        add_device_identity_arguments(parser)
        for argv in ([], ["--device-part", "p"], ["--device-partition", "full"]):
            with (
                self.subTest(argv=argv),
                self.assertRaises(SystemExit),
                open("/dev/null", "w") as devnull,
            ):
                with contextlib.redirect_stderr(devnull):
                    require_device_identity(parser, parser.parse_args(argv))
        args = parser.parse_args(
            ["--device-part", " test part ", "--device-partition", "full"]
        )
        self.assertEqual(require_device_identity(parser, args), ("test part", "full"))


class WriteCaseTest(unittest.TestCase):
    def test_same_kernel_writes_identical_metadata_without_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compile.json"
            options = {
                "arch": "gfx942",
                "source": "tlx_ops",
                "target": "mm",
                "case": "case",
                "provenance": _provenance(),
            }
            entry = write_case(directory, _kernel(), **options)
            self.assertEqual(entry["schema_version"], 2)
            self.assertEqual(entry["provenance"], options["provenance"])
            self.assertNotIn("exported_at", entry)
            self.assertNotIn(GENERATED_TOKEN, entry)
            first = path.read_bytes()
            self.assertEqual(
                json.loads(first), {GENERATED_TOKEN: GENERATED_JSON_VALUE, **entry}
            )
            # The marker is the first line after the brace, where
            # Phabricator's generated-file matcher looks for it.
            self.assertEqual(
                first.decode().splitlines()[1],
                f'  "{GENERATED_TOKEN}": "{GENERATED_JSON_VALUE}",',
            )
            write_case(directory, _kernel(), **options)
            self.assertEqual(path.read_bytes(), first)

    def test_winner_config_is_normalized_to_canonical_json(self) -> None:
        class _Config:
            def all_kwargs(self):
                return {"BLOCK": 16, "multicast": False}

        self.assertEqual(
            normalize_winner_config(_Config()),
            '{"BLOCK":16,"multicast":false}',
        )
        self.assertEqual(normalize_winner_config("{'BLOCK': 16}"), '{"BLOCK":16}')
        self.assertEqual(normalize_winner_config({"BLOCK": 16}), '{"BLOCK":16}')
        self.assertIsNone(normalize_winner_config(None))

    def test_opaque_winner_config_is_rejected_at_write_time(self) -> None:
        with self.assertRaises(ValueError):
            normalize_winner_config(
                "<triton.runtime.autotuner.Config object at 0x7f123456>"
            )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_case(
                    directory,
                    _kernel(),
                    arch="gfx942",
                    source="tlx_ops",
                    target="mm",
                    case="case",
                    provenance=_provenance(),
                    extra={
                        "winner_config": "<triton.runtime.autotuner.Config object at 0x1>"
                    },
                )

    def test_provenance_is_required_and_checked_before_writing(self) -> None:
        options = {
            "arch": "gfx942",
            "source": "tlx_ops",
            "target": "mm",
            "case": "case",
        }
        with tempfile.TemporaryDirectory() as directory:
            # No default to fall back to.
            self.assertEqual(
                inspect.signature(write_case).parameters["provenance"].default,
                inspect.Parameter.empty,
            )
            out = Path(directory) / "case"
            for name, kernel, provenance, launch in (
                # The compiler didn't say what it targeted.
                ("no target", _FakeKernel(), _provenance(), None),
                (
                    "shared doesn't fit",
                    _kernel(),
                    _provenance(),
                    {"block": {"shared": 65537}},
                ),
                ("other arch", _kernel(), _provenance("gfx950"), None),
            ):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    write_case(
                        str(out),
                        kernel,
                        provenance=provenance,
                        launch=launch,
                        **options,
                    )
                self.assertFalse(out.exists())

    def test_manifest_keeps_provenance_per_case(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            arch_dir = Path(directory, "gfx942")
            arch_dir.mkdir()
            (arch_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "arch": "gfx942",
                        "provenance": {"part": "a stale top-level claim"},
                        "artifacts": [],
                        "failures": [],
                    }
                )
            )
            entry = write_case(
                str(arch_dir / "tlx_ops/mm/case"),
                _kernel(),
                arch="gfx942",
                source="tlx_ops",
                target="mm",
                case="case",
                provenance=_provenance(),
            )
            append_run_manifest(directory, "gfx942", "tlx_ops", [entry], [])
            manifest = json.loads((arch_dir / "manifest.json").read_text())
            self.assertNotIn("provenance", manifest)
            self.assertEqual(manifest["artifacts"][0]["schema_version"], 2)
            self.assertEqual(
                manifest["artifacts"][0]["provenance"], entry["provenance"]
            )


def _launcher_with_kernel(kernel):
    scope: dict = {}

    def _define() -> None:
        exec("def launcher(*args, **kwargs):\n    return 'launched'\n", scope)

    _define()
    scope["bin"] = kernel
    return scope["launcher"]


class _FakeAutotuner:
    """Stand-in for torch._inductor.runtime.triton_heuristics.CachingAutotuner."""

    def __init__(self, fn, launchers, inductor_meta, fail=False) -> None:
        self.fn = fn
        self.launchers = launchers
        self.inductor_meta = inductor_meta
        self.fail = fail

    def run(self, *args, stream=None, **kwargs):
        if self.fail:
            raise RuntimeError("boom")
        return "launched"


_HEURISTICS_PATH = "torch._inductor.runtime.triton_heuristics"


def _stub_heuristics(cls):
    module = types.ModuleType(_HEURISTICS_PATH)
    module.CachingAutotuner = cls
    parents = ["torch", "torch._inductor", "torch._inductor.runtime"]
    stubs = {}
    for name in parents:
        parent = types.ModuleType(name)
        parent.__path__ = []  # type: ignore[attr-defined]
        stubs[name] = parent
    return stubs, module


class CaptureAutotunerTest(unittest.TestCase):
    def _enter(self, autotuner, on_capture=None):
        stubs, module = _stub_heuristics(type(autotuner))
        saved = {}
        for name, stub in {**stubs, _HEURISTICS_PATH: module}.items():
            saved[name] = sys.modules.get(name, None)
            sys.modules[name] = stub
        self.addCleanup(self._restore_modules, saved)
        session = CaptureSession(on_capture=on_capture)
        session.__enter__()
        self.addCleanup(session.__exit__, None, None, None)
        return session

    @staticmethod
    def _restore_modules(saved) -> None:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    def _autotuner(self, fail=False):
        kernel = _FakeKernel()
        launcher = _launcher_with_kernel(kernel)
        return _FakeAutotuner(
            _FakeJitFn(),
            [launcher],
            {"extra_launcher_args": ["_grid_0", "_grid_1", "_grid_2"]},
            fail=fail,
        ), kernel

    def test_template_launch_is_captured(self) -> None:
        autotuner, kernel = self._autotuner()
        session = self._enter(autotuner)
        a, b, out = _FakeTensor(), _FakeTensor(), _FakeTensor()
        result = autotuner.run(a, b, out, 1024, 1, 1, stream=0)
        self.assertEqual(result, "launched")
        self.assertEqual(session.kernels, [("triton_tem_fused_mm_0", kernel)])
        launch = session.launches[id(kernel)]
        self.assertEqual(launch["grid"], [1024, 1, 1])
        self.assertEqual(
            [arg["name"] for arg in launch["args"]],
            ["arg_A", "arg_B", "out_ptr0"],
        )

    def test_template_launch_failure_records_nothing(self) -> None:
        autotuner, kernel = self._autotuner(fail=True)
        session = self._enter(autotuner)
        with self.assertRaises(RuntimeError):
            autotuner.run(
                _FakeTensor(), _FakeTensor(), _FakeTensor(), 1, 1, 1, stream=0
            )
        self.assertEqual(session.kernels, [])
        self.assertEqual(session.launches, {})

    def test_template_launch_without_kernel_records_nothing(self) -> None:
        kernel = _FakeKernel()
        scope: dict = {}
        exec("def launcher(*args, **kwargs):\n    return 'launched'\n", scope)
        autotuner = _FakeAutotuner(
            _FakeJitFn(),
            [scope["launcher"]],
            {"extra_launcher_args": ["_grid_0", "_grid_1", "_grid_2"]},
        )
        session = self._enter(autotuner)
        autotuner.run(_FakeTensor(), _FakeTensor(), _FakeTensor(), 1, 1, 1, stream=0)
        self.assertEqual(session.kernels, [])
        self.assertNotIn(id(kernel), session.launches)

    def test_repeated_template_launch_records_once(self) -> None:
        autotuner, kernel = self._autotuner()
        session = self._enter(autotuner)
        args = (_FakeTensor(), _FakeTensor(), _FakeTensor())
        autotuner.run(*args, 512, 1, 1, stream=0)
        autotuner.run(*args, 256, 1, 1, stream=0)
        self.assertEqual(session.kernels, [("triton_tem_fused_mm_0", kernel)])
        self.assertEqual(session.launches[id(kernel)]["grid"], [256, 1, 1])

    def test_on_capture_sees_the_kernel_and_launch_before_run_returns(self) -> None:
        seen = []
        autotuner, kernel = self._autotuner()
        session = self._enter(
            autotuner,
            on_capture=lambda compiled: seen.append(
                (compiled, dict(session.launches[id(compiled)]))
            ),
        )
        args = (_FakeTensor(), _FakeTensor(), _FakeTensor())
        autotuner.run(*args, 512, 1, 1, stream=0)
        # The callback has already run by the time the hook returns, and a
        # relaunch reports again because the latest launch changed.
        self.assertEqual(
            [(k, launch["grid"]) for k, launch in seen], [(kernel, [512, 1, 1])]
        )
        autotuner.run(*args, 256, 1, 1, stream=0)
        self.assertEqual(
            [launch["grid"] for _, launch in seen], [[512, 1, 1], [256, 1, 1]]
        )


class CaptureCallbackTest(unittest.TestCase):
    def test_run_reports_relaunches_and_compile_hooks_report_new_kernels(self) -> None:
        seen = []
        kernel = _FakeKernel()
        session = CaptureSession(
            on_capture=lambda compiled: seen.append(
                (compiled, id(compiled) in session.launches)
            )
        )
        run = _run_wrapper(session, lambda fn, *args, **kwargs: kernel)
        args = (_FakeTensor(), _FakeTensor(), _FakeTensor())
        self.assertIs(run(_FakeJitFn(), *args, grid=(8, 1, 1)), kernel)
        self.assertIs(run(_FakeJitFn(), *args, grid=(4, 1, 1)), kernel)
        self.assertEqual(seen, [(kernel, True), (kernel, True)])
        self.assertEqual(len(session.kernels), 1)

        compiled = _FakeKernel()
        compile_kernel = _compile_wrapper(session, lambda *args, **kwargs: compiled)
        compile_kernel()
        compile_kernel()
        self.assertEqual(seen[-1], (compiled, False))
        self.assertEqual(len(seen), 3)

        static = _FakeKernel()
        make_launcher = _launcher_wrapper(session, lambda result: "launcher")
        result = types.SimpleNamespace(kernel=static)
        self.assertEqual(make_launcher(result), "launcher")
        self.assertEqual(make_launcher(result), "launcher")
        self.assertEqual(seen[-1], (static, False))
        self.assertEqual(len(seen), 4)

    def test_on_capture_failure_propagates(self) -> None:
        def fail(compiled):
            raise OSError("capture disk is full")

        session = CaptureSession(on_capture=fail)
        compile_kernel = _compile_wrapper(session, _FakeKernel)
        with self.assertRaisesRegex(OSError, "disk is full"):
            compile_kernel()


class CaptureLaunchRoleTest(unittest.TestCase):
    @staticmethod
    def _roles(session, kernel):
        return {
            arg["name"]: arg["role"] for arg in session.launches[id(kernel)]["args"]
        }

    @staticmethod
    def _runner(session, kernel, out=None):
        def original_run(fn, *args, **kwargs):
            if out is not None:
                out.data = [2.0]
            return kernel

        return _run_wrapper(session, original_run)

    def test_unhashed_and_deterministic_relaunches_keep_known_roles(self) -> None:
        session = CaptureSession()
        kernel = _FakeKernel()
        args = (_FakeTensor(), _FakeTensor(), _FakeTensor())
        run = self._runner(session, kernel, out=args[2])
        expected = {"arg_A": "in", "arg_B": "in", "out_ptr0": "out"}

        run(_FakeJitFn(), *args, grid=(8, 1, 1))
        self.assertEqual(self._roles(session, kernel), expected)

        # Benching skips hashing, as a graph-captured launch effectively
        # does. The launch still supplies the latest grid.
        session._bench_active = True
        run(_FakeJitFn(), *args, grid=(4, 1, 1))
        self.assertEqual(session.launches[id(kernel)]["grid"], [4, 1, 1])
        self.assertEqual(self._roles(session, kernel), expected)

        # The output already holds this launch's result, so hashing alone
        # would now call it an input.
        session._bench_active = False
        run(_FakeJitFn(), *args, grid=(2, 1, 1))
        self.assertEqual(session.launches[id(kernel)]["grid"], [2, 1, 1])
        self.assertEqual(self._roles(session, kernel), expected)

    def test_later_hashed_launch_fills_roles_and_replay_keeps_them(self) -> None:
        session = CaptureSession()
        kernel = _FakeKernel()
        args = (_FakeTensor(), _FakeTensor(), _FakeTensor())
        run = self._runner(session, kernel)
        session._bench_active = True
        run(_FakeJitFn(), *args, grid=(8, 1, 1))
        self.assertEqual(set(self._roles(session, kernel).values()), {"unknown"})

        session._bench_active = False
        run(_FakeJitFn(), *args, grid=(4, 1, 1))
        self.assertEqual(set(self._roles(session, kernel).values()), {"in"})

        tuning = types.SimpleNamespace(
            timings={},
            recompiled={
                id(kernel): (_FakeJitFn(), args, {"grid": (1, 1, 1)}),
            },
        )
        session.apply_tuning_replay(tuning)
        self.assertEqual(session.launches[id(kernel)]["grid"], [1, 1, 1])
        self.assertEqual(set(self._roles(session, kernel).values()), {"in"})

    def test_roles_do_not_cross_a_shape_change(self) -> None:
        session = CaptureSession()
        kernel = _FakeKernel()
        args = (_FakeTensor(), _FakeTensor(), _FakeTensor())
        run = self._runner(session, kernel)
        run(_FakeJitFn(), *args, grid=(8, 1, 1))

        session._bench_active = True
        run(_FakeJitFn(), _FakeTensor(shape=(8, 8)), args[1], args[2], grid=(4, 1, 1))
        self.assertEqual(
            self._roles(session, kernel),
            {"arg_A": "unknown", "arg_B": "in", "out_ptr0": "in"},
        )

    def test_recorded_values_follow_the_preserved_role(self) -> None:
        session = CaptureSession()
        kernel = _FakeKernel()

        def launch(idx, out):
            base = {
                "kind": "tensor",
                "dtype": "int32",
                "shape": [2],
                "stride": [1],
            }
            return {
                "args": [
                    {**base, "name": "idx", **idx},
                    {**base, "name": "out", **out},
                ]
            }

        _store_launch(
            session,
            kernel,
            launch({"role": "in", "values": [0, 3]}, {"role": "out"}),
        )
        _store_launch(
            session,
            kernel,
            launch({"role": "unknown"}, {"role": "unknown", "values": [0, 0]}),
        )
        args = {arg["name"]: arg for arg in session.launches[id(kernel)]["args"]}
        self.assertEqual(args["idx"]["role"], "in")
        self.assertEqual(args["idx"]["values"], [0, 3])
        self.assertEqual(args["out"]["role"], "out")
        self.assertNotIn("values", args["out"])


class AppendRunManifestTest(unittest.TestCase):
    def test_full_run_preserves_failed_target_autotune(self) -> None:
        with tempfile.TemporaryDirectory() as out_root:
            arch = "sm90"
            manifest = {
                "manifest_version": 1,
                "arch": arch,
                "triton_channel": "beta",
                "artifacts": [],
                "failures": [],
                "autotune": {
                    "tlx_ops": {
                        "good_op": {"key": "old-winner"},
                        "bad_op": {"key": "old-winner"},
                    }
                },
            }
            manifest_dir = Path(out_root, arch)
            manifest_dir.mkdir(parents=True)
            (manifest_dir / "manifest.json").write_text(json.dumps(manifest))
            append_run_manifest(
                out_root,
                arch,
                "tlx_ops",
                [{"target": "good_op", "case": "case"}],
                [{"target": "bad_op", "case": "*", "error": "boom"}],
                tuning_records={"good_op": {"key": "new-winner"}},
            )
            updated = json.loads((manifest_dir / "manifest.json").read_text())
            records = updated["autotune"]["tlx_ops"]
            self.assertEqual(records["good_op"], {"key": "new-winner"})
            self.assertEqual(records["bad_op"], {"key": "old-winner"})
            # A legacy manifest without the marker gains it on rewrite; the
            # artifacts copied from compile.json entries do not carry it.
            self.assertEqual(updated[GENERATED_TOKEN], GENERATED_JSON_VALUE)
            self.assertTrue(all(GENERATED_TOKEN not in a for a in updated["artifacts"]))

    def test_profile_hashes_follow_the_recipes_this_run_replaced(self) -> None:
        digest, other = "a" * 64, "b" * 64
        with tempfile.TemporaryDirectory() as out_root:
            append_run_manifest(
                out_root,
                "gfx1250",
                "tlx_ops",
                [
                    {"target": "good", "case": "case"},
                    {"target": "bad", "case": "case"},
                ],
                [{"target": "bad", "case": "*", "error": "boom"}],
                compile_only_profile_sha256=digest,
            )
            path = Path(out_root, "gfx1250", "manifest.json")
            manifest = json.loads(path.read_text())
            # Only what compiled under the profile carries its hash.
            self.assertEqual(
                manifest["compile_only_profile_hashes"], {"tlx_ops": {"good": digest}}
            )
            # A filtered re-export of one recipe leaves the other recipe's
            # hash alone, and a live one drops the claim it replaced.
            append_run_manifest(
                out_root,
                "gfx1250",
                "tlx_ops",
                [{"target": "bad", "case": "case"}],
                [],
                targets={"bad"},
                compile_only_profile_sha256=other,
            )
            manifest = json.loads(path.read_text())
            self.assertEqual(
                manifest["compile_only_profile_hashes"],
                {"tlx_ops": {"bad": other, "good": digest}},
            )
            append_run_manifest(
                out_root,
                "gfx1250",
                "tlx_ops",
                [{"target": "good", "case": "case"}],
                [],
                targets={"good"},
            )
            manifest = json.loads(path.read_text())
            self.assertEqual(
                manifest["compile_only_profile_hashes"], {"tlx_ops": {"bad": other}}
            )
            with self.assertRaises(ValueError):
                append_run_manifest(
                    out_root,
                    "gfx1250",
                    "tlx_ops",
                    [{"target": "good", "case": "case"}],
                    [],
                    targets={"good"},
                    compile_only_profile_sha256="not a hash",
                )


class _Matrix:
    """A plan tensor whose address must never be read."""

    def __init__(self, shape=(4, 8), stride=(8, 1), dtype="float16"):
        self.shape, self._stride, self.dtype = shape, stride, dtype

    def stride(self):
        return self._stride

    def data_ptr(self):
        raise AssertionError("capture read a buffer address")

    def element_size(self):
        return 2

    def numel(self):
        return 32


def _grouped_launch():
    return {
        "grid": [2, 1, 1],
        "block": {"num_warps": 4, "shared": 4096},
        "device": "cuda",
        "args": [
            {
                "name": "group_a_ptrs",
                "kind": "tensor",
                "dtype": "int64",
                "shape": [2],
                "stride": [1],
                "role": "in",
                "values": [9876543210, 9876543274],
            },
            {
                "name": "group_c_ptrs",
                "kind": "tensor",
                "dtype": "int64",
                "shape": [1],
                "stride": [1],
                "role": "in",
                "values": [9876544000],
            },
            {
                "name": "sizes",
                "kind": "tensor",
                "dtype": "int32",
                "shape": [3],
                "stride": [1],
                "role": "in",
                "values": [4, 8, 8],
            },
        ],
    }


class PointerTableCaptureTest(unittest.TestCase):
    def test_attach_replaces_contents_in_the_original_slot(self) -> None:
        launch = _grouped_launch()
        declared = attach_pointer_tables(
            launch,
            buffers=[
                buffer_record("a0", _Matrix(), "in", alignment_bytes=16),
                buffer_record("c0", _Matrix(stride=(1, 4)), "out", alignment_bytes=16),
            ],
            tables={
                "group_a_ptrs": {
                    "alignment_bytes": 16,
                    "entries": [{"buffer": "a0", "offset_bytes": 16}, None],
                },
                "group_c_ptrs": {"alignment_bytes": 16, "entries": ["c0"]},
            },
        )
        self.assertEqual(
            [a["name"] for a in declared["args"]],
            ["group_a_ptrs", "group_c_ptrs", "sizes"],
        )
        self.assertEqual(declared["args"][0]["kind"], "pointer_table")
        self.assertNotIn("values", declared["args"][0])
        self.assertNotIn("987654", json.dumps(declared))
        self.assertEqual(declared["buffers"][1]["stride"], [1, 4])
        self.assertEqual(declared["buffers"][1]["role_source"], "declared")
        # The hook's original record is untouched.
        self.assertIn("values", launch["args"][0])
        with tempfile.TemporaryDirectory() as directory:
            entry = write_case(
                directory,
                _kernel(),
                target="t",
                case="c",
                arch="gfx942",
                source="s",
                provenance=_provenance(),
                launch=declared,
            )
            self.assertEqual(entry["launch"], declared)
            with self.assertRaises(ValueError):
                write_case(
                    directory,
                    _kernel(),
                    target="t",
                    case="raw",
                    arch="gfx942",
                    source="s",
                    provenance=_provenance(),
                    launch=_grouped_launch(),
                )

    def test_attach_fails_on_an_incomplete_declaration(self) -> None:
        with self.assertRaisesRegex(ValueError, "undeclared|unsafe"):
            attach_pointer_tables(
                _grouped_launch(),
                buffers=[buffer_record("a0", _Matrix(), "in", alignment_bytes=16)],
                tables={
                    "group_a_ptrs": {"alignment_bytes": 16, "entries": ["a0", None]}
                },
            )
        with self.assertRaisesRegex(ValueError, "unknown kernel args"):
            attach_pointer_tables(_grouped_launch(), buffers=[], tables={"nope": {}})
        with self.assertRaisesRegex(ValueError, "intermediate|in/out/inout"):
            buffer_record("a0", _Matrix(), "intermediate", alignment_bytes=16)

    def test_plan_adapter_dedupes_by_tensor_identity(self) -> None:
        a, c = _Matrix(), _Matrix()

        def plan_buffer(name, tensor, role):
            return types.SimpleNamespace(name=name, tensor=tensor, role=role)

        def table(index, buffers):
            return types.SimpleNamespace(arg_index=index, buffers=buffers)

        # One tensor behind both entries of the A table.
        plan = types.SimpleNamespace(
            pointer_tables=(
                table(0, (plan_buffer("a0", a, "in"), plan_buffer("a0", a, "in"))),
                table(1, (plan_buffer("c0", c, "out"),)),
            )
        )
        declared = attach_plan_pointer_tables(
            _grouped_launch(),
            plan,
            ["group_a_ptrs", "group_c_ptrs", "sizes"],
            buffer_alignment_bytes={"a0": 16, "c0": 64},
            table_alignment_bytes=16,
        )
        self.assertEqual([b["id"] for b in declared["buffers"]], ["a0", "c0"])
        self.assertEqual(declared["buffers"][1]["alignment_bytes"], 64)
        self.assertEqual(
            [e["buffer"] for e in declared["args"][0]["entries"]], ["a0", "a0"]
        )
        self.assertNotIn("987654", json.dumps(declared))
        conflict = types.SimpleNamespace(
            pointer_tables=(
                table(0, (plan_buffer("a0", a, "in"), plan_buffer("a0", a, "out"))),
            )
        )
        with self.assertRaisesRegex(ValueError, "declare its role"):
            attach_plan_pointer_tables(
                _grouped_launch(),
                conflict,
                ["group_a_ptrs"],
                buffer_alignment_bytes=16,
                table_alignment_bytes=16,
            )
        empty = types.SimpleNamespace(pointer_tables=())
        launch = {"args": []}
        self.assertIs(
            attach_plan_pointer_tables(
                launch, empty, [], buffer_alignment_bytes=16, table_alignment_bytes=16
            ),
            launch,
        )

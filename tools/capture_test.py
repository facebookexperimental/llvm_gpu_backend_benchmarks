# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tests for the inductor-template capture hook in capture.py."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

try:
    from triton.benchmarks.tools.capture import (
        amd_codegen_options,
        append_run_manifest,
        CaptureSession,
        describe_compiled,
        GENERATED_JSON_VALUE,
        GENERATED_TOKEN,
        normalize_winner_config,
        write_case,
    )
except ImportError:
    # Plain python3 (no buck packaging): the module lives next to this test.
    # pyrefly: ignore [missing-import]
    from capture import (
        amd_codegen_options,
        append_run_manifest,
        CaptureSession,
        describe_compiled,
        GENERATED_JSON_VALUE,
        GENERATED_TOKEN,
        normalize_winner_config,
        write_case,
    )


class _FakeTensor:
    def __init__(self) -> None:
        self.shape = (4, 8)
        self.dtype = "float16"
        self.device = "cuda:0"
        self.data_ptr = 0
        self.element_size = 2
        self.numel = 32

    def stride(self):
        return [8, 1]

    def detach(self):
        return self

    def reshape(self, *_args):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return [0.0]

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


class WriteCaseTest(unittest.TestCase):
    def test_same_kernel_writes_identical_metadata_without_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compile.json"
            options = {
                "arch": "gfx942",
                "source": "tlx_ops",
                "target": "mm",
                "case": "case",
            }
            entry = write_case(directory, _FakeKernel(), **options)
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
            write_case(directory, _FakeKernel(), **options)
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
                    _FakeKernel(),
                    arch="gfx942",
                    source="tlx_ops",
                    target="mm",
                    case="case",
                    extra={
                        "winner_config": "<triton.runtime.autotuner.Config object at 0x1>"
                    },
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
    def _enter(self, autotuner):
        stubs, module = _stub_heuristics(type(autotuner))
        saved = {}
        for name, stub in {**stubs, _HEURISTICS_PATH: module}.items():
            saved[name] = sys.modules.get(name, None)
            sys.modules[name] = stub
        self.addCleanup(self._restore_modules, saved)
        session = CaptureSession()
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

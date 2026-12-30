# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tests for validate_benchmark_export.py (plain python3)."""

import hashlib
import json
import os
import tempfile
import unittest

try:
    from triton.benchmarks.tools.validate_benchmark_export import (
        _profile_hash_problems,
        check_benchmark_only,
        check_hashes,
        check_llir_structure,
        find_generated_problems,
        find_loc_problems,
        main,
        manifest_compile_only_targets,
        validate_tree,
    )
except ImportError:
    # Plain python3 (no buck packaging): the module lives next to this test.
    # pyrefly: ignore [missing-import]
    from validate_benchmark_export import (
        _profile_hash_problems,
        check_benchmark_only,
        check_hashes,
        check_llir_structure,
        find_generated_problems,
        find_loc_problems,
        main,
        manifest_compile_only_targets,
        validate_tree,
    )

_TOKEN = "@" + "generated"

_CLEAN_LLIR = (
    f"; {_TOKEN} by triton.benchmarks.tools.capture; do not edit.\n"
    + """\
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target triple = "amdgcn-amd-amdhsa"
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32"
define amdgpu_kernel void @k(ptr %a) {
  %v = load i32, ptr %a
  ret void
}
!llvm.module.flags = !{!0}
!0 = !{i32 2, !"Debug Info Version", i32 3}
"""
)

_DIRTY_LLIR = _CLEAN_LLIR + '!1 = !DIFile(filename: "gfx942.py", directory: "/tmp")\n'

_CLEAN_TTIR = f"""\
// {_TOKEN} by triton.benchmarks.tools.capture; do not edit.
module {{
  tt.func public @k(%a: !tt.ptr<i64>) {{
    %c = arith.constant 128 : i32
    tt.return
  }}
}}
"""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_case(root: str, llir: str = _CLEAN_LLIR) -> str:
    cdir = os.path.join(root, "gfx942", "tlx_ops", "mm", "case1")
    os.makedirs(cdir)
    files = {
        "kernel.llir": llir,
    }
    compile_info = {
        "arch": "gfx942",
        "source": "tlx_ops",
        "target": "mm",
        "case": "case1",
        "files": {
            stage: {"file": name, "sha256": _sha(text)}
            for stage, (name, text) in zip(("llir",), files.items())
        },
    }
    for name, text in files.items():
        with open(os.path.join(cdir, name), "w") as f:
            f.write(text)
    with open(os.path.join(cdir, "compile.json"), "w") as f:
        json.dump(compile_info, f)
    manifest = {
        "arch": "gfx942",
        "artifacts": [compile_info],
        "failures": [],
    }
    with open(os.path.join(root, "gfx942", "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return cdir


_PROVENANCE = {
    "kind": "device",
    "part": "test part (not a real part)",
    "partition": "test partition (not a real partition)",
    "warp_size": 64,
    "shared_bytes_per_block": 65536,
    "reported_arch_id": "gfx942:xnack-",
    "triton_version": "3.10.0",
}


def _make_current(root: str, mutate=None) -> None:
    """Turn the legacy fixture into a schema version 2 case and manifest."""
    cdir = os.path.join(root, "gfx942", "tlx_ops", "mm", "case1")
    with open(os.path.join(cdir, "compile.json")) as f:
        info = json.load(f)
    info.update(
        schema_version=2,
        target_arch="gfx942",
        provenance=dict(_PROVENANCE),
        launch={"block": {"shared": 4096}},
    )
    if mutate is not None:
        mutate(info)
    with open(os.path.join(cdir, "compile.json"), "w") as f:
        json.dump(info, f)
    manifest_path = os.path.join(root, "gfx942", "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest["artifacts"] = [info]
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)


def _pointer_launch(*, declared=True, raw=False):
    arg = {
        "name": "group_a_ptrs",
        "kind": "tensor",
        "dtype": "int64",
        "shape": [1],
        "stride": [1],
        "role": "in",
    }
    if raw:
        arg["values"] = [9876543210]
    launch = {"block": {"shared": 4096}, "args": [arg]}
    if declared:
        arg.update(
            kind="pointer_table",
            role_source="declared",
            alignment_bytes=16,
            entries=[{"buffer": "a0", "offset_bytes": 0}],
        )
        launch["buffers"] = [
            {
                "id": "a0",
                "dtype": "float16",
                "shape": [4, 8],
                "stride": [8, 1],
                "role": "in",
                "role_source": "declared",
                "alignment_bytes": 16,
            }
        ]
    return launch


class SchemaTest(unittest.TestCase):
    def test_legacy_tree_passes_with_a_listing_until_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            report = validate_tree(tmp, "gfx942")
            self.assertEqual(report["failures"], {})
            self.assertEqual(report["legacy"], ["tlx_ops/mm/case1"])
            self.assertEqual(main(["--arch", "gfx942", "--out", tmp]), 0)
            strict = validate_tree(tmp, "gfx942", require_current_schema=True)
            self.assertIn("tlx_ops/mm/case1", strict["failures"])
            self.assertEqual(
                main(["--arch", "gfx942", "--out", tmp, "--require-current-schema"]),
                1,
            )
            # A scope with no legacy cases isn't held back by the rest.
            self.assertEqual(
                validate_tree(
                    tmp, "gfx942", "tlx_tutorials", require_current_schema=True
                )["legacy"],
                [],
            )

    def test_current_case_passes_the_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            _make_current(tmp)
            report = validate_tree(tmp, "gfx942", require_current_schema=True)
            self.assertEqual(report["failures"], {})
            self.assertEqual(report["legacy"], [])

    def test_malformed_and_unknown_versions_hard_fail(self) -> None:
        mutations = {
            "unknown version": lambda i: i.update(schema_version=3),
            "no provenance": lambda i: i.pop("provenance"),
            "null target": lambda i: i.update(target_arch=None),
            "bool warp": lambda i: i["provenance"].update(warp_size=True),
            "wrong warp": lambda i: i["provenance"].update(warp_size=32),
            "shared over capacity": lambda i: i.update(
                launch={"block": {"shared": 65537}}
            ),
            # A stored kind that contradicts the per-record signal is
            # ignored: kind=compile_only with an agreeing device id is a
            # device-honest record, not a failure. Only a disagreeing id
            # still fails the arch-agreement honesty check.
            "compile_only kind, wrong-arch device id": lambda i: i["provenance"].update(
                kind="compile_only",
                reported_arch_id="gfx950:xnack-",
            ),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                _write_case(tmp)
                _make_current(tmp, mutate)
                report = validate_tree(tmp, "gfx942")
                self.assertIn("tlx_ops/mm/case1", report["failures"])

    def test_kind_free_and_contradictory_kind_records_validate(self) -> None:
        passing = {
            "kind-free device record": lambda i: i["provenance"].pop("kind"),
            "compile_only kind, agreeing device id": lambda i: i["provenance"].update(
                kind="compile_only",
                reported_arch_id="gfx942:xnack-",
            ),
            "unknown kind, agreeing device id": lambda i: i["provenance"].update(
                kind="banana",
            ),
            "device kind, null reported id": lambda i: i["provenance"].update(
                kind="device",
                reported_arch_id=None,
            ),
        }
        for name, mutate in passing.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                _write_case(tmp)
                _make_current(tmp, mutate)
                self.assertEqual(validate_tree(tmp, "gfx942")["failures"], {})

    def test_compile_only_record_passes_and_feeds_the_hash_map(self) -> None:
        compile_only = {
            "part": "gfx942",
            "partition": "logical device",
            "warp_size": 64,
            "shared_bytes_per_block": 65536,
            "reported_arch_id": None,
            "triton_version": "3.10.0",
        }
        digest = "ab" * 32
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            _make_current(tmp, lambda i: i["provenance"].update(compile_only))
            path = os.path.join(tmp, "gfx942", "manifest.json")
            with open(path) as f:
                manifest = json.load(f)
            manifest["compile_only_profile_hashes"] = {"tlx_ops": {"mm": digest}}
            with open(path, "w") as f:
                json.dump(manifest, f)
            self.assertEqual(validate_tree(tmp, "gfx942")["failures"], {})

    def test_stale_profile_hash_without_a_compile_only_case_fails(self) -> None:
        digest = "ab" * 32
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            _make_current(tmp)
            path = os.path.join(tmp, "gfx942", "manifest.json")
            with open(path) as f:
                manifest = json.load(f)
            manifest["compile_only_profile_hashes"] = {"tlx_ops": {"mm": digest}}
            with open(path, "w") as f:
                json.dump(manifest, f)
            report = validate_tree(tmp, "gfx942")
            self.assertTrue(
                any("stale hash" in p for p in report["failures"]["manifest.json"])
            )

    def test_manifest_compile_only_targets_read_path(self) -> None:
        digest = "ab" * 32
        device = dict(_PROVENANCE)
        compile_only = {**_PROVENANCE, "reported_arch_id": None}
        legacy = {"arch": "gfx942"}
        mm = {"source": "tlx_ops", "target": "mm", "provenance": device}
        mm_free = {"source": "tlx_ops", "target": "mm", "provenance": compile_only}
        mm_legacy = {"source": "tlx_ops", "target": "mm"}
        hashed = {"compile_only_profile_hashes": {"tlx_ops": {"mm": digest}}}
        self.assertEqual(manifest_compile_only_targets(hashed), {("tlx_ops", "mm")})
        self.assertEqual(manifest_compile_only_targets({}), set())
        self.assertEqual(
            manifest_compile_only_targets({"compile_only_profile_hashes": []}),
            set(),
        )
        self.assertEqual(
            manifest_compile_only_targets(
                {"compile_only_profile_hashes": {"tlx_ops": ["mm"]}}
            ),
            set(),
        )
        # No map: vacuous. A map that names nothing filed is still the
        # pre-existing dangling-name failure, not a stale hash.
        self.assertEqual(_profile_hash_problems({}, [mm]), [])
        self.assertTrue(
            any("doesn't carry" in p for p in _profile_hash_problems(hashed, []))
        )
        # A compile-only-dispatching case -- kind-free or stamped --
        # satisfies the hash; mixed targets pass with just one.
        self.assertEqual(_profile_hash_problems(hashed, [mm_free]), [])
        self.assertEqual(
            _profile_hash_problems(
                hashed, [{**mm_free, "provenance": {"reported_arch_id": None}}]
            ),
            [],
        )
        self.assertEqual(_profile_hash_problems(hashed, [mm_free, mm]), [])
        # Device-only and legacy-only filings under a hash are stale.
        for artifacts in ([mm], [mm_legacy]):
            with self.subTest(artifacts=artifacts):
                problems = _profile_hash_problems(hashed, artifacts)
                self.assertTrue(any("stale hash" in p for p in problems), problems)

    def test_llir_triple_and_manifest_provenance_must_agree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(
                tmp,
                llir=_CLEAN_LLIR.replace("amdgcn-amd-amdhsa", "amdgpu9.50-amd-amdhsa"),
            )
            _make_current(tmp)
            self.assertIn("tlx_ops/mm/case1", validate_tree(tmp, "gfx942")["failures"])
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            _make_current(tmp)
            path = os.path.join(tmp, "gfx942", "manifest.json")
            with open(path) as f:
                manifest = json.load(f)
            manifest["artifacts"][0]["provenance"]["part"] = "another test part"
            with open(path, "w") as f:
                json.dump(manifest, f)
            report = validate_tree(tmp, "gfx942")
            self.assertTrue(
                any(
                    "provenance disagree" in p
                    for p in report["failures"]["manifest.json"]
                )
            )

    def test_declared_buffers_pass_and_plain_tables_hard_fail_v2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            _make_current(tmp, lambda i: i.update(launch=_pointer_launch()))
            self.assertEqual(
                validate_tree(tmp, "gfx942", require_current_schema=True)["failures"],
                {},
            )
        for launch in (
            _pointer_launch(declared=False),
            _pointer_launch(declared=False, raw=True),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                _write_case(tmp)
                _make_current(tmp, lambda i, x=launch: i.update(launch=x))
                self.assertIn(
                    "tlx_ops/mm/case1", validate_tree(tmp, "gfx942")["failures"]
                )

    def test_legacy_raw_pointers_are_listed_until_the_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            # Legacy case and manifest, both carrying the exporting address.
            for path, key in (
                (os.path.join(tmp, "gfx942/tlx_ops/mm/case1/compile.json"), None),
                (os.path.join(tmp, "gfx942/manifest.json"), "artifacts"),
            ):
                with open(path) as f:
                    doc = json.load(f)
                (doc[key][0] if key else doc)["launch"] = _pointer_launch(
                    declared=False, raw=True
                )
                with open(path, "w") as f:
                    json.dump(doc, f)
            report = validate_tree(tmp, "gfx942")
            self.assertEqual(report["failures"], {})
            self.assertEqual(report["legacy"], ["tlx_ops/mm/case1"])
            self.assertEqual(report["legacy_unsafe"], ["tlx_ops/mm/case1"])
            self.assertEqual(main(["--arch", "gfx942", "--out", tmp]), 0)
            strict = validate_tree(tmp, "gfx942", require_current_schema=True)
            self.assertTrue(
                any(
                    "raw pointer values" in p
                    for p in strict["failures"]["tlx_ops/mm/case1"]
                )
            )


class GateTest(unittest.TestCase):
    def test_benchmark_only(self) -> None:
        ok = [
            "fbcode/triton/benchmarks/fbexperimental_triton_tlx_ops/gfx942/tlx_ops/mm/case1/kernel.llir"
        ]
        self.assertEqual(check_benchmark_only(ok, "gfx942", "tlx_ops/mm"), [])
        bad = ok + ["fbcode/triton/benchmarks/gfx942/tlx_ops/mm/case1/kernel.llir"]
        self.assertEqual(len(check_benchmark_only(bad, "gfx942", "tlx_ops/mm")), 1)
        wrong_arch = [
            "fbcode/triton/benchmarks/fbexperimental_triton_tlx_ops/gfx950/tlx_ops/mm/case1/kernel.llir"
        ]
        self.assertEqual(len(check_benchmark_only(wrong_arch, "gfx942")), 1)

    def test_changed_file_gate_requires_config_under_nested_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            kernel = (
                "fbcode/triton/benchmarks/fbexperimental_triton_tlx_ops/"
                "gfx942/tlx_ops/mm/case1/kernel.llir"
            )
            paths = os.path.join(tmp, "changed.txt")
            args = ["--arch", "gfx942", "--out", tmp, "--changed-files", paths]
            with open(paths, "w") as f:
                f.write(kernel + "\n")
            self.assertEqual(main(args), 1)
            with open(paths, "a") as f:
                f.write(kernel.removesuffix("kernel.llir") + "compile.json\n")
            self.assertEqual(main(args), 0)

    def test_loc_detection(self) -> None:
        self.assertEqual(find_loc_problems("kernel.llir", _CLEAN_LLIR), [])
        self.assertTrue(find_loc_problems("kernel.llir", _DIRTY_LLIR))
        # Non-LLIR stage names are not validated (never stored).
        self.assertEqual(find_loc_problems("kernel.ttir", _CLEAN_TTIR), [])

    def test_llir_structure(self) -> None:
        self.assertEqual(check_llir_structure(_CLEAN_LLIR), [])
        self.assertTrue(check_llir_structure("not ir at all"))

    def test_generated_marker_detection(self) -> None:
        self.assertEqual(find_generated_problems("kernel.llir", _CLEAN_LLIR), [])
        self.assertTrue(find_generated_problems("kernel.llir", "; ModuleID = 'x'\n"))
        self.assertEqual(find_generated_problems("compile.json", "{}"), [])

    def test_unmarked_kernel_fails_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp, llir=_CLEAN_LLIR.replace(_TOKEN, "plain"))
            report = validate_tree(tmp, "gfx942", "tlx_ops", "mm")
            self.assertEqual(report["ok"], 0)
            self.assertTrue(
                any(
                    "missing generated" in problem
                    for problem in report["failures"]["tlx_ops/mm/case1"]
                )
            )

    def test_tree_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = _write_case(tmp)
            self.assertEqual(check_hashes(cdir), [])
            report = validate_tree(tmp, "gfx942", "tlx_ops", "mm")
            self.assertEqual(report["cases"], 1)
            self.assertEqual(report["ok"], 1)
            self.assertEqual(report["failures"], {})
            # Corrupt one file: hash gate must fire.
            with open(os.path.join(cdir, "kernel.llir"), "a") as f:
                f.write("#loc = loc(/tmp/x.py:1:1)\n")
            report = validate_tree(tmp, "gfx942", "tlx_ops", "mm")
            self.assertEqual(report["ok"], 0)
            self.assertIn("tlx_ops/mm/case1", report["failures"])
            self.assertEqual(main(["--arch", "gfx942", "--out", tmp]), 1)


class ManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = temporary.name
        self.cdir = _write_case(self.root)
        self.path = os.path.join(self.root, "gfx942", "manifest.json")

    def read_manifest(self):
        with open(self.path) as stream:
            return json.load(stream)

    def write_manifest(self, manifest):
        with open(self.path, "w") as stream:
            json.dump(manifest, stream)

    def test_opaque_winner_config_fails_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_case(tmp)
            manifest_path = os.path.join(tmp, "gfx942", "manifest.json")
            with open(manifest_path) as f:
                manifest = json.load(f)
            manifest["artifacts"][0]["extra"] = {
                "winner_config": "<triton.runtime.autotuner.Config object at 0x1>"
            }
            with open(manifest_path, "w") as f:
                json.dump(manifest, f)
            # Scoped and unscoped validation both reject the object id.
            for scope in (("tlx_ops", "mm"), ()):
                report = validate_tree(tmp, "gfx942", *scope)
                self.assertTrue(
                    any(
                        "winner_config" in p
                        for p in report["failures"].get("manifest.json", [])
                    ),
                    scope,
                )

    def test_grid_repr_fails_in_case_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = _write_case(tmp)
            launch = {"grid": [4, 1, 1], "grid_repr": "<function grid at 0x7f00>"}
            config_path = os.path.join(cdir, "compile.json")
            with open(config_path) as f:
                info = json.load(f)
            info["launch"] = dict(launch)
            with open(config_path, "w") as f:
                json.dump(info, f)
            manifest_path = os.path.join(tmp, "gfx942", "manifest.json")
            with open(manifest_path) as f:
                manifest = json.load(f)
            manifest["artifacts"][0]["launch"] = dict(launch)
            with open(manifest_path, "w") as f:
                json.dump(manifest, f)
            report = validate_tree(tmp, "gfx942")
            for name in ("tlx_ops/mm/case1", "manifest.json"):
                self.assertTrue(
                    any("grid_repr" in p for p in report["failures"].get(name, [])),
                    name,
                )
            # The structured grid alone is the accepted launch record.
            del info["launch"]["grid_repr"]
            del manifest["artifacts"][0]["launch"]["grid_repr"]
            with open(config_path, "w") as f:
                json.dump(info, f)
            with open(manifest_path, "w") as f:
                json.dump(manifest, f)
            self.assertEqual(validate_tree(tmp, "gfx942")["failures"], {})

    def test_stale_manifest_hash_fails(self) -> None:
        manifest = self.read_manifest()
        manifest["artifacts"][0]["files"]["llir"]["sha256"] = "0" * 64
        self.write_manifest(manifest)
        self.assertEqual(check_hashes(self.cdir), [])
        report = validate_tree(self.root, "gfx942")
        self.assertIn("manifest.json", report["failures"])
        self.assertIn("disagree", report["failures"]["manifest.json"][0])
        self.assertEqual(main(["--arch", "gfx942", "--out", self.root]), 1)

    def test_missing_manifest_fails(self) -> None:
        os.unlink(self.path)
        self.assertIn("manifest.json", validate_tree(self.root, "gfx942")["failures"])

    def test_empty_corpus_fails(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(main(["--arch", "gfx942", "--out", empty]), 1)

    def test_wrong_architecture_fails(self) -> None:
        manifest = self.read_manifest()
        manifest["arch"] = "gfx950"
        self.write_manifest(manifest)
        self.assertIn("manifest.json", validate_tree(self.root, "gfx942")["failures"])

    def test_missing_kernel_fails(self) -> None:
        os.unlink(os.path.join(self.cdir, "kernel.llir"))
        report = validate_tree(self.root, "gfx942")
        self.assertIn("tlx_ops/mm/case1", report["failures"])

    def test_duplicate_manifest_case_fails(self) -> None:
        manifest = self.read_manifest()
        manifest["artifacts"].append(manifest["artifacts"][0])
        self.write_manifest(manifest)
        report = validate_tree(self.root, "gfx942")
        self.assertTrue(
            any("duplicate" in issue for issue in report["failures"]["manifest.json"])
        )

    def test_orphan_output_case_fails(self) -> None:
        manifest = self.read_manifest()
        manifest["artifacts"][0]["case"] = "other_case"
        self.write_manifest(manifest)
        report = validate_tree(self.root, "gfx942")
        self.assertTrue(
            any(
                "absent from manifest" in issue
                for issue in report["failures"]["manifest.json"]
            )
        )

    def test_hash_record_cannot_escape_case_directory(self) -> None:
        path = os.path.join(self.cdir, "compile.json")
        with open(path) as stream:
            info = json.load(stream)
        info["files"]["llir"]["file"] = "../kernel.llir"
        with open(path, "w") as stream:
            json.dump(info, stream)
        self.assertTrue(
            any("invalid filename" in issue for issue in check_hashes(self.cdir))
        )

    def test_compiled_for_another_arch_fails(self) -> None:
        manifest = self.read_manifest()
        manifest["artifacts"][0]["target_arch"] = "gfx950"
        self.write_manifest(manifest)
        report = validate_tree(self.root, "gfx942")
        self.assertTrue(
            any(
                "compiled for" in issue for issue in report["failures"]["manifest.json"]
            )
        )

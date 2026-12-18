# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tests for validate_benchmark_export.py (plain python3)."""

import hashlib
import json
import os
import tempfile
import unittest

try:
    from triton.benchmarks.tools.validate_benchmark_export import (
        check_benchmark_only,
        check_hashes,
        check_llir_structure,
        find_generated_problems,
        find_loc_problems,
        main,
        validate_tree,
    )
except ImportError:
    # Plain python3 (no buck packaging): the module lives next to this test.
    # pyrefly: ignore [missing-import]
    from validate_benchmark_export import (
        check_benchmark_only,
        check_hashes,
        check_llir_structure,
        find_generated_problems,
        find_loc_problems,
        main,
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

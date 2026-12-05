# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Verify exported kernel.llir files are exactly the IR consumable by LLVM.

For every case dir under <out>/<arch> with a kernel.llir, structural checks
confirm a well-formed LLVM module for the arch. When a saved reference output
(``kernel.amdgcn`` / ``kernel.ptx``) is present -- legacy corpora, or a local
export that kept best-effort references -- this re-feeds the saved LLVM IR
text through the production Triton-Beta backend stage
(``HIPBackend.make_amdgcn`` on AMD, ``CUDABackend.make_ptx`` on NVIDIA -- the
same entries the exporters' compilations used) and compares the result with
the reference. An exact (or comment-normalized) match proves the .llir is
byte-for-byte the input LLVM consumed. Cases without a reference only get
structural checks: the corpus stores the LLIR input, not the backend output
(the benchmark is used for the amdgcn, not a snapshot of it).

Run on the export host (CPU-only, no GPU kernels launched)::

    buck2 run @fbcode//mode/opt-amd-gpu fbcode//triton/benchmarks/tools:verify_llir -- \\
        --arch gfx950 --out /data/llvm_export_20250101

Requires TRITON_AMD_CODEGEN_PATH on AMD (same as the exporters).
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys

import torch  # noqa: F401 - imported for triton backend discovery at runtime
from triton.benchmarks.tools.llir_build import (
    iter_cases,
    KERNEL_RE,
    PTX_KERNEL_RE,
    round_trip,
    round_trip_ptx,
)


def structural_check(text: str, arch: str = "gfx950") -> list[str]:
    """Well-formed LLVM IR module for the arch; returns problem strings."""
    problems = []
    if "; ModuleID" not in text[:500] and "source_filename" not in text[:500]:
        problems.append("missing LLVM module header")
    if arch.startswith("sm"):
        # NVPTX LLIR from the MLIR LLVM dialect carries no target-triple
        # line; the ptx_kernel definitions are the arch marker.
        if not PTX_KERNEL_RE.search(text):
            problems.append("no ptx_kernel definition")
    else:
        if not re.search(r'target triple = "amdgpu[\d.]*-amd-amdhsa"', text) and (
            'target triple = "amdgcn-amd-amdhsa"' not in text
        ):
            problems.append("missing amdgcn triple")
        if not KERNEL_RE.search(text):
            problems.append("no amdgpu_kernel definition")
    if "target datalayout" not in text:
        problems.append("missing datalayout")
    for marker in ("tt.func", "#ttg", "ttg.", "// -----//"):
        if marker in text:
            problems.append(f"contains MLIR marker {marker!r}")
    return problems


def normalize_amdgcn(text: str) -> str:
    """Drop comments/blank lines for comparison (code lines only)."""
    out = []
    for line in text.splitlines():
        line = line.split(";")[0].rstrip()
        if line.strip():
            out.append(line)
    return "\n".join(out) + "\n"


def normalize_ptx(text: str) -> str:
    """Drop // comments/blank lines for comparison (code lines only)."""
    out = []
    for line in text.splitlines():
        line = line.split("//")[0].rstrip()
        if line.strip():
            out.append(line)
    return "\n".join(out) + "\n"


def _normalize(text: str, arch: str) -> str:
    return normalize_ptx(text) if arch.startswith("sm") else normalize_amdgcn(text)


_DEFAULT_LABEL = "disable_packed_fp32_ops=False enable_fp_fusion=True"


def _match_candidate(candidates, ref, ref_norm, arch: str = "gfx950"):
    """First exact match wins, else first comment-normalized match."""
    fallback = None
    for opts, regen in candidates:
        if regen == ref:
            return ("exact", opts)
        if fallback is None and _normalize(regen, arch) == ref_norm:
            fallback = ("normalized", opts)
    return fallback


def _check_case(source, target, case, cdir, arch, dump_regen) -> str:
    """Verify one case dir. Returns a status counter name; prints details."""
    name = f"{source}/{target}/{case}"
    llir = open(os.path.join(cdir, "kernel.llir")).read()
    problems = structural_check(llir, arch)
    if problems:
        print(f"[verify] STRUCT {name}: {problems}")
        return "structural_fail"
    ref_name = "kernel.ptx" if arch.startswith("sm") else "kernel.amdgcn"
    ref_path = os.path.join(cdir, ref_name)
    if not os.path.isfile(ref_path):
        print(f"[verify] SKIP {name}: no {ref_name}")
        return "skip"
    trip = round_trip_ptx if arch.startswith("sm") else round_trip
    try:
        candidates = trip(llir, arch)
    except Exception as e:  # noqa: BLE001 - record and continue
        print(f"[verify] ROUNDTRIP-FAIL {name}: {e}")
        return "roundtrip_fail"
    ref = open(ref_path).read()
    matched = _match_candidate(candidates, ref, _normalize(ref, arch), arch)
    if matched is None and not arch.startswith("sm"):
        # Fall back to the full grid (TLX per-config pressure flags).
        try:
            candidates = round_trip(llir, arch, full_grid=True)
        except Exception as e:  # noqa: BLE001 - record and continue
            print(f"[verify] ROUNDTRIP-FAIL {name}: {e}")
            return "roundtrip_fail"
        matched = _match_candidate(candidates, ref, _normalize(ref, arch), arch)
    if matched is not None:
        if matched[1] != _DEFAULT_LABEL:
            print(f"[verify] MATCH {name} [{matched[0]} {matched[1]}]")
        return matched[0]
    best = min(
        candidates,
        key=lambda c: len(
            list(difflib.unified_diff(ref.splitlines(), c[1].splitlines()))
        ),
    )
    n_diff = len(
        list(difflib.unified_diff(ref.splitlines(), best[1].splitlines(), lineterm=""))
    )
    print(f"[verify] DIVERGED {name} [closest={best[0]}]: {n_diff} diff lines")
    if dump_regen:
        dump = os.path.join(dump_regen, source, target, case)
        os.makedirs(dump, exist_ok=True)
        for opts, regen in candidates:
            safe = opts.replace("=", "-").replace(" ", "_")
            with open(os.path.join(dump, f"regen.{safe}.s"), "w") as f:
                f.write(regen)
    return "diverged"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify exported LLIR via LLVM.")
    parser.add_argument(
        "--arch",
        required=True,
        choices=["gfx950", "gfx942", "gfx1250", "sm90", "sm100"],
    )
    parser.add_argument("--out", required=True, help="export root")
    parser.add_argument("--limit", type=int, default=0, help="check at most N cases")
    parser.add_argument(
        "--match", default="", help="only check cases whose path contains this"
    )
    parser.add_argument(
        "--dump-regen",
        default="",
        help="write regenerated amdgcn for diverged cases under this dir",
    )
    parser.add_argument(
        "--skip-round-trip",
        action="store_true",
        help="structural checks only (no LLVM compilation)",
    )
    args = parser.parse_args(argv)

    cases = list(iter_cases(args.out, args.arch))
    if args.match:
        cases = [c for c in cases if args.match in "/".join(c[:3])]
    if args.limit:
        cases = cases[: args.limit]
    print(f"[verify] {len(cases)} cases with kernel.llir", flush=True)
    counts = {
        "exact": 0,
        "normalized": 0,
        "structural_fail": 0,
        "roundtrip_fail": 0,
        "diverged": 0,
        "skip": 0,
    }
    for i, (source, target, case, cdir) in enumerate(cases):
        if args.skip_round_trip:
            llir = open(os.path.join(cdir, "kernel.llir")).read()
            problems = structural_check(llir, args.arch)
            if problems:
                counts["structural_fail"] += 1
                print(f"[verify] STRUCT {source}/{target}/{case}: {problems}")
            continue
        status = _check_case(source, target, case, cdir, args.arch, args.dump_regen)
        if status in counts:
            counts[status] += 1
        if (i + 1) % 50 == 0:
            print(f"[verify] ... {i + 1}/{len(cases)}", flush=True)
    print(
        json.dumps(
            {
                "cases": len(cases),
                "exact": counts["exact"],
                "normalized_match": counts["normalized"],
                "structural_fail": counts["structural_fail"],
                "roundtrip_fail": counts["roundtrip_fail"],
                "diverged": counts["diverged"],
                "skip": counts["skip"],
            }
        )
    )
    failed = counts["structural_fail"] + counts["roundtrip_fail"] + counts["diverged"]
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

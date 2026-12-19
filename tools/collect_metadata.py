# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Collect benchmark-ready metadata for the pruned corpus.

Walks ``<out>/<arch>`` case dirs (grouping multi-kernel ``__kN`` siblings)
and writes ``metadata.json``: per-kernel launch readiness plus grid, block,
per-arg and indirect-buffer byte summaries, with per-case problem FLOPs (approximate
formulas from each case's ``input_spec``) and arithmetic intensity.

CPU-only; needs no GPU or triton import::

    python3 collect_metadata.py --arch gfx950 --out /data/llvm_export
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

# Version 2 counts indirect buffers once and emits them per kernel.
VERSION = 2
CASE_SUFFIX_RE = re.compile(r"__k\d+$")
# Threads per warp/wavefront by arch (mirrors launch_hip / launch_cuda).
WAVEFRONTS = {"gfx950": 64, "gfx942": 64, "gfx1250": 32, "sm90": 32, "sm100": 32}


def _siblings():
    """Sibling helpers (buck layout, mirrored for plain python3)."""
    try:
        from triton.benchmarks.tools.capture import iter_cases
        from triton.benchmarks.tools.launch_hip import (
            drop_specialized_args,
            parse_kernel_signature,
            strip_scratch,
            validate_launch,
        )
    except ImportError:
        from capture import iter_cases  # pyrefly: ignore [missing-import]
        from launch_hip import (  # pyrefly: ignore [missing-import]
            drop_specialized_args,
            parse_kernel_signature,
            strip_scratch,
            validate_launch,
        )
    return (
        iter_cases,
        parse_kernel_signature,
        strip_scratch,
        validate_launch,
        drop_specialized_args,
    )


_DTYPE_BYTES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2fnuz": 1,
    "float8_e8m0fnu": 1,
    "float16": 2,
    "bfloat16": 2,
    "half": 2,
    "bf16": 2,
    "fp16": 2,
    "int16": 2,
    "uint16": 2,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "fp32": 4,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
    "fp64": 8,
}


try:
    from triton.benchmarks.tools.spec_flops import problem_flops
except ImportError:
    # Plain python3 (no buck packaging): load the sibling file by path so no
    # pyrefly suppression is needed for the fallback.
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "spec_flops",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "spec_flops.py"),
    )
    if _spec is None or _spec.loader is None:
        raise RuntimeError("cannot load spec_flops fallback for collect_metadata")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    problem_flops = _mod.problem_flops


# Same marker as capture.GENERATED_TOKEN / GENERATED_JSON_VALUE (this script
# also runs without buck packaging, so it does not import capture).
_GENERATED_TOKEN = "@" + "generated"
_GENERATED_JSON_VALUE = "by triton.benchmarks.tools; regenerate, do not edit"


def _logical_nbytes(rec: dict) -> int | None:
    """Logical bytes of a tensor-like record, not its padded storage."""
    try:
        elems = 1
        for dim in rec.get("shape") or []:
            elems *= int(dim)
    except (TypeError, ValueError):
        return None
    size = _DTYPE_BYTES.get(str(rec.get("dtype", "")))
    return elems * size if size is not None else None


def _arg_nbytes(rec: dict, sig_entry) -> int | None:
    """Byte size of one recorded arg (tensor dims or scalar width)."""
    if rec.get("kind") in ("tensor", "pointer_table"):
        return _logical_nbytes(rec)
    _kind, bits = sig_entry
    return bits // 8


def _counted(role, nbytes: int) -> tuple[int, int]:
    """(input, output) bytes for a role; an inout is read and written."""
    if role == "inout":
        return nbytes, nbytes
    return (0, nbytes) if role == "out" else (nbytes, 0)


def _launch_details(launch: dict, sig, strip_scratch, wavefront: int) -> dict:
    """Grid/block/arg summaries plus input/output bytes for a valid launch."""
    user_sig, _n_scratch = strip_scratch(sig, launch)
    block = launch.get("block") or {}
    grid = launch["grid"]
    ctas = 1
    for dim in grid:
        ctas *= dim
    in_bytes = out_bytes = 0
    exact = True
    # A pointer table is a small input; the matrices behind it aren't
    # arguments, so each declared buffer counts exactly once below however
    # many tables alias it.
    records = [
        (rec.get("role"), _arg_nbytes(rec, entry))
        for rec, entry in zip(launch["args"], user_sig)
    ]
    args = [
        {"name": rec.get("name"), "nbytes": nbytes}
        for rec, (_role, nbytes) in zip(launch["args"], records)
    ]
    buffers = [
        {"id": rec.get("id"), "role": rec.get("role"), "nbytes": _logical_nbytes(rec)}
        for rec in launch.get("buffers") or []
    ]
    records.extend((rec["role"], rec["nbytes"]) for rec in buffers)
    for role, nbytes in records:
        if nbytes is None:
            exact = False
        else:
            read, written = _counted(role, nbytes)
            in_bytes += read
            out_bytes += written
    return {
        "grid": grid,
        "ctas": ctas,
        "threads": int(block["num_warps"]) * wavefront,
        "shared": block.get("shared"),
        "args": args,
        "buffers": buffers,
        "input_bytes": in_bytes if exact else None,
        "output_bytes": out_bytes if exact else None,
    }


def kernel_record(
    cdir: str, parse, strip_scratch, validate, wavefront: int = 64, normalize=None
) -> dict:
    """One kernel's metadata: launch readiness plus summaries when valid."""
    rec: dict = {"dir": os.path.basename(cdir)}
    try:
        with open(os.path.join(cdir, "compile.json")) as f:
            compile_info = json.load(f)
    except (OSError, ValueError):
        compile_info = {}
    if not isinstance(compile_info, dict):
        compile_info = {}
    rec["input_spec"] = compile_info.get("input_spec")
    launch = compile_info.get("launch")
    try:
        with open(os.path.join(cdir, "kernel.llir")) as f:
            llir = f.read()
        name, sig = parse(llir)
    except (OSError, ValueError):
        rec["status"] = "bad-llir"
        return rec
    rec["name"] = name
    if normalize is not None:
        launch = normalize(launch, sig)
    problems = validate(launch, sig)
    if problems:
        rec["status"] = problems[0]
        rec["problems"] = problems
        return rec
    if launch is None:
        rec["status"] = "missing-launch"
        return rec
    try:
        details = _launch_details(launch, sig, strip_scratch, wavefront)
    except (KeyError, TypeError, ValueError) as e:
        rec["status"] = "bad-launch"
        rec["problems"] = [f"bad-launch: {e!r}"]
        return rec
    rec["status"] = "ok"
    rec.update(details)
    return rec


def group_key(case: str) -> str:
    """Case group for a case dir (multi-kernel __kN siblings grouped)."""
    return CASE_SUFFIX_RE.sub("", case)


def case_record(source: str, target: str, group: str, kernels: list) -> dict:
    """One case group's metadata: kernels plus FLOPs and intensity."""
    flops = formula = None
    for kernel in kernels:
        spec = kernel.pop("input_spec", None)
        if flops is None and spec is not None:
            flops, formula = problem_flops(source, target, spec)
    total_in = total_out = 0
    exact = True
    for kernel in kernels:
        for key in ("input_bytes", "output_bytes"):
            value = kernel.get(key)
            if value is None:
                exact = False
            elif key == "input_bytes":
                total_in += value
            else:
                total_out += value
    total = total_in + total_out if exact else None
    intensity = flops / total if flops is not None and total else None
    return {
        "source": source,
        "target": target,
        "case": group,
        "kernels": kernels,
        "flops": flops,
        "flops_from": formula,
        "total_bytes": total,
        "intensity_flop_per_byte": intensity,
    }


def collect(out_root: str, arch: str) -> dict:
    """Collect per-case metadata for one arch. Returns the metadata doc."""
    iter_cases, parse, strip_scratch, validate, normalize = _siblings()
    wavefront = WAVEFRONTS.get(arch, 64)
    groups: dict[tuple[str, str, str], list] = {}
    for source, target, case, cdir in iter_cases(out_root, arch):
        rec = kernel_record(
            cdir, parse, strip_scratch, validate, wavefront, normalize=normalize
        )
        groups.setdefault((source, target, group_key(case)), []).append(rec)
    cases = [
        case_record(source, target, group, sorted(kernels, key=lambda r: r["dir"]))
        for (source, target, group), kernels in sorted(groups.items())
    ]
    kernels = [k for case in cases for k in case["kernels"]]
    return {
        "version": VERSION,
        "arch": arch,
        "cases": cases,
        "summary": {
            "cases": len(cases),
            "kernels": len(kernels),
            "replay_ready": sum(1 for k in kernels if k["status"] == "ok"),
            "flops_known": sum(1 for c in cases if c["flops"] is not None),
            "bytes_known": sum(1 for c in cases if c["total_bytes"] is not None),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Collect corpus metadata.")
    parser.add_argument(
        "--arch",
        required=True,
        choices=["gfx950", "gfx942", "gfx1250", "sm90", "sm100"],
    )
    parser.add_argument("--out", required=True, help="export root")
    args = parser.parse_args(argv)
    doc = collect(args.out, args.arch)
    path = os.path.join(args.out, args.arch, "metadata.json")
    with open(path, "w") as f:
        json.dump(
            {_GENERATED_TOKEN: _GENERATED_JSON_VALUE, **doc},
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")
    summary = doc["summary"]
    print(
        f"[collect] {path}: cases={summary['cases']} "
        f"kernels={summary['kernels']} "
        f"replay_ready={summary['replay_ready']} "
        f"flops_known={summary['flops_known']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

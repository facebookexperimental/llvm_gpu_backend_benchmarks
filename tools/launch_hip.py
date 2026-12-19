# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""HIP runtime launcher for exported LLVM-stage kernels.

For every case dir with a kernel.llir plus a compile.json ``launch`` record
(see capture.record_launch), this builds a launchable HSACO from the saved
LLIR (default backend options), replays the recorded launch on GPU via raw
HIP module calls, and reports median ms plus output finiteness::

    buck2 run @fbcode//mode/opt-amd-gpu fbcode//triton/benchmarks/tools:launch_hip -- \\
        --arch gfx950 --out /data/llvm_export_20250101 [--match mm] [--limit 5]

Requires a GPU host, torch, and TRITON_AMD_CODEGEN_PATH (same as the
exporters). Cases without launch metadata (older exports) report
``missing-launch``; multi-CTA/cluster launches report ``unsupported``.
Declared pointer tables are rebuilt from fresh indirect-buffer allocations;
an undeclared table, or one still carrying the exporting process's raw
addresses, is refused before anything allocates. Top-level imports are
stdlib plus the stdlib-only ``case_schema``, so the pure helpers stay
plain-python testable; torch/triton load lazily inside the GPU path.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
from typing import Any, NamedTuple

try:
    from triton.benchmarks.tools.case_schema import (
        DTYPE_BYTES,
        launch_buffer_problems,
        storage_extent_elements,
    )
except ImportError:
    # Plain python3: sibling file in the same directory.
    from case_schema import (  # pyrefly: ignore [missing-import]
        DTYPE_BYTES,
        launch_buffer_problems,
        storage_extent_elements,
    )

WARMUP = 10
REPS = 30
SEED = 0

_SIG_RE = re.compile(
    r"define (?:amdgpu_kernel|ptx_kernel) void @([a-zA-Z_][a-zA-Z0-9_]*)\("
)
# gfx1250 (CDNA5) has 32-lane waves; gfx942/gfx950 have 64.
_WARP_SIZES = {"gfx942": 64, "gfx950": 64, "gfx1250": 32}


def warp_size_for_arch(arch: str) -> int:
    """Lanes per wave for a replay arch (raises ValueError when unknown)."""
    try:
        return _WARP_SIZES[arch]
    except KeyError:
        raise ValueError(f"unknown warp size for arch {arch!r}") from None


_EXTERNAL_SMEM_RE = re.compile(r"@global_smem = external[^\n]*addrspace\(3\)")


# Triton 3.10+ allocates all AMD LDS statically (block["shared"] is already
# in the HSACO), so replay requests 0 dynamic LDS. Older captures still need
# the recorded shared size passed through.
def dynamic_shared_bytes(triton_version: str, block: dict, llir: str = "") -> int:
    """Dynamic LDS bytes to pass to hipModuleLaunchKernel.

    The LLIR decides when it is available: an external @global_smem is
    dynamic however new the backend that recompiles it is (the HSACO's
    group segment stays 0), while a sized one is already static.
    """
    if "@global_smem" in llir:
        return int(block.get("shared") or 0) if _EXTERNAL_SMEM_RE.search(llir) else 0
    try:
        major, minor, *_ = triton_version.split(".")
        if (int(major), int(minor)) < (3, 10):
            return int(block.get("shared") or 0)
    except (ValueError, AttributeError):
        pass
    return 0


def parse_kernel_signature(llir: str) -> tuple[str, list[tuple[str, int]]]:
    """Parse the kernel/function name plus [(kind, bits)] params.

    Handles both AMD (``amdgpu_kernel``) and NVIDIA (``ptx_kernel``) LLIR.
    Kinds: ``ptr`` (any addrspace), ``int`` (iN), ``float`` (half/bfloat/
    float/double). Raises ValueError when no kernel or an unknown type.
    """
    m = _SIG_RE.search(llir)
    if not m:
        raise ValueError("no amdgpu_kernel/ptx_kernel definition")
    name = m.group(1)
    params = _kernel_param_text(llir, m.end())
    return name, [_classify_param(p) for p in _split_top_level(params)]


def _kernel_param_text(llir: str, start: int) -> str:
    """Param text up to the matching close paren (addrspace(1) nests)."""
    depth, i = 1, start
    while i < len(llir) and depth:
        if llir[i] == "(":
            depth += 1
        elif llir[i] == ")":
            depth -= 1
        i += 1
    if depth:
        raise ValueError("unterminated kernel signature")
    return llir[start : i - 1].strip()


def _classify_param(param: str) -> tuple[str, int]:
    """Map one param's leading LLVM type to (kind, bits)."""
    text = param.strip()
    m = re.match(r"(ptr|i\d+|half|bfloat|float|double)\b", text)
    if not m:
        raise ValueError(f"unsupported param {text!r}")
    ty = m.group(1)
    if ty == "ptr":
        return ("ptr", 64)
    if ty.startswith("i"):
        return ("int", int(ty[1:]))
    if ty in ("half", "bfloat"):
        return ("float", 16)
    if ty == "float":
        return ("float", 32)
    return ("float", 64)


def _split_top_level(params: str) -> list[str]:
    """Split signature params on top-level commas (attrs nest parens)."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(params):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(params[start:i])
            start = i + 1
    tail = params[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _is_ptr_arg(rec: dict) -> bool:
    """A pointer table occupies a pointer slot, exactly like a tensor."""
    return rec.get("kind") in ("tensor", "pointer_table")


def _is_none_arg(rec: dict) -> bool:
    return rec.get("kind") == "other" and (
        rec.get("type") == "NoneType" or rec.get("repr") == "None"
    )


def drop_specialized_args(
    launch: dict | None, sig: list[tuple[str, int]]
) -> dict | None:
    """Drop recorded args that Triton compiled in as constants.

    Triton turns None args and int args equal to 1 (unless listed in
    ``do_not_specialize``) into constants, so they are not kernel params.
    Records that list them have more args than the signature. None args are
    always dropped; int args equal to 1 are dropped only when their count is
    exactly the remaining surplus and the remaining args match the
    signature's pointer/scalar kinds. Returns a copy of the launch, or the
    launch unchanged when nothing is dropped.
    """
    if not launch:
        return launch
    args = launch.get("args") or []
    kept = [rec for rec in args if not _is_none_arg(rec)]
    ones = [
        i
        for i, rec in enumerate(kept)
        if rec.get("kind") == "int" and rec.get("value") == 1
    ]
    sizes = {len(strip_scratch(sig, launch)[0])}
    if len(sig) >= 2 and sig[-1][0] == "ptr" and sig[-2][0] == "ptr":
        sizes.add(len(sig) - 2)
    without_ones = [rec for i, rec in enumerate(kept) if i not in set(ones)]
    # A do_not_specialize int can also be 1 (NUM_HEADS=1 beside unit
    # strides): then only the stride-named ones were compiled in.
    stride_ones = {
        i
        for i in ones
        if str(kept[i].get("name", "")).lower().startswith(("stride", "stride_"))
        or "_stride" in str(kept[i].get("name", "")).lower()
    }
    without_stride_ones = [rec for i, rec in enumerate(kept) if i not in stride_ones]
    # Prefer reading the record as-is over dropping int args equal to 1.
    for candidate in (kept, without_ones, without_stride_ones):
        if any(
            len(candidate) == n_params
            and all(
                _is_ptr_arg(rec) == (kind == "ptr")
                for rec, (kind, _bits) in zip(candidate, sig)
            )
            for n_params in sizes
        ):
            kept = candidate
            break
    if len(kept) == len(args):
        return launch
    return {**launch, "args": kept}


def strip_scratch(
    sig: list[tuple[str, int]], launch: dict | None = None
) -> tuple[list[tuple[str, int]], int]:
    """Split a kernel signature into (user_params, n_scratch).

    Triton appends two trailing pointer params (global_scratch,
    profile_scratch); the replay passes NULL or an allocated buffer for
    each. Signatures without that trailer (hand-written LLIR) strip to
    (sig, 0).

    With a launch record, the trailer must be confirmed by it: recorded
    user args covering the whole signature mean the trailing pointers
    are user args, not scratch. Without a record, fall back to the
    trailing-pointer heuristic.
    """
    if len(sig) < 2 or sig[-1][0] != "ptr" or sig[-2][0] != "ptr":
        return sig, 0
    if launch is None:
        return sig[:-2], 2
    args = launch.get("args") or []
    if len(args) == len(sig):
        return sig, 0
    block = launch.get("block") or {}
    if (
        len(args) == len(sig) - 2
        or "global_scratch_size" in block
        or "profile_scratch_size" in block
    ):
        return sig[:-2], 2
    return sig, 0


def _arg_list_problem(args: list[dict], user_sig: list[tuple[str, int]]) -> str:
    """Why the recorded args cannot map one-to-one onto the user params
    (an arg the replay cannot build, e.g. a TMA descriptor, or a count
    mismatch), or "" when they can."""
    for rec in args:
        if rec.get("kind") not in ("tensor", "pointer_table", "int", "bool", "float"):
            if not _is_none_arg(rec):
                return f"unsupported: arg {rec.get('name')} is not a tensor or scalar"
    if len(args) != len(user_sig):
        return f"arg-count {len(args)} != signature {len(user_sig)}"
    return ""


def validate_launch(launch: dict | None, sig: list[tuple[str, int]]) -> list[str]:
    """Check a launch record against the parsed signature. Returns problems."""
    if not launch:
        return ["missing-launch"]
    # Safety first: raw addresses and undeclared tables are the status a
    # reader needs, not whatever grid problem happens to sit beside them.
    problems = launch_buffer_problems(launch)
    grid = launch.get("grid") or []
    if len(grid) != 3 or not all(isinstance(v, int) and v >= 0 for v in grid):
        problems.append("bad-grid")
    block = launch.get("block") or {}
    if not isinstance(block.get("num_warps"), int):
        problems.append("missing-num_warps")
    if block.get("num_ctas", 1) != 1:
        problems.append("unsupported: num_ctas != 1")
    cluster_dims = block.get("cluster_dims")
    if cluster_dims is not None and any(int(v) != 1 for v in cluster_dims):
        problems.append("unsupported: cluster_dims set")
    for key in ("global_scratch_size", "profile_scratch_size"):
        size = block.get(key, 0)
        if not isinstance(size, int) or size < 0:
            problems.append(f"bad-{key}")
    args = launch.get("args") or []
    if not isinstance(args, list) or not all(isinstance(a, dict) for a in args):
        return problems or ["bad-args"]
    user_sig, _n_scratch = strip_scratch(sig, launch)
    arg_list_problem = _arg_list_problem(args, user_sig)
    if arg_list_problem:
        problems.append(arg_list_problem)
        return problems
    for rec, (kind, _bits) in zip(args, user_sig):
        want = "ptr" if _is_ptr_arg(rec) else "scalar"
        got = "ptr" if kind == "ptr" else "scalar"
        if want != got:
            problems.append(f"arg {rec.get('name')}: {want} != {got}")
    return problems


_CLUSTER_RE = re.compile(r'"amdgpu-cluster-dims"="(\d+),(\d+),(\d+)"')


def cluster_dims_for_launch(launch: dict, llir: str) -> tuple[int, int, int]:
    """AMD workgroup-cluster dims: recorded ctas_per_cga, else the LLIR
    amdgpu-cluster-dims attribute older captures did not record."""
    recorded = (launch.get("block") or {}).get("ctas_per_cga")
    if recorded is not None:
        dims = tuple(int(v) for v in recorded)
        if len(dims) == 3 and all(v >= 1 for v in dims):
            return dims  # type: ignore[return-value]
        raise ValueError(f"bad ctas_per_cga {recorded!r}")
    m = _CLUSTER_RE.search(llir)
    return tuple(int(v) for v in m.groups()) if m else (1, 1, 1)  # type: ignore[return-value]


def make_arg_ptrs(
    arg_values: list, sig: list[tuple[str, int]]
) -> tuple[list, ctypes.Array]:
    """Build ctypes storage plus the void* array for hipModuleLaunchKernel.

    Returns (buffers, ptr_array); callers must keep buffers alive through
    the launch. Tensor values expose ``data_ptr()`` (raw ints also pass as
    addresses, for NULL scratch); scalars are ints, floats, or bools.
    Raises ValueError on kind/width mismatch.
    """
    if len(arg_values) != len(sig):
        raise ValueError(f"arg-count {len(arg_values)} != signature {len(sig)}")
    buffers: list = []
    ptrs = []
    for value, (kind, bits) in zip(arg_values, sig):
        if kind == "ptr":
            addr = value.data_ptr() if hasattr(value, "data_ptr") else int(value)
            buf = ctypes.c_uint64(addr)
        elif kind == "int":
            buf = _pack_int(value, bits)
        elif kind == "float":
            buf = _pack_float(value, bits)
        else:
            raise ValueError(f"unsupported kind {kind!r}")
        buffers.append(buf)
        ptrs.append(ctypes.cast(ctypes.byref(buf), ctypes.c_void_p))
    return buffers, (ctypes.c_void_p * len(ptrs))(*ptrs)


def _pack_int(value, bits: int):
    """ctypes cell for an iN kernel arg (exact bit pattern)."""
    if bits <= 0 or bits > 64:
        raise ValueError(f"unsupported int width {bits}")
    ival = int(value) & ((1 << bits) - 1)
    if bits <= 8:
        return ctypes.c_uint8(ival)
    if bits <= 16:
        return ctypes.c_uint16(ival)
    if bits <= 32:
        return ctypes.c_uint32(ival)
    return ctypes.c_uint64(ival)


def _pack_float(value, bits: int):
    """ctypes cell for a floating kernel arg (no f16 scalars)."""
    fval = float(value)
    if bits == 16:
        raise ValueError("f16 scalar args unsupported")
    if bits == 32:
        return ctypes.c_float(fval)
    if bits == 64:
        return ctypes.c_double(fval)
    raise ValueError(f"unsupported float width {bits}")


def _hip():
    """Load libamdhip64 with the module-launch entry points (GPU hosts)."""
    last = None
    for soname in ("libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"):
        try:
            lib = ctypes.CDLL(soname)
            break
        except OSError as e:
            last = e
    else:
        raise RuntimeError(f"could not load HIP runtime ({last})")
    lib.hipModuleLoadData.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.hipModuleLoadData.restype = ctypes.c_int
    lib.hipModuleGetFunction.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.hipModuleGetFunction.restype = ctypes.c_int
    lib.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.hipModuleLaunchKernel.restype = ctypes.c_int
    if hasattr(lib, "hipDrvLaunchKernelEx"):
        lib.hipDrvLaunchKernelEx.argtypes = [ctypes.c_void_p] * 4
        lib.hipDrvLaunchKernelEx.restype = ctypes.c_int
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    return lib


def _check(lib, status: int, what: str) -> None:
    if status != 0:
        try:
            msg = lib.hipGetErrorString(status).decode("utf-8", "replace")
        except Exception:
            msg = f"code {status}"
        raise RuntimeError(f"{what} failed: {msg}")


_DTYPE_CTORS = {
    "float16": "half",
    "bfloat16": "bfloat16",
    "float32": "float",
    "float64": "double",
    "int32": "int",
    "int64": "long",
    "bool": "bool",
    "uint8": "uint8",
    # Packed FP8 operands replay as bytes: the kernel only sees a pointer,
    # and torch has no portable randn for these dtypes.
    "float8_e4m3fn": "uint8",
    "float8_e5m2": "uint8",
    "float8_e4m3fnuz": "uint8",
    "float8_e5m2fnuz": "uint8",
}


_FLOAT_CTORS = ("half", "bfloat16", "float", "double")
_BYTE_CTORS = ("uint8", "bool")


def alloc_tensors(
    torch, records: list[dict], device: str | None, seed: int
) -> dict[str, Any]:
    """Allocate recorded tensor args (seeded): recorded ``values`` when
    present, else zeros outputs, randn float inputs and random-byte
    uint8/bool inputs. Raises ValueError for wider integer inputs without
    recorded values."""
    torch.manual_seed(seed)
    if hasattr(torch, "cuda") and hasattr(torch.cuda, "manual_seed_all"):
        torch.cuda.manual_seed_all(seed)
    out: dict[str, object] = {}
    for rec in records:
        if rec.get("kind") != "tensor":
            continue
        ctor = _DTYPE_CTORS.get(rec.get("dtype", ""))
        if ctor is None:
            raise ValueError(f"unsupported dtype {rec.get('dtype')!r}")
        shape = tuple(rec.get("shape", []))
        dtype = getattr(torch, ctor)
        dev = device or "cuda"
        if "values" in rec:
            out[rec["name"]] = torch.tensor(
                rec["values"], dtype=dtype, device=dev
            ).reshape(shape)
        elif rec.get("role") == "out":
            out[rec["name"]] = torch.zeros(shape, dtype=dtype, device=dev)
        elif ctor in _FLOAT_CTORS:
            out[rec["name"]] = torch.randn(shape, dtype=dtype, device=dev)
        elif ctor in _BYTE_CTORS:
            # Packed low-precision data and scales: any byte pattern is valid.
            high = 2 if ctor == "bool" else 256
            out[rec["name"]] = torch.randint(0, high, shape, dtype=dtype, device=dev)
        else:
            # Wider integer inputs are indices, offsets or counts; random
            # values would address out of bounds.
            raise ValueError(f"integer input {rec['name']} has no recorded values")
    return out


def _storage(torch, rec: dict, label: str, elements: int, device: str):
    """Initialized flat storage, under the same policy as a direct tensor."""
    ctor = _DTYPE_CTORS.get(rec.get("dtype", ""))
    if ctor is None:
        raise ValueError(f"unsupported dtype {rec.get('dtype')!r} for {label}")
    dtype = getattr(torch, ctor)
    shape = (elements,)
    if "values" in rec or rec.get("role") == "out":
        return torch.zeros(shape, dtype=dtype, device=device)
    if ctor in _FLOAT_CTORS:
        return torch.randn(shape, dtype=dtype, device=device)
    if ctor in _BYTE_CTORS:
        high = 2 if ctor == "bool" else 256
        return torch.randint(0, high, shape, dtype=dtype, device=device)
    raise ValueError(f"integer input {label} has no recorded values")


def _alloc_strided(torch, rec: dict, label: str, device: str):
    """(view, storage) honoring shape, element strides and alignment.

    Torch's allocator alignment isn't the contract, so the storage carries
    enough padding for the declared alignment and the view starts at the
    first aligned element. Values are logical contents copied through the
    view, which is what keeps a column-major or padded buffer honest.
    """
    element_bytes = DTYPE_BYTES[rec["dtype"]]
    alignment = int(rec["alignment_bytes"])
    extent = storage_extent_elements(rec["shape"], rec["stride"])
    storage = _storage(
        torch, rec, label, extent + alignment // element_bytes - 1, device
    )
    offset = (-storage.data_ptr()) % alignment
    if offset % element_bytes:
        raise ValueError(f"{label} storage isn't element-aligned")
    view = torch.as_strided(
        storage,
        tuple(rec["shape"]),
        tuple(rec["stride"]),
        storage_offset=offset // element_bytes,
    )
    if "values" in rec:
        ctor = _DTYPE_CTORS[rec["dtype"]]
        view.copy_(
            torch.tensor(
                rec["values"], dtype=getattr(torch, ctor), device=device
            ).reshape(tuple(rec["shape"]))
        )
    return view, storage


class LaunchAllocations(NamedTuple):
    """Everything one replay owns: argument tensors, buffers, storages."""

    tensors: dict
    buffers: dict
    storages: tuple


def alloc_launch(torch, launch: dict, seed: int) -> LaunchAllocations:
    """Allocate a whole launch, rebuilding pointer tables last.

    Each declared buffer allocates once, however many tables alias it, and
    only then does a table get its contents: a fresh ``data_ptr()`` plus the
    declared offset, or zero for a null entry. The graph is checked again
    here, so a caller that skips :func:`validate_launch` still can't get
    replay to allocate from a recorded address.
    """
    problems = launch_buffer_problems(launch)
    if problems:
        raise ValueError("; ".join(problems))
    device = launch.get("device") or "cuda"
    tensors = alloc_tensors(torch, launch["args"], device, seed)
    buffers, storages = {}, []
    for rec in launch.get("buffers") or []:
        view, storage = _alloc_strided(torch, rec, rec["id"], device)
        buffers[rec["id"]] = view
        storages.append(storage)
    for rec in launch["args"]:
        if rec.get("kind") != "pointer_table":
            continue
        addresses = [
            0
            if entry is None
            else buffers[entry["buffer"]].data_ptr() + int(entry["offset_bytes"])
            for entry in rec["entries"]
        ]
        view, storage = _alloc_strided(
            torch, {**rec, "values": addresses}, rec["name"], device
        )
        tensors[rec["name"]] = view
        storages.append(storage)
    return LaunchAllocations(tensors, buffers, tuple(storages))


def _resolve_arg_value(rec: dict, tensors: dict):
    """Replay value for one recorded arg (raises ValueError when unusable)."""
    kind = rec.get("kind")
    if kind in ("tensor", "pointer_table"):
        return tensors[rec["name"]]
    if kind in ("int", "bool"):
        return int(rec["value"])
    if kind == "float":
        return float(rec["value"])
    raise ValueError(f"unsupported arg {rec.get('name')}")


def _timed_ms(torch, fire) -> float:
    """Mean ms per rep over REPS timed launches after WARMUP warmups."""
    for _ in range(WARMUP):
        fire()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(REPS):
        fire()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / REPS


def _output_tensors(launch: dict, tensors: dict, buffers: dict | None) -> dict:
    """Written tensors by argument name or buffer id (the ids can't collide).

    Indirect outputs are the point: grouped GEMM's C matrices aren't kernel
    arguments at all. A declared ``inout`` is written too, direct or not,
    and a legacy ``unknown`` direct tensor keeps being checked.
    """
    outputs = {
        rec["name"]: tensors[rec["name"]]
        for rec in launch["args"]
        if rec.get("kind") == "tensor"
        and rec.get("role") in ("out", "inout", "unknown")
    }
    outputs.update(
        {
            rec["id"]: (buffers or {})[rec["id"]]
            for rec in launch.get("buffers") or []
            if rec.get("role") in ("out", "inout")
        }
    )
    return outputs


def _outputs_finite(
    torch, launch: dict, tensors: dict, buffers: dict | None = None
) -> bool:
    """True when every replayed output, indirect included, is finite."""
    return all(
        bool(torch.isfinite(tensor).all())
        for tensor in _output_tensors(launch, tensors, buffers).values()
    )


def _collected_outputs(launch: dict, tensors: dict, buffers: dict) -> dict:
    return {
        name: tensor.cpu()
        for name, tensor in _output_tensors(launch, tensors, buffers).items()
    }


def _scratch_ptrs(torch, launch: dict, n_scratch: int) -> list:
    """ABI scratch args: allocated zero buffers, or NULL (0) when size is 0.

    Callers must keep the returned tensors alive through the launch.
    """
    if not n_scratch:
        return []
    block = launch.get("block") or {}
    device = launch.get("device") or "cuda"
    ptrs = []
    for key in ("global_scratch_size", "profile_scratch_size")[:n_scratch]:
        # Triton's driver allocates scratch per program, not per launch.
        grid = launch.get("grid") or [1, 1, 1]
        size = int(block.get(key) or 0) * int(grid[0]) * int(grid[1]) * int(grid[2])
        if size > 0:
            ptrs.append(torch.zeros((size,), dtype=torch.int8, device=device))
        else:
            ptrs.append(0)
    return ptrs


class _HipLaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_char * 4),
        ("val", ctypes.c_char * 64),
    ]


class _HipLaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_HipLaunchAttribute)),
        ("numAttrs", ctypes.c_uint),
    ]


def _cluster_launch_config(cluster, gx, gy, gz, threads, shared, stream):
    """(HIP_LAUNCH_CONFIG, attrs) for a clustered launch, else (None, None).

    Mirrors Triton's AMD driver: the public grid counts physical CTAs and
    hipDrvLaunchKernelEx carries the cluster dimensions as an attribute.
    Callers keep attrs alive through the launch.
    """
    if tuple(cluster) == (1, 1, 1):
        return None, None
    if gx % cluster[0] or gy % cluster[1] or gz % cluster[2]:
        raise ValueError(f"grid {(gx, gy, gz)} not divisible by cluster {cluster}")
    attrs = (_HipLaunchAttribute * 2)()
    attrs[0].id = 4  # hipLaunchAttributeClusterDimension
    ctypes.memmove(
        ctypes.addressof(attrs[0]) + _HipLaunchAttribute.val.offset,
        (ctypes.c_uint * 3)(*cluster),
        12,
    )
    attrs[1].id = 2  # hipLaunchAttributeCooperative; zeroed val = False
    cfg = _HipLaunchConfig(
        gx, gy, gz, threads, 1, 1, shared, ctypes.c_void_p(stream), attrs, 2
    )
    return cfg, attrs


def launch_case(
    cdir: str,
    arch: str,
    torch,
    hip,
    seed: int,
    write_hsaco: bool,
    hsaco_path: str | None = None,
    collect_outputs: bool = False,
) -> dict:
    """Build HSACO from kernel.llir and replay the recorded launch on GPU.

    Pass ``hsaco_path`` to replay a prebuilt object instead of compiling
    (skips the ``llir_build`` backend import entirely). Pass
    ``collect_outputs`` to also return CPU copies of the output tensors
    under ``res["outputs"]`` (test-only; the CLI never sets this).
    """
    with open(os.path.join(cdir, "kernel.llir")) as f:
        llir = f.read()
    with open(os.path.join(cdir, "compile.json")) as f:
        compile_info = json.load(f)
    name, sig = parse_kernel_signature(llir)
    launch = drop_specialized_args(compile_info.get("launch"), sig)
    problems = validate_launch(launch, sig)
    if problems:
        return {"status": problems[0], "problems": problems}
    assert launch is not None
    _user_sig, n_scratch = strip_scratch(sig, launch)
    if hsaco_path is not None:
        with open(hsaco_path, "rb") as f:
            hsaco = f.read()
    else:
        try:
            from triton.benchmarks.tools.llir_build import build_hsaco
        except ImportError:
            # Plain python3: sibling file in the same directory.
            # pyrefly: ignore [missing-import]
            from llir_build import build_hsaco

        recorded = (compile_info.get("compile") or {}).get("codegen_options")
        _opts_label, hsaco = build_hsaco(llir, arch, recorded)
        if write_hsaco:
            with open(os.path.join(cdir, "kernel.hsaco"), "wb") as f:
                f.write(hsaco)
    module = ctypes.c_void_p()
    _check(hip, hip.hipModuleLoadData(ctypes.byref(module), hsaco), "module load")
    try:
        func = ctypes.c_void_p()
        _check(
            hip,
            hip.hipModuleGetFunction(ctypes.byref(func), module, name.encode()),
            "get function",
        )
        values = []
        rec: dict = {}
        try:
            allocated = alloc_launch(torch, launch, seed)
            tensors = allocated.tensors
            for rec in launch["args"]:
                values.append(_resolve_arg_value(rec, tensors))
        except ValueError as e:
            return {
                "status": "unsupported-arg",
                "arg": rec.get("name"),
                "problems": [str(e)],
            }
        values += _scratch_ptrs(torch, launch, n_scratch)
        buffers, arg_array = make_arg_ptrs(values, sig)
        gx, gy, gz = (int(v) for v in launch["grid"])
        block = launch["block"]
        threads = int(block["num_warps"]) * warp_size_for_arch(arch)
        triton_version = (compile_info.get("provenance") or {}).get(
            "triton_version"
        ) or ""
        shared = dynamic_shared_bytes(triton_version, block, llir)
        cluster = cluster_dims_for_launch(launch, llir)
        launch_cfg, attrs = _cluster_launch_config(
            cluster,
            gx,
            gy,
            gz,
            threads,
            shared,
            torch.cuda.current_stream().cuda_stream,
        )
        stream = torch.cuda.current_stream().cuda_stream

        def _fire():
            if launch_cfg is not None:
                _check(
                    hip,
                    hip.hipDrvLaunchKernelEx(
                        ctypes.byref(launch_cfg),
                        func,
                        ctypes.cast(arg_array, ctypes.c_void_p),
                        None,
                    ),
                    "cluster launch",
                )
                return
            _check(
                hip,
                hip.hipModuleLaunchKernel(
                    func,
                    gx,
                    gy,
                    gz,
                    threads,
                    1,
                    1,
                    shared,
                    ctypes.c_void_p(stream),
                    ctypes.cast(arg_array, ctypes.c_void_p),
                    None,
                ),
                "launch",
            )

        ms = _timed_ms(torch, _fire)
        torch.cuda.synchronize()
        finite = _outputs_finite(torch, launch, tensors, allocated.buffers)
        res = {
            "status": "ok",
            "median_ms": ms,
            "finite": finite,
            "grid": launch["grid"],
            "seed": seed,
        }
        if collect_outputs:
            res["outputs"] = _collected_outputs(launch, tensors, allocated.buffers)
        del buffers
        return res
    finally:
        try:
            if hasattr(hip, "hipModuleUnload"):
                hip.hipModuleUnload(module)
        except Exception:
            pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Replay exported kernels via HIP.")
    parser.add_argument(
        "--arch",
        required=True,
        choices=["gfx950", "gfx942", "gfx1250", "sm90", "sm100"],
    )
    parser.add_argument("--out", required=True, help="export root")
    parser.add_argument("--limit", type=int, default=0, help="launch at most N cases")
    parser.add_argument(
        "--match", default="", help="only launch cases whose path contains this"
    )
    parser.add_argument("--seed", type=int, default=SEED, help="input RNG seed")
    parser.add_argument(
        "--write-hsaco",
        action="store_true",
        help="save built kernel.hsaco next to kernel.llir",
    )
    parser.add_argument(
        "--hsaco",
        default=None,
        help="replay this prebuilt HSACO instead of compiling kernel.llir",
    )
    args = parser.parse_args(argv)

    import torch

    try:
        from triton.benchmarks.tools.llir_build import iter_cases
    except ImportError:
        # Plain python3: sibling file in the same directory.
        # pyrefly: ignore [missing-import]
        from llir_build import iter_cases

    if args.arch.startswith("sm"):
        print(f"[launch] {args.arch} kernels replay via launch_cuda", flush=True)
        return 2
    hip = _hip()
    cases = [
        c
        for c in iter_cases(args.out, args.arch)
        if not args.match or args.match in "/".join(c[:3])
    ]
    if args.limit:
        cases = cases[: args.limit]
    print(f"[launch] {len(cases)} cases", flush=True)
    results: dict[str, dict] = {}
    for source, target, case, cdir in cases:
        name = f"{source}/{target}/{case}"
        try:
            res = launch_case(
                cdir,
                args.arch,
                torch,
                hip,
                args.seed,
                args.write_hsaco,
                hsaco_path=args.hsaco,
            )
        except Exception as e:  # noqa: BLE001 - record and continue
            res = {"status": "error", "error": repr(e)[:300]}
        results[name] = res
        ms = res.get("median_ms")
        # pyrefly: ignore[bad-argument-type]
        extra = f" {ms:.4f}ms finite={res.get('finite')}" if ms is not None else ""
        print(f"[launch] {res['status']} {name}{extra}", flush=True)
    ok = sum(1 for r in results.values() if r["status"] == "ok")
    print(json.dumps({"cases": len(results), "ok": ok, "results": results}))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

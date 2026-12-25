# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Shared LLVM-stage capture for the Triton-Beta export workstream.

Import surface (GPU drivers only; importing this module never imports torch
or triton, so host-side tooling can reuse the naming/manifest helpers)::

    from capture import CaptureSession, write_case, run_manifest_entry

How capture works: every kernel compiled through Triton Beta ends up as a
``CompiledKernel`` with an ``asm`` dict. The LLVM stage input is exactly
``asm["llir"]`` -- that string is the only artifact we export. The backend
reference outputs (``amdgcn`` on AMD, ``ptx`` on NVIDIA) and ``ttir`` are
consumed, never stored: the benchmark is used for the backend, not a
snapshot of it. Four hooks cover every
launch path:

- ``JITFunction.run`` (covers ``@triton.jit`` launches and autotune winners:
  the autotuner benchmarks candidates internally and the winning launch is
  what ``run`` returns, so the winner's ``llir`` is what we capture).
- ``triton.compiler.compiler.compile`` (covers direct compiles).
- ``CachingAutotuner.run`` (covers inductor template launches such as the
  torchtlx path: the template wrapper compiles through ``triton.compile``
  bound in inductor and launches the ``CompiledKernel`` directly, so
  neither hook above fires; the wrapper's launcher holds the
  ``CompiledKernel`` and its trailing run args carry the grid).
- Inductor compile-result ``make_launcher`` (covers template kernels
  compiled in worker processes and launched via the static launcher, which
  bypass both hooks above in the parent process).

Best-config selection for multi-config kernels is therefore the runtime
winner by default. ``config_filter`` (a ``re`` pattern matched against each
candidate config's repr) can narrow the candidate set first; it is applied
by wrapping ``triton.autotune``'s config list at capture time.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
import re
import shutil
from pathlib import Path

try:
    from triton.benchmarks.tools.case_schema import (
        backend_for_arch,
        case_schema_problems,
        compile_only_provenance as compile_only_provenance,
        CURRENT_SCHEMA_VERSION,
        launch_buffer_problems,
        normalized_target_arch,
        provenance_problems,
    )
except ImportError:
    # Plain python3: sibling file in the same directory.
    from case_schema import (  # pyrefly: ignore [missing-import]
        backend_for_arch,
        case_schema_problems,
        compile_only_provenance as compile_only_provenance,  # noqa: F401
        CURRENT_SCHEMA_VERSION,
        launch_buffer_problems,
        normalized_target_arch,
        provenance_problems,
    )

MANIFEST_VERSION = 1

# Stage preference order: llir is the deliverable. The backend reference
# outputs and ttir are consumed at capture time (e.g. the torchtlx kernel
# filter reads the in-memory ttgir), never written to disk.
STAGES = ("llir",)

# Phabricator treats a file as generated when its content carries this
# token. Assemble it from pieces so this hand-written file does not carry
# it and get classified as generated itself.
GENERATED_TOKEN = "@" + "generated"
_COMMENT_PREFIX = {
    "llir": ";",
}


# JSON has no comments, so generated JSON carries the token as a top-level key
# (the form most checked-in fbsource JSON uses). With sort_keys it is the
# first line, where Phabricator's generated-file matcher, and with it the
# RADAR size limits on non-generated files, recognize it.
GENERATED_JSON_VALUE = "by triton.benchmarks.tools; regenerate, do not edit"


def with_generated_marker(doc: dict) -> dict:
    """Return ``doc`` with the generated-file marker key, for writing to disk."""
    return {GENERATED_TOKEN: GENERATED_JSON_VALUE, **doc}


def mark_generated(stage: str, text: str) -> str:
    """Return artifact text prefixed with the generated-file marker."""
    if GENERATED_TOKEN in text:
        return text
    header = (
        f"{_COMMENT_PREFIX[stage]} {GENERATED_TOKEN} "
        "by triton.benchmarks.tools.capture; do not edit.\n"
    )
    return header + text


def case_dir(out_root: str, arch: str, source: str, target: str, case: str) -> str:
    """Hardware-sorted output directory for one compiled kernel case."""

    def safe(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)

    return os.path.join(out_root, arch, source, safe(target), safe(case))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def probe_arch_id() -> str:
    """Best-effort arch identifiers for device 0 (never raises).

    Some hosts report a generic marketing name (e.g. 'AMD Radeon Graphics')
    from both rocm-smi and torch, so name matching alone cannot confirm the
    hardware. This collects arch-level identifiers instead: torch's
    gcnArchName and the Triton driver's target arch.
    """
    parts: list[str] = []
    try:
        import torch

        parts.append(str(torch.cuda.get_device_properties(0).gcnArchName))
    except Exception:
        pass
    try:
        # NOTE: `import triton.runtime.driver as drv` binds the DriverConfig
        # *instance* (the package shadows the submodule), which the type
        # checker cannot see; import the instance from the module instead.
        from triton.runtime.driver import driver

        target = driver.active.get_current_target()
        parts.append(str(getattr(target, "arch", target)))
    except Exception as e:
        parts.append(f"target-probe-error:{e!r}")
    return " ".join(parts)


def add_device_identity_arguments(parser) -> None:
    """The declared part/partition flags every live exporter carries.

    Neither is ``required=True``: a compile-only mode takes both from its
    device profile, and a dry run exports nothing. The exporter calls
    :func:`require_device_identity` on the path that actually runs a device.
    """
    parser.add_argument(
        "--device-part",
        help="public label for the GPU a live export runs on, recorded on "
        "every case (the driver doesn't know it, and hardware identifiers "
        "don't belong in a case)",
    )
    parser.add_argument(
        "--device-partition",
        help="public partition label for a live export ('full' when "
        "unpartitioned, 'logical device' when the numbers describe one)",
    )


def require_device_identity(parser, args) -> tuple[str, str]:
    """The declared (part, partition), or the parser's error naming what's missing."""
    part = (args.device_part or "").strip()
    partition = (args.device_partition or "").strip()
    if not part or not partition:
        parser.error(
            "a live export requires --device-part and --device-partition "
            "('full' when unpartitioned): the driver reports numbers, not "
            "the part or the partition, and this tool won't guess either"
        )
    return part, partition


def _device_provenance(
    arch: str,
    *,
    part: str,
    partition: str,
    device: int,
    properties,
    driver_properties: dict,
    target,
    triton_version: str,
) -> dict:
    backend = backend_for_arch(arch)
    if backend is None:
        raise ValueError(f"unknown arch {arch!r}")
    target_arch = normalized_target_arch(getattr(target, "arch", None))
    if getattr(target, "backend", None) != backend or target_arch != arch:
        raise RuntimeError(
            f"the Triton driver targets {getattr(target, 'backend', None)!r}/"
            f"{target_arch!r}, not {backend!r}/{arch!r}"
        )
    missing = [
        field
        for field in ("multiprocessor_count", "max_shared_mem", "warpSize")
        if field not in driver_properties
    ]
    if missing:
        raise RuntimeError(f"the Triton driver didn't report {missing} for {arch}")
    if driver_properties["warpSize"] != getattr(target, "warp_size", None):
        raise RuntimeError(
            f"the Triton driver reports warp size {driver_properties['warpSize']!r} "
            f"but its target says {getattr(target, 'warp_size', None)!r}"
        )
    if backend == "hip":
        reported_arch_id = str(getattr(properties, "gcnArchName", "") or "")
    else:
        reported_arch_id = (
            f"{getattr(properties, 'major', '')}.{getattr(properties, 'minor', '')}"
        )
    provenance = {
        "kind": "device",
        "backend": backend,
        "arch": arch,
        "part": part,
        "partition": partition,
        "compute_units": driver_properties["multiprocessor_count"],
        "compute_unit_kind": "CU" if backend == "hip" else "SM",
        "warp_size": driver_properties["warpSize"],
        "shared_bytes_per_block": driver_properties["max_shared_mem"],
        "reported_name": str(getattr(properties, "name", "") or ""),
        "reported_arch_id": reported_arch_id,
        "numbers_source": "triton_driver",
        "identity_source": "declared",
        "detail": (
            f"logical device {device}: numbers and target from the Triton "
            "driver, reported name and arch id from torch, part and "
            "partition declared by the caller"
        ),
        "triton_version": triton_version,
        # Capture hooks also see compiles and retained tuning alternatives,
        # so one run-level object can't honestly claim either per case.
        "launched": None,
        "timed": None,
    }
    problems = provenance_problems(provenance, arch)
    if problems:
        raise RuntimeError(
            f"device {device} doesn't match the requested {arch}: "
            + "; ".join(problems)
        )
    return provenance


def device_provenance(arch: str, *, part: str, partition: str, device: int = 0) -> dict:
    """Version 2 provenance for a live export on ``device``.

    The numbers come from Triton's driver rather than torch, because torch's
    ``shared_mem_per_block`` is the static CUDA budget: recording it as the
    capacity would reject perfectly legal opt-in shared memory. Torch only
    supplies what the device called itself. ``part`` and ``partition`` stay
    the caller's declaration, since neither library knows them.
    """
    import torch
    import triton
    from triton.runtime.driver import driver

    # The concrete drivers carry `utils`; their shared base doesn't declare it.
    utils = getattr(driver.active, "utils")  # noqa: B009
    # get_current_target describes the current device, so the numbers and
    # the target only describe one device when those are the same device.
    # The GPU drivers set get_current_device to torch.cuda.current_device,
    # but DriverBase doesn't declare it, so ask torch directly.
    if torch.cuda.current_device() != device:
        raise RuntimeError(
            f"the current device isn't {device}; the exporters run on logical device 0"
        )
    return _device_provenance(
        arch,
        part=part,
        partition=partition,
        device=device,
        properties=torch.cuda.get_device_properties(device),
        driver_properties=utils.get_device_properties(device),
        target=driver.active.get_current_target(),
        triton_version=str(triton.__version__),
    )


def timed_launch(torch, fn) -> float | None:
    """Time one relaunch of an already-captured case (never raises).

    Caches are hot (the case just ran under capture), so this measures a
    single launch without benchmarking overhead. Noisy for tiny kernels, but
    shape rankings span orders of magnitude.
    """
    try:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end))
    except Exception:
        return None


def case_latencies(session, torch, run, timeable: bool = True) -> dict:
    """Map each captured kernel to ``(latency_ms, latency_kind)``.

    Autotuned configs carry their sweep median; anything else shares one timed
    relaunch of the case (exact for single-kernel cases) -- but only when the
    caller opts in by passing ``timeable=True``. Regeneration passes
    ``timeable=False`` unless a retune sweep was explicitly requested, so a
    refresh never retimes: latencies are never stored in the corpus, and the
    sweep median exists only to rank the in-flight sweep. Non-timeable cases
    (e.g. script executions with side effects) keep whatever the sweep
    recorded, if anything.
    """
    out: dict = {}
    missing = []
    for _, kernel in session.kernels:
        hit = session.timings.get(id(kernel))
        if hit is not None:
            out[id(kernel)] = (hit[1], "autotune_median")
        else:
            missing.append(kernel)
    if missing and timeable:
        ms = timed_launch(torch, run)
        if ms is not None:
            for kernel in missing:
                out[id(kernel)] = (ms, "single_launch")
    return out


# HIPOptions fields that change what the AMD codegen library emits for a given
# LLIR (consumed by HIPBackend.make_amdgcn). Options applied before LLIR, such
# as llvm_fn_attrs and waves_per_eu, are already in kernel.llir.
AMD_CODEGEN_OPTIONS = (
    "enable_fp_fusion",
    "llvm_cl_opts",
    "reverse_local_assignment",
    "sink_insts_to_avoid_spills",
    "regclass_priority_trumps_globalness",
    "disable_unclustered_high_rp_reschedule",
    "mfma_vgpr_form",
    "va_vdst_anti_hints",
    "disable_packed_fp32_ops",
)


def amd_codegen_options(metadata) -> dict | None:
    """The kernel's AMD codegen options, or None for a non-HIP kernel."""
    try:
        if metadata.target.backend != "hip":
            return None
    except AttributeError:
        return None
    return {
        name: _jsonable(getattr(metadata, name))
        for name in AMD_CODEGEN_OPTIONS
        if hasattr(metadata, name)
    }


def describe_compiled(kernel) -> dict:
    """Extract backend/arch/options/config from a CompiledKernel (never raises)."""
    info: dict = {"name": getattr(kernel, "name", "unknown")}
    try:
        metadata = getattr(kernel, "metadata", None)
        if metadata is not None:
            for attr in (
                "target",
                "num_warps",
                "num_ctas",
                "num_stages",
                "cluster_dims",
                "ctas_per_cga",
            ):
                try:
                    info[attr] = _jsonable(getattr(metadata, attr))
                except Exception:
                    pass
            try:
                info["target_arch"] = metadata.target.arch
            except Exception:
                pass
            try:
                info["backend"] = type(metadata.target.backend).__name__
            except Exception:
                pass
            options = amd_codegen_options(metadata)
            if options is not None:
                info["codegen_options"] = options
        asm = getattr(kernel, "asm", {}) or {}
        info["stages_present"] = sorted(asm.keys())
    except Exception as e:
        info["describe_error"] = repr(e)
    return info


def _is_tensor(value) -> bool:
    """Duck-typed torch.Tensor check (no torch import)."""
    return all(
        hasattr(value, attr)
        for attr in ("shape", "dtype", "stride", "data_ptr", "element_size", "numel")
    )


def _tensor_sample_hash(tensor) -> str | None:
    """Short hash over head+tail samples (cheap role probe, never raises)."""
    try:
        if getattr(tensor, "is_cuda", False):
            import torch

            if torch.cuda.is_current_stream_capturing():
                return None
        flat = tensor.detach().reshape(-1)
        n = flat.shape[0]
        head = flat[:8192].cpu().tolist()
        tail = flat[-8192:].cpu().tolist() if n > 8192 else head
        return hashlib.sha256(repr((head, tail)).encode("utf-8")).hexdigest()[:32]
    except Exception:
        return None


def _bind_by_names(jit_fn, args, kwargs, names, params) -> list:
    """Bind positional/kwarg values to kernel arg names (empty when none)."""
    bound = []
    pos = list(args)
    for i, name in enumerate(names):
        if i < len(pos):
            value = pos[i]
        elif name in kwargs:
            value = kwargs[name]
        elif (
            i < len(params)
            and getattr(params[i], "default", inspect.Parameter.empty)
            is not inspect.Parameter.empty
        ):
            # The binder supplied this default, and the binary still takes
            # the argument when it isn't constexpr. Omitting it made the
            # tutorial attention cases fail replay's signature count,
            # because that launcher leaves BATCH/NUM_HEADS at their defaults.
            value = params[i].default
        else:
            continue
        is_const = False
        if i < len(params):
            try:
                is_const = bool(params[i].is_constexpr)
            except Exception:
                pass
        bound.append((name, value, is_const))
    return bound


def bind_launch_args(jit_fn, args, kwargs) -> list:
    """Bind run args to [(name, value, is_constexpr)], skipping grid/warmup."""
    try:
        names = list(getattr(jit_fn, "arg_names", []) or [])
        # JITFunction carries resolved Parameter objects on `.params`
        # (with `.is_constexpr`); `.fn.params` is the raw-function fallback
        # used by the unit-test fakes.
        params = getattr(jit_fn, "params", None) or []
        if not params:
            params = getattr(getattr(jit_fn, "fn", None), "params", None) or []
        if names:
            bound = _bind_by_names(jit_fn, args, kwargs or {}, names, params)
            if bound:
                return bound
    except Exception:
        pass
    bound = [(f"arg{i}", v, False) for i, v in enumerate(args)]
    for k, v in (kwargs or {}).items():
        if k in ("grid", "warmup"):
            continue
        bound.append((k, v, False))
    return bound


def eval_grid(grid, meta: dict | None) -> tuple | None:
    """Evaluated (x, y, z) grid tuple, or None when not decidable."""
    try:
        if callable(grid):
            grid = grid(meta or {})
        vals = (grid,) if isinstance(grid, int) else tuple(int(v) for v in grid)
        if len(vals) > 3 or not all(v >= 0 for v in vals):
            return None
        return vals + (1,) * (3 - len(vals))
    except Exception:
        return None


def _launch_block(compiled) -> dict:
    """Block/cluster/shared/scratch launch properties from kernel metadata.

    Best effort; the scratch sizes size the two trailing ABI params
    (global_scratch, profile_scratch) the replay appends after user args.
    """
    info: dict = {}
    for attr in (
        "num_warps",
        "num_ctas",
        "cluster_dims",
        "ctas_per_cga",
        "shared",
        "global_scratch_size",
        "profile_scratch_size",
    ):
        try:
            md = getattr(compiled, "metadata", None)
            v = getattr(md, attr) if md is not None else getattr(compiled, attr)
            info[attr] = _jsonable(v)
        except Exception:
            pass
    return info


def _constexpr_value(value):
    """(True, unwrapped) for a ``tl.constexpr`` wrapper, else (False, value).

    Duck-typed, since this module must not import triton: the grouped GEMM
    launchers pass ``tl.constexpr(group_size)`` to a parameter that isn't
    declared constexpr, and the wrapper used to land in ``args`` as an
    ``other`` record replay could never build.
    """
    if type(value).__name__ != "constexpr" or not hasattr(value, "value"):
        return False, value
    while type(value).__name__ == "constexpr" and hasattr(value, "value"):
        value = value.value
    return True, value


def _record_grid(desc: dict, bound: list, kwargs) -> None:
    """Fill grid from the run kwargs plus constexpr meta values."""
    try:
        meta = {}
        for name, value, is_const in bound:
            wrapped, unwrapped = _constexpr_value(value)
            if (is_const or wrapped) and isinstance(unwrapped, (bool, int, float, str)):
                meta[name] = unwrapped
        desc["constexprs"] = meta
        grid = (kwargs or {}).get("grid")
        grid_vals = eval_grid(grid, meta)
        desc["grid"] = list(grid_vals) if grid_vals else None
    except Exception:
        pass


def _record_tensor_arg(value, rec: dict, pre) -> None:
    """Fill a tensor arg record (shape/dtype/stride plus an in/out role)."""
    rec["kind"] = "tensor"
    rec["shape"] = [int(d) for d in value.shape]
    rec["dtype"] = str(value.dtype).split(".")[-1]
    rec["stride"] = [int(s) for s in value.stride()]
    post = _tensor_sample_hash(value) if pre is not None else None
    if pre is None or post is None:
        rec["role"] = "unknown"
    else:
        rec["role"] = "in" if pre == post else "out"


def _record_scalar_arg(value, rec: dict) -> None:
    """Fill a non-tensor arg record (scalars record values, else a repr)."""
    if isinstance(value, bool):
        rec["kind"] = "bool"
        rec["value"] = value
    elif isinstance(value, int):
        rec["kind"] = "int"
        rec["value"] = value
    elif isinstance(value, float):
        rec["kind"] = "float"
        rec["value"] = value
    else:
        rec["kind"] = "other"
        rec["type"] = type(value).__qualname__


def record_launch(
    jit_fn,
    args,
    kwargs,
    compiled,
    pre_hashes=None,
    int_values=None,
    roles=None,
    pointer_table_names=(),
) -> dict:
    """Launch-desc record for HIP replay (never raises; Nones when undecidable).

    Tensors record shape/dtype/stride plus an in/out role from pre/post
    sample hashes (skipped during autotune benching so timing stays clean);
    non-output tensors listed in ``int_values`` (name -> flat pre-run values)
    also record ``values``; constexprs are excluded (baked into the binary);
    scalars record values. ``roles`` declares tensor roles by argument name
    for a compile-only capture, where no launch exists to hash around; a
    declaration wins over hashing and says so in ``role_source``, so a reader
    can tell an assertion from an observation. ``pointer_table_names`` names
    arguments the caller will declare through :func:`attach_pointer_tables`:
    their integer contents are never recorded, even when ``int_values``
    carries them, because those contents are this process's addresses.
    A ``tl.constexpr`` wrapper belongs in ``constexprs`` whether or not its
    parameter was declared constexpr; either way the binary baked it in.
    """
    desc: dict = {
        "grid": None,
        "block": {},
        "device": None,
        "args": [],
    }
    try:
        bound = bind_launch_args(jit_fn, args, kwargs)
    except Exception:
        return desc
    _record_grid(desc, bound, kwargs)
    try:
        desc["block"] = _launch_block(compiled)
    except Exception:
        pass
    names = getattr(jit_fn, "arg_names", ()) or ()
    constants = getattr(getattr(compiled, "src", None), "constants", {}) or {}
    specialized = {
        names[key[0]]
        for key in constants
        if isinstance(key, tuple) and len(key) == 1 and key[0] < len(names)
    }
    pre_hashes = pre_hashes or {}
    int_values = int_values or {}
    excluded = set(pointer_table_names)
    for name, value, is_const in bound:
        wrapped, _unwrapped = _constexpr_value(value)
        if not is_const and not wrapped and name not in specialized:
            rec = _record_one_arg(desc, name, value, pre_hashes.get(name))
            if roles and name in roles and rec.get("kind") == "tensor":
                rec["role"] = roles[name]
                rec["role_source"] = "declared"
            if name in int_values and name not in excluded and rec.get("role") != "out":
                rec["values"] = int_values[name]
            desc["args"].append(rec)
    return desc


def _record_one_arg(desc: dict, name, value, pre) -> dict:
    """One launch arg record; also fills desc device from the first tensor."""
    rec: dict = {"name": str(name)}
    try:
        if _is_tensor(value):
            _record_tensor_arg(value, rec, pre)
            if desc["device"] is None:
                try:
                    desc["device"] = str(value.device)
                except Exception:
                    pass
        else:
            _record_scalar_arg(value, rec)
    except Exception:
        rec["kind"] = "other"
        rec["repr"] = "unrecordable"
    return rec


# A changed sample proves the kernel wrote the tensor. An unchanged sample
# doesn't prove the opposite, because a deterministic relaunch into the same
# buffer rewrites the values that were already there.
_ROLE_EVIDENCE = {"unknown": 0, "in": 1, "out": 2, "inout": 3}


def _store_launch(session, compiled, launch: dict) -> None:
    """Store the latest launch without losing tensor-role evidence.

    The new record supplies the grid and arguments. For a tensor with the
    same name, dtype, shape and stride, whichever record holds the stronger
    role wins, so an unhashed benching, warmup or graph-captured launch
    can't turn a known role back into ``unknown``. Recorded integer values
    follow the same rule, except that an output never carries them.
    """
    previous = session.launches.get(id(compiled))
    if previous:
        prior_by_name = {arg.get("name"): arg for arg in previous.get("args") or []}
        for arg in launch.get("args") or []:
            prior = prior_by_name.get(arg.get("name"))
            if (
                prior is None
                or arg.get("kind") != "tensor"
                or prior.get("kind") != "tensor"
                or any(
                    arg.get(key) != prior.get(key)
                    for key in ("dtype", "shape", "stride")
                )
            ):
                continue
            if _ROLE_EVIDENCE.get(prior.get("role"), 0) > _ROLE_EVIDENCE.get(
                arg.get("role"), 0
            ):
                arg["role"] = prior["role"]
                if "role_source" in prior:
                    arg["role_source"] = prior["role_source"]
                else:
                    arg.pop("role_source", None)
            if arg.get("role") == "out":
                arg.pop("values", None)
            elif "values" not in arg and "values" in prior:
                arg["values"] = list(prior["values"])
    session.launches[id(compiled)] = launch


# Replay needs the real contents of index-like inputs (offsets, ids, block
# tables); larger integer tensors are left for the replay to reject.
_MAX_RECORDED_INT_ELEMS = 1 << 16


def _snapshot_int_values(
    session, jit_fn, args, kwargs, copy: bool, exclude_names=()
) -> dict:
    """Pre-run contents of small int32/int64 tensor args, keyed by arg name.

    Each tensor is copied to the host at most once per session (``copy``
    is False inside timed autotune benching); later launches reuse it.
    ``exclude_names`` is how a caller that knows its pointer tables keeps
    their addresses out of the session entirely; the hooks can't know, so
    :func:`attach_pointer_tables` still strips whatever they recorded.
    Never raises.
    """
    out: dict = {}
    try:
        excluded = set(exclude_names)
        for name, value, is_const in bind_launch_args(jit_fn, args, kwargs):
            if is_const or name in excluded or not _is_tensor(value):
                continue
            if str(name).lower().endswith(("_ptrs", "_pointers")):
                # Pointer tables hold addresses from this process; replaying
                # the recorded values would dereference stale pointers.
                continue
            dtype = str(value.dtype).split(".")[-1]
            if (
                dtype not in ("int32", "int64")
                or value.numel() > _MAX_RECORDED_INT_ELEMS
            ):
                continue
            key = (id(jit_fn), name, value.data_ptr(), tuple(value.shape), dtype)
            if key not in session.int_values and copy:
                if getattr(value, "is_cuda", False):
                    import torch

                    if torch.cuda.is_current_stream_capturing():
                        continue
                session.int_values[key] = value.detach().reshape(-1).cpu().tolist()
            if key in session.int_values:
                out[name] = session.int_values[key]
    except Exception:
        pass
    return out


def _snapshot_pre_hashes(jit_fn, args, kwargs) -> dict:
    """Pre-run sample hashes for tensor args, keyed by arg name."""
    try:
        return {
            name: _tensor_sample_hash(value)
            for name, value, is_const in bind_launch_args(jit_fn, args, kwargs)
            if not is_const and _is_tensor(value)
        }
    except Exception:
        return {}


def buffer_record(
    buffer_id: str, tensor, role: str, *, alignment_bytes: int, values=None
) -> dict:
    """Declare one indirect buffer from its tensor. Never reads an address.

    Shape, dtype and element strides come from the tensor; the role and
    the alignment contract are the caller's declaration, because a recipe
    knows what its kernel was promised and an observed allocation address
    doesn't. ``values``, when a wide integer buffer needs them, are logical
    row-major contents the caller supplies explicitly.
    """
    if not _is_tensor(tensor):
        raise ValueError(f"buffer {buffer_id!r} isn't a tensor")
    if role not in ("in", "out", "inout"):
        raise ValueError(
            f"buffer {buffer_id!r} role {role!r} isn't in/out/inout for this "
            "launch; a plan intermediate still has a role in each launch"
        )
    rec = {
        "id": str(buffer_id),
        "dtype": str(tensor.dtype).split(".")[-1],
        "shape": [int(dim) for dim in tensor.shape],
        "stride": [int(step) for step in tensor.stride()],
        "role": role,
        "role_source": "declared",
        "alignment_bytes": alignment_bytes,
    }
    if values is not None:
        rec["values"] = list(values)
    return rec


def _normalized_entry(entry):
    if entry is None or isinstance(entry, dict):
        return entry
    if isinstance(entry, str):
        return {"buffer": entry, "offset_bytes": 0}
    raise ValueError(f"pointer table entry {entry!r} isn't a buffer id, dict or null")


def attach_pointer_tables(launch: dict, *, buffers, tables) -> dict:
    """Return ``launch`` with declared pointer tables and their buffers.

    ``buffers`` holds :func:`buffer_record` records. ``tables`` maps an
    argument name to ``{"alignment_bytes": int, "entries": [...]}``, where
    an entry is a buffer id, ``{"buffer": id, "offset_bytes": int}`` or
    ``None``. Each named argument keeps its original slot and is replaced
    wholesale, which is what makes this safe after a capture hook that
    couldn't know the tensor held addresses: any recorded contents go
    away with the old record rather than needing a scrub. The result is
    checked against ``case_schema`` before it returns, so an undeclared
    second table or an orphan buffer fails here, not at write time. The
    input launch isn't mutated.
    """
    result = copy.deepcopy(launch)
    args = result.get("args")
    if not isinstance(args, list):
        raise ValueError("a launch without args has no pointer table to declare")
    if result.get("buffers"):
        raise ValueError("this launch already declares buffers")
    by_name = {rec.get("name"): index for index, rec in enumerate(args)}
    unknown = sorted(set(tables) - set(by_name))
    if unknown:
        raise ValueError(f"pointer tables for unknown kernel args: {unknown}")
    for name, table in tables.items():
        old = args[by_name[name]]
        if old.get("kind") != "tensor":
            raise ValueError(
                f"{name} was recorded as {old.get('kind')!r}, not a tensor"
            )
        if set(table) != {"alignment_bytes", "entries"}:
            raise ValueError(
                f"table {name!r} must declare exactly alignment_bytes and entries"
            )
        entries = [_normalized_entry(entry) for entry in table["entries"]]
        # Shape comes from the recorded argument, not the declaration, so a
        # declaration for another launch can't quietly resize the table.
        args[by_name[name]] = {
            "name": name,
            "kind": "pointer_table",
            "dtype": old.get("dtype"),
            "shape": old.get("shape"),
            "stride": old.get("stride"),
            "role": "in",
            "role_source": "declared",
            "alignment_bytes": table["alignment_bytes"],
            "entries": entries,
        }
    result["buffers"] = [dict(rec) for rec in buffers]
    problems = launch_buffer_problems(result)
    if problems:
        raise ValueError("; ".join(problems))
    return result


def _declared_alignment(alignment, name: str) -> int:
    if isinstance(alignment, dict):
        if name not in alignment:
            raise ValueError(f"no declared alignment for {name!r}")
        return alignment[name]
    return alignment


def attach_plan_pointer_tables(
    launch: dict,
    plan_launch,
    arg_names,
    *,
    buffer_alignment_bytes,
    table_alignment_bytes,
    values=None,
) -> dict:
    """Declare a TLX launch plan's pointer tables on a recorded launch.

    Duck-typed on the plan (``pointer_tables`` of ``arg_index`` plus
    ``buffers`` carrying ``name``/``tensor``/``role``), because benchmarks
    shouldn't make capture import TLX and TLX must not import benchmarks.
    ``arg_index`` indexes the plan's positional args, so ``arg_names`` is
    the kernel's argument names in order. Buffers are deduplicated by
    tensor identity, exactly as the plan identifies them: one tensor behind
    two tables becomes one buffer replay allocates once, while the same
    tensor declared with conflicting names or roles is an error rather
    than a guess. Alignments are an int for every table or buffer, or a
    mapping by argument or buffer name when a recipe's contracts differ;
    ``values`` maps a buffer name to explicit integer contents. A plan
    can't express a null entry or an offset, which is what the lower-level
    :func:`attach_pointer_tables` is for.
    """
    buffers: list = []
    seen: dict = {}
    tables = {}
    for table in plan_launch.pointer_tables:
        if not 0 <= table.arg_index < len(arg_names):
            raise ValueError(
                f"plan pointer table arg_index {table.arg_index} is out of range"
            )
        name = arg_names[table.arg_index]
        if name in tables:
            raise ValueError(f"plan declares pointer table {name!r} twice")
        entries = []
        for plan_buffer in table.buffers:
            key = id(plan_buffer.tensor)
            if key in seen:
                if seen[key] != (plan_buffer.name, plan_buffer.role):
                    raise ValueError(
                        f"one tensor is declared as both {seen[key]} and "
                        f"{(plan_buffer.name, plan_buffer.role)}; declare its "
                        "role in this launch once"
                    )
            else:
                seen[key] = (plan_buffer.name, plan_buffer.role)
                buffers.append(
                    buffer_record(
                        plan_buffer.name,
                        plan_buffer.tensor,
                        plan_buffer.role,
                        alignment_bytes=_declared_alignment(
                            buffer_alignment_bytes, plan_buffer.name
                        ),
                        values=(values or {}).get(plan_buffer.name),
                    )
                )
            entries.append(plan_buffer.name)
        tables[name] = {
            "alignment_bytes": _declared_alignment(table_alignment_bytes, name),
            "entries": entries,
        }
    if not tables:
        return launch
    return attach_pointer_tables(launch, buffers=buffers, tables=tables)


def normalize_winner_config(value) -> str | None:
    """Return the canonical JSON encoding of a winner config, or None.

    Accepts a Triton ``Config`` (via ``all_kwargs``), a dict, or a string in
    either recoverable encoding (canonical JSON or a Python dict literal).
    Raises ``ValueError`` for anything else -- including opaque
    ``"<...Config object at 0x...>"`` strings. Such strings carry no config
    data: writing one into a manifest silently makes the selection
    unrecoverable on the next refresh (``tuning_replay`` can only replay
    configs it can parse), so fail loudly at export time instead of
    publishing a manifest that will block the next regeneration. This is
    deliberately the writer gate only: manifests being carried forward may
    still contain legacy opaque entries for targets not being regenerated,
    and those are the retune workers' problem, not this export's.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        for parse in (json.loads, ast.literal_eval):
            try:
                config = parse(raw)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(config, dict):
                break
            raise ValueError(f"winner_config is not a config dict: {value!r:.120}")
        else:
            raise ValueError(
                f"winner_config is not a recoverable tuning selection: {value!r:.120}"
            )
    elif isinstance(value, dict):
        config = value
    else:
        all_kwargs = getattr(value, "all_kwargs", None)
        if not callable(all_kwargs):
            raise ValueError(f"winner_config is not serializable: {value!r:.120}")
        config = all_kwargs()
        if not isinstance(config, dict):
            raise ValueError(
                f"winner_config all_kwargs() did not return a dict: {value!r:.120}"
            )
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def write_case(
    out_dir: str,
    kernel,
    *,
    target: str,
    case: str,
    arch: str,
    source: str,
    provenance: dict,
    input_spec: dict | None = None,
    extra: dict | None = None,
    launch: dict | None = None,
) -> dict:
    """Write one captured kernel's artifacts + compile.json. Returns the manifest entry.

    ``provenance`` has no default and this function won't invent one: a live
    exporter passes :func:`device_provenance`, a compile-only one passes
    ``compile_only_provenance(profile.public_record(), ...)``. The whole record is
    checked against ``case_schema`` before anything reaches disk, so an
    export that the validator would reject fails at the case that caused it
    rather than at the end of a long run.
    """
    extra = dict(extra) if extra else {}
    if "winner_config" in extra:
        extra["winner_config"] = normalize_winner_config(extra["winner_config"])
    asm = getattr(kernel, "asm", {}) or {}
    texts = {
        stage: mark_generated(stage, asm[stage])
        for stage in STAGES
        if stage in asm and isinstance(asm[stage], str)
    }
    files = {
        stage: {"file": f"kernel.{stage}", "sha256": sha256_text(text)}
        for stage, text in texts.items()
    }
    desc = describe_compiled(kernel)
    # stages_present mirrors what was exported (files above), not every
    # stage the compiler produced: asm still carries ttgir at runtime (used
    # e.g. by the torchtlx kernel filter in export_tlx_ops), but the file
    # is no longer written.
    desc["stages_present"] = sorted(files.keys())
    entry = {
        "manifest_version": MANIFEST_VERSION,
        "schema_version": CURRENT_SCHEMA_VERSION,
        "provenance": dict(provenance) if isinstance(provenance, dict) else provenance,
        "arch": arch,
        "source": source,
        "target": target,
        "case": case,
        "kernel_name": desc.get("name"),
        "target_arch": desc.get("target_arch"),
        "launch": launch,
        "files": files,
        "compile": desc,
        "input_spec": input_spec or {},
        "extra": extra or {},
    }
    problems = case_schema_problems(entry, llir=texts.get("llir"))
    if problems:
        raise ValueError(f"{source}/{target}/{case}: " + "; ".join(problems))
    os.makedirs(out_dir, exist_ok=True)
    for stage, text in texts.items():
        with open(os.path.join(out_dir, files[stage]["file"]), "w") as f:
            f.write(text)
    with open(os.path.join(out_dir, "compile.json"), "w") as f:
        json.dump(with_generated_marker(entry), f, indent=2, sort_keys=True)
        f.write("\n")
    return entry


def _notify_capture(session, compiled) -> None:
    callback = getattr(session, "on_capture", None)
    if callback is not None:
        callback(compiled)


def _run_wrapper(session, original_run):
    """JITFunction.run wrapper capturing compiles plus launch metadata."""

    def run_and_capture(jit_fn, *args, **kwargs):
        warmup = kwargs.get("warmup", False)
        pre_hashes = (
            {}
            if session._bench_active or warmup
            else _snapshot_pre_hashes(jit_fn, args, kwargs)
        )
        int_values = _snapshot_int_values(
            session, jit_fn, args, kwargs, copy=not (session._bench_active or warmup)
        )
        compiled = original_run(jit_fn, *args, **kwargs)
        # Cache-hit relaunches return the same object (manual benchmark
        # loops without CUDA graphs relaunch thousands of times); capture
        # distinct compiles only.
        if id(compiled) not in session._seen:
            session._seen.add(id(compiled))
            try:
                fn_name = getattr(jit_fn, "__name__", type(jit_fn).__name__)
            except Exception:
                fn_name = "unknown"
            session.kernels.append((fn_name, compiled))
        try:
            _store_launch(
                session,
                compiled,
                record_launch(
                    jit_fn,
                    args,
                    kwargs,
                    compiled,
                    pre_hashes=pre_hashes,
                    int_values=int_values,
                ),
            )
        except Exception:
            pass
        _notify_capture(session, compiled)
        return compiled

    return run_and_capture


def _compile_wrapper(session, original_compile):
    """triton.compile wrapper capturing kernels not already seen via run()."""

    def compile_and_capture(*args, **kwargs):
        compiled = original_compile(*args, **kwargs)
        # Avoid double-counting kernels already seen via run().
        if id(compiled) not in session._seen:
            session._seen.add(id(compiled))
            session.kernels.append(("triton.compile", compiled))
            _notify_capture(session, compiled)
        return compiled

    return compile_and_capture


def _launcher_kernel(launcher) -> object | None:
    """CompiledKernel behind one inductor launcher, or None."""
    scope = getattr(launcher, "__globals__", None) or {}
    kernel = scope.get("bin")
    if kernel is not None:
        return kernel
    compile_result = getattr(launcher, "_compile_result", None)
    kernel = getattr(compile_result, "kernel", None)
    if kernel is not None:
        return kernel
    for attr in ("bin", "kernel"):
        kernel = getattr(launcher, attr, None)
        if kernel is not None:
            return kernel
    return None


def _autotuner_kernels(autotuner) -> list:
    """Distinct compiled kernels behind an autotuner's launchers."""
    kernels: list = []
    for launcher in getattr(autotuner, "launchers", None) or []:
        try:
            kernel = _launcher_kernel(launcher)
        except Exception:
            continue
        if kernel is not None and all(kernel is not seen for seen in kernels):
            kernels.append(kernel)
    return kernels


def _autotuner_split(autotuner, args) -> tuple[list, tuple | None]:
    """Split template-run args into kernel args and trailing grid dims."""
    count = 0
    try:
        extra = getattr(autotuner, "inductor_meta", {}).get("extra_launcher_args")
        count = len(extra or [])
    except Exception:
        count = 0
    if count and len(args) >= count:
        tail = tuple(args[-count:])
        if all(isinstance(v, int) and not isinstance(v, bool) for v in tail):
            return list(args[:-count]), tuple(int(v) for v in tail)
    if len(args) >= 3:
        tail = tuple(args[-3:])
        if all(isinstance(v, int) and not isinstance(v, bool) for v in tail):
            return list(args[:-3]), tuple(int(v) for v in tail)
    return list(args), None


def _autotuner_run_wrapper(session, original_run):
    """CachingAutotuner.run wrapper capturing inductor template launches."""

    def run_and_capture(autotuner, *args, **kwargs):
        bind_args, grid = _autotuner_split(autotuner, args)
        jit_fn = getattr(autotuner, "fn", None)
        pre_hashes = _snapshot_pre_hashes(jit_fn, bind_args, {"grid": grid})
        result = original_run(autotuner, *args, **kwargs)
        for kernel in _autotuner_kernels(autotuner):
            if id(kernel) not in session._seen:
                session._seen.add(id(kernel))
                label = getattr(kernel, "name", None) or getattr(
                    jit_fn, "__name__", type(jit_fn).__name__
                )
                session.kernels.append((label, kernel))
            try:
                _store_launch(
                    session,
                    kernel,
                    record_launch(
                        jit_fn,
                        bind_args,
                        {"grid": grid},
                        kernel,
                        pre_hashes=pre_hashes,
                    ),
                )
            except Exception:
                pass
            _notify_capture(session, kernel)
        return result

    return run_and_capture


def _read_stage_dir(directory: str, stem: str) -> dict | None:
    """Stage texts from ``<stem>.<stage>`` files in one directory, or None."""
    asm: dict[str, str] = {}
    for stage in STAGES:
        try:
            with open(os.path.join(directory, f"{stem}.{stage}")) as f:
                asm[stage] = f.read()
        except OSError:
            continue
    return asm if "llir" in asm else None


def _load_cached_asm(kernel, compile_result=None) -> dict | None:
    """Stage texts for a deserialized kernel, from its Triton cache dir.

    Statically launched compile results arrive without ``asm``; the worker
    that compiled them wrote the stages next to the cubin. The cubin path
    is usually unset at launcher time, so the hash dir is reconstructed
    from ``kernel.hash`` via the inductor cache layout instead. Returns
    None when no candidate directory holds the ``llir`` stage.
    """
    stem = getattr(kernel, "name", None)
    if not stem:
        return None
    cubin = getattr(kernel, "cubin_path", None) or getattr(kernel, "_cubin_path", None)
    if cubin:
        directory, _ = os.path.split(cubin)
        asm = _read_stage_dir(directory, stem)
        if asm is not None:
            return asm
    try:
        from torch._inductor.runtime.cache_dir_utils import triton_cache_dir
        from torch._inductor.runtime.runtime_utils import triton_hash_to_path_key

        compile_meta = getattr(compile_result, "compile_meta", None) or {}
        device = compile_meta.get("device")
        if not isinstance(device, int):
            try:
                import torch

                device = torch.cuda.current_device()
            except Exception:
                device = 0
        directory = os.path.join(
            triton_cache_dir(device), triton_hash_to_path_key(kernel.hash)
        )
        return _read_stage_dir(directory, stem)
    except Exception:
        return None


def _launcher_wrapper(session, original_make_launcher):
    """Inductor compile-result wrapper capturing statically launched kernels.

    Inductor template kernels (e.g. the torchtlx GEMM path) are compiled in
    worker processes and launched in the parent via a static launcher that
    loads the cubin directly, so neither ``JITFunction.run`` nor
    ``triton.compile`` runs in the parent. The compile result still carries
    the ``CompiledKernel`` on ``self.kernel``, but without ``asm``; the
    stages are recovered from the Triton cache dir for its hash.
    """

    def make_launcher_and_capture(compile_result, *args, **kwargs):
        launcher = original_make_launcher(compile_result, *args, **kwargs)
        kernel = getattr(compile_result, "kernel", None)
        asm = getattr(kernel, "asm", None)
        if not (isinstance(asm, dict) and "llir" in asm):
            asm = _load_cached_asm(kernel, compile_result)
            if asm is not None:
                try:
                    kernel.asm = asm
                except Exception:
                    asm = None
        if isinstance(asm, dict) and "llir" in asm and id(kernel) not in session._seen:
            session._seen.add(id(kernel))
            session.kernels.append(("inductor.compile_result", kernel))
            _notify_capture(session, kernel)
        return launcher

    return make_launcher_and_capture


class CaptureSession:
    """Context manager installing capture hooks (JITFunction, compile, inductor).

    ``session.kernels`` accumulates distinct (label, CompiledKernel) pairs
    (cache-hit relaunches return an already-seen object and are skipped).
    ``label`` identifies the launch site; the driver assigns target/case
    names when writing.

    ``on_capture``, when given, is called with the compiled kernel after a
    hook has recorded the kernel and any launch metadata for that event.
    Relaunch hooks call it again even for an already-seen kernel, because
    the latest launch may have changed; compile-only hooks call it only for
    a new kernel. The callback runs synchronously and its exceptions
    propagate. That is the point for callers that persist capture as it
    happens: a write failure must not become a silently missing kernel.
    """

    def __init__(self, config_filter: str | None = None, on_capture=None):
        self.config_filter = config_filter
        self.on_capture = on_capture
        self.kernels: list[tuple[str, object]] = []
        self._seen: set[int] = set()
        self._patches: list[tuple[object, str, object]] = []
        self._config_stats: dict[str, int] = {
            "candidates_seen": 0,
            "candidates_kept": 0,
        }
        # id(CompiledKernel) -> (config repr, median ms) for autotuned configs.
        self.timings: dict[int, tuple[str, float]] = {}
        # id(CompiledKernel) -> launch-desc record for HIP replay (latest wins).
        self.launches: dict[int, dict] = {}
        # True inside Autotuner._bench: skip role hashing so timing stays clean.
        self._bench_active: bool = False
        # (jit fn, arg name, data_ptr, shape, dtype) -> flat pre-run values of
        # small integer tensor args.
        self.int_values: dict[tuple, list] = {}

    def _patch(self, obj, name: str, wrapper):
        original = getattr(obj, name)
        setattr(obj, name, wrapper)
        self._patches.append((obj, name, original))
        return original

    def __enter__(self) -> "CaptureSession":
        from unittest import mock  # noqa: F401  (documents the technique)

        import triton
        from triton.runtime.jit import JITFunction

        self._patch(JITFunction, "run", _run_wrapper(self, JITFunction.run))

        self._patch(triton, "compile", _compile_wrapper(self, triton.compile))
        try:
            import triton.compiler.compiler as compiler_mod

            if hasattr(compiler_mod, "compile"):
                self._patch(
                    compiler_mod,
                    "compile",
                    _compile_wrapper(self, compiler_mod.compile),
                )
        except Exception:
            pass

        try:
            import torch._inductor.runtime.triton_heuristics as heuristics_mod

            autotuner_cls = getattr(heuristics_mod, "CachingAutotuner", None)
            if autotuner_cls is not None and hasattr(autotuner_cls, "run"):
                self._patch(
                    autotuner_cls,
                    "run",
                    _autotuner_run_wrapper(self, autotuner_cls.run),
                )
        except Exception:
            pass
        self._install_launcher_hook()

        if self.config_filter:
            self._install_config_filter()
        self._install_bench_hook()
        return self

    def _install_launcher_hook(self):
        """Record kernels from inductor compile results, if torch is present.

        No-op (and never raising) when the inductor runtime is unavailable:
        host-side tooling imports this module without torch or triton.
        """
        try:
            from torch._inductor.runtime.triton_heuristics import (
                StaticTritonCompileResult,
                TritonCompileResult,
            )

            for cls in (TritonCompileResult, StaticTritonCompileResult):
                if hasattr(cls, "make_launcher"):
                    self._patch(
                        cls,
                        "make_launcher",
                        _launcher_wrapper(self, cls.make_launcher),
                    )
        except Exception:
            pass

    def _install_bench_hook(self):
        """Record per-config autotune timings keyed by compiled kernel.

        ``Autotuner._bench`` returns ``[median, p20, p80]`` ms and records the
        config's CompiledKernel on ``_last_compiled_kernel`` -- the only point
        where a config's timing and its compiled artifact meet.
        """
        session = self
        try:
            import triton.runtime.autotuner as autotuner_mod

            if not hasattr(autotuner_mod.Autotuner, "_bench"):
                return
            original_bench = autotuner_mod.Autotuner._bench

            def bench_and_record(autotuner, *args, config=None, **meta):
                session._bench_active = True
                try:
                    timing = original_bench(autotuner, *args, config=config, **meta)
                finally:
                    session._bench_active = False
                try:
                    kernel = getattr(autotuner, "_last_compiled_kernel", None)
                    ms = timing[0] if isinstance(timing, (list, tuple)) else timing
                    if kernel is not None:
                        session.timings[id(kernel)] = (
                            repr(config.all_kwargs()),
                            float(ms),
                        )
                except Exception:
                    pass
                return timing

            self._patch(autotuner_mod.Autotuner, "_bench", bench_and_record)
        except Exception:
            pass

    def _install_config_filter(self):
        """Narrow autotune candidate lists by regex before selection."""
        import triton.runtime.jit as jit_mod

        pattern = re.compile(self.config_filter)
        session = self
        original_autotune = jit_mod.autotune

        def filtered_autotune(configs, *args, **kwargs):
            kept = [c for c in configs if pattern.search(repr(c.all_kwargs()))]
            session._config_stats["candidates_seen"] += len(configs)
            session._config_stats["candidates_kept"] += len(kept)
            return original_autotune(kept or configs, *args, **kwargs)

        # Only patch when used as @autotune(configs, ...) decorator factory.
        try:
            self._patch(jit_mod, "autotune", filtered_autotune)
        except Exception:
            pass

    def __exit__(self, exc_type, exc, tb):
        for obj, name, original in reversed(self._patches):
            try:
                setattr(obj, name, original)
            except Exception:
                pass
        self._patches = []
        return False

    def apply_tuning_replay(self, tuning) -> None:
        self.timings.update(tuning.timings)
        for _, compiled in self.kernels:
            replay = tuning.recompiled.get(id(compiled))
            if replay is None:
                continue
            fn, args, kwargs = replay
            _store_launch(self, compiled, record_launch(fn, args, kwargs, compiled))
            _notify_capture(self, compiled)

    def config_selection_report(self) -> dict:
        return dict(self._config_stats)


def iter_cases(root: str, arch: str):
    """Yield (source, target, case, casedir) for case dirs holding kernel.llir."""
    base = os.path.join(root, arch)
    for source in sorted(os.listdir(base)):
        sdir = os.path.join(base, source)
        if not os.path.isdir(sdir):
            continue
        for target in sorted(os.listdir(sdir)):
            tdir = os.path.join(sdir, target)
            if not os.path.isdir(tdir):
                continue
            for case in sorted(os.listdir(tdir)):
                cdir = os.path.join(tdir, case)
                llir = os.path.join(cdir, "kernel.llir")
                if os.path.isfile(llir):
                    yield source, target, case, cdir


def write_run_manifest(
    out_root: str, arch: str, entries: list[dict], failures: list[dict]
) -> str:
    """Write the per-arch run manifest. Returns its path."""
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "arch": arch,
        "triton_channel": "beta",
        "artifacts": [dict(entry) for entry in entries],
        "failures": failures,
    }
    return _write_manifest(out_root, arch, manifest)


def _write_manifest(out_root: str, arch: str, manifest: dict) -> str:
    path = os.path.join(out_root, arch, "manifest.json")
    manifest.pop("exported_at", None)
    # Provenance is per case: a partial manifest can mix parts, so a stale
    # top-level copy from an older writer would be a claim nobody made.
    manifest.pop("provenance", None)
    for entry in manifest["artifacts"]:
        entry.pop("exported_at", None)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(with_generated_marker(manifest), f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def parse_generation_commit(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", value) is None or value == "0" * 40:
        raise ValueError("expected a full Sapling commit hash")
    return value


def _update_generation_hashes(
    manifest: dict,
    source: str,
    targets: set[str] | None,
    entries: list[dict],
    failures: list[dict],
    generation_commit: str | None,
) -> None:
    hashes = manifest.get("automation_hashes")
    if not isinstance(hashes, dict):
        hashes = {}
    previous = hashes.pop(source, None)
    source_hashes = {}
    if targets is not None:
        if isinstance(previous, str) and source == "tlx_ops":
            source_hashes = {
                a["target"]: previous
                for a in manifest.get("artifacts", [])
                if a.get("source") == source and a["target"] not in targets
            }
        elif isinstance(previous, dict):
            source_hashes = {
                key: value for key, value in previous.items() if key not in targets
            }
    if generation_commit is not None:
        failed = {f["target"] for f in failures if f.get("status") != "skipped"}
        source_hashes.update(
            (e["target"], generation_commit)
            for e in entries
            if e["target"] not in failed
        )
    if source_hashes:
        hashes[source] = source_hashes
    if hashes:
        manifest["automation_hashes"] = hashes
    else:
        manifest.pop("automation_hashes", None)


def _update_profile_hashes(
    manifest: dict,
    source: str,
    targets: set[str] | None,
    entries: list[dict],
    failures: list[dict],
    profile_sha256: str | None,
) -> None:
    """Per-recipe compile-only profile hash, beside the generation hashes.

    A recipe this run replaced loses its old hash first, the way it loses
    its generation hash, so a live re-export can't leave a profile claim
    behind and a failed recipe can't gain one it didn't compile under. The
    hash names the attestation exactly while saying nothing about what it
    contains, which is the whole point of recording it instead.
    """
    hashes = manifest.get("compile_only_profile_hashes")
    if not isinstance(hashes, dict):
        hashes = {}
    previous = hashes.pop(source, None)
    source_hashes = {}
    if targets is not None and isinstance(previous, dict):
        source_hashes = {
            key: value for key, value in previous.items() if key not in targets
        }
    if profile_sha256 is not None:
        if re.fullmatch(r"[0-9a-f]{64}", profile_sha256) is None:
            raise ValueError("expected a compile-only profile SHA-256")
        failed = {f["target"] for f in failures if f.get("status") != "skipped"}
        source_hashes.update(
            (e["target"], profile_sha256) for e in entries if e["target"] not in failed
        )
    if source_hashes:
        hashes[source] = source_hashes
    if hashes:
        manifest["compile_only_profile_hashes"] = hashes
    else:
        manifest.pop("compile_only_profile_hashes", None)


def _remove_replaced_cases(
    out_root: str, arch: str, source: str, replaced: list[dict], retained: list[dict]
) -> None:
    def case_paths(records: list[dict]) -> set[Path]:
        paths = set()
        for record in records:
            target, case = record.get("target"), record.get("case")
            if (
                target
                and case
                and target not in (".", "..")
                and case not in (".", "..")
            ):
                paths.add(Path(case_dir(out_root, arch, source, target, case)))
        return paths

    source_root = Path(out_root, arch, source).resolve()
    for path in case_paths(replaced) - case_paths(retained):
        if path.is_dir() and path.resolve().parent.parent == source_root:
            shutil.rmtree(path)


def append_run_manifest(
    out_root: str,
    arch: str,
    source: str,
    entries: list[dict],
    failures: list[dict],
    *,
    targets: set[str] | None = None,
    generation_commit: str | None = None,
    tuning_records: dict | None = None,
    compile_only_profile_sha256: str | None = None,
) -> str:
    """Replace one source or a selected set of recipes, preserving other hashes."""
    path = os.path.join(out_root, arch, "manifest.json")
    manifest: dict
    try:
        with open(path) as f:
            manifest = json.load(f)
    except FileNotFoundError:
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "arch": arch,
            "triton_channel": "beta",
            "artifacts": [],
            "failures": [],
        }

    def replaced(record: dict) -> bool:
        return record.get("source") == source and (
            targets is None or record.get("target") in targets
        )

    if generation_commit is not None:
        parse_generation_commit(generation_commit)
        prior = manifest.get("artifacts", [])
        failed = {f["target"] for f in failures if f.get("status") != "skipped"}
        _remove_replaced_cases(
            out_root,
            arch,
            source,
            [a for a in prior if replaced(a) and a.get("target") not in failed],
            entries
            + [a for a in prior if a.get("source") == source and not replaced(a)],
        )
    _update_generation_hashes(
        manifest, source, targets, entries, failures, generation_commit
    )
    _update_profile_hashes(
        manifest, source, targets, entries, failures, compile_only_profile_sha256
    )
    if tuning_records is not None:
        tuning = manifest.setdefault("autotune", {})
        source_records = tuning.setdefault(source, {})
        if targets is None:
            # Full runs only repopulate successful targets: keep the saved
            # selections of failed targets instead of dropping them.
            failed_targets = {
                f["target"]
                for f in failures
                if f.get("target") and f.get("status") != "skipped"
            }
            preserved = {
                target: records
                for target, records in source_records.items()
                if target in failed_targets
            }
            source_records.clear()
            source_records.update(preserved)
        else:
            for target in targets:
                source_records.pop(target, None)
        source_records.update(
            {target: records for target, records in tuning_records.items() if records}
        )
        if not source_records:
            tuning.pop(source)
        if not tuning:
            manifest.pop("autotune")
    for field, records in (("artifacts", entries), ("failures", failures)):
        manifest[field] = [
            record for record in manifest.get(field, []) if not replaced(record)
        ] + [dict(record, source=source) for record in records]
    return _write_manifest(out_root, arch, manifest)

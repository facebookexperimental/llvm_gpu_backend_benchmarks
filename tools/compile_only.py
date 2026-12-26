# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Explicit-target compilation for benchmark capture, without a device.

`JITFunction.run` always asks the active driver for a device, stream and
target, including for `warmup=True`, so it cannot compile gfx1250 code on a
host without that GPU. `triton.compile` does not have that coupling when the
caller supplies a `GPUTarget`: the AMD backend derives its passes, triple,
warp size and LDS budget from the architecture string and never queries HIP.

This module bridges the two without inventing a specialization. It runs the
same binder and ``_pack_args`` that `JITFunction.run` runs (the pattern
`triton._filecheck.run_parser` already uses), so pointer alignment,
pointer-range, integer divisibility and constants come from Triton itself
rather than from hand-maintained attribute tables that drift.

A `DeviceProfile` is not a fake device. Nothing here patches torch or the
Triton driver, and a profile has no default CU count or LDS size: gfx1250
parts and partitions disagree on the CU count the driver reports, and that
count reaches constexprs in the persistent kernels, so the caller must name
the part it is compiling for and say where the numbers came from. Host
dispatch that still reads `torch.cuda.get_device_properties` therefore does
not become compile-only by importing this module. What does work is a TLX
launch plan, where the launcher itself took an explicit target and returned
what it would have launched; `compile_plan` below is the recording half of
that contract.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Iterator, Mapping, Sequence

try:
    from triton.benchmarks.tools.capture import (
        attach_plan_pointer_tables,
        bind_launch_args,
        compile_only_provenance,
        record_launch,
    )
    from triton.benchmarks.tools.device_profile import (
        DeviceProfile as DeviceProfile,
        load_device_profile as load_device_profile,
    )
except ImportError:
    # Plain python3: sibling files in the same directory.
    from capture import (  # pyrefly: ignore [missing-import]
        attach_plan_pointer_tables,
        bind_launch_args,
        compile_only_provenance,
        record_launch,
    )
    from device_profile import (  # pyrefly: ignore [missing-import]
        DeviceProfile as DeviceProfile,  # noqa: F401
        load_device_profile as load_device_profile,  # noqa: F401
    )

# Wider integers are offsets, sizes, strides or schedules. The capture
# hooks use the same bound for a live snapshot; compile-only fails the case
# past it instead of silently omitting contents replay would then reject.
_MAX_RECORDED_INT_ELEMS = 1 << 16
_INDEX_DTYPES = frozenset({"int16", "uint16", "int32", "uint32", "int64", "uint64"})


@contextlib.contextmanager
def _compile_target(target) -> Iterator[None]:
    """Point `target_info.current_target()` at the compile target.

    Kernels that branch on `is_hip_cdna5()` read the active driver, not the
    target passed to `triton.compile`, so without this they would take the
    build host's branch. Mirrors `fbcode//triton/cc:compiler`.
    """
    from triton.language import target_info

    previous = target_info.current_target

    def current_target():
        return target

    current_target.__triton_builtin__ = True  # type: ignore[attr-defined]
    target_info.current_target = current_target
    try:
        yield
    finally:
        target_info.current_target = previous


def profile_target(profile: DeviceProfile):
    """The profile as Triton's own target; CUDA spells its arch as an int."""
    from triton.backends.compiler import GPUTarget

    arch = profile.arch
    return GPUTarget(
        profile.backend,
        int(arch.removeprefix("sm")) if profile.backend == "cuda" else arch,
        profile.warp_size,
    )


def compile_jit(jit_fn, profile: DeviceProfile, *args, **kwargs):
    """Compile one `@triton.jit` launch for `profile`. Never launches.

    `args` and `kwargs` are exactly what the launcher would pass to
    `kernel[grid](...)`, minus the grid; CPU tensors are fine, because the
    binder reads only dtype, shape-derived storage size and pointer
    alignment. Autotuners are refused rather than resolved: choosing among
    candidates is a measurement, and this function measures nothing.
    """
    from triton import knobs
    from triton.compiler import ASTSource, compile as triton_compile, make_backend
    from triton.runtime.jit import create_function_from_signature, JITFunction

    if not isinstance(jit_fn, JITFunction):
        raise TypeError(
            f"compile_jit needs a JITFunction, got {type(jit_fn).__name__}; "
            "an autotuner has to be resolved by its caller, from a saved "
            "selection or a heuristic, before it can be compiled"
        )
    kwargs.setdefault("debug", jit_fn.debug)
    kwargs.setdefault("sanitize_overflow", False)
    kwargs.setdefault("instrumentation_mode", "")
    kwargs.setdefault("fpsan_homomorphic_casts", False)

    target = profile_target(profile)
    backend = make_backend(target)
    binder = create_function_from_signature(jit_fn.signature, jit_fn.params, backend)
    bound_args, specialization, options = binder(*args, **kwargs)
    options, signature, constexprs, attrs = jit_fn._pack_args(
        backend, kwargs, bound_args, specialization, options
    )
    if jit_fn.is_gluon():
        # _runtime rather than the package: only beta re-exports it, and
        # this library type-checks against the default channel.
        from triton.experimental.gluon._runtime import GluonASTSource

        source = GluonASTSource(jit_fn, signature, constexprs, attrs)
    else:
        source = ASTSource(jit_fn, signature, constexprs, attrs)

    listener = knobs.compilation.listener
    knobs.compilation.listener = None
    try:
        with _compile_target(target):
            compiled = triton_compile(source, target=target, options=options.__dict__)
    finally:
        knobs.compilation.listener = listener

    # The compiler budgets LDS while pipelining but only the HIP loader
    # rejects a kernel that does not fit, and there is no loader here.
    shared = getattr(compiled.metadata, "shared", None)
    if shared is not None and shared > profile.lds_bytes:
        raise ValueError(
            f"{compiled.name} needs {shared} bytes of shared memory, over the "
            f"{profile.lds_bytes} the {profile.arch} profile allows"
        )
    arch = getattr(compiled.metadata.target, "arch", None)
    if arch != target.arch:
        raise ValueError(f"compiled for {arch!r}, not {target.arch!r}")
    return compiled


def declared_roles(roles: Mapping[str, str], names) -> dict[str, str]:
    """Check a recipe's declared tensor roles against the kernel's args.

    Roles observed by hashing tensors around a launch are unavailable
    without a launch, and they were never sound for pointer-table kernels,
    whose matrices are not arguments at all. A recipe that wants replayable
    metadata declares them; a declaration naming an argument the kernel
    does not have is a typo, not a detail to drop silently.
    """
    unknown = sorted(set(roles) - set(names))
    if unknown:
        raise ValueError(f"declared roles for unknown kernel args: {unknown}")
    bad = sorted(set(roles.values()) - {"in", "out", "inout"})
    if bad:
        raise ValueError(f"unknown tensor roles: {bad}")
    return dict(roles)


def add_compile_only_argument(parser) -> None:
    """The profile flag every compile-only exporter carries."""
    parser.add_argument(
        "--compile-only-profile",
        metavar="PATH",
        help="compile for the caller-supplied device profile in this JSON "
        "file, without a GPU; no profile field has a default",
    )


def compile_only_profile(parser, args) -> DeviceProfile | None:
    """The validated profile for ``args``, or None for a live export.

    The conflicts are checked by name rather than left to whichever code
    path happens to run first. A live device identity beside a profile
    would leave two claims about one case, --retune asks for real autotune
    sweeps this mode cannot make, and --config-filter only narrows capture
    hooks that never install here.
    """
    path = getattr(args, "compile_only_profile", None)
    if not path:
        return None
    conflicts = []
    if getattr(args, "device_part", None) or getattr(args, "device_partition", None):
        conflicts.append("--device-part/--device-partition (the profile carries both)")
    if getattr(args, "retune", False) or getattr(args, "retune_target", None):
        conflicts.append("--retune/--retune-target (real autotune sweeps need a GPU)")
    if getattr(args, "config_filter", None) is not None:
        conflicts.append("--config-filter (there is no autotune sweep to narrow)")
    if getattr(args, "dry_run", False):
        conflicts.append("--dry-run (list cases without a profile instead)")
    if conflicts:
        parser.error(
            "--compile-only-profile cannot be combined with " + ", ".join(conflicts)
        )
    try:
        return load_device_profile(path, arch=args.arch)
    except ValueError as error:
        parser.error(str(error))


def profile_provenance(profile: DeviceProfile) -> dict:
    """Schema version 2 provenance for one compile-only run."""
    import triton

    return compile_only_provenance(
        profile.public_record(), triton_version=str(triton.__version__)
    )


def explicit_tlx_target(profile: DeviceProfile):
    """The profile as TLX's own hardware model.

    The benchmarks layer is the only one that knows both types, so the
    conversion lives here rather than making TLX import a profile or the
    profile import TLX.
    """
    # By module name: TLX's hardware model is beta-only, and this library
    # also type-checks against the default channel.
    explicit_target = importlib.import_module(
        "triton.language.extra.tlx.hw.target"
    ).explicit_target

    return explicit_target(
        profile.arch, num_cus=profile.num_cus, lds_bytes=profile.lds_bytes
    )


def compile_only_selection(space: str | None, skipped_gpu_gates: Sequence[str]) -> dict:
    """What chose this case's config: the launcher's heuristic, unmeasured.

    The live capture counters stay, at zero, so a reader comparing
    ``extra.selection`` across cases doesn't have to special-case the
    compile-only ones. ``skipped_gpu_gates`` names every device check the
    mode bypassed, because a case that doesn't say so looks like one that
    passed them.
    """
    return {
        "kind": "heuristic",
        "mode": "compile_only",
        "measured": False,
        "space": space,
        "candidates_seen": 0,
        "candidates_kept": 0,
        "skipped_gpu_gates": list(skipped_gpu_gates),
    }


def _is_tensor(value) -> bool:
    return all(
        hasattr(value, attr)
        for attr in ("shape", "dtype", "stride", "data_ptr", "element_size", "numel")
    )


def _alignment(alignment, name: str, context: str) -> int:
    value = alignment.get(name) if isinstance(alignment, Mapping) else alignment
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{context}: no contract alignment declared for {name!r}")
    return value


def _check_alignment(name: str, tensor, alignment: int, context: str) -> None:
    # The binder specialises on the CPU allocation it was handed, so an
    # unaligned CPU tensor would quietly compile a different kernel from
    # the one the recipe's fresh device allocations produce.
    remainder = tensor.data_ptr() % alignment
    if remainder:
        raise ValueError(
            f"{context}: buffer {name!r} is {remainder} bytes past a "
            f"{alignment}-byte boundary; this recipe's contract requires "
            f"{alignment}-byte alignment, so the case fails rather than "
            "compiling a differently specialised pointer"
        )


def _plan_roles(launch, bound: list, context: str) -> dict[str, str]:
    """Declared roles by kernel argument name, from the plan's buffers.

    Buffers are identified by tensor identity, exactly as the plan
    identifies them. Every direct tensor has to be declared, and one
    tensor in two argument slots fails: the plan gave it one role in this
    launch, and guessing which slot that role describes isn't an option.
    """
    occurrences: dict[int, list[str]] = {}
    for name, value, _is_const in bound:
        if _is_tensor(value):
            occurrences.setdefault(id(value), []).append(name)
    roles: dict[str, str] = {}
    for buffer in launch.buffers:
        names = occurrences.get(id(buffer.tensor), [])
        if not names:
            raise ValueError(
                f"{context}: plan buffer {buffer.name!r} isn't an argument "
                "of this launch"
            )
        if len(names) > 1:
            raise ValueError(
                f"{context}: plan buffer {buffer.name!r} occupies argument "
                f"slots {names}; declare its role in this launch once per slot "
                "or split the launch"
            )
        if names[0] in roles:
            raise ValueError(f"{context}: argument {names[0]!r} is declared twice")
        roles[names[0]] = buffer.role
    undeclared = sorted(
        name for names in occurrences.values() for name in names if name not in roles
    )
    if undeclared:
        raise ValueError(
            f"{context}: the launch plan doesn't declare tensor arguments "
            f"{undeclared}; compile-only can't hash around a launch to infer them"
        )
    return roles


def _integer_values(name: str, tensor, context: str) -> list:
    if tensor.numel() > _MAX_RECORDED_INT_ELEMS:
        raise ValueError(
            f"{context}: integer input {name!r} has {tensor.numel()} elements, "
            f"past the {_MAX_RECORDED_INT_ELEMS} an export records; replay "
            "would reject it without contents"
        )
    return tensor.detach().reshape(-1).cpu().tolist()


def _direct_int_values(
    bound: list, roles: dict, table_names: set, context: str
) -> dict:
    values = {}
    for name, value, _is_const in bound:
        if (
            _is_tensor(value)
            and name not in table_names
            and roles.get(name) != "out"
            and str(value.dtype).split(".")[-1] in _INDEX_DTYPES
        ):
            values[name] = _integer_values(name, value, context)
    return values


def _buffer_int_values(launch, context: str) -> dict:
    return {
        buffer.name: _integer_values(buffer.name, buffer.tensor, context)
        for table in launch.pointer_tables
        for buffer in table.buffers
        if buffer.role != "out"
        and str(buffer.tensor.dtype).split(".")[-1] in _INDEX_DTYPES
    }


def compile_plan_launch(launch, profile: DeviceProfile, *, context: str, alignment):
    """Compile one planned launch and record it for ``write_case``.

    Returns ``(label, compiled, launch_record)``. ``alignment`` is the
    recipe's contract, as one int or a mapping by buffer name; it's
    checked on every direct buffer, pointer table and indirect matrix
    before anything compiles. Declared roles come from the plan, integer
    contents cover offsets, sizes, leading strides and schedules, and
    pointer tables are declared through ``attach_plan_pointer_tables`` so
    no CPU address can reach the record. ``device`` is None: no device
    ran this, and ``"cpu"`` would send replay looking for CPU buffers.
    """
    if callable(launch.grid):
        raise ValueError(
            f"{context}: the plan's grid isn't concrete, which means it "
            "still carries an autotuner"
        )
    arg_names = list(getattr(launch.kernel, "arg_names", ()) or ())
    if not arg_names:
        raise ValueError(f"{context}: the planned kernel names no arguments")
    bound = bind_launch_args(launch.kernel, launch.args, launch.kwargs)
    roles = declared_roles(_plan_roles(launch, bound, context), arg_names)
    for buffer in launch.buffers:
        _check_alignment(
            buffer.name,
            buffer.tensor,
            _alignment(alignment, buffer.name, context),
            context,
        )
    for table in launch.pointer_tables:
        for buffer in table.buffers:
            _check_alignment(
                buffer.name,
                buffer.tensor,
                _alignment(alignment, buffer.name, context),
                context,
            )
    table_names = {arg_names[table.arg_index] for table in launch.pointer_tables}
    compiled = compile_jit(launch.kernel, profile, *launch.args, **launch.kwargs)
    record = record_launch(
        launch.kernel,
        launch.args,
        {**launch.kwargs, "grid": launch.grid},
        compiled,
        int_values=_direct_int_values(bound, roles, table_names, context),
        roles=roles,
        pointer_table_names=table_names,
    )
    record["device"] = None
    if record.get("grid") is None:
        raise ValueError(f"{context}: grid {launch.grid!r} couldn't be recorded")
    bad = [
        arg.get("name")
        for arg in record["args"]
        if arg.get("kind") == "other"
        or (arg.get("kind") == "tensor" and arg.get("role_source") != "declared")
    ]
    if bad:
        raise ValueError(f"{context}: arguments {bad} didn't record replayably")
    record = attach_plan_pointer_tables(
        record,
        launch,
        arg_names,
        buffer_alignment_bytes=alignment,
        table_alignment_bytes=_table_alignments(launch, arg_names, alignment, bound),
        values=_buffer_int_values(launch, context),
    )
    label = getattr(launch.kernel, "__name__", type(launch.kernel).__name__)
    return label, compiled, record


def _table_alignments(launch, arg_names: list, alignment, bound: list):
    """Table contracts by argument name, from each table buffer's declaration."""
    if not isinstance(alignment, Mapping):
        return alignment
    by_tensor = {id(buffer.tensor): buffer.name for buffer in launch.buffers}
    tensors = {name: value for name, value, _ in bound if _is_tensor(value)}
    return {
        arg_names[table.arg_index]: alignment[
            by_tensor[id(tensors[arg_names[table.arg_index]])]
        ]
        for table in launch.pointer_tables
    }


def compile_plan(plan, profile: DeviceProfile, *, context: str, alignment) -> list:
    """Every launch of one plan, in order, as ``compile_plan_launch`` rows."""
    if not plan.launches:
        raise ValueError(f"{context}: the launch plan launches nothing")
    return [
        compile_plan_launch(launch, profile, context=context, alignment=alignment)
        for launch in plan.launches
    ]

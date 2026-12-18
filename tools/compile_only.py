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
not become compile-only by importing this module; it needs the profile
threaded through it.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterator, Mapping


@dataclasses.dataclass(frozen=True)
class DeviceProfile:
    """One named part or partition to compile for, with its provenance."""

    arch: str
    warp_size: int
    num_cus: int
    lds_bytes: int
    # Where num_cus and lds_bytes came from, e.g. a device query on a named
    # host. Required, because an unattributed profile is a guess.
    provenance: str
    # The declared part and partition ("full" for an unpartitioned part).
    # No defaults: torch reports a generic name and the driver doesn't
    # identify either, so only the caller can name what it compiled for.
    part: str
    partition: str
    backend: str = "hip"

    def __post_init__(self) -> None:
        if (
            not self.arch.strip()
            or not self.provenance.strip()
            or not self.part.strip()
            or not self.partition.strip()
            or not self.backend.strip()
        ):
            raise ValueError(
                "a device profile needs an arch, provenance, part, "
                "partition and backend"
            )
        if self.warp_size <= 0 or self.num_cus <= 0 or self.lds_bytes <= 0:
            raise ValueError(f"implausible device profile: {self!r}")

    @property
    def target(self):
        from triton.backends.compiler import GPUTarget

        return GPUTarget(self.backend, self.arch, self.warp_size)

    def record(self) -> dict:
        """Manifest-ready provenance. Compile-only is stated, never implied."""
        return {
            "kind": "compile_only",
            "backend": self.backend,
            "arch": self.arch,
            "part": self.part,
            "partition": self.partition,
            "warp_size": self.warp_size,
            "num_cus": self.num_cus,
            "lds_bytes": self.lds_bytes,
            "provenance": self.provenance,
            "launched": False,
            "timed": False,
        }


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

    target = profile.target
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
            f"{compiled.name} needs {shared} bytes of LDS, over the "
            f"{profile.lds_bytes} the {profile.arch} profile allows"
        )
    arch = getattr(compiled.metadata.target, "arch", None)
    if arch != profile.arch:
        raise ValueError(f"compiled for {arch!r}, not {profile.arch!r}")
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

# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""The per-case export schema, shared by capture and validation.

Standard library only, and no import of capture, torch or triton: the
validator runs as a plain script, and capture must stay importable on a host
with no GPU. Indirect-buffer records will extend this module rather than
teach a second checker the same rules.

Schema version 2 adds one required ``provenance`` object per case. It lives
on the case, not the manifest, because a partial manifest can legitimately
mix parts -- a gfx950 tree refreshed one recipe at a time has no single
honest top-level part. An absent ``schema_version`` (or an explicit 1) is a
legacy case: whole-tree validation lists those instead of failing an
unrelated partial regeneration, and ``--require-current-schema`` is the
ratchet for a scope that has finished regenerating. Everything else --
unknown versions, and version 2 records that don't meet the contract
below -- always fails.

The provenance object has exactly these keys::

    kind                   "device" | "compile_only"
    backend                "hip" | "cuda", as the arch implies
    arch                   the case arch
    part, partition        declared by the caller, never guessed
    compute_units          positive int
    compute_unit_kind      "CU" | "SM"
    warp_size              positive int, checked for known arches
    shared_bytes_per_block positive int: LDS/shared capacity per workgroup
    reported_name          what the device called itself, null iff compile_only
    reported_arch_id       full gcnArchName or CUDA capability, likewise
    numbers_source         "triton_driver" | "declared_profile"
    identity_source        "declared"
    detail                 free-text attribution for the profile or run
    triton_version         non-empty string
    launched, timed        bool, or null when a device run can't honestly say

``part`` and ``partition`` aren't nullable and have no defaults anywhere.
Torch reports a generic name on some hosts and the Triton driver supplies
numbers, not a marketing part, so only the caller can name what it ran or
compiled for. Generation commit isn't here either: ``automation_hashes``
and ``generation_base`` already own it, and a manual export may not have one.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TypeGuard

CURRENT_SCHEMA_VERSION = 2

PROVENANCE_KEYS = frozenset(
    {
        "kind",
        "backend",
        "arch",
        "part",
        "partition",
        "compute_units",
        "compute_unit_kind",
        "warp_size",
        "shared_bytes_per_block",
        "reported_name",
        "reported_arch_id",
        "numbers_source",
        "identity_source",
        "detail",
        "triton_version",
        "launched",
        "timed",
    }
)

# Warp/wavefront width for the arches the corpus carries. An arch that isn't
# listed still has to look like a GPU arch and carry a plausible width, so
# adding one to the corpus doesn't need a schema change in the same diff --
# but listing it here is what makes the check exact.
_KNOWN_WARP_SIZES = {"gfx942": 64, "gfx950": 64, "gfx1250": 32, "sm90": 32, "sm100": 32}
_ARCH_RE = re.compile(r"^(gfx\d+|sm\d+)$")
_CAPABILITY_RE = re.compile(r"^(\d+)\.(\d+)$")
_AMD_TRIPLE_RE = re.compile(r'target triple = "amdgpu(\d+)\.(\d+)-amd-amdhsa"')


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def normalized_target_arch(value: object) -> str | None:
    """``target_arch`` as an arch name; NVIDIA carries the capability as an int."""
    if _is_int(value):
        return f"sm{value}"
    if _nonempty(value):
        return str(value).strip()
    return None


def backend_for_arch(arch: str) -> str | None:
    if arch.startswith("gfx"):
        return "hip"
    if arch.startswith("sm"):
        return "cuda"
    return None


def is_legacy_case(record: Mapping) -> bool:
    version = record.get("schema_version")
    return "schema_version" not in record or (_is_int(version) and version == 1)


def _reported_arch_problems(provenance: Mapping, arch: str) -> list[str]:
    reported = provenance.get("reported_arch_id")
    if not _nonempty(reported):
        return []  # The kind check already reports a missing reported id.
    reported = str(reported).strip()
    if arch.startswith("gfx"):
        # gcnArchName carries feature suffixes ("gfx942:sramecc+:xnack-"),
        # so the arch has to be the whole first field, not a prefix.
        if reported.split(":", 1)[0] != arch:
            return [
                f"provenance.reported_arch_id {reported!r} isn't the case arch {arch!r}"
            ]
        return []
    match = _CAPABILITY_RE.match(reported)
    if match is None or f"sm{int(match.group(1)) * 10 + int(match.group(2))}" != arch:
        return [
            f"provenance.reported_arch_id {reported!r} isn't the CUDA "
            f"capability for {arch!r}"
        ]
    return []


def _compile_only_problems(provenance: Mapping) -> list[str]:
    problems = []
    if provenance.get("numbers_source") != "declared_profile":
        problems.append(
            "compile_only provenance must take its numbers from a declared_profile"
        )
    for field in ("reported_name", "reported_arch_id"):
        if provenance.get(field) is not None:
            problems.append(
                f"compile_only provenance.{field} must be null; no device reported it"
            )
    for field in ("launched", "timed"):
        if provenance.get(field) is not False:
            problems.append(f"compile_only provenance.{field} must be false")
    return problems


def _device_problems(provenance: Mapping) -> list[str]:
    problems = []
    if provenance.get("numbers_source") != "triton_driver":
        problems.append(
            "device provenance must take its numbers from the triton_driver"
        )
    for field in ("reported_name", "reported_arch_id"):
        if not _nonempty(provenance.get(field)):
            problems.append(f"device provenance.{field} must be a non-empty string")
    for field in ("launched", "timed"):
        value = provenance.get(field)
        if value is not None and not isinstance(value, bool):
            problems.append(f"provenance.{field} must be a bool, or null when unknown")
    return problems


def _kind_problems(provenance: Mapping) -> list[str]:
    kind = provenance.get("kind")
    if kind == "compile_only":
        return _compile_only_problems(provenance)
    if kind == "device":
        return _device_problems(provenance)
    return [f"provenance.kind must be 'device' or 'compile_only', got {kind!r}"]


def _arch_problems(provenance: Mapping, arch: str) -> list[str]:
    backend = backend_for_arch(arch)
    if backend is None:
        return [f"unknown arch {arch!r}"]
    problems = []
    if provenance.get("backend") != backend:
        problems.append(
            f"provenance.backend must be {backend!r} for {arch}, "
            f"got {provenance.get('backend')!r}"
        )
    unit = "CU" if backend == "hip" else "SM"
    if provenance.get("compute_unit_kind") != unit:
        problems.append(
            f"provenance.compute_unit_kind must be {unit!r} for {arch}, "
            f"got {provenance.get('compute_unit_kind')!r}"
        )
    warp = provenance.get("warp_size")
    if _is_int(warp) and warp > 0:
        known = _KNOWN_WARP_SIZES.get(arch)
        if known is not None and warp != known:
            problems.append(f"provenance.warp_size must be {known} for {arch}")
        elif known is None and warp not in (32, 64):
            problems.append(f"provenance.warp_size {warp} isn't a warp width")
    return problems


def provenance_problems(provenance: object, arch: str) -> list[str]:
    """Every way ``provenance`` fails the version 2 contract for ``arch``."""
    if not isinstance(provenance, dict):
        return ["schema version 2 requires a provenance object"]
    problems = []
    if set(provenance) != PROVENANCE_KEYS:
        missing = sorted(PROVENANCE_KEYS - set(provenance))
        extra = sorted(set(provenance) - PROVENANCE_KEYS)
        if missing:
            problems.append(f"provenance is missing {missing}")
        if extra:
            problems.append(f"provenance carries unknown keys {extra}")
    for field in ("arch", "part", "partition", "detail", "triton_version"):
        if not _nonempty(provenance.get(field)):
            problems.append(f"provenance.{field} must be a non-empty string")
    if _nonempty(provenance.get("arch")) and provenance["arch"] != arch:
        problems.append(
            f"provenance.arch {provenance['arch']!r} doesn't match the case arch {arch!r}"
        )
    if provenance.get("identity_source") != "declared":
        problems.append(
            "provenance.identity_source must be 'declared'; no driver knows "
            "the part or the partition"
        )
    for field in ("compute_units", "warp_size", "shared_bytes_per_block"):
        if not _is_int(provenance.get(field)) or provenance[field] <= 0:
            problems.append(f"provenance.{field} must be a positive int")

    problems.extend(_arch_problems(provenance, arch))
    problems.extend(_kind_problems(provenance))
    if provenance.get("kind") == "device":
        problems.extend(_reported_arch_problems(provenance, arch))
    return problems


def _shared_problems(record: Mapping, provenance: Mapping) -> list[str]:
    launch = record.get("launch")
    if launch is None:
        return []
    if not isinstance(launch, dict):
        return ["launch must be an object or null"]
    block = launch.get("block")
    if block is None:
        return []
    if not isinstance(block, dict):
        return ["launch.block must be an object"]
    if "shared" not in block:
        return []
    shared = block["shared"]
    if not _is_int(shared) or shared < 0:
        return ["launch.block.shared must be a non-negative int"]
    capacity = provenance.get("shared_bytes_per_block")
    if _is_int(capacity) and shared > capacity:
        return [
            f"launch.block.shared {shared} exceeds the {capacity} bytes per "
            "workgroup the provenance allows"
        ]
    return []


def _llir_arch_problems(llir: str, arch: str) -> list[str]:
    """A versioned AMD triple in the LLIR has to name the case arch.

    A generic ``amdgcn-amd-amdhsa`` triple says nothing either way, so it's
    allowed: ``target_arch`` is the field that has to agree, and this only
    catches a module that contradicts it.
    """
    match = _AMD_TRIPLE_RE.search(llir)
    if match is None:
        return []
    digits = arch.removeprefix("gfx")
    if not arch.startswith("gfx") or not digits.isdigit() or len(digits) < 3:
        return [f"kernel.llir carries an AMD triple but the case arch is {arch!r}"]
    if (int(match.group(1)), int(match.group(2))) != (
        int(digits[:-2]),
        int(digits[-2:]),
    ):
        return [
            f"kernel.llir triple amdgpu{match.group(1)}.{match.group(2)} isn't {arch}"
        ]
    return []


def case_schema_problems(
    record: Mapping,
    *,
    expected_arch: str | None = None,
    llir: str | None = None,
    require_current: bool = False,
) -> list[str]:
    """Problems with one case record; empty for a valid or a legacy case.

    Legacy cases aren't the caller's to forget: :func:`is_legacy_case` says
    which ones they are, and ``require_current`` turns them into failures.
    """
    version = record.get("schema_version")
    if is_legacy_case(record):
        if require_current:
            return [
                "legacy case: no schema_version 2 provenance; regenerate this "
                "scope or drop --require-current-schema"
            ]
        return []
    if not _is_int(version) or version != CURRENT_SCHEMA_VERSION:
        return [
            f"unknown schema_version {version!r}; this checker knows "
            f"{CURRENT_SCHEMA_VERSION} and legacy records without one"
        ]
    arch = record.get("arch")
    if not _nonempty(arch) or _ARCH_RE.match(str(arch)) is None:
        return [f"schema version 2 requires a GPU arch, got {arch!r}"]
    arch = str(arch)
    problems = []
    if expected_arch is not None and arch != expected_arch:
        problems.append(f"case arch {arch!r} is filed under {expected_arch!r}")
    # `arch` is what the exporter was asked for; `target_arch` is what the
    # compiler actually targeted. A version 2 case has to carry the second
    # one, since a missing target is exactly how a corpus compiled for the
    # build host passes as another architecture.
    target_arch = normalized_target_arch(record.get("target_arch"))
    if target_arch is None:
        problems.append(
            "schema version 2 requires a non-null target_arch; the compiler "
            "didn't say what it targeted"
        )
    elif target_arch != arch:
        problems.append(f"compiled for {target_arch!r}, filed under {arch!r}")
    compile_info = record.get("compile")
    if isinstance(compile_info, dict) and compile_info.get("target_arch") is not None:
        described = normalized_target_arch(compile_info["target_arch"])
        if described != arch:
            problems.append(
                f"compile.target_arch {compile_info['target_arch']!r} isn't {arch!r}"
            )
    provenance = record.get("provenance")
    problems.extend(provenance_problems(provenance, arch))
    if isinstance(provenance, dict):
        problems.extend(_shared_problems(record, provenance))
    if llir is not None:
        problems.extend(_llir_arch_problems(llir, arch))
    return problems


def _checked(provenance: dict, arch: str) -> dict:
    problems = provenance_problems(provenance, arch)
    if problems:
        raise ValueError("; ".join(problems))
    return provenance


def compile_only_provenance(profile_record: Mapping, *, triton_version: str) -> dict:
    """Version 2 provenance from ``DeviceProfile.record()``.

    The profile stays the only source of numbers and identity; this builder
    only renames its fields into the shared schema and adds the Triton
    version the caller compiled with, which a profile can't know.
    """
    missing = sorted(
        {
            "kind",
            "backend",
            "arch",
            "part",
            "partition",
            "warp_size",
            "num_cus",
            "lds_bytes",
            "provenance",
            "launched",
            "timed",
        }
        - set(profile_record)
    )
    if missing:
        raise ValueError(f"device profile record is missing {missing}")
    if profile_record["kind"] != "compile_only":
        raise ValueError(
            f"not a compile-only profile record: {profile_record['kind']!r}"
        )
    arch = str(profile_record["arch"])
    return _checked(
        {
            "kind": "compile_only",
            "backend": profile_record["backend"],
            "arch": arch,
            "part": profile_record["part"],
            "partition": profile_record["partition"],
            "compute_units": profile_record["num_cus"],
            "compute_unit_kind": "CU" if arch.startswith("gfx") else "SM",
            "warp_size": profile_record["warp_size"],
            "shared_bytes_per_block": profile_record["lds_bytes"],
            "reported_name": None,
            "reported_arch_id": None,
            "numbers_source": "declared_profile",
            "identity_source": "declared",
            "detail": profile_record["provenance"],
            "triton_version": triton_version,
            "launched": profile_record["launched"],
            "timed": profile_record["timed"],
        },
        arch,
    )

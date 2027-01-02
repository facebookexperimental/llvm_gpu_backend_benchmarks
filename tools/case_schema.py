# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""The per-case export schema, shared by capture and validation.

Standard library only, and no import of capture, torch or triton: the
validator runs as a plain script, capture must stay importable on a host
with no GPU, and HIP/CUDA replay plus metadata need the same contract
without four chances to drift.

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

    part, partition        a public label; fixed from the arch compile-only
                           (a retired `kind` key -- "device" |
                           "compile_only" -- is tolerated but never read:
                           the validator dispatches on `reported_arch_id`
                           nullability instead, and the exporters take an
                           explicit compile-only flag)
    shared_bytes_per_block positive int: LDS/shared capacity per workgroup
    reported_arch_id       full gcnArchName or CUDA capability,
                           null iff compile_only
    triton_version         non-empty string

``part`` and ``partition`` aren't nullable and have no defaults anywhere.
Torch reports a generic name on some hosts and the Triton driver supplies
numbers, not a marketing part, so a live caller declares the public label
for what it ran on. Compile-only declares nothing: the profile's own part,
partition and provenance are an attestation that may identify hardware much
more precisely than a reader needs, so the builder never sees them and
derives ``part`` and ``partition`` from the architecture alone.
As a backstop for hand-written and live records alike, validation rejects
identity-shaped strings -- PCI or firmware identifiers, partition
codenames, chiplet counts and host names -- wherever they appear in
provenance. Generation commit isn't here either: ``automation_hashes`` and
``generation_base`` already own it, and a manual export may not have one.

Indirect buffers (grouped GEMM and kin) keep the pointer table in its
original argument slot and declare what it points at separately. No record
ever carries an address: replay allocates ``launch.buffers`` first and
only then builds each table from the fresh allocations. The exact shapes
are::

    {"name": "group_a_ptrs", "kind": "pointer_table", "dtype": "int64",
     "shape": [2], "stride": [1], "role": "in", "role_source": "declared",
     "alignment_bytes": 16,
     "entries": [{"buffer": "a0", "offset_bytes": 0}, None]}

    "launch": {"buffers": [
      {"id": "a0", "dtype": "float16", "shape": [256, 256],
       "stride": [256, 1], "role": "in", "role_source": "declared",
       "alignment_bytes": 16}]}

A table is one-dimensional, unit-stride int64, read-only, and never has
``values``; an entry is null or exactly ``buffer`` plus ``offset_bytes``.
Buffers have unique ids that don't collide with argument names, a known
dtype, positive shape, non-negative element strides, a declared
``in``/``out``/``inout`` role, and power-of-two ``alignment_bytes`` at
least the element size. ``values`` is their only optional key, in logical
row-major order, and integer inputs (or inouts) wide enough to be indices
require it. A buffer carrying ``values`` must map each logical element to
its own storage element: a zero or otherwise overlapping stride has no
honest copy through replay's view. Every buffer is referenced by some
table, every entry resolves, and an offset stays inside computed storage
while preserving the buffer's declared alignment, because the entry is
the base the kernel
was promised. There are deliberately no buffers without tables, and a
version 2 plain tensor named ``*_ptrs``/``*_pointers`` is rejected as a
backstop even though the suffix isn't the schema.

Legacy raw pointer contents get the same ratchet as legacy provenance,
for a different reason: four checked-in grouped cases (two gfx950, two
sm100) carry exporting-process addresses, and failing every ordinary
whole-tree run would block partial regeneration of unrelated scopes
without making those cases any safer. Plain validation therefore lists
them under ``legacy_unsafe`` with a warning, ``--require-current-schema``
fails them naming the raw values, and replay and metadata refuse them
unconditionally -- replay never dereferences, or even allocates from, a
recorded address. Scrubbing or re-exporting that corpus is separate work.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import TypeGuard

CURRENT_SCHEMA_VERSION = 2

POINTER_TABLE_SUFFIXES = ("_ptrs", "_pointers")
DTYPE_BYTES = {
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
    "int16": 2,
    "uint16": 2,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
}
_BUFFER_KEYS = frozenset(
    {"id", "dtype", "shape", "stride", "role", "role_source", "alignment_bytes"}
)
_TABLE_KEYS = frozenset(
    {
        "name",
        "kind",
        "dtype",
        "shape",
        "stride",
        "role",
        "role_source",
        "alignment_bytes",
        "entries",
    }
)
# Wide integers are indices, offsets or counts; byte-like data can keep
# replay's random-byte policy.
_INDEX_DTYPES = frozenset({"int16", "uint16", "int32", "uint32", "int64", "uint64"})

PROVENANCE_KEYS = frozenset(
    {
        "part",
        "partition",
        "shared_bytes_per_block",
        "reported_arch_id",
        "triton_version",
    }
)

# Retired provenance fields (Dec 2026): device-count and driver-identity
# annotations with no codegen content, plus the arch-implied backend the
# validator recomputes from the arch instead of reading, plus the case
# arch itself (the record-level arch carries filing and validation, and
# the trainer checks it against the capture config there). Writers no
# longer emit them, but scopes that have not regenerated yet may still
# carry them, so each is neither required nor an error here -- just
# ignored, like `detail`.
# `kind` joined the tolerated set with the kind-decoupling refactor:
# writers still emit it, but nothing dispatches on it anymore -- the
# validator reads `reported_arch_id` nullability and the exporters take
# an explicit compile-only flag -- so a record carrying it (even a stale
# or contradictory value) validates exactly as the same record without
# it. Writer deletion is a follow-up; this set is what lets it land.
# `warp_size` joined the tolerated set with the warp/channel drop: the
# width is implied by the arch (replay recomputes it via warp_size_for_arch
# and its mirrors), so the validator no longer reads the stored copy --
# an old record carrying it, even a wrong width, validates exactly as
# the same record without it.
_RETIRED_PROVENANCE_KEYS = frozenset(
    {
        "detail",
        "arch",
        "backend",
        "kind",
        "warp_size",
        "compute_units",
        "compute_unit_kind",
        "reported_name",
        "numbers_source",
        "identity_source",
        "launched",
        "timed",
    }
)

# Retired record.compile fields (Jan 2027): the compiler-echo group the
# capture used to copy off the live CompiledKernel (kernel name, target,
# launch geometry, backend identity, exported-stage list). Nothing reads
# the stored copy -- replay rebuilds launch geometry from launch.block
# (falling back to the LLIR), launch_hip rebuilds the faithful hsaco from
# compile.codegen_options, and only the compile.target_arch cross-check
# below reads the compile subdict -- so each retired key is neither
# required nor forbidden here, just ignored. The code diff lands first so
# corpora that still carry these keys keep validating (same landing order
# as the provenance-retirement drops).
_RETIRED_COMPILE_KEYS = frozenset(
    {
        "name",
        "target",
        "num_warps",
        "num_ctas",
        "num_stages",
        "ctas_per_cga",
        "backend",
        "stages_present",
    }
)

_ARCH_RE = re.compile(r"^(gfx\d+|sm\d+)$")
_CAPABILITY_RE = re.compile(r"^(\d+)\.(\d+)$")
_AMD_TRIPLE_RE = re.compile(r'target triple = "amdgpu(\d+)\.(\d+)-amd-amdhsa"')

# What an attestation says and a published case must not. These match shapes,
# not particular hardware: a PCI id or a firmware string is out of place in a
# benchmark case whatever part it names, because reproducing the compilation
# needs the architecture and the numeric target and nothing about which
# machine supplied them. Reported arch ids and Triton versions aren't
# scanned, since neither is free text and both have their own checks.
_IDENTITY_PATTERNS = (
    (
        "a PCI identity",
        re.compile(r"(?i)\bPCI\b|\bsubsystem\b|\b[0-9a-f]{4}:[0-9a-f]{4}\b"),
    ),
    (
        "a firmware version",
        re.compile(r"(?i)\bVBIOS\b|\b\d{3}-[A-Za-z]\d{4,}(?:-[\w]+)?\b"),
    ),
    ("a partition codename", re.compile(r"(?i)\b(?:SPX|DPX|TPX|CPX|NPS\d+)\b")),
    (
        "a chiplet count",
        re.compile(r"(?i)\b\d+\s*XCCs?\b|\bXCCs?\s*(?:count|=|:)"),
    ),
    (
        "a host name",
        re.compile(r"(?i)\b[a-z0-9-]+\.[a-z0-9-]+\.[a-z]{2,}\b|\bdevgpu\d+\b"),
    ),
    (
        "a serial or board identity",
        re.compile(
            r"(?i)\bserial(?:_number)?\b|\bfru_id\b|\bproduct_number\b"
            r"|\bboard_info\b"
        ),
    ),
)
_IDENTITY_FIELDS = ("part", "partition")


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
        return []  # The device branch already reports a missing reported id.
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
    if provenance.get("reported_arch_id") is not None:
        problems.append(
            "compile_only provenance.reported_arch_id must be null; "
            "no device reported it"
        )
    return problems


def _device_problems(provenance: Mapping) -> list[str]:
    problems = []
    if not _nonempty(provenance.get("reported_arch_id")):
        problems.append("device provenance.reported_arch_id must be a non-empty string")
    return problems


# There is deliberately no kind dispatch left: `kind` is tolerated but
# never read (see _RETIRED_PROVENANCE_KEYS). The branch a record takes is
# decided by `reported_arch_id` nullability alone -- null takes the
# compile-only checks, anything else takes the device checks including
# the arch-agreement honesty check -- so a record whose stored kind
# contradicts its reported id validates exactly as the same record
# without the kind key.


def _arch_problems(provenance: Mapping, arch: str) -> list[str]:
    # The backend is implied by the arch (hip for gfx*, cuda for sm*), so
    # it is recomputed here, never read from the stored provenance: a
    # retired `backend` key on an old record is ignored outright. The
    # warp width is implied the same way (replay recomputes it from the
    # arch via warp_size_for_arch): a retired `warp_size` key on an old
    # record is likewise ignored outright, not checked against a table.
    if backend_for_arch(arch) is None:
        return [f"unknown arch {arch!r}"]
    return []


def _identity_problems(provenance: Mapping) -> list[str]:
    """Identity-shaped strings in a case's provenance, whatever built it."""
    problems = []
    for field in _IDENTITY_FIELDS:
        value = provenance.get(field)
        if not isinstance(value, str):
            continue
        for what, pattern in _IDENTITY_PATTERNS:
            if pattern.search(value):
                problems.append(
                    f"provenance.{field} carries {what}; a published case "
                    "records the architecture and the numeric target, and "
                    "the attestation behind them stays with the caller"
                )
    return problems


def provenance_problems(provenance: object, arch: str) -> list[str]:
    """Every way ``provenance`` fails the version 2 contract for ``arch``."""
    if not isinstance(provenance, dict):
        return ["schema version 2 requires a provenance object"]
    problems = []
    # Retired fields (see _RETIRED_PROVENANCE_KEYS) are neither required
    # nor an error here -- just ignored -- so scopes that have not
    # regenerated yet still validate.
    if set(provenance) - _RETIRED_PROVENANCE_KEYS != PROVENANCE_KEYS:
        missing = sorted(PROVENANCE_KEYS - set(provenance))
        extra = sorted(set(provenance) - PROVENANCE_KEYS - _RETIRED_PROVENANCE_KEYS)
        if missing:
            problems.append(f"provenance is missing {missing}")
        if extra:
            problems.append(f"provenance carries unknown keys {extra}")
    for field in ("part", "partition", "triton_version"):
        if not _nonempty(provenance.get(field)):
            problems.append(f"provenance.{field} must be a non-empty string")
    # A retired `arch` key on an old record is ignored outright, like
    # `backend`: the record-level arch carries the filing check and the
    # trainer's config check, never the stored provenance copy.
    if (
        not _is_int(provenance.get("shared_bytes_per_block"))
        or provenance["shared_bytes_per_block"] <= 0
    ):
        problems.append("provenance.shared_bytes_per_block must be a positive int")

    problems.extend(_identity_problems(provenance))
    problems.extend(_arch_problems(provenance, arch))
    if provenance.get("reported_arch_id") is None:
        problems.extend(_compile_only_problems(provenance))
    else:
        problems.extend(_device_problems(provenance))
        problems.extend(_reported_arch_problems(provenance, arch))
    return problems


def is_pointer_table_name(name: object) -> bool:
    return isinstance(name, str) and name.lower().endswith(POINTER_TABLE_SUFFIXES)


def raw_pointer_problems(launch: object) -> list[str]:
    """Recorded addresses in a launch, whatever its schema version.

    Plain validation only lists these on a legacy case (see the module
    docstring); replay calls the full checker and refuses them always.
    """
    if not isinstance(launch, dict):
        return []
    args = launch.get("args")
    if not isinstance(args, list):
        return []
    problems = []
    for rec in args:
        if not isinstance(rec, dict) or "values" not in rec:
            continue
        if rec.get("kind") == "pointer_table" or (
            rec.get("kind") == "tensor" and is_pointer_table_name(rec.get("name"))
        ):
            problems.append(
                f"unsafe: {rec.get('name')} carries raw pointer values from "
                "the exporting process; re-export it with declared buffers "
                "so replay can rebuild the table from fresh allocations"
            )
    return problems


def storage_extent_elements(shape, stride) -> int:
    """Elements spanned by a positive shape and its non-negative strides."""
    return 1 + sum((int(dim) - 1) * int(step) for dim, step in zip(shape, stride))


def _alignment_problems(label: str, alignment: object, element_bytes: int) -> list[str]:
    if not _is_int(alignment) or alignment <= 0 or alignment & (alignment - 1):
        return [f"{label}.alignment_bytes must be a positive power of two"]
    if alignment < element_bytes:
        return [
            f"{label}.alignment_bytes {alignment} is under its "
            f"{element_bytes}-byte element size"
        ]
    return []


def _values_problems(label: str, rec: Mapping, numel: int) -> list[str]:
    dtype, role = rec.get("dtype"), rec.get("role")
    if "values" not in rec:
        if dtype in _INDEX_DTYPES and role in ("in", "inout"):
            return [
                f"{label} is a {dtype} {role} buffer without values; replay "
                "won't invent indices"
            ]
        return []
    values = rec["values"]
    if role == "out":
        return [f"{label} is an output and must not carry values"]
    if not isinstance(values, list) or len(values) != numel:
        return [f"{label}.values must hold {numel} logical elements"]
    problems = []
    for value in values:
        if dtype == "bool":
            valid = isinstance(value, bool)
        elif dtype in _INDEX_DTYPES or dtype in ("int8", "uint8"):
            valid = _is_int(value)
        else:
            valid = (_is_int(value) or isinstance(value, float)) and math.isfinite(
                float(value)
            )
        if not valid:
            problems.append(f"{label}.values must be finite {dtype} numbers")
            break
    return problems


def _overlapping_values_problems(label: str, shape, stride, values) -> list[str]:
    """Reject strides that alias logical elements once values must land.

    Checking the offsets themselves is exact, so a strided layout whose
    dimension ranges interleave without colliding still passes. It also
    stays bounded by the record, because replayable ``values`` hold one
    entry per logical element. Buffers without a well-sized values list
    aren't checked here; the values check already reports what's wrong,
    and a view nobody copies into may legitimately broadcast.
    """
    if not isinstance(values, list) or len(values) != math.prod(shape):
        return []
    offsets = {0}
    for dim, step in zip(shape, stride):
        expanded: set[int] = set()
        for offset in offsets:
            for index in range(dim):
                element = offset + index * step
                if element in expanded:
                    return [
                        f"{label}.stride {stride} maps two logical elements of "
                        f"shape {shape} onto one storage element, so its values "
                        "can't be replayed"
                    ]
                expanded.add(element)
        offsets = expanded
    return []


def _key_problems(label, rec, required, optional=frozenset()):
    problems = []
    if missing := sorted(required - set(rec)):
        problems.append(f"{label} is missing {missing}")
    if extra := sorted(set(rec) - required - optional):
        problems.append(f"{label} carries unknown keys {extra}")
    return problems


def _shape_stride_problems(label, shape, stride):
    shape_ok = (
        isinstance(shape, list)
        and bool(shape)
        and all(_is_int(dim) and dim > 0 for dim in shape)
    )
    problems = []
    if not shape_ok:
        problems.append(f"{label}.shape must be a non-empty list of positive ints")
    stride_ok = (
        isinstance(stride, list)
        and shape_ok
        and len(stride) == len(shape)
        and all(_is_int(step) and step >= 0 for step in stride)
    )
    if not stride_ok:
        problems.append(
            f"{label}.stride must be non-negative element strides, one per dim"
        )
    return shape_ok, stride_ok, problems


def _buffer_problems(rec: object, arg_names: set) -> tuple[str | None, list[str]]:
    if not isinstance(rec, dict):
        return None, ["launch.buffers entries must be objects"]
    buffer_id = rec.get("id")
    label = f"buffer {buffer_id!r}"
    problems = []
    if not _nonempty(buffer_id):
        return None, ["every launch buffer needs a non-empty id"]
    buffer_id = str(buffer_id)
    if buffer_id in arg_names:
        problems.append(f"{label} collides with a kernel argument name")
    problems.extend(_key_problems(label, rec, _BUFFER_KEYS, {"values"}))
    dtype = rec.get("dtype")
    element_bytes = DTYPE_BYTES.get(dtype) if isinstance(dtype, str) else None
    if element_bytes is None:
        problems.append(f"{label}.dtype {dtype!r} isn't a known dtype")
    shape = rec.get("shape")
    shape_ok, stride_ok, found = _shape_stride_problems(label, shape, rec.get("stride"))
    problems.extend(found)
    if rec.get("role") not in ("in", "out", "inout"):
        problems.append(f"{label}.role must be 'in', 'out' or 'inout'")
    if rec.get("role_source") != "declared":
        problems.append(
            f"{label}.role_source must be 'declared'; matrices behind a "
            "pointer table were never hashed around a launch"
        )
    if element_bytes is not None:
        problems.extend(
            _alignment_problems(label, rec.get("alignment_bytes"), element_bytes)
        )
        if shape_ok:
            numel = math.prod(shape or [])
            problems.extend(_values_problems(label, rec, numel))
            if stride_ok and "values" in rec:
                problems.extend(
                    _overlapping_values_problems(
                        label, shape, rec["stride"], rec["values"]
                    )
                )
    return buffer_id, problems


def _entry_problems(label: str, entry: object, buffers: dict, referenced: set):
    if entry is None:
        return []
    if not isinstance(entry, dict) or set(entry) != {"buffer", "offset_bytes"}:
        return [f"{label} entries must be null or exactly buffer + offset_bytes"]
    buffer_id, offset = entry.get("buffer"), entry.get("offset_bytes")
    if not isinstance(buffer_id, str) or buffer_id not in buffers:
        return [f"{label} points at unknown buffer {buffer_id!r}"]
    referenced.add(buffer_id)
    if not _is_int(offset) or offset < 0:
        return [f"{label} offset_bytes must be a non-negative int"]
    rec = buffers[buffer_id]
    dtype = rec.get("dtype")
    element_bytes = DTYPE_BYTES.get(dtype) if isinstance(dtype, str) else None
    shape, stride, alignment = (
        rec.get("shape"),
        rec.get("stride"),
        rec.get("alignment_bytes"),
    )
    if (
        element_bytes is None
        or not isinstance(shape, list)
        or not isinstance(stride, list)
        or len(shape) != len(stride)
        or not all(_is_int(v) for v in [*shape, *stride])
        or not _is_int(alignment)
        or alignment <= 0
    ):
        return []  # The buffer check already said what's wrong with it.
    storage = storage_extent_elements(shape, stride) * element_bytes
    problems = []
    if offset >= storage:
        problems.append(
            f"{label} offset {offset} is outside buffer {buffer_id!r}'s "
            f"{storage} bytes of storage"
        )
    if offset % alignment:
        problems.append(
            f"{label} offset {offset} breaks buffer {buffer_id!r}'s declared "
            f"{alignment}-byte alignment"
        )
    return problems


def _table_problems(rec: Mapping, buffers: dict, referenced: set) -> list[str]:
    label = f"pointer table {rec.get('name')!r}"
    problems = []
    problems.extend(_key_problems(label, rec, _TABLE_KEYS))
    if rec.get("dtype") != "int64":
        problems.append(f"{label}.dtype must be 'int64'")
    shape = rec.get("shape")
    if not (
        isinstance(shape, list)
        and len(shape) == 1
        and _is_int(shape[0])
        and shape[0] > 0
    ):
        problems.append(f"{label}.shape must be one positive dimension")
        shape = None
    if rec.get("stride") != [1]:
        problems.append(f"{label}.stride must be [1]")
    if rec.get("role") != "in" or rec.get("role_source") != "declared":
        problems.append(f"{label} must declare role 'in'; the kernel reads addresses")
    problems.extend(_alignment_problems(label, rec.get("alignment_bytes"), 8))
    entries = rec.get("entries")
    if not isinstance(entries, list):
        return problems + [f"{label}.entries must be a list"]
    if shape is not None and len(entries) != shape[0]:
        problems.append(f"{label} has {len(entries)} entries for shape {shape}")
    for entry in entries:
        problems.extend(_entry_problems(label, entry, buffers, referenced))
    return problems


def launch_buffer_problems(launch: object) -> list[str]:
    """Every way a launch's indirect-buffer graph fails the contract.

    Shared by version 2 validation, capture's attach helper, replay and
    metadata. A plain ``*_ptrs`` tensor is a problem here even without
    contents, because nothing declared what it points at; callers dealing
    with a legacy tree decide separately whether that fails the tree.
    """
    if launch is None:
        return []
    if not isinstance(launch, dict):
        return ["launch must be an object or null"]
    args = launch.get("args", [])
    buffers = launch.get("buffers", [])
    if not isinstance(args, list) or not all(isinstance(a, dict) for a in args):
        return ["launch.args must be a list of objects"]
    if not isinstance(buffers, list):
        return ["launch.buffers must be a list"]
    problems = raw_pointer_problems(launch)
    arg_names = [a["name"] for a in args if isinstance(a.get("name"), str)]
    problems.extend(
        f"unsupported: {rec.get('name')} is an undeclared pointer "
        "table; nothing says what its addresses point at"
        for rec in args
        if rec.get("kind") == "tensor"
        and is_pointer_table_name(rec.get("name"))
        and "values" not in rec
    )
    by_id: dict = {}
    for rec in buffers:
        buffer_id, found = _buffer_problems(rec, set(arg_names))
        problems.extend(found)
        if buffer_id is not None:
            if buffer_id in by_id:
                problems.append(f"duplicate buffer id {buffer_id!r}")
            else:
                by_id[buffer_id] = rec
    referenced: set = set()
    tables = [a for a in args if a.get("kind") == "pointer_table"]
    names = [a.get("name") for a in tables]
    if len(names) != len(set(map(str, names))):
        problems.append("duplicate pointer table argument")
    for rec in tables:
        problems.extend(_table_problems(rec, by_id, referenced))
    if buffers and not tables:
        problems.append("launch.buffers without a pointer table points at nothing")
    for orphan in sorted(set(by_id) - referenced):
        problems.append(f"buffer {orphan!r} isn't referenced by any pointer table")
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
                "scope or drop --require-current-schema",
                *raw_pointer_problems(record.get("launch")),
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
    # Retired compile-group keys (see _RETIRED_COMPILE_KEYS) ride along
    # opaquely here: only the target_arch cross-check reads the subdict.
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
    problems.extend(launch_buffer_problems(record.get("launch")))
    if llir is not None:
        problems.extend(_llir_arch_problems(llir, arch))
    return problems


def _checked(provenance: dict, arch: str) -> dict:
    problems = provenance_problems(provenance, arch)
    if problems:
        raise ValueError("; ".join(problems))
    return provenance


def compile_only_provenance(profile_record: Mapping, *, triton_version: str) -> dict:
    """Version 2 provenance from ``DeviceProfile.public_record()``.

    The profile stays the only source of numbers, while its identity never
    arrives here: a record still carrying a part, partition or provenance
    string is the internal attestation, and this builder refuses it instead
    of picking fields out of it. The labels a case does carry are fixed
    wording derived from the architecture -- the arch itself as the part,
    and ``logical device`` because that's what the numeric target describes
    -- so no caller-supplied text reaches a compile-only case at all.
    """
    internal = sorted({"part", "partition", "provenance"} & set(profile_record))
    if internal:
        raise ValueError(
            f"a case can't be built from a profile attestation carrying "
            f"{internal}; pass DeviceProfile.public_record(), which holds "
            "only the architecture and the numeric target"
        )
    missing = sorted(
        {
            "kind",
            "arch",
            "num_cus",
            "lds_bytes",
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
            "part": arch,
            "partition": "logical device",
            "shared_bytes_per_block": profile_record["lds_bytes"],
            "reported_arch_id": None,
            "triton_version": triton_version,
        },
        arch,
    )

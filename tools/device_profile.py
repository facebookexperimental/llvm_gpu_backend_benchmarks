# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""A caller-supplied device profile for compile-only benchmark exports.

Standard library only, so the CPU planner can validate a profile without
importing torch or Triton and the exporters can share exactly the same
parser. There is deliberately no registry of parts and no default for any
field in the JSON form. Nothing attested in this tree names an MI450 part,
its partition, its CU count or its LDS capacity, so compile-only work can
only proceed when the caller supplies those numbers and says where they
came from.

The JSON form has exactly these keys::

    {
      "arch": "gfx1250",
      "backend": "hip",
      "warp_size": 32,
      "num_cus": <positive int>,
      "lds_bytes": <positive int>,
      "provenance": "<where the numbers came from>",
      "part": "<declared part>",
      "partition": "<declared partition, or full>"
    }
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

_PROFILE_KEYS = frozenset(
    {
        "arch",
        "backend",
        "warp_size",
        "num_cus",
        "lds_bytes",
        "provenance",
        "part",
        "partition",
    }
)
_STRING_FIELDS = ("arch", "backend", "provenance", "part", "partition")
_INT_FIELDS = ("warp_size", "num_cus", "lds_bytes")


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


def load_device_profile(path: str, *, arch: str | None = None) -> DeviceProfile:
    """Load and strictly validate one profile JSON file.

    Every field must be present, including ``backend``: the Python
    constructor's convenience default must not turn an incomplete file into
    a claim about a machine. Unknown keys fail too, because a misspelled
    topology field that was silently ignored would be worse than no
    profile at all. ``arch``, when given, is the arch the caller is about
    to export or plan.
    """
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(
            f"cannot read compile-only profile {path!r}: {error}"
        ) from error
    if not isinstance(raw, dict):
        raise ValueError(f"compile-only profile {path!r} must be a JSON object")
    if set(raw) != _PROFILE_KEYS:
        missing = sorted(_PROFILE_KEYS - set(raw))
        extra = sorted(set(raw) - _PROFILE_KEYS)
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unknown {extra}")
        raise ValueError(
            f"compile-only profile {path!r} has the wrong keys ({'; '.join(details)}); "
            "every field is required and none has a default"
        )
    for field in _STRING_FIELDS:
        if not isinstance(raw[field], str) or not raw[field].strip():
            raise ValueError(
                f"compile-only profile {path!r}: {field} must be a non-empty string"
            )
    for field in _INT_FIELDS:
        if not isinstance(raw[field], int) or isinstance(raw[field], bool):
            raise ValueError(f"compile-only profile {path!r}: {field} must be an int")
    profile = DeviceProfile(**raw)
    if arch is not None and profile.arch != arch:
        raise ValueError(
            f"compile-only profile {path!r} describes {profile.arch!r}, "
            f"not the requested {arch!r}"
        )
    return profile

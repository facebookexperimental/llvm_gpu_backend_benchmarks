# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""The compile-only profile file: caller-supplied, with no defaults."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from triton.benchmarks.tools.device_profile import load_device_profile

# Test inputs, not a claim about a real part or partition.
PROFILE = {
    "arch": "gfx1250",
    "backend": "hip",
    "warp_size": 32,
    "num_cus": 96,
    "lds_bytes": 320 * 1024,
    "provenance": "device_profile_test input",
    "part": "test part (not a real part)",
    "partition": "test partition (not a real partition)",
}


class DeviceProfileTest(unittest.TestCase):
    def _load(self, value, arch=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(value if isinstance(value, str) else json.dumps(value))
            return load_device_profile(str(path), arch=arch)

    def test_complete_profile_loads(self) -> None:
        profile = self._load(PROFILE, arch="gfx1250")
        self.assertEqual(profile.num_cus, PROFILE["num_cus"])
        self.assertEqual(profile.part, PROFILE["part"])
        self.assertEqual(profile.record()["kind"], "compile_only")
        self.assertEqual(
            (profile.record()["launched"], profile.record()["timed"]), (False, False)
        )
        # The hash covers the file as written, so it changes with any edit
        # to the attestation, including one that only rewords it.
        self.assertEqual(
            profile.sha256, hashlib.sha256(json.dumps(PROFILE).encode()).hexdigest()
        )
        public = profile.public_record()
        self.assertNotIn("part", public)
        self.assertNotIn("partition", public)
        self.assertNotIn("provenance", public)
        self.assertEqual(public["num_cus"], PROFILE["num_cus"])

    def test_no_field_has_a_default(self) -> None:
        for field in PROFILE:
            with (
                self.subTest(missing=field),
                self.assertRaisesRegex(ValueError, "none has a default"),
            ):
                self._load({k: v for k, v in PROFILE.items() if k != field})

    def test_unknown_and_mistyped_fields_fail(self) -> None:
        cases = (
            {**PROFILE, "num_xcds": 8},
            {**PROFILE, "num_cus": True},
            {**PROFILE, "num_cus": "96"},
            {**PROFILE, "lds_bytes": 0},
            {**PROFILE, "part": "  "},
            {**PROFILE, "provenance": 3},
            [],
            "not json",
        )
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self._load(value)

    def test_arch_mismatch_and_missing_file_fail_by_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "not the requested 'gfx950'"):
            self._load(PROFILE, arch="gfx950")
        with self.assertRaisesRegex(ValueError, "cannot read compile-only profile"):
            load_device_profile("/nonexistent/profile.json")

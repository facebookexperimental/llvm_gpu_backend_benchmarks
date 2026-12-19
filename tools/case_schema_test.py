# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tests for the schema version 2 case contract in case_schema.py."""

import copy
import unittest

try:
    from triton.benchmarks.tools.case_schema import (
        case_schema_problems,
        compile_only_provenance,
        is_legacy_case,
        normalized_target_arch,
        provenance_problems,
    )
except ImportError:
    # Plain python3 (no buck packaging): the module lives next to this test.
    # pyrefly: ignore [missing-import]
    from case_schema import (
        case_schema_problems,
        compile_only_provenance,
        is_legacy_case,
        normalized_target_arch,
        provenance_problems,
    )

# Test identity throughout: these numbers and names are inputs, not claims
# about a real part.
DEVICE = {
    "kind": "device",
    "backend": "hip",
    "arch": "gfx942",
    "part": "test part (not a real part)",
    "partition": "test partition (not a real partition)",
    "compute_units": 100,
    "compute_unit_kind": "CU",
    "warp_size": 64,
    "shared_bytes_per_block": 65536,
    "reported_name": "AMD Radeon Graphics",
    "reported_arch_id": "gfx942:sramecc+:xnack-",
    "numbers_source": "triton_driver",
    "identity_source": "declared",
    "detail": "case_schema_test input",
    "triton_version": "3.10.0",
    "launched": None,
    "timed": None,
}


def _case(**overrides) -> dict:
    record = {
        "schema_version": 2,
        "arch": "gfx942",
        "target_arch": "gfx942",
        "provenance": copy.deepcopy(DEVICE),
        "launch": {"block": {"shared": 4096}},
    }
    record.update(overrides)
    return record


class CaseSchemaTest(unittest.TestCase):
    def test_device_case_passes(self) -> None:
        self.assertEqual(case_schema_problems(_case()), [])

    def test_nvidia_int_target_and_capability(self) -> None:
        provenance = {
            **DEVICE,
            "backend": "cuda",
            "arch": "sm90",
            "compute_unit_kind": "SM",
            "warp_size": 32,
            "reported_name": "test GPU",
            "reported_arch_id": "9.0",
        }
        case = _case(arch="sm90", target_arch=90, provenance=provenance)
        self.assertEqual(case_schema_problems(case), [])
        self.assertEqual(normalized_target_arch(True), None)

    def test_legacy_is_listed_not_failed_until_required(self) -> None:
        for record in ({"arch": "gfx942"}, {"arch": "gfx942", "schema_version": 1}):
            with self.subTest(record=record):
                self.assertTrue(is_legacy_case(record))
                self.assertEqual(case_schema_problems(record), [])
                self.assertTrue(case_schema_problems(record, require_current=True))

    def test_unknown_version_always_fails(self) -> None:
        for version in (3, "2", True, None, 0):
            with self.subTest(version=version):
                problems = case_schema_problems(_case(schema_version=version))
                self.assertTrue(any("unknown schema_version" in p for p in problems))

    def test_v2_requires_agreeing_target_arch(self) -> None:
        for target in (None, "", "gfx950", True):
            with self.subTest(target=target):
                self.assertTrue(case_schema_problems(_case(target_arch=target)))
        case = _case()
        del case["target_arch"]
        self.assertTrue(any("non-null" in p for p in case_schema_problems(case)))
        self.assertTrue(case_schema_problems(_case(compile={"target_arch": "gfx950"})))
        self.assertTrue(case_schema_problems(_case(), expected_arch="gfx950"))

    def test_llir_triple_must_not_contradict_the_arch(self) -> None:
        good = 'target triple = "amdgpu9.42-amd-amdhsa"\n'
        generic = 'target triple = "amdgcn-amd-amdhsa"\n'
        bad = 'target triple = "amdgpu9.50-amd-amdhsa"\n'
        self.assertEqual(case_schema_problems(_case(), llir=good), [])
        self.assertEqual(case_schema_problems(_case(), llir=generic), [])
        self.assertTrue(case_schema_problems(_case(), llir=bad))

    def test_provenance_shape_and_types(self) -> None:
        mutations = {
            "missing provenance": None,
            "bool compute units": {**DEVICE, "compute_units": True},
            "zero shared": {**DEVICE, "shared_bytes_per_block": 0},
            "blank part": {**DEVICE, "part": "  "},
            "null partition": {**DEVICE, "partition": None},
            "extra key": {**DEVICE, "hostname": "h"},
            "guessed identity": {**DEVICE, "identity_source": "driver"},
            "wrong backend": {**DEVICE, "backend": "cuda"},
            "wrong unit": {**DEVICE, "compute_unit_kind": "SM"},
            "wrong warp": {**DEVICE, "warp_size": 32},
            "wrong reported arch": {**DEVICE, "reported_arch_id": "gfx9420"},
            "profile numbers on a device": {
                **DEVICE,
                "numbers_source": "declared_profile",
            },
            "launched isn't a bool": {**DEVICE, "launched": "yes"},
        }
        missing = dict(DEVICE)
        del missing["detail"]
        mutations["missing key"] = missing
        for name, provenance in mutations.items():
            with self.subTest(name=name):
                self.assertTrue(provenance_problems(provenance, "gfx942"))
                self.assertTrue(case_schema_problems(_case(provenance=provenance)))

    def test_kernel_shared_must_fit_the_declared_capacity(self) -> None:
        self.assertEqual(
            case_schema_problems(_case(launch={"block": {"shared": 65536}})), []
        )
        self.assertEqual(case_schema_problems(_case(launch=None)), [])
        self.assertEqual(case_schema_problems(_case(launch={"block": {}})), [])
        for shared in (65537, -1, True, "4096"):
            with self.subTest(shared=shared):
                self.assertTrue(
                    case_schema_problems(_case(launch={"block": {"shared": shared}}))
                )

    def test_compile_only_builder_maps_a_profile_record(self) -> None:
        record = {
            "kind": "compile_only",
            "backend": "hip",
            "arch": "gfx1250",
            "part": "test part (not a real part)",
            "partition": "test partition (not a real partition)",
            "warp_size": 32,
            "num_cus": 96,
            "lds_bytes": 320 * 1024,
            "provenance": "case_schema_test profile",
            "launched": False,
            "timed": False,
        }
        provenance = compile_only_provenance(record, triton_version="3.10.0")
        self.assertEqual(provenance["compute_units"], 96)
        self.assertEqual(provenance["compute_unit_kind"], "CU")
        self.assertEqual(provenance["shared_bytes_per_block"], 320 * 1024)
        self.assertEqual(provenance["numbers_source"], "declared_profile")
        self.assertEqual(provenance["detail"], "case_schema_test profile")
        self.assertEqual(provenance["triton_version"], "3.10.0")
        case = _case(arch="gfx1250", target_arch="gfx1250", provenance=provenance)
        self.assertEqual(case_schema_problems(case), [])

        for name, broken in {
            "launched": {**provenance, "launched": True},
            "timed unknown": {**provenance, "timed": None},
            "reported name": {**provenance, "reported_name": "a device"},
            "driver numbers": {**provenance, "numbers_source": "triton_driver"},
        }.items():
            with self.subTest(name=name):
                self.assertTrue(provenance_problems(broken, "gfx1250"))
        with self.assertRaises(ValueError):
            compile_only_provenance({**record, "warp_size": 64}, triton_version="3")
        with self.assertRaises(ValueError):
            compile_only_provenance(
                {k: v for k, v in record.items() if k != "part"},
                triton_version="3",
            )

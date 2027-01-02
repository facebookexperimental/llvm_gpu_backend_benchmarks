# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tests for the schema version 2 case contract in case_schema.py."""

import copy
import unittest

try:
    from triton.benchmarks.tools.case_schema import (
        case_schema_problems,
        compile_only_provenance,
        is_legacy_case,
        launch_buffer_problems,
        normalized_target_arch,
        provenance_problems,
        raw_pointer_problems,
    )
except ImportError:
    # Plain python3 (no buck packaging): the module lives next to this test.
    # pyrefly: ignore [missing-import]
    from case_schema import (
        case_schema_problems,
        compile_only_provenance,
        is_legacy_case,
        launch_buffer_problems,
        normalized_target_arch,
        provenance_problems,
        raw_pointer_problems,
    )

# Test identity throughout: these numbers and names are inputs, not claims
# about a real part.
DEVICE = {
    "kind": "device",
    "part": "test part (not a real part)",
    "partition": "test partition (not a real partition)",
    "warp_size": 64,
    "shared_bytes_per_block": 65536,
    "reported_arch_id": "gfx942:sramecc+:xnack-",
    "triton_version": "3.10.0",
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


def _buffer(buffer_id="a0", **overrides) -> dict:
    rec = {
        "id": buffer_id,
        "dtype": "float16",
        "shape": [4, 8],
        "stride": [8, 1],
        "role": "in",
        "role_source": "declared",
        "alignment_bytes": 16,
    }
    rec.update(overrides)
    return rec


def _table(name="group_a_ptrs", entries=None, **overrides) -> dict:
    entries = (
        [{"buffer": "a0", "offset_bytes": 0}, None] if entries is None else entries
    )
    rec = {
        "name": name,
        "kind": "pointer_table",
        "dtype": "int64",
        "shape": [len(entries)],
        "stride": [1],
        "role": "in",
        "role_source": "declared",
        "alignment_bytes": 16,
        "entries": entries,
    }
    rec.update(overrides)
    return rec


def _indirect_launch() -> dict:
    return {
        "block": {"shared": 4096},
        "args": [
            _table(),
            _table("group_c_ptrs", [{"buffer": "c0", "offset_bytes": 0}]),
            {
                "name": "sizes",
                "kind": "tensor",
                "dtype": "int32",
                "shape": [3],
                "stride": [1],
                "role": "in",
                "values": [4, 8, 8],
            },
        ],
        "buffers": [_buffer(), _buffer("c0", role="out")],
    }


class CaseSchemaTest(unittest.TestCase):
    def test_device_case_passes(self) -> None:
        self.assertEqual(case_schema_problems(_case()), [])

    def test_nvidia_int_target_and_capability(self) -> None:
        provenance = {
            **DEVICE,
            "warp_size": 32,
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
            "zero shared": {**DEVICE, "shared_bytes_per_block": 0},
            "blank part": {**DEVICE, "part": "  "},
            "null partition": {**DEVICE, "partition": None},
            "extra key": {**DEVICE, "hostname": "h"},
            "wrong reported arch": {**DEVICE, "reported_arch_id": "gfx9420"},
        }
        missing = dict(DEVICE)
        del missing["partition"]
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
            "warp_size": 32,
            "num_cus": 96,
            "lds_bytes": 320 * 1024,
        }
        provenance = compile_only_provenance(record, triton_version="3.10.0")
        self.assertEqual(provenance["shared_bytes_per_block"], 320 * 1024)
        # The labels come from the architecture, in fixed wording. There's
        # no input they could have been copied from.
        self.assertEqual(provenance["part"], "gfx1250")
        self.assertEqual(provenance["partition"], "logical device")
        self.assertNotIn("detail", provenance)
        self.assertNotIn("arch", provenance)
        self.assertNotIn("backend", provenance)
        self.assertNotIn("warp_size", provenance)
        self.assertEqual(provenance["triton_version"], "3.10.0")
        case = _case(arch="gfx1250", target_arch="gfx1250", provenance=provenance)
        self.assertEqual(case_schema_problems(case), [])

        # Dispatch keys off reported_arch_id nullability, not kind: a
        # reported id that agrees with the arch validates as a device
        # record even though the stored kind says compile_only, while a
        # disagreeing one still fails the arch-agreement honesty check.
        self.assertEqual(
            provenance_problems(
                {**provenance, "reported_arch_id": "gfx1250:sramecc+:xnack-"},
                "gfx1250",
            ),
            [],
        )
        for name, broken in {
            "reported arch id": {
                **provenance,
                "reported_arch_id": "gfx942:sramecc+:xnack-",
            },
        }.items():
            with self.subTest(name=name):
                self.assertTrue(provenance_problems(broken, "gfx1250"))
        with self.assertRaises(ValueError):
            compile_only_provenance(
                {k: v for k, v in record.items() if k != "num_cus"},
                triton_version="3",
            )
        # The internal attestation isn't a case input, even a harmless one:
        # accepting it and picking fields out is how a precise hardware
        # identity would eventually ride along.
        for internal in ("part", "partition", "provenance"):
            with (
                self.subTest(internal=internal),
                self.assertRaisesRegex(ValueError, "public_record"),
            ):
                compile_only_provenance(
                    {**record, internal: "test input"}, triton_version="3"
                )

    def test_identity_shaped_strings_never_pass_as_provenance(self) -> None:
        # Synthetic shapes, not any real machine: the guard matches what an
        # attestation looks like, so it doesn't need to know a part to
        # refuse one. Live and compile-only records go through the same
        # check, and so does a case somebody edited by hand.
        identities = (
            "AMD gfx1250 (PCI 1234:abcd, subsystem 1234:abce)",
            "firmware 000-X1234567-000",
            "VBIOS 000-X1234567-000",
            "DPX/NPS2",
            "spread over 3 XCCs",
            "measured on node7.lab.example",
            "serial 12345",
        )
        for field in ("part", "partition"):
            for identity in identities:
                with self.subTest(field=field, identity=identity):
                    provenance = {**DEVICE, field: identity}
                    problems = provenance_problems(provenance, "gfx942")
                    self.assertTrue(
                        any("published case" in p for p in problems), problems
                    )
                    self.assertTrue(case_schema_problems(_case(provenance=provenance)))
        # A released marketing name and the fixed labels aren't identities.
        self.assertEqual(
            provenance_problems(
                {
                    **DEVICE,
                    "part": "AMD Instinct MI300X",
                    "partition": "full",
                },
                "gfx942",
            ),
            [],
        )

    def test_retired_detail_is_neither_required_nor_forbidden(self) -> None:
        # `detail` left the schema (Dec 2026); scopes that have not
        # regenerated yet may still carry it. It must not fail a case.
        self.assertEqual(provenance_problems(DEVICE, "gfx942"), [])
        self.assertEqual(
            provenance_problems({**DEVICE, "detail": "legacy"}, "gfx942"),
            [],
        )
        self.assertEqual(
            case_schema_problems(_case(provenance={**DEVICE, "detail": "x"})),
            [],
        )

    def test_retired_provenance_fields_are_neither_required_nor_forbidden(
        self,
    ) -> None:
        # The Dec 2026 clear-drop (compute counts, driver identity strings,
        # source labels, launch/timing flags): writers no longer emit them,
        # but scopes that have not regenerated yet may still carry any mix.
        # `backend` joined the retired set later (it is implied by the
        # arch, so the validator recomputes it instead of reading the
        # stored copy): an old record carrying it -- even a wrong one --
        # still validates. `arch` joined it later still (the record-level
        # arch carries filing and validation instead): an old record
        # carrying it -- even a wrong one -- still validates.
        # `warp_size` joined the retired set with the warp/channel drop
        # (replay recomputes the width from the arch, so the validator
        # ignores the stored copy): an old record carrying it -- even a
        # wrong width or a non-int -- still validates, and so does a
        # record without it.
        for backend in ("hip", "cuda"):
            with self.subTest(backend=backend):
                self.assertEqual(
                    provenance_problems({**DEVICE, "backend": backend}, "gfx942"),
                    [],
                )
        for warp in (32, 64, True, "64"):
            with self.subTest(warp=warp):
                self.assertEqual(
                    provenance_problems({**DEVICE, "warp_size": warp}, "gfx942"),
                    [],
                )
        nowarp = {k: v for k, v in DEVICE.items() if k != "warp_size"}
        self.assertEqual(provenance_problems(nowarp, "gfx942"), [])
        self.assertEqual(case_schema_problems(_case(provenance=nowarp)), [])
        for arch in ("gfx942", "sm90"):
            with self.subTest(arch=arch):
                self.assertEqual(
                    provenance_problems({**DEVICE, "arch": arch}, "gfx942"),
                    [],
                )
        legacy = {
            **DEVICE,
            "backend": "hip",
            "compute_units": 100,
            "compute_unit_kind": "CU",
            "reported_name": "AMD Radeon Graphics",
            "numbers_source": "triton_driver",
            "identity_source": "declared",
            "launched": None,
            "timed": None,
        }
        self.assertEqual(provenance_problems(legacy, "gfx942"), [])
        self.assertEqual(
            case_schema_problems(_case(provenance=legacy)),
            [],
        )

    def test_retired_compile_fields_are_neither_required_nor_forbidden(
        self,
    ) -> None:
        # The Jan 2027 compile-group drop (name, target, num_warps,
        # num_ctas, num_stages, ctas_per_cga, backend, stages_present):
        # writers no longer emit them, but scopes that have not
        # regenerated yet may still carry any mix -- even wrong values --
        # and validate exactly as the migrated record. Only the
        # compile.target_arch cross-check still reads the subdict.
        legacy_compile = {
            "name": "k",
            "target": "GPUTarget(backend='hip', arch='gfx942', warp_size=64)",
            "num_warps": 8,
            "num_ctas": 2,
            "num_stages": 0,
            "ctas_per_cga": [2, 1, 1],
            "backend": "str",
            "stages_present": ["llir", "ttgir"],
            "target_arch": "gfx942",
            "codegen_options": {},
        }
        self.assertEqual(case_schema_problems(_case(compile=legacy_compile)), [])
        self.assertEqual(
            case_schema_problems(
                _case(compile={"target_arch": "gfx942", "codegen_options": {}})
            ),
            [],
        )
        self.assertEqual(case_schema_problems(_case()), [])
        # The surviving cross-check still fires on a mistargeted compile.
        self.assertNotEqual(
            case_schema_problems(
                _case(compile={**legacy_compile, "target_arch": "gfx950"})
            ),
            [],
        )

    def test_dispatch_keys_off_reported_arch_id_nullability(self) -> None:
        device = {k: v for k, v in DEVICE.items() if k != "kind"}
        compile_only = {
            "part": "gfx1250",
            "partition": "logical device",
            "warp_size": 32,
            "shared_bytes_per_block": 320 * 1024,
            "reported_arch_id": None,
            "triton_version": "3.10.0",
        }
        # Null takes the compile-only checks; anything else takes the
        # device checks including arch agreement. The stored kind, when
        # present, changes nothing either way.
        passing = [
            (device, "gfx942"),
            ({**device, "kind": "device"}, "gfx942"),
            ({**device, "kind": "compile_only"}, "gfx942"),
            ({**device, "kind": "banana"}, "gfx942"),
            (compile_only, "gfx1250"),
            ({**compile_only, "kind": "compile_only"}, "gfx1250"),
            ({**compile_only, "reported_arch_id": "gfx1250"}, "gfx1250"),
            # A stored kind that contradicts the per-record signal is
            # ignored: null reported still takes the compile-only branch.
            ({"kind": "device", **compile_only}, "gfx1250"),
        ]
        for provenance, arch in passing:
            with self.subTest(provenance=provenance, arch=arch):
                self.assertEqual(provenance_problems(provenance, arch), [])
        failing = [
            # A blank id is neither a null claim nor a device claim.
            ({**device, "reported_arch_id": ""}, "gfx942"),
            ({**device, "reported_arch_id": "  "}, "gfx942"),
            ({**compile_only, "reported_arch_id": ""}, "gfx1250"),
            # Non-string ids fail the device non-empty-string requirement.
            ({**device, "reported_arch_id": True}, "gfx942"),
            ({**device, "reported_arch_id": 123}, "gfx942"),
            # A non-null id must agree with the arch: the live honesty
            # check, and the one kind can no longer excuse or erase.
            ({**device, "reported_arch_id": "gfx950"}, "gfx942"),
            (
                {**compile_only, "reported_arch_id": "gfx942"},
                "gfx1250",
            ),
        ]
        for provenance, arch in failing:
            with self.subTest(provenance=provenance, arch=arch):
                self.assertTrue(provenance_problems(provenance, arch))
                self.assertTrue(
                    case_schema_problems(
                        _case(
                            arch=arch,
                            target_arch=arch,
                            provenance=provenance,
                        )
                    )
                )

    def test_retired_kind_is_neither_required_nor_forbidden(self) -> None:
        # The kind-decoupling refactor (Dec 2026): writers still emit
        # kind, but nothing dispatches on it. Old records carrying it
        # validate, and kind-free records validate identically.
        with_kind = dict(DEVICE)
        without_kind = {k: v for k, v in DEVICE.items() if k != "kind"}
        self.assertEqual(provenance_problems(with_kind, "gfx942"), [])
        self.assertEqual(provenance_problems(without_kind, "gfx942"), [])
        self.assertEqual(case_schema_problems(_case()), [])
        self.assertEqual(case_schema_problems(_case(provenance=without_kind)), [])
        # A contradictory or unknown kind value is ignored outright, like
        # a retired `backend`: the per-record signal decides the branch.
        for kind in ("compile_only", "banana", None, ""):
            with self.subTest(kind=kind):
                self.assertEqual(
                    provenance_problems({**without_kind, "kind": kind}, "gfx942"),
                    [],
                )

    def test_declared_indirect_buffers_pass(self) -> None:
        launch = _indirect_launch()
        self.assertEqual(launch_buffer_problems(launch), [])
        self.assertEqual(case_schema_problems(_case(launch=launch)), [])
        # Kernel LDS still has to fit the provenance capacity beside them.
        launch["block"]["shared"] = 65537
        self.assertTrue(case_schema_problems(_case(launch=launch)))

    def test_buffer_graph_is_checked_whole(self) -> None:
        def broken(mutate):
            launch = _indirect_launch()
            mutate(launch)
            return launch

        cases = {
            "duplicate id": lambda x: x["buffers"].append(_buffer()),
            "orphan": lambda x: x["buffers"].append(_buffer("orphan")),
            "unknown buffer": lambda x: x["args"][0]["entries"].__setitem__(
                0, {"buffer": "nope", "offset_bytes": 0}
            ),
            "id collides with arg": lambda x: x["buffers"][0].update(id="sizes"),
            "buffers without tables": lambda x: x.update(args=x["args"][2:]),
            "entry count": lambda x: x["args"][0].update(shape=[3]),
            "offset outside storage": lambda x: x["args"][0]["entries"][0].update(
                offset_bytes=64
            ),
            "offset breaks alignment": lambda x: x["args"][0]["entries"][0].update(
                offset_bytes=2
            ),
            "entry extra key": lambda x: x["args"][0]["entries"][0].update(ptr=1),
            "table values": lambda x: x["args"][0].update(values=[1, 0]),
            "table dtype": lambda x: x["args"][0].update(dtype="int32"),
            "table stride": lambda x: x["args"][0].update(stride=[2]),
            "table shape": lambda x: x["args"][0].update(shape=[2, 1]),
            "table role": lambda x: x["args"][0].update(role="out"),
            "table alignment": lambda x: x["args"][0].update(alignment_bytes=24),
            "unknown role": lambda x: x["buffers"][0].update(role="unknown"),
            "observed role": lambda x: x["buffers"][0].update(role_source="hashed"),
            "alignment under element": lambda x: x["buffers"][0].update(
                dtype="float64", alignment_bytes=4
            ),
            "negative stride": lambda x: x["buffers"][0].update(stride=[8, -1]),
            "zero dim": lambda x: x["buffers"][0].update(shape=[0, 8]),
            "unknown dtype": lambda x: x["buffers"][0].update(dtype="weird"),
            "address key": lambda x: x["buffers"][0].update(data_ptr=4096),
            "integer buffer without values": lambda x: x["buffers"][0].update(
                dtype="int32"
            ),
            "values wrong length": lambda x: x["buffers"][0].update(
                dtype="int32", values=[1]
            ),
            "output values": lambda x: x["buffers"][1].update(values=[0.0] * 32),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                launch = broken(mutate)
                self.assertTrue(launch_buffer_problems(launch), name)
                self.assertTrue(case_schema_problems(_case(launch=launch)), name)

    def test_plain_pointer_tensor_and_legacy_raw_ratchet(self) -> None:
        for name in ("group_a_ptrs", "group_a_pointers"):
            plain = {
                "args": [
                    {
                        "name": name,
                        "kind": "tensor",
                        "dtype": "int64",
                        "shape": [2],
                        "stride": [1],
                        "role": "in",
                    }
                ]
            }
            with self.subTest(name=name):
                self.assertTrue(
                    any("undeclared" in p for p in launch_buffer_problems(plain))
                )
                self.assertTrue(case_schema_problems(_case(launch=plain)))
                self.assertEqual(raw_pointer_problems(plain), [])
                plain["args"][0]["values"] = [12345678, 12345776]
                # A legacy tree lists this rather than failing an unrelated
                # scope; the ratchet names the raw values, replay refuses it.
                legacy = {"arch": "gfx942", "launch": plain}
                self.assertEqual(case_schema_problems(legacy), [])
                strict = case_schema_problems(legacy, require_current=True)
                self.assertTrue(any("raw pointer values" in p for p in strict))
                self.assertTrue(
                    any("unsafe" in p for p in launch_buffer_problems(plain))
                )

    def test_aliased_and_strided_integer_buffers(self) -> None:
        launch = _indirect_launch()
        launch["args"][0]["entries"][1] = {"buffer": "a0", "offset_bytes": 16}
        launch["buffers"][0].update(
            dtype="int32",
            shape=[2, 3],
            stride=[1, 4],
            values=list(range(6)),
            role="inout",
        )
        self.assertEqual(launch_buffer_problems(launch), [])

    def test_values_need_strides_that_do_not_alias(self) -> None:
        def launch(shape, stride, values):
            result = _indirect_launch()
            result["buffers"][0].update(
                dtype="int32", shape=shape, stride=stride, values=values
            )
            return result

        # A zero stride makes torch's copy_ raise; a plain overlap is
        # worse, because copy_ accepts it and one value overwrites another.
        for shape, stride, numel in (
            ([3], [0], 3),
            ([2, 2], [1, 1], 4),
            ([2, 3], [2, 1], 6),
            ([2, 2, 2], [4, 1, 1], 8),
        ):
            with self.subTest(shape=shape, stride=stride):
                problems = launch_buffer_problems(
                    launch(shape, stride, list(range(numel)))
                )
                self.assertTrue(
                    any("one storage element" in p for p in problems), problems
                )
        # Interleaving ranges that never collide, a zero stride on a
        # singleton, and a broadcast nobody copies values into all pass.
        self.assertEqual(
            launch_buffer_problems(launch([3, 2], [2, 3], list(range(6)))), []
        )
        self.assertEqual(
            launch_buffer_problems(launch([1, 3], [0, 1], list(range(3)))), []
        )
        broadcast = _indirect_launch()
        broadcast["buffers"][0].update(shape=[3, 4], stride=[0, 1])
        self.assertEqual(launch_buffer_problems(broadcast), [])

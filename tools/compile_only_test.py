# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Compile-only capture tests: no GPU, no ROCm torch, no fake device."""

import dataclasses
import inspect
import unittest

from triton.benchmarks.tools.capture import compile_only_provenance, record_launch
from triton.benchmarks.tools.compile_only import (
    compile_jit,
    declared_roles,
    DeviceProfile,
)

# Every value here is a test input, not a claim about a real part: gfx1250
# parts and partitions report different CU counts, which is exactly why the
# profile makes the caller supply the part, partition and numbers with
# provenance.
PROFILE = DeviceProfile(
    arch="gfx1250",
    warp_size=32,
    num_cus=96,
    lds_bytes=320 * 1024,
    provenance="compile_only_test input",
    part="test part (not a real part)",
    partition="test partition (not a real partition)",
)


class CompileOnlyTest(unittest.TestCase):
    def test_profile_refuses_unattributed_numbers(self) -> None:
        parameters = inspect.signature(DeviceProfile).parameters
        blank = (
            ("provenance", lambda: dataclasses.replace(PROFILE, provenance="  ")),
            ("part", lambda: dataclasses.replace(PROFILE, part="  ")),
            ("partition", lambda: dataclasses.replace(PROFILE, partition="  ")),
        )
        for field, make_profile in blank:
            with self.subTest(field=field), self.assertRaises(ValueError):
                make_profile()
            with self.subTest(field=f"missing {field}"):
                self.assertIs(parameters[field].default, inspect.Parameter.empty)
        record = PROFILE.record()
        self.assertEqual(record["launched"], False)
        self.assertEqual(record["kind"], "compile_only")
        self.assertEqual(record["backend"], "hip")
        self.assertEqual(record["part"], PROFILE.part)
        self.assertEqual(record["partition"], PROFILE.partition)
        # The attestation above is refused as a case input; only the public
        # record, which has no free text, can become provenance.
        with self.assertRaisesRegex(ValueError, "public_record"):
            compile_only_provenance(record, triton_version="3.10.0")
        public = PROFILE.public_record()
        self.assertEqual(
            set(public),
            {
                "kind",
                "backend",
                "arch",
                "warp_size",
                "num_cus",
                "lds_bytes",
                "launched",
                "timed",
            },
        )
        provenance = compile_only_provenance(public, triton_version="3.10.0")
        self.assertEqual(provenance["part"], "gfx1250")
        for value in provenance.values():
            if isinstance(value, str):
                self.assertNotIn("test part", value)
                self.assertNotIn("compile_only_test", value)
        self.assertEqual(provenance["compute_units"], PROFILE.num_cus)
        self.assertEqual(provenance["shared_bytes_per_block"], PROFILE.lds_bytes)
        self.assertEqual(provenance["numbers_source"], "declared_profile")
        self.assertIsNone(provenance["reported_name"])
        self.assertEqual((provenance["launched"], provenance["timed"]), (False, False))

    def test_declared_roles_must_name_real_args(self) -> None:
        self.assertEqual(
            declared_roles({"o_ptr": "out"}, ["q_ptr", "o_ptr"]), {"o_ptr": "out"}
        )
        with self.assertRaises(ValueError):
            declared_roles({"out_ptr": "out"}, ["q_ptr", "o_ptr"])

    def test_gfx1250_attention_compiles_from_cpu_tensors(self) -> None:
        """The real tutorial kernel, at a shape targets.yaml asks for.

        Tile selection is the launcher's own pure heuristic, fed the profile's
        CU count instead of a device query. Everything else the exporter
        needs -- LLIR, LDS, warps, grid, argument records -- comes from the
        compiled kernel and the declared roles.
        """
        import torch
        from triton.tlx.ops.kernels.flash_attn.gfx1250 import (
            _select_tile_sizes,
            attn_fwd_tdm_pipelined_kernel,
        )

        batch, heads, seqlen, dim = 2, 4, 512, 128
        q, k, v = (
            torch.empty((batch, heads, seqlen, dim), dtype=torch.bfloat16)
            for _ in range(3)
        )
        o = torch.empty_like(q, dtype=torch.float32)
        block_m, block_n = _select_tile_sizes(
            batch, heads, seqlen, seqlen, dim, PROFILE.num_cus
        )
        args = (
            q,
            k,
            v,
            o,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *o.stride(),
            dim**-0.5,
            seqlen,
            seqlen,
            block_m,
            block_n,
            dim,
            True,
        )
        kwargs = {"num_warps": 4, "waves_per_eu": 1}
        compiled = compile_jit(attn_fwd_tdm_pipelined_kernel, PROFILE, *args, **kwargs)

        self.assertEqual(compiled.metadata.target.arch, "gfx1250")
        self.assertLessEqual(compiled.metadata.shared, PROFILE.lds_bytes)
        self.assertIn("amdgpu_kernel", compiled.asm["llir"])
        self.assertIn("gfx1250", compiled.asm["amdgcn"] + compiled.asm["llir"])

        grid = (batch, heads, seqlen // block_m)
        launch = record_launch(
            attn_fwd_tdm_pipelined_kernel,
            args,
            {**kwargs, "grid": grid},
            compiled,
            roles=declared_roles(
                {"q_ptr": "in", "k_ptr": "in", "v_ptr": "in", "o_ptr": "out"},
                attn_fwd_tdm_pipelined_kernel.arg_names,
            ),
        )
        self.assertEqual(launch["grid"], list(grid))
        self.assertEqual(launch["block"]["shared"], compiled.metadata.shared)
        roles = {
            a["name"]: (a.get("role"), a.get("role_source")) for a in launch["args"]
        }
        self.assertEqual(roles["o_ptr"], ("out", "declared"))
        self.assertEqual(roles["q_ptr"], ("in", "declared"))

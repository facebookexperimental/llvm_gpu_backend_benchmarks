# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Remote-GPU smoke test: replay the probe fixtures on a real MI350.

Runs on RE workers (``python_unittest_remote_gpu``, amd-gpu/MI350) or a
local MI350X host; skips anywhere without a GPU::

    buck2 test @fbcode//mode/opt-amd-gpu \
        fbcode//triton/benchmarks/tools:launch_re_test

Uses the prebuilt probe HSACO (no triton import on the worker; needs
torch + HIP only) and checks exactness against reproduced RNG inputs.
"""

import json
import os
import shutil
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

try:
    from triton.benchmarks.tools.launch_hip import _hip, launch_case
except ImportError:
    # Plain python3: sibling file in the same directory.
    # pyrefly: ignore [missing-import]
    from launch_hip import _hip, launch_case

HERE = os.path.dirname(os.path.abspath(__file__))


def _cdir() -> str:
    cdir = os.path.join(HERE, "re_probe")
    if not os.path.isdir(cdir):
        raise AssertionError(
            f"re_probe fixtures missing at {cdir}; "
            f"contents of {HERE}: {sorted(os.listdir(HERE))}"
        )
    return cdir


class ReProbeTest(unittest.TestCase):
    def test_probe_add_on_gpu(self) -> None:
        self._check_probe(_cdir())

    def test_recorded_shared_not_requested_as_dynamic_lds(self) -> None:
        # A recorded size above any AMD LDS limit: requesting it as dynamic
        # LDS fails the launch with hipErrorInvalidValue.
        src = _cdir()
        with tempfile.TemporaryDirectory() as cdir:
            for name in ("kernel.llir", "kernel.hsaco"):
                shutil.copy(os.path.join(src, name), cdir)
            with open(os.path.join(src, "compile.json")) as f:
                info = json.load(f)
            info["launch"]["block"]["shared"] = 1 << 20
            info["provenance"] = {"triton_version": "3.10.0"}
            with open(os.path.join(cdir, "compile.json"), "w") as f:
                json.dump(info, f)
            self._check_probe(cdir)

    def _check_probe(self, cdir: str) -> None:
        if torch is None:
            self.skipTest("torch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("no CUDA/HIP device")
        hip = _hip()
        with open(os.path.join(cdir, "compile.json")) as f:
            launch = json.load(f)["launch"]
        res = launch_case(
            cdir,
            "gfx950",
            torch,
            hip,
            0,
            False,
            hsaco_path=os.path.join(cdir, "kernel.hsaco"),
            collect_outputs=True,
        )
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["finite"])
        self.assertGreater(res["median_ms"], 0)
        self.assertEqual(res["grid"], launch["grid"])
        n = next(r["value"] for r in launch["args"] if r["name"] == "n")
        torch.manual_seed(0)
        if hasattr(torch.cuda, "manual_seed_all"):
            torch.cuda.manual_seed_all(0)
        a = torch.randn((n,), dtype=torch.float32, device="cuda")
        b = torch.randn((n,), dtype=torch.float32, device="cuda")
        expected = (a + b).cpu()
        got = res["outputs"]["c_ptr"]
        max_diff = float((got - expected).abs().max())
        self.assertTrue(
            torch.allclose(got, expected, rtol=1e-5, atol=1e-6),
            f"c != a+b (max diff {max_diff})",
        )


if __name__ == "__main__":
    unittest.main()

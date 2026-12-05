# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from __future__ import annotations

import unittest
from contextlib import nullcontext
from types import SimpleNamespace

from triton.benchmarks.tools.tuning_replay import (
    _canonical,
    _identity,
    parse_winner_config,
    SelectionUnavailable,
    TuningReplay,
)


def _kernel() -> None:
    pass


class _Config:
    def __init__(self, block: int, pre_hook=None) -> None:
        self.block = block
        self.pre_hook = pre_hook

    def all_kwargs(self) -> dict[str, int]:
        return {"BLOCK": self.block}


class _Autotuner:
    arg_names = ["N"]
    keys = ["N"]
    base_fn = staticmethod(_kernel)

    def __init__(self, knobs) -> None:
        self.knobs = knobs
        self.cache = {}
        self.cache_results = True
        self.configs = [_Config(16), _Config(32), _Config(64)]
        self.warmed = []
        self.hook_calls: list[int] = []
        self.fn = SimpleNamespace(run=self._compile)
        self.benchmarks = 0

    def _compile(self, n: int, *, BLOCK: int, warmup: bool):
        if not warmup:
            raise AssertionError("replay must not launch alternatives")
        if self.hook_calls and self.hook_calls[-1] != BLOCK:
            raise AssertionError("warmup compiled with a stale pre_hook shape")
        self.warmed.append(BLOCK)
        return object()

    def run(self, n: int, **kwargs):
        key = (n,)
        if key not in self.cache:
            self.benchmarks += 1
            self.configs_timings = dict(zip(self.configs, ([2.0], [1.0], [4.0])))
            self.cache[key] = self.configs[1]
            if self.knobs.autotuning.listener:
                self.knobs.autotuning.listener(fn=_kernel, key=key, cache_hit=False)
        self.best_config = self.cache[key]
        return self.best_config.all_kwargs()


def _knobs():
    return SimpleNamespace(
        autotuning=SimpleNamespace(listener=None, scope=nullcontext),
        runtime=SimpleNamespace(
            use_autotune_c_cache=True, enable_c_cache=True, scope=nullcontext
        ),
    )


class TuningReplayTest(unittest.TestCase):
    def _record(self) -> dict:
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay({}, [], "a" * 40, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.benchmarks, 1)
        self.assertTrue(tuner.cache_results)
        self.assertEqual(len(replay.records), 1)
        return replay.records

    def test_refresh_replays_winner_and_alternatives_without_retiming(self) -> None:
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay(history, [], "b" * 40, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.benchmarks, 0)
        self.assertEqual(tuner.warmed, [16, 64])
        self.assertEqual(replay.records, history)

    def test_refresh_applies_candidate_pre_hook_before_warmup(self) -> None:
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        for config in tuner.configs:
            config.pre_hook = lambda nargs, block=config.block: tuner.hook_calls.append(
                block
            )
        replay = TuningReplay(history, [], "b" * 40, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.warmed, [16, 64])
        # The winner's hook is restored after the alternatives compile.
        self.assertEqual(tuner.hook_calls[-1], 32)

    def test_in_process_selection_from_other_autotuner_sweeps_this_one(self) -> None:
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        tuner.configs = [_Config(256), _Config(128)]
        replay = TuningReplay(history, [], "b" * 40, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            # History holds a record for the same workload/kernel from
            # a different candidate space; this variant never offered
            # it, so it must sweep rather than fail closed.
            self.assertEqual(tuner.run(64), {"BLOCK": 128})
        self.assertEqual(tuner.benchmarks, 1)

    def test_pre_fingerprint_record_is_adopted_when_it_matches(self) -> None:
        records = self._record()
        record = next(iter(records.values()))
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        name, cache_key = _identity(tuner, (64,), {})
        legacy_identity = _canonical(["case", name, cache_key])
        history = {legacy_identity: record}
        replay = TuningReplay(history, [], "b" * 40, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.benchmarks, 0)
        self.assertEqual(tuner.warmed, [16, 64])
        # The adopted record is re-stored under the fingerprinted
        # identity; the superseded legacy key is dropped.
        self.assertEqual(len(replay.records), 1)
        self.assertNotIn(legacy_identity, replay.records)

    def test_partial_overlap_record_fails_closed(self) -> None:
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        tuner.configs = [config for config in tuner.configs if config.block != 32]
        replay = TuningReplay(history, [], None, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs), self.assertRaises(SelectionUnavailable):
            tuner.run(64)
        self.assertEqual(tuner.benchmarks, 0)

    def test_explicit_retune_ignores_cache_and_stamps_actual_sweep(self) -> None:
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        tuner.cache[(64,)] = tuner.configs[0]
        replay = TuningReplay(history, [], "b" * 40, True)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.benchmarks, 1)
        self.assertEqual(tuner.cache[(64,)].all_kwargs(), {"BLOCK": 16})
        record = next(iter(replay.records.values()))
        self.assertEqual(record["tuned_commit"], "b" * 40)
        self.assertIn("tuned_at", record)

    def test_removed_selection_fails_without_a_sweep(self) -> None:
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        tuner.configs[1] = _Config(128)
        replay = TuningReplay(history, [], None, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs), self.assertRaises(SelectionUnavailable):
            tuner.run(64)
        self.assertEqual(tuner.benchmarks, 0)

    def test_recoverable_legacy_config_is_replayed_without_inventing_date(self) -> None:
        artifacts = [
            {
                "case": "case",
                "kernel_name": "_kernel",
                "latency_ms": 2.0,
                "extra": {"winner_config": "{'BLOCK': 16}"},
            }
        ]
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay({}, artifacts, None, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 16})
        self.assertEqual(tuner.benchmarks, 0)
        self.assertNotIn("tuned_at", next(iter(replay.records.values())))

    def test_stored_record_has_identifiable_descriptor_and_no_latencies(self) -> None:
        records = self._record()
        record = next(iter(records.values()))
        self.assertEqual(record["workload"], "case")
        self.assertEqual(record["kernel"], "_kernel")
        descriptor = record["descriptor"]
        self.assertEqual(descriptor["workload"], "case")
        self.assertEqual(descriptor["kernel"], "_kernel")
        self.assertIn("candidate_fingerprint", descriptor)
        self.assertTrue(descriptor["autotuner"].endswith("._kernel"))
        for option in record["configs"]:
            self.assertEqual(set(option), {"config"})
            self.assertNotIn("latency_ms", option)

    def test_json_winner_config_is_replayed(self) -> None:
        # TuningReplay timings are canonical JSON (json.dumps), which uses
        # false/true/null -- ast.literal_eval alone rejects those, so the
        # legacy parser must accept JSON too. No latency is stored or needed.
        artifacts = [
            {
                "case": "case",
                "kernel_name": "_kernel",
                "extra": {"winner_config": '{"BLOCK": 16}'},
            }
        ]
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay({}, artifacts, None, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 16})
        self.assertEqual(tuner.benchmarks, 0)

    def test_parse_winner_config_accepts_json_booleans(self) -> None:
        # Canonical JSON (TuningReplay timings) uses false/true/null,
        # which ast.literal_eval rejects on its own.
        self.assertEqual(
            parse_winner_config('{"BLOCK": 16, "multicast": false}'),
            {"BLOCK": 16, "multicast": False},
        )
        self.assertEqual(parse_winner_config("{'BLOCK': 16}"), {"BLOCK": 16})
        self.assertEqual(parse_winner_config({"BLOCK": 16}), {"BLOCK": 16})
        self.assertIsNone(
            parse_winner_config(
                "<triton.runtime.autotuner.Config object at 0x7f123456>"
            )
        )
        self.assertIsNone(parse_winner_config(None))
        self.assertIsNone(parse_winner_config("16"))

    def test_opaque_config_object_winner_is_unrecoverable(self) -> None:
        artifacts = [
            {
                "case": "case",
                "kernel_name": "_kernel",
                "latency_ms": 2.0,
                "extra": {
                    "winner_config": (
                        "<triton.runtime.autotuner.Config object at 0x7f123456>"
                    )
                },
            }
        ]
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay({}, artifacts, None, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs), self.assertRaises(SelectionUnavailable):
            tuner.run(64)
        self.assertEqual(tuner.benchmarks, 0)

    def test_refresh_only_selects_saved_workloads(self) -> None:
        history = self._record()
        replay = TuningReplay(history, [{"case": "case__k2"}], None, False)
        self.assertTrue(replay.includes("case"))
        self.assertFalse(replay.includes("other"))
        with self.assertRaisesRegex(SelectionUnavailable, "saved workload"):
            replay.require_coverage()

    def test_unknown_workload_skip_is_logged(self) -> None:
        history = self._record()
        replay = TuningReplay(history, [{"case": "case__k2"}], None, False)
        with self.assertLogs(level="WARNING") as logs:
            self.assertFalse(replay.includes("other"))
        self.assertTrue(any("other" in line for line in logs.output))

    def test_saved_winner_triton_error_fails_closed(self) -> None:
        history = self._record()

        class _TritonError(Exception):
            pass

        class _FailingTuner(_Autotuner):
            def run(self, n: int, **kwargs):
                raise _TritonError("compile failed")

        knobs = _knobs()
        tuner = _FailingTuner(knobs)
        replay = TuningReplay(history, [], None, False)
        replay.workload = "case"
        with (
            replay.install(_FailingTuner, knobs),
            self.assertRaises(SelectionUnavailable),
        ):
            tuner.run(64)
        self.assertEqual(tuner.benchmarks, 0)

    def test_retained_alternative_failure_drops_it_and_replays_winner(self) -> None:
        # Warmup compilation is not the sweep path that established the
        # record: an alternative that fails only under warmup (e.g. a
        # TMA descriptor shape that specializes differently) must not
        # discard the winner, and must be pruned so the next refresh
        # does not retry it.
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay(history, [], None, False)
        replay.workload = "case"
        compile_fn = tuner.fn.run

        def _compile(n: int, *, BLOCK: int, warmup: bool):
            if BLOCK != 32 and BLOCK != 64:
                raise RuntimeError("alternative no longer compiles")
            return compile_fn(n, BLOCK=BLOCK, warmup=warmup)

        tuner.fn.run = _compile
        with self.assertLogs(level="WARNING") as logs:
            with replay.install(_Autotuner, knobs):
                self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.benchmarks, 0)
        self.assertEqual(tuner.warmed, [64])
        self.assertTrue(
            any("Dropping retained alternative" in line for line in logs.output)
        )
        record = next(iter(replay.records.values()))
        self.assertEqual(
            [option["config"]["BLOCK"] for option in record["configs"]], [32, 64]
        )
        # The pruned record replays without retrying the dead alternative.
        tuner.warmed = []
        replay2 = TuningReplay(replay.records, [], None, False)
        replay2.workload = "case"
        with replay2.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.warmed, [64])

    def test_unmatched_retained_alternative_is_dropped(self) -> None:
        history = self._record()
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        tuner.configs = [config for config in tuner.configs if config.block != 64]
        replay = TuningReplay(history, [], None, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs):
            self.assertEqual(tuner.run(64), {"BLOCK": 32})
        self.assertEqual(tuner.benchmarks, 0)
        self.assertEqual(tuner.warmed, [16])
        record = next(iter(replay.records.values()))
        self.assertEqual(
            [option["config"]["BLOCK"] for option in record["configs"]], [32, 16]
        )

    def test_winner_mismatch_error_names_workload_and_wanted_config(self) -> None:
        history = self._record()
        record = next(iter(history.values()))
        record["config"] = {"BLOCK": 128}
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay(history, [], None, False)
        replay.workload = "case"
        with (
            replay.install(_Autotuner, knobs),
            self.assertRaisesRegex(SelectionUnavailable, r"_kernel.*case.*BLOCK.*128"),
        ):
            tuner.run(64)
        self.assertEqual(tuner.benchmarks, 0)

    def test_opaque_legacy_winner_does_not_silently_run_a_sweep(self) -> None:
        artifacts = [
            {
                "case": "case",
                "kernel_name": "_kernel",
                "extra": {"winner_config": "<Config object>"},
            }
        ]
        knobs = _knobs()
        tuner = _Autotuner(knobs)
        replay = TuningReplay({}, artifacts, None, False)
        replay.workload = "case"
        with replay.install(_Autotuner, knobs), self.assertRaises(SelectionUnavailable):
            tuner.run(64)
        self.assertEqual(tuner.benchmarks, 0)

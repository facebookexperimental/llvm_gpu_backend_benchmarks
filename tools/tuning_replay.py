# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Replay benchmark-owned Triton autotune selections across compiler revisions."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

from triton.benchmarks.tools.export_status import SelectionUnavailable

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


logger: logging.Logger = logging.getLogger(__name__)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identity(autotuner, args, kwargs) -> tuple[str, tuple]:
    named = {**dict(zip(autotuner.arg_names, args)), **kwargs}
    named = {k: v for k, v in named.items() if k in autotuner.arg_names}
    key = [named[k] for k in autotuner.keys if k in named]
    key.extend(str(v.dtype) for v in named.values() if hasattr(v, "dtype"))
    fn = autotuner.base_fn
    return f"{fn.__module__}.{fn.__qualname__}", tuple(key)


def _matching_config(configs, values: dict, context: str = ""):
    matches = [
        config
        for config in configs
        if _canonical(config.all_kwargs()) == _canonical(values)
    ]
    if not matches or any(
        config.pre_hook is not matches[0].pre_hook for config in matches
    ):
        candidates = ", ".join(
            _canonical(config.all_kwargs()) for config in configs[:8]
        )
        if len(configs) > 8:
            candidates += f", ... ({len(configs)} candidates)"
        raise SelectionUnavailable(
            "saved configuration is missing or ambiguous in the current "
            f"candidates; assess the change and use --retune explicitly"
            f"{f' [{context}]' if context else ''}: "
            f"wanted {_canonical(values)}; candidates: {candidates or '(none)'}"
        )
    return matches[0]


def parse_winner_config(raw) -> dict | None:
    """Parse a stored ``winner_config`` into a config dict, or None.

    Writers have produced two recoverable encodings: a Python dict literal
    (``repr(config.all_kwargs())`` from the capture hook) and canonical JSON
    (``_canonical`` from ``TuningReplay`` timings, which uses JSON
    booleans/null). ``ast.literal_eval`` alone rejects the JSON form
    (``false``/``true``/``null``), so try JSON first, then literal_eval.
    A dict value is accepted as-is. Anything else -- including opaque
    ``"<...Config object at 0x...>"`` strings, which carry no config data
    -- returns None instead of inventing a selection.
    """
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    for parse in (json.loads, ast.literal_eval):
        try:
            config = parse(raw)
        except (ValueError, SyntaxError, TypeError):
            continue
        return config if isinstance(config, dict) else None
    return None


def _legacy_configs(
    artifacts: list[dict], workload: str, kernel: str
) -> list[dict] | None:
    found: list[dict] = []
    for artifact in artifacts:
        case = artifact.get("case", "")
        if case != workload and not case.startswith(f"{workload}__k"):
            continue
        if artifact.get("kernel_name") != kernel:
            continue
        config = parse_winner_config((artifact.get("extra") or {}).get("winner_config"))
        if config is None:
            continue
        if not isinstance(config, dict):
            continue
        found.append({"config": config})
    return found or None


def _config_fingerprint(configs) -> str:
    """Stable discriminator for one autotuner's candidate space.

    Two autotuners for one kernel can offer different spaces (e.g. the
    swapped-AB launcher) while sharing the (workload, kernel, key)
    identity; without this, one's saved record overwrites the other's.
    This is the same hash ``_run`` already stores as
    ``candidate_fingerprint`` on new records.
    """
    return hashlib.sha256(
        _canonical(sorted({_canonical(c.all_kwargs()) for c in configs})).encode()
    ).hexdigest()


def read_baseline(root: str, arch: str) -> dict:
    try:
        return json.loads(Path(root, arch, "manifest.json").read_text())
    except FileNotFoundError:
        return {}


def target_history(baseline: dict, source: str, target: str) -> tuple[dict, list[dict]]:
    records = baseline.get("autotune", {}).get(source, {}).get(target, {})
    artifacts = [
        a
        for a in baseline.get("artifacts", [])
        if (a.get("source"), a.get("target")) == (source, target)
    ]
    return records, artifacts


def _source_path(fn) -> str | None:
    path = getattr(getattr(fn, "__code__", None), "co_filename", "")
    for marker in (
        "third-party/triton/beta/",
        "fbcode/triton/benchmarks/",
        "fbcode/mslk/",
    ):
        if marker in path:
            return path[path.index(marker) :]
    return None


def workload_cases(artifacts: list[dict]) -> set[str]:
    return {
        re.sub(r"__k\d+$", "", recorded)
        for artifact in artifacts
        if isinstance(recorded := artifact.get("case"), str)
    }


class TuningReplay:
    def __init__(
        self,
        history: dict,
        artifacts: list[dict],
        commit: str | None,
        retune: bool,
        compile_only: bool = False,
    ) -> None:
        self.history: dict = history
        self.artifacts: list[dict] = artifacts
        self.cases: set[str] = workload_cases(artifacts)
        self.commit: str | None = commit
        self.retune: bool = retune
        self.compile_only: bool = compile_only
        self.records: dict = {} if retune else dict(history)
        self.timings: dict[int, tuple[str, float]] = {}
        self.recompiled: dict[int, tuple] = {}
        self.winners: dict[int, object] = {}
        self.workload: str = ""
        self._selected: dict[str, dict] = {}
        self._replayed: set[str] = set()
        self._measured: set[tuple[str, str]] = set()
        self._observed_cases: set[str] = set()
        self._observed_selections: set[str] = set()
        self._observed_legacy_selections: set[str] = set()

    def includes(self, workload: str) -> bool:
        if self.retune or not self.cases or workload in self.cases:
            return True
        if self.compile_only:
            logger.warning(
                "Skipping %s: no baseline artifact; plain regeneration "
                "keeps the baseline cases, compile-only included",
                workload,
            )
        else:
            logger.warning(
                "Skipping %s: no baseline artifact; assess it before using --retune",
                workload,
            )
        return False

    def observe_compile_only(self, workload: str, recipe: str) -> None:
        """Mark one compile-only workload exported, without installing hooks.

        Case selection deliberately stays the live one: ``includes`` has
        already filtered this workload against the baseline, and
        ``require_coverage`` will still complain if a saved workload
        disappears. A saved autotune selection is different. The launch
        plan picks one heuristic config, so a recipe with tuning history
        fails by name here instead of quietly exporting a config nobody
        measured for a kernel whose selection the corpus owns.
        """
        if self.retune:
            raise SelectionUnavailable(
                f"{recipe}: compile-only can't retune; a sweep needs a GPU"
            )
        if self.history:
            kernels = sorted(
                {
                    str(record.get("kernel"))
                    for record in self.history.values()
                    if isinstance(record, dict)
                }
            )
            raise SelectionUnavailable(
                f"{recipe}: the baseline holds saved autotune selections "
                f"for {kernels}, so compile-only would replace a measured "
                "config with a heuristic one; resolve the saved selection "
                "into the launch plan first"
            )
        self.workload = workload
        self._observed_cases.add(workload)

    def require_coverage(self) -> None:
        if self.retune:
            return
        if missing := self.cases - self._observed_cases:
            raise SelectionUnavailable(
                f"saved workload no longer exported: {min(missing)}; assess it before using --retune"
            )
        for key, record in self.history.items():
            if (
                record.get("workload") in self.cases
                and key not in self._observed_selections
                and key not in self._observed_legacy_selections
            ):
                raise SelectionUnavailable(
                    f"saved kernel no longer dispatched: {record['kernel']}; assess it before using --retune"
                )

    def _mark_adopted(self, record: dict) -> None:
        # An adopted record may be keyed in the history under an old
        # identity; mark those keys observed so require_coverage does
        # not report the kernel as no longer dispatched.
        for key, value in self.history.items():
            if value is record:
                self._observed_legacy_selections.add(key)

    @staticmethod
    def _winner_matches(configs, record: dict) -> bool:
        try:
            _matching_config(configs, record["config"])
        except SelectionUnavailable:
            return False
        return True

    @staticmethod
    def _retained_overlaps(record: dict, current: set[str]) -> bool:
        retained = record.get("configs") or [{"config": record.get("config")}]
        return any(
            isinstance(row, dict)
            and isinstance(row.get("config"), dict)
            and _canonical(row["config"]) in current
            for row in retained
        )

    def _prior(
        self,
        key: str,
        kernel: str,
        configs,
        legacy_identity: str | None = None,
    ) -> dict | None:
        if key in self.history:
            return self.history[key]
        # A record stored under the legacy identity, or under a
        # fingerprint from a candidate list that has since evolved, is
        # adopted when its saved winner is still offered. Winner match
        # is the strongest evidence a record belongs to this autotuner:
        # requiring an exact fingerprint match would orphan every
        # record whenever a config is added, removed, or pruned from
        # the candidate list, turning ordinary evolution back into
        # fail-closed (the drop-alternatives path exists precisely to
        # handle alternatives that no longer appear).
        if legacy_identity:
            record = self.history.get(legacy_identity)
            if record is not None:
                try:
                    _matching_config(configs, record["config"])
                except SelectionUnavailable:
                    pass
                else:
                    self._mark_adopted(record)
                    return record
        same = [
            record
            for record in self.history.values()
            if record.get("workload") == self.workload
            and record.get("kernel") == kernel
        ]
        current = {_canonical(c.all_kwargs()) for c in configs}
        matching = [record for record in same if self._winner_matches(configs, record)]
        # A saved record whose retained configs still appear in this
        # space but whose winner is gone is a drifted selection: fail
        # closed. A record whose retained configs are entirely disjoint
        # from this space belongs to a different autotuner variant of
        # the kernel (e.g. swapped-AB), which has no saved selection
        # here: sweep it (handled by falling through below).
        if any(
            self._retained_overlaps(record, current)
            for record in same
            if record not in matching
        ):
            raise SelectionUnavailable(
                f"{kernel}: existing workload has a different tuning key; assess it before using --retune"
            )
        # Exactly one saved record for this workload/kernel whose winner
        # is still offered: adopt it even though it is keyed under a
        # different fingerprint. Ambiguity fails closed.
        if len(matching) == 1:
            self._mark_adopted(matching[0])
            return matching[0]
        if len(matching) > 1:
            raise SelectionUnavailable(
                f"{kernel}: multiple saved selections match the current "
                "candidates; assess it before using --retune"
            )
        if self.workload:
            legacy = _legacy_configs(self.artifacts, self.workload, kernel)
            if legacy:
                return {
                    "kernel": kernel,
                    "config": legacy[0]["config"],
                    "configs": legacy,
                    "workload": self.workload,
                }
            known = any(
                (
                    a.get("case") == self.workload
                    or str(a.get("case", "")).startswith(f"{self.workload}__k")
                )
                and a.get("kernel_name") == kernel
                for a in self.artifacts
            )
        else:
            known = not self.history and any(
                a.get("kernel_name") == kernel for a in self.artifacts
            )
        if known:
            raise SelectionUnavailable(
                f"{kernel}: baseline has no recoverable tuning selection; use --retune to establish one"
            )
        return None

    def _store(
        self, autotuner, kernel: str, key: str, benchmarked: bool, fingerprint: str
    ) -> dict:
        winner = autotuner.best_config
        record: dict = {
            "kernel": kernel,
            "workload": self.workload,
            "config": winner.all_kwargs(),
            # What this selection is, without parsing the ledger key: the
            # workload case, the kernel, the autotuner that offered the
            # candidates, and the fingerprint of that candidate space.
            "descriptor": {
                "workload": self.workload,
                "kernel": kernel,
                "candidate_fingerprint": fingerprint,
            },
        }
        path = _source_path(autotuner.base_fn)
        if path:
            record["source_path"] = path
            record["descriptor"]["source_path"] = path
        record["descriptor"]["autotuner"] = (
            f"{autotuner.base_fn.__module__}.{autotuner.base_fn.__qualname__}"
        )
        record["candidate_fingerprint"] = fingerprint
        if benchmarked:
            record["tuned_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            if self.commit:
                record["tuned_commit"] = self.commit
            # Retained alternatives carry configs only: replay matches the
            # winner against the live candidates, and latencies are never
            # stored. Ranked by the in-flight sweep timing for a stable
            # top-5, then the numbers are dropped.
            options = sorted(
                (
                    {"config": config.all_kwargs(), "latency_ms": timing[0]}
                    for config, timing in autotuner.configs_timings.items()
                    if math.isfinite(timing[0])
                ),
                key=lambda row: row["latency_ms"],
            )
            record["configs"] = [{"config": row["config"]} for row in options[:5]]
        self.records[key] = record
        return record

    def _drop_superseded_key(
        self, identity: str, legacy_identity: str, record: dict | None
    ) -> None:
        # A record re-stored under the fingerprinted identity supersedes
        # the key it was adopted from: drop any other key in the ledger
        # being written back that maps to the same record object, so the
        # next refresh does not keep adopting (or colliding with) it.
        # A legacy key mapping to a *different* record (a disjoint
        # variant's saved selection) is left alone.
        if record is None:
            return
        if legacy_identity != identity and self.records.get(legacy_identity) is record:
            self.records.pop(legacy_identity, None)
        for stale in [
            stale_key
            for stale_key, value in self.records.items()
            if value is record and stale_key != identity
        ]:
            self.records.pop(stale, None)

    def _run(self, original, autotuner, *args, **kwargs):
        if len(autotuner.configs) <= 1 and (self.retune or not self.history):
            return self._launch_winner(original, autotuner, args, kwargs)
        name, cache_key = _identity(autotuner, args, kwargs)
        event_key = (name, _canonical(cache_key))
        kernel = autotuner.base_fn.__name__
        legacy_identity = _canonical([self.workload, name, cache_key])
        self._observed_legacy_selections.add(legacy_identity)
        fingerprint = _config_fingerprint(autotuner.configs)
        identity = _canonical([legacy_identity, fingerprint])
        self._observed_selections.add(identity)
        prior = self._selected.get(identity)
        collided = False
        if prior is not None:
            # The identity (workload, kernel, key) does not distinguish
            # autotuner variants of one kernel (e.g. the swapped-AB
            # launcher, which swaps M/N and the row-major flags and can
            # collide on square, symmetric shapes). A record selected in
            # this process by a different autotuner is not a saved
            # selection for this config space: sweep this autotuner
            # instead of failing closed on a config it never offered.
            # Saved-history records still go through _prior/_reuse below
            # and fail closed when they no longer match.
            try:
                _matching_config(autotuner.configs, prior["config"])
            except SelectionUnavailable:
                collided = True
                prior = None
                self._selected.pop(identity, None)
        if prior is None and not self.retune and not collided:
            if len(autotuner.configs) <= 1 and identity not in self.history:
                return self._launch_winner(original, autotuner, args, kwargs)
            prior = self._prior(identity, kernel, autotuner.configs, legacy_identity)
        if prior is not None:
            result = self._reuse(
                original, autotuner, args, kwargs, identity, cache_key, prior
            )
            self._drop_superseded_key(
                identity, legacy_identity, self.records.get(identity)
            )
            return result
        self._measured.discard(event_key)
        cached = autotuner.cache.pop(cache_key, None)
        cache_results = autotuner.cache_results
        autotuner.cache_results = False
        try:
            result = self._launch_winner(original, autotuner, args, kwargs)
            record = self._store(
                autotuner, kernel, identity, event_key in self._measured, fingerprint
            )
            record["descriptor"]["key"] = json.loads(_canonical(cache_key))
            self._selected[identity] = record
            self._drop_superseded_key(identity, legacy_identity, record)
            return result
        finally:
            autotuner.cache_results = cache_results
            self._restore_cache(autotuner, cache_key, cached)

    def _launch_winner(self, original, autotuner, args, kwargs):
        result = original(autotuner, *args, **kwargs)
        if result is not None:
            self.winners[id(result)] = result
        return result

    @staticmethod
    def _restore_cache(autotuner, key, cached) -> None:
        if cached is None:
            autotuner.cache.pop(key, None)
        else:
            autotuner.cache[key] = cached

    def _reuse(self, original, autotuner, args, kwargs, identity, cache_key, record):
        winner = _matching_config(
            autotuner.configs,
            record["config"],
            context=(
                f"{record['kernel']} (workload {self.workload}): "
                "saved winner configuration"
            ),
        )
        cached = autotuner.cache.get(cache_key)
        autotuner.cache[cache_key] = winner
        try:
            try:
                result = self._launch_winner(original, autotuner, args, kwargs)
            except SelectionUnavailable:
                raise
            except Exception as error:  # noqa: BLE001 - any launch failure fails closed
                raise SelectionUnavailable(
                    f"{record['kernel']}: saved configuration no longer compiles or launches; assess it before using --retune"
                ) from error
            for option in record.get("configs", []):
                if option["config"] == record["config"]:
                    self.timings[id(result)] = (
                        _canonical(record["config"]),
                        option.get("latency_ms"),
                    )
                    break
            if identity not in self._replayed:
                if record is not self._selected.get(identity):
                    self._compile_other_options(autotuner, args, kwargs, record)
                self._replayed.add(identity)
            self.records[identity] = record
            self._selected[identity] = record
            return result
        finally:
            self._restore_cache(autotuner, cache_key, cached)

    @staticmethod
    def _apply_pre_hook(autotuner, args, kwargs, config) -> None:
        # Mirror Autotuner.run/_bench: a config's pre_hook mutates the
        # shared argument objects in full_nargs in place (e.g. a TMA
        # descriptor's block_shape) before compilation. _compile_other_options
        # bypasses Autotuner.run, so it must apply the hook itself; the
        # dict is rebuilt here, but its values are the same argument
        # objects fn.run will receive, so in-place mutation propagates.
        # Only the config's hook is applied: the autotuner's own pre_hook
        # is paired with a post_hook in Autotuner.run, which warmup
        # compilation has no equivalent for.
        pre_hook = getattr(config, "pre_hook", None)
        if not callable(pre_hook):
            return
        full_nargs = {
            **dict(zip(autotuner.arg_names, args)),
            **kwargs,
            **config.all_kwargs(),
        }
        pre_hook(full_nargs)

    def _compile_other_options(self, autotuner, args, kwargs, record: dict) -> None:
        # Compile retained alternatives without running their kernels or timing them.
        # An alternative is not the winner: if it no longer matches any
        # current candidate, or no longer compiles under warmup, drop it
        # from the retained record instead of failing the whole workload.
        # Warmup compilation is not the sweep path that established the
        # record (the sweep benchmarks each config for real), so a
        # warmup-only failure -- e.g. a TMA descriptor shape that
        # specializes differently under warmup -- must not discard a
        # winner that compiles and launches. Dropping the alternative
        # from ``record["configs"]`` is what ``_reuse`` writes back into
        # the ledger, so the next refresh no longer retries it: the
        # record self-heals. The winner itself is never dropped here;
        # its failure still fails closed in ``_reuse``.
        # Each candidate's pre_hook is applied before its warmup compile
        # (and the winner's hook is restored in the finally): without it
        # the shared descriptors still carry the winner's block_shape
        # and a differently-shaped alternative fails compilation despite
        # compiling under autotune.
        winner = None
        kept: list[dict] = []
        try:
            winner = _matching_config(
                autotuner.configs,
                record["config"],
                context=(
                    f"{record['kernel']} (workload {self.workload}): "
                    "saved winner configuration"
                ),
            )
            for option in record.get("configs", []):
                values = option.get("config") if isinstance(option, dict) else None
                if not isinstance(values, dict):
                    logger.warning(
                        "Dropping malformed retained alternative for %s (workload %s): %r",
                        record["kernel"],
                        self.workload,
                        option,
                    )
                    continue
                if values == record["config"]:
                    kept.append(option)
                    continue
                try:
                    candidate = _matching_config(
                        autotuner.configs,
                        values,
                        context=(
                            f"{record['kernel']} (workload {self.workload}): "
                            "retained alternative"
                        ),
                    )
                    self._apply_pre_hook(autotuner, args, kwargs, candidate)
                    options = {**kwargs, **candidate.all_kwargs()}
                    compiled = autotuner.fn.run(*args, **{**options, "warmup": True})
                except Exception as error:  # noqa: BLE001 - drop one dead alternative
                    logger.warning(
                        "Dropping retained alternative for %s (workload %s) "
                        "that no longer matches or compiles: %s: %s",
                        record["kernel"],
                        self.workload,
                        _canonical(values),
                        error,
                    )
                    continue
                kept.append(option)
                self.timings[id(compiled)] = (
                    _canonical(values),
                    option.get("latency_ms"),
                )
                self.recompiled[id(compiled)] = (autotuner.fn, args, options)
        finally:
            # Leave the shared args (e.g. descriptors) in the winner's shape.
            if winner is not None:
                self._apply_pre_hook(autotuner, args, kwargs, winner)
        if len(kept) != len(record.get("configs", [])):
            record["configs"] = kept

    @contextmanager
    def install(self, autotuner_cls, knobs) -> Iterator[None]:
        original_run = autotuner_cls.run
        listener = knobs.autotuning.listener
        with (
            knobs.autotuning.scope(),
            knobs.runtime.scope(),
            patch.object(autotuner_cls, "run", self._wrap(original_run)),
        ):
            knobs.runtime.use_autotune_c_cache = False
            knobs.runtime.enable_c_cache = False
            knobs.autotuning.listener = self._listener(listener)
            yield

    def _listener(self, previous: Callable | None) -> Callable:
        def notice(**event):
            if not event["cache_hit"]:
                fn = event["fn"]
                self._measured.add(
                    (f"{fn.__module__}.{fn.__qualname__}", _canonical(event["key"]))
                )
            if previous is not None:
                previous(**event)

        return notice

    def _wrap(self, original: Callable) -> Callable:
        def run(autotuner, *args, **kwargs):
            return self._run(original, autotuner, *args, **kwargs)

        return run

    @contextmanager
    def capture(self, workload: str) -> Iterator[None]:
        from triton import knobs
        from triton.runtime.autotuner import Autotuner

        self.workload = workload
        self._observed_cases.add(workload)
        self.timings.clear()
        self.recompiled.clear()
        self.winners.clear()
        self._replayed.clear()
        with self.install(Autotuner, knobs):
            yield

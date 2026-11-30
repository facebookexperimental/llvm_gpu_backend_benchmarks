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

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


logger: logging.Logger = logging.getLogger(__name__)


class SelectionUnavailable(RuntimeError):
    """An existing workload has a selection that cannot be safely replayed."""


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
        ms = artifact.get("latency_ms")
        if (
            isinstance(config, dict)
            and isinstance(ms, (float, int))
            and math.isfinite(ms)
        ):
            found.append({"config": config, "latency_ms": ms})
    return sorted(found, key=lambda item: float(item["latency_ms"])) or None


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
        self, history: dict, artifacts: list[dict], commit: str | None, retune: bool
    ) -> None:
        self.history: dict = history
        self.artifacts: list[dict] = artifacts
        self.cases: set[str] = workload_cases(artifacts)
        self.commit: str | None = commit
        self.retune: bool = retune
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

    def includes(self, workload: str) -> bool:
        if self.retune or not self.cases or workload in self.cases:
            return True
        logger.warning(
            "Skipping %s: no baseline artifact; assess it before using --retune",
            workload,
        )
        return False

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
            ):
                raise SelectionUnavailable(
                    f"saved kernel no longer dispatched: {record['kernel']}; assess it before using --retune"
                )

    def _prior(self, key: str, kernel: str) -> dict | None:
        if key in self.history:
            return self.history[key]
        if any(
            record.get("workload") == self.workload and record.get("kernel") == kernel
            for record in self.history.values()
        ):
            raise SelectionUnavailable(
                f"{kernel}: existing workload has a different tuning key; assess it before using --retune"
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
        }
        path = _source_path(autotuner.base_fn)
        if path:
            record["source_path"] = path
        record["candidate_fingerprint"] = fingerprint
        if benchmarked:
            record["tuned_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            if self.commit:
                record["tuned_commit"] = self.commit
            options = sorted(
                (
                    {"config": config.all_kwargs(), "latency_ms": timing[0]}
                    for config, timing in autotuner.configs_timings.items()
                    if math.isfinite(timing[0])
                ),
                key=lambda row: row["latency_ms"],
            )
            record["configs"] = options[:5]
        self.records[key] = record
        return record

    def _run(self, original, autotuner, *args, **kwargs):
        if len(autotuner.configs) <= 1 and (self.retune or not self.history):
            return self._launch_winner(original, autotuner, args, kwargs)
        name, cache_key = _identity(autotuner, args, kwargs)
        event_key = (name, _canonical(cache_key))
        kernel = autotuner.base_fn.__name__
        identity = _canonical([self.workload, name, cache_key])
        self._observed_selections.add(identity)
        prior = self._selected.get(identity)
        if prior is None and not self.retune:
            if len(autotuner.configs) <= 1 and identity not in self.history:
                return self._launch_winner(original, autotuner, args, kwargs)
            prior = self._prior(identity, kernel)
        if prior is not None:
            return self._reuse(
                original, autotuner, args, kwargs, identity, cache_key, prior
            )
        fingerprint = hashlib.sha256(
            _canonical(
                sorted({_canonical(c.all_kwargs()) for c in autotuner.configs})
            ).encode()
        ).hexdigest()
        self._measured.discard(event_key)
        cached = autotuner.cache.pop(cache_key, None)
        cache_results = autotuner.cache_results
        autotuner.cache_results = False
        try:
            result = self._launch_winner(original, autotuner, args, kwargs)
            record = self._store(
                autotuner, kernel, identity, event_key in self._measured, fingerprint
            )
            self._selected[identity] = record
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
                        option["latency_ms"],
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
        kept: list[dict] = []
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
            self.timings[id(compiled)] = (_canonical(values), option["latency_ms"])
            self.recompiled[id(compiled)] = (autotuner.fn, args, options)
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

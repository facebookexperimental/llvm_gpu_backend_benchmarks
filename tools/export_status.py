# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Exporter exit statuses shared with the regeneration driver (stdlib only)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

logger: logging.Logger = logging.getLogger(__name__)


class SelectionUnavailable(RuntimeError):
    """An existing workload has a selection that cannot be safely replayed."""


# A recipe whose saved selection cannot be replayed needs an explicit retune;
# the driver reports it separately from other export failures.
EXIT_SELECTION_UNAVAILABLE = 3


def run_exporter(main: Callable[[], int]) -> int:
    """Run an exporter entry point, mapping SelectionUnavailable to its exit status."""
    try:
        return main()
    except SelectionUnavailable as error:
        logger.error("Selection unavailable: %s", error)
        return EXIT_SELECTION_UNAVAILABLE

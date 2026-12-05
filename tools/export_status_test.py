# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import unittest

from triton.benchmarks.tools.export_status import (
    EXIT_SELECTION_UNAVAILABLE,
    run_exporter,
    SelectionUnavailable,
)


class RunExporterTest(unittest.TestCase):
    def test_returns_the_entry_point_status(self) -> None:
        self.assertEqual(run_exporter(lambda: 0), 0)

    def test_maps_selection_unavailable_to_its_exit_status(self) -> None:
        def main() -> int:
            raise SelectionUnavailable("mm: baseline has no recoverable selection")

        with self.assertLogs("triton.benchmarks.tools.export_status") as logs:
            self.assertEqual(run_exporter(main), EXIT_SELECTION_UNAVAILABLE)
        self.assertIn("baseline has no recoverable selection", logs.output[0])

    def test_other_errors_propagate(self) -> None:
        def main() -> int:
            raise ValueError("bad recipe")

        with self.assertRaises(ValueError):
            run_exporter(main)

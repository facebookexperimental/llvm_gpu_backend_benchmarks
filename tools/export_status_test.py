# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import unittest

from triton.benchmarks.tools.export_status import (
    EXIT_SELECTION_UNAVAILABLE,
    export_exit_status,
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


class ExportExitStatusTest(unittest.TestCase):
    def test_ready_failure_fails_the_export(self) -> None:
        self.assertEqual(export_exit_status([]), 0)
        self.assertEqual(
            export_exit_status([{"target": "amd_bmm", "case": "*", "status": "ready"}]),
            1,
        )
        # A record with no status is a ready failure, not a skip.
        self.assertEqual(export_exit_status([{"target": "mm", "case": "*"}]), 1)

    def test_provisional_and_skipped_records_do_not_fail(self) -> None:
        self.assertEqual(
            export_exit_status(
                [
                    {"target": "moe", "case": "*", "status": "provisional"},
                    {"target": "dist", "case": "*", "status": "skipped"},
                ]
            ),
            0,
        )

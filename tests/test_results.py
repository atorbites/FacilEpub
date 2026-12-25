"""Pruebas de los estados y resúmenes de resultados (Ola 1)."""
import unittest

from src.results import (
    BatchResult,
    FileResult,
    TranslationStats,
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARTIAL,
    status_from_stats,
    summarize_batch,
)


class StatusTests(unittest.TestCase):
    def test_done_when_no_failures(self):
        stats = TranslationStats(total=10, failed=0)
        self.assertEqual(status_from_stats(stats), STATUS_DONE)

    def test_partial_when_some_failures_below_half(self):
        stats = TranslationStats(total=10, failed=2)
        self.assertEqual(status_from_stats(stats), STATUS_PARTIAL)

    def test_failed_when_half_or_more_failures(self):
        self.assertEqual(status_from_stats(TranslationStats(total=10, failed=5)), STATUS_FAILED)
        self.assertEqual(status_from_stats(TranslationStats(total=10, failed=10)), STATUS_FAILED)
        self.assertEqual(status_from_stats(TranslationStats(total=1, failed=1)), STATUS_FAILED)

    def test_cancelled_takes_precedence(self):
        stats = TranslationStats(total=10, failed=3, cancelled=True)
        self.assertEqual(status_from_stats(stats), STATUS_CANCELLED)
        self.assertEqual(
            status_from_stats(TranslationStats(total=10, failed=0), cancelled=True),
            STATUS_CANCELLED,
        )

    def test_error_forces_failed(self):
        stats = TranslationStats(total=10, failed=0, error="fallo de configuración")
        self.assertEqual(status_from_stats(stats), STATUS_FAILED)

    def test_record_failure(self):
        stats = TranslationStats(total=3)
        stats.record_failure()
        stats.record_failure(2)
        self.assertEqual(stats.failed, 3)
        self.assertAlmostEqual(stats.failure_ratio, 1.0)


class SummaryTests(unittest.TestCase):
    def test_done_summary_is_success(self):
        result = BatchResult(status=STATUS_DONE, files=[FileResult("a.epub", STATUS_DONE)])
        level, title, msg = summarize_batch(result)
        self.assertEqual(level, "success")
        self.assertIn("con éxito", msg)

    def test_cancelled_summary_is_not_success(self):
        result = BatchResult(
            status=STATUS_CANCELLED,
            files=[FileResult("a.epub", STATUS_CANCELLED, error="Cancelado por el usuario")],
            cancelled=True,
        )
        level, title, msg = summarize_batch(result)
        self.assertEqual(level, "info")
        self.assertNotIn("éxito", msg.lower())
        self.assertIn("cancelada", msg.lower())

    def test_partial_summary_is_warning_and_lists_problems(self):
        result = BatchResult(
            status=STATUS_PARTIAL,
            files=[
                FileResult("a.epub", STATUS_DONE),
                FileResult("b.epub", STATUS_FAILED, error="fallo simulado"),
            ],
        )
        level, title, msg = summarize_batch(result)
        self.assertEqual(level, "warning")
        self.assertNotIn("éxito", msg.lower())
        self.assertIn("b.epub", msg)
        self.assertIn("fallo simulado", msg)

    def test_failed_summary_is_warning(self):
        result = BatchResult(
            status=STATUS_FAILED,
            files=[FileResult("a.epub", STATUS_FAILED, error="boom")],
        )
        level, title, msg = summarize_batch(result)
        self.assertEqual(level, "warning")
        self.assertNotIn("éxito", msg.lower())
        self.assertIn("boom", msg)

    def test_combine_status(self):
        done = BatchResult(files=[FileResult("a", STATUS_DONE), FileResult("b", STATUS_DONE)])
        self.assertEqual(done.combine_status(), STATUS_DONE)
        partial = BatchResult(files=[FileResult("a", STATUS_DONE), FileResult("b", STATUS_FAILED)])
        self.assertEqual(partial.combine_status(), STATUS_PARTIAL)
        failed = BatchResult(files=[FileResult("a", STATUS_FAILED)])
        self.assertEqual(failed.combine_status(), STATUS_FAILED)
        cancelled = BatchResult(
            files=[FileResult("a", STATUS_DONE), FileResult("b", STATUS_CANCELLED)]
        )
        self.assertEqual(cancelled.combine_status(), STATUS_CANCELLED)
        self.assertEqual(BatchResult().combine_status(), STATUS_FAILED)


if __name__ == "__main__":
    unittest.main()

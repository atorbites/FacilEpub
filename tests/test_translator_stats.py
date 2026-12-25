"""Pruebas de estadísticas de fallos y cancelación del traductor (Ola 1/2)."""
import threading
import unittest
from unittest import mock

import deep_translator

from src import translator
from src.results import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARTIAL,
    TranslationStats,
    status_from_stats,
)

SEP = translator.GOOGLE_BATCH_SEPARATOR


class GoogleStatsTests(unittest.TestCase):
    def _patches(self, fake_translate):
        return [
            mock.patch.object(translator, "google_translate_text", side_effect=fake_translate),
            mock.patch.object(translator, "cache_lookup", return_value=None),
            mock.patch.object(translator, "cache_store"),
            mock.patch.object(translator, "flush_cache"),
            mock.patch.object(translator, "flush_google_usage"),
            mock.patch.object(translator, "increment_google_request_count"),
            mock.patch.object(translator.RateLimiter, "wait", return_value=None),
        ]

    def _run(self, texts, single_translate, stop_event=None):
        """Ejecuta translate_text_to_spanish con un Google falso que respeta lotes."""
        def fake_batch(text, **kwargs):
            # Google mantiene el separador: se traduce cada segmento por separado.
            parts = text.split(SEP)
            return SEP.join(single_translate(part) for part in parts)

        stats = TranslationStats()
        patches = self._patches(fake_batch)
        for p in patches:
            p.start()
        try:
            result = translator.translate_text_to_spanish(
                texts, logger=lambda m: None, stop_event=stop_event, stats=stats
            )
        finally:
            for p in reversed(patches):
                p.stop()
        return result, stats

    def test_all_ok(self):
        result, stats = self._run(["hello", "world", "again"], lambda t: f"ES:{t}")
        self.assertEqual(result, ["ES:hello", "ES:world", "ES:again"])
        self.assertEqual(stats.total, 3)
        self.assertEqual(stats.failed, 0)
        self.assertEqual(status_from_stats(stats), STATUS_DONE)

    def test_some_failures_are_counted_as_partial(self):
        def single(text):
            if text == "bad":
                raise RuntimeError("fallo simulado")
            return f"ES:{text}"

        result, stats = self._run(["good", "bad", "other"], single)
        self.assertEqual(result, ["ES:good", "bad", "ES:other"])
        self.assertEqual(stats.total, 3)
        self.assertEqual(stats.failed, 1)
        self.assertEqual(status_from_stats(stats), STATUS_PARTIAL)

    def test_all_failures_mark_failed(self):
        def single(text):
            raise RuntimeError("fallo simulado")

        result, stats = self._run(["one", "two"], single)
        self.assertEqual(result, ["one", "two"])
        self.assertEqual(stats.failed, stats.total)
        self.assertEqual(status_from_stats(stats), STATUS_FAILED)

    def test_cancel_flags_stats(self):
        event = threading.Event()
        event.set()

        def single(text):
            raise AssertionError("no debería traducir si está cancelado")

        result, stats = self._run(["a", "b"], single, stop_event=event)
        self.assertTrue(stats.cancelled)
        self.assertEqual(status_from_stats(stats), STATUS_CANCELLED)
        self.assertEqual(result, ["a", "b"])

    def test_setup_failure_reports_error(self):
        stats = TranslationStats(total=2)
        with mock.patch.object(
            deep_translator, "LibreTranslator", side_effect=RuntimeError("sin API key")
        ):
            result = translator.translate_text_to_spanish(
                ["a", "b"],
                logger=lambda m: None,
                model="LibreTranslate",
                stats=stats,
            )
        self.assertEqual(result, ["a", "b"])
        self.assertEqual(stats.failed, stats.total)
        self.assertIn("sin API key", stats.error or "")
        self.assertEqual(status_from_stats(stats), STATUS_FAILED)


if __name__ == "__main__":
    unittest.main()

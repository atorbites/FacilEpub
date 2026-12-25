"""Pruebas del batching de Google, cortacircuitos y separación de lotes (Ola 2)."""
import unittest
from unittest import mock

from src import translator
from src.results import (
    STATUS_FAILED,
    TranslationStats,
    status_from_stats,
)

SEP = translator.GOOGLE_BATCH_SEPARATOR


class GoogleBatchingTests(unittest.TestCase):
    def setUp(self):
        translator.reset_google_breaker_state()
        self.addCleanup(translator.reset_google_breaker_state)
        self.cache_lookup = self._patch("cache_lookup", return_value=None)
        self.cache_store = self._patch("cache_store")
        self.flush_cache = self._patch("flush_cache")
        self.flush_google_usage = self._patch("flush_google_usage")
        self.increment = self._patch("increment_google_request_count")
        p = mock.patch.object(translator.RateLimiter, "wait", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def _patch(self, name, **kwargs):
        p = mock.patch.object(translator, name, **kwargs)
        mock_obj = p.start()
        self.addCleanup(p.stop)
        return mock_obj

    @staticmethod
    def _batch_fake(single):
        def fake(text, **kwargs):
            return SEP.join(single(part) for part in text.split(SEP))

        return fake

    def test_batches_many_paragraphs_into_one_request(self):
        texts = ["uno", "dos", "tres"]
        with mock.patch.object(
            translator,
            "google_translate_text",
            side_effect=self._batch_fake(lambda t: f"ES:{t}"),
        ) as google:
            stats = TranslationStats()
            out = translator.translate_text_to_spanish(
                texts, logger=lambda m: None, stats=stats
            )

        self.assertEqual(out, ["ES:uno", "ES:dos", "ES:tres"])
        self.assertEqual(stats.failed, 0)
        self.assertEqual(google.call_count, 1)
        combined = google.call_args[0][0]
        self.assertIn(SEP, combined)
        self.assertLessEqual(len(combined), translator.GOOGLE_MAX_CHUNK_CHARS)
        self.assertEqual(self.cache_store.call_count, 3)
        self.assertEqual(self.increment.call_args[0][0], 1)

    def test_many_short_paragraphs_are_packed(self):
        texts = [f"x{i}" for i in range(150)]
        with mock.patch.object(
            translator,
            "google_translate_text",
            side_effect=self._batch_fake(lambda t: f"ES:{t}"),
        ) as google:
            out = translator.translate_text_to_spanish(
                texts, logger=lambda m: None, stats=TranslationStats()
            )
        self.assertEqual(len(out), 150)
        self.assertEqual(out[0], "ES:x0")
        self.assertEqual(out[-1], "ES:x149")
        self.assertEqual(google.call_count, 1)

    def test_long_paragraphs_split_respecting_char_limit(self):
        texts = ["a" * 1600, "b" * 1600, "c" * 1600, "d" * 1600]
        with mock.patch.object(
            translator,
            "google_translate_text",
            side_effect=self._batch_fake(lambda t: f"ES:{t}"),
        ) as google:
            out = translator.translate_text_to_spanish(
                texts, logger=lambda m: None, stats=TranslationStats()
            )
        self.assertEqual(len(out), 4)
        self.assertEqual(google.call_count, 2)
        for call in google.call_args_list:
            self.assertLessEqual(
                len(call[0][0]), translator.GOOGLE_MAX_CHUNK_CHARS
            )

    def test_unseparable_batch_falls_back_to_individual_paragraphs(self):
        calls = []

        def fake(text, **kwargs):
            calls.append(text)
            if SEP in text:
                return "respuesta sin separador"
            return f"ES:{text}"

        with mock.patch.object(translator, "google_translate_text", side_effect=fake):
            stats = TranslationStats()
            out = translator.translate_text_to_spanish(
                ["uno", "dos", "tres"], logger=lambda m: None, stats=stats
            )

        self.assertEqual(out, ["ES:uno", "ES:dos", "ES:tres"])
        self.assertEqual(stats.failed, 0)
        self.assertEqual(len(calls), 4)  # 1 intento por lote + 3 individuales
        self.assertEqual(calls[0], SEP.join(["uno", "dos", "tres"]))

    def test_cached_paragraphs_are_not_sent_to_google(self):
        self.cache_lookup.side_effect = (
            lambda text, *a, **k: "CACHEADO" if text in ("uno", "dos") else None
        )
        with mock.patch.object(
            translator,
            "google_translate_text",
            side_effect=self._batch_fake(lambda t: f"ES:{t}"),
        ) as google:
            out = translator.translate_text_to_spanish(
                ["uno", "dos", "tres"], logger=lambda m: None, stats=TranslationStats()
            )

        self.assertEqual(out, ["CACHEADO", "CACHEADO", "ES:tres"])
        self.assertEqual(google.call_count, 1)
        self.assertEqual(google.call_args[0][0], "tres")
        self.cache_store.assert_called_once_with("tres", "ES:tres")

    def test_circuit_breaker_aborts_and_remembers_block(self):
        class _Resp:
            status_code = 429
            headers = {"Retry-After": "30"}
            url = "https://translate.googleapis.com/translate_a/single"

        class _RateLimitError(Exception):
            def __init__(self):
                super().__init__("HTTP 429")
                self.response = _Resp()

        def fail(text, **kwargs):
            raise _RateLimitError()

        stop_event = mock.Mock()
        stop_event.is_set.return_value = False
        stats = TranslationStats()
        with mock.patch.object(
            translator, "GOOGLE_BREAKER_FAILURE_THRESHOLD", 1
        ), mock.patch.object(translator, "google_translate_text", side_effect=fail) as google:
            out = translator.translate_text_to_spanish(
                ["uno", "dos", "tres"],
                logger=lambda m: None,
                stop_event=stop_event,
                stats=stats,
            )

        self.assertEqual(len(out), 3)
        self.assertIsNotNone(stats.error)
        self.assertIn("Google", stats.error)
        self.assertEqual(status_from_stats(stats), STATUS_FAILED)
        self.assertEqual(google.call_count, 1)

        # Una segunda traducción no debe insistir contra Google mientras dure el bloqueo.
        stats2 = TranslationStats()
        with mock.patch.object(translator, "google_translate_text", side_effect=fail) as google2:
            out2 = translator.translate_text_to_spanish(
                ["otro"], logger=lambda m: None, stop_event=stop_event, stats=stats2
            )
        self.assertEqual(google2.call_count, 0)
        self.assertIsNotNone(stats2.error)
        self.assertEqual(out2, ["otro"])

    def test_breaker_threshold_and_success_reset(self):
        breaker = translator.GoogleCircuitBreaker()
        for _ in range(4):
            breaker.record_failure(0.0)
        self.assertFalse(breaker.is_open)
        breaker.record_success()
        self.assertEqual(breaker.failures, 0)
        for _ in range(4):
            breaker.record_failure(0.0)
        self.assertFalse(breaker.is_open)
        breaker.record_failure(0.0)
        self.assertTrue(breaker.is_open)
        with self.assertRaises(translator.GoogleCircuitOpenError):
            breaker.check()

    def test_pack_batches_respects_char_limit(self):
        texts = ["a" * 2000, "b" * 2000, "c" * 500]
        batches = translator.google_pack_batches(texts)
        self.assertEqual(batches, [[0, 1], [2]])
        for batch in batches:
            joined = SEP.join(texts[i] for i in batch)
            self.assertLessEqual(len(joined), translator.GOOGLE_MAX_CHUNK_CHARS)

    def test_split_batch(self):
        self.assertEqual(
            translator.google_split_batch("uno\n<<<|||>>>\ndos", 2), ["uno", "dos"]
        )
        self.assertEqual(
            translator.google_split_batch("  uno  ", 1), ["uno"]
        )
        self.assertIsNone(translator.google_split_batch("uno\n<<<|||>>>\ndos", 3))
        self.assertIsNone(translator.google_split_batch("", 1))


if __name__ == "__main__":
    unittest.main()

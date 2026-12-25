"""Pruebas de caché LRU y contador de uso con volcado diferido (Ola 2)."""
import json
import os
import shutil
import tempfile
import time
import unittest
import uuid
from collections import OrderedDict
from pathlib import Path
from unittest import mock

from src import translator


def _mkdtemp() -> Path:
    path = Path(tempfile.gettempdir()) / f"facilepub-cache-{os.getpid()}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


class _TranslatorStateMixin:
    """Guarda/restaura el estado global de translator.py que tocan estas pruebas."""

    STATE_NAMES = ()

    def save_state(self):
        self._saved = {name: getattr(translator, name) for name in self.STATE_NAMES}

    def restore_state(self):
        for name, value in self._saved.items():
            setattr(translator, name, value)


class CacheTests(_TranslatorStateMixin, unittest.TestCase):
    STATE_NAMES = (
        "GOOGLE_CACHE_FILE",
        "CACHE_MAX_ENTRIES",
        "CACHE_TRIM_TO",
        "CACHE_SAVE_INTERVAL_SECONDS",
        "_translation_cache",
        "_cache_loaded",
        "_cache_dirty",
        "_cache_last_save",
    )

    def setUp(self):
        self.tmp = _mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.save_state()
        self.addCleanup(self.restore_state)
        translator.GOOGLE_CACHE_FILE = self.tmp / "cache.json"
        translator.CACHE_MAX_ENTRIES = 5
        translator.CACHE_TRIM_TO = 3
        translator.CACHE_SAVE_INTERVAL_SECONDS = 9999
        translator._translation_cache = OrderedDict()
        translator._cache_loaded = True
        translator._cache_dirty = False
        translator._cache_last_save = time.monotonic()

    def test_deferred_write_until_flush(self):
        translator.cache_store("hola", "ES:hola")
        self.assertFalse((self.tmp / "cache.json").exists())
        self.assertEqual(translator.cache_lookup("hola"), "ES:hola")
        translator.flush_cache()
        self.assertTrue((self.tmp / "cache.json").exists())
        self.assertEqual(list(self.tmp.glob("*.tmp")), [])

    def test_lru_trim_keeps_most_recently_used(self):
        for i in range(1, 6):
            translator.cache_store(f"texto {i}", f"TR {i}")
        # "texto 1" se usa ahora: debe sobrevivir al recorte.
        self.assertEqual(translator.cache_lookup("texto 1"), "TR 1")
        translator.cache_store("texto 6", "TR 6")
        translator.flush_cache()

        data = json.loads((self.tmp / "cache.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data), 3)
        self.assertIsNone(translator.cache_lookup("texto 2"))
        self.assertIsNone(translator.cache_lookup("texto 3"))
        self.assertIsNone(translator.cache_lookup("texto 4"))
        self.assertEqual(translator.cache_lookup("texto 1"), "TR 1")
        self.assertEqual(translator.cache_lookup("texto 5"), "TR 5")
        self.assertEqual(translator.cache_lookup("texto 6"), "TR 6")

        # Recargar desde disco
        translator._cache_loaded = False
        translator._translation_cache = OrderedDict()
        self.assertEqual(translator.cache_lookup("texto 1"), "TR 1")
        self.assertIsNone(translator.cache_lookup("texto 2"))


class UsageTests(_TranslatorStateMixin, unittest.TestCase):
    STATE_NAMES = (
        "GOOGLE_USAGE_FILE",
        "USAGE_SAVE_INTERVAL_SECONDS",
        "_google_usage",
        "_usage_dirty",
        "_usage_last_save",
    )

    def setUp(self):
        self.tmp = _mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.save_state()
        self.addCleanup(self.restore_state)
        translator.GOOGLE_USAGE_FILE = self.tmp / "usage.json"
        translator.USAGE_SAVE_INTERVAL_SECONDS = 9999
        translator._google_usage = None
        translator._usage_dirty = False
        translator._usage_last_save = time.monotonic()

    def test_usage_is_throttled_and_flushed(self):
        translator.increment_google_request_count(1, 10)
        translator.increment_google_request_count(2, 25)
        self.assertFalse((self.tmp / "usage.json").exists())
        count, _, _ = translator.get_google_request_usage()
        self.assertEqual(count, 3)
        translator.flush_google_usage()
        data = json.loads((self.tmp / "usage.json").read_text(encoding="utf-8"))
        self.assertEqual(data["count"], 3)
        self.assertEqual(data["chars"], 35)
        self.assertEqual(list(self.tmp.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()

"""Integración Hito 2: worker de novela ligera y apertura desde la App.

Google y el diálogo se sustituyen por dobles; no se llama a redes ni se usan
claves reales.
"""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

from ebooklib import epub
from PySide6.QtWidgets import QApplication, QDialog

from src import gui_pyside
from src import light_novel_dialog
from src.light_novel_core import resolve_preset
from src.light_novel_dialog import LightNovelSelection
from src.light_novel_epub import extract_light_novel
from src.gui_pyside import TranslatorWorker, WorkerSignals
from src.results import STATUS_CANCELLED, STATUS_DONE, STATUS_FAILED, STATUS_PARTIAL


def _make_epub(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("facilepub-ln-integration")
    book.set_title("第一章")
    book.set_language("ja")
    book.add_author("Autora de Prueba")
    chapter = epub.EpubHtml(title="第一章", file_name="chap_01.xhtml", lang="ja")
    chapter.content = (
        "<html><head><title>Cap 1</title></head><body>"
        "<h1>第一章</h1><p>「こんにちは」</p><p>彼は歩いた。</p>"
        "</body></html>"
    )
    book.add_item(chapter)
    book.toc = (epub.Link("chap_01.xhtml", "第一章", "c1"),)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book, {"version": "3.0"})


def fake_google(texts, *args, **kwargs):
    stats = kwargs.get("stats")
    if stats is not None:
        stats.total = len(texts)
        stats.failed = 0
        stats.cancelled = False
    return [f"Traducción {i + 1}" for i in range(len(texts))]


class FakeSecretStore:
    def __init__(self, data=None):
        self.data = dict(data or {})

    def get(self, provider):
        return self.data.get(provider)

    def set(self, provider, value):
        self.data[provider] = value

    def delete(self, provider):
        return self.data.pop(provider, None) is not None

    def masked(self, provider):
        value = self.data.get(provider)
        return ("••••" + value[-4:]) if value else None


class WorkerLightNovelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(tempfile.gettempdir()) / f"facilepub-ln-integ-{os.getpid()}-{uuid.uuid4().hex}"
        self.tmp.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.source = self.tmp / "novela.epub"
        _make_epub(self.source)

    def test_worker_uses_light_novel_pipeline_for_google_100(self):
        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": True,
            "output_custom_dirs": [],
            "output_custom_enabled": [],
            "source_languages": {str(self.source): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 1.0,
            },
        }
        signals = WorkerSignals()
        received = []
        logs = []
        signals.finished.connect(received.append)
        signals.log.connect(lambda message, color: logs.append(message))
        worker = TranslatorWorker([str(self.source)], options, signals)
        with mock.patch("src.light_novel_pipeline.translate_text_to_spanish", side_effect=fake_google), \
             mock.patch.object(gui_pyside, "translate_epub", side_effect=AssertionError("no debe usar el modo clásico")):
            worker.run()
        self.assertEqual(len(received), 1)
        batch = received[0]
        self.assertEqual(batch.status, STATUS_DONE)
        self.assertEqual(batch.files[0].status, STATUS_DONE)
        output = self.tmp / "novela_es.epub"
        self.assertTrue(output.is_file())
        self.assertTrue(any("Uso real de IA: 0 llamadas" in line for line in logs))
        self.assertEqual(extract_light_novel(str(output)).title, "Traducción 1")


    def test_worker_falls_back_to_writable_output_dir(self):
        bad_dir = self.tmp / "salida_no_utilizable"
        bad_dir.write_text("x", encoding="utf-8")
        fallback = self.tmp / "salida_respaldo"
        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": False,
            "output_custom_dirs": [str(bad_dir)],
            "output_custom_enabled": [True],
            "fallback_output_dirs": [str(fallback)],
            "source_languages": {str(self.source): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 1.0,
            },
        }
        signals = WorkerSignals()
        received = []
        logs = []
        signals.finished.connect(received.append)
        signals.log.connect(lambda message, color: logs.append(message))
        worker = TranslatorWorker([str(self.source)], options, signals)
        with mock.patch(
            "src.light_novel_pipeline.translate_text_to_spanish",
            side_effect=fake_google,
        ):
            worker.run()
        batch = received[0]
        result = batch.files[0]
        output = (fallback / "novela_es.epub").resolve()
        self.assertEqual(Path(result.output_path), output)
        self.assertTrue(output.is_file())
        self.assertEqual(result.status, STATUS_PARTIAL)
        self.assertEqual(batch.status, STATUS_PARTIAL)
        self.assertTrue(any("carpeta alternativa" in line for line in logs))
        self.assertTrue(any("No se puede usar la carpeta de salida" in line for line in logs))
        self.assertIn("No se pudo escribir en", result.error or "")

    def test_worker_does_not_start_pipeline_without_writable_output(self):
        bad_dir = self.tmp / "salida_no_utilizable"
        bad_dir.write_text("x", encoding="utf-8")
        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": False,
            "output_custom_dirs": [str(bad_dir)],
            "output_custom_enabled": [True],
            "fallback_output_dirs": [],
            "source_languages": {str(self.source): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 1.0,
            },
        }
        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker([str(self.source)], options, signals)
        with mock.patch(
            "src.light_novel_pipeline.run_light_novel_translation"
        ) as run_pipeline:
            worker.run()
        run_pipeline.assert_not_called()
        result = received[0].files[0]
        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("No hay una carpeta de salida válida", result.error or "")

    def test_worker_rejects_output_path_too_long(self):
        if os.name != "nt":
            self.skipTest("El límite de ruta de 260 caracteres es específico de Windows")
        fallback = self.tmp / "corta"
        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": False,
            "output_custom_dirs": [],
            "output_custom_enabled": [],
            "fallback_output_dirs": [],
            "source_languages": {str(self.source): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 1.0,
            },
        }
        worker = TranslatorWorker(
            [str(self.source)], options, WorkerSignals()
        )
        ok, reason = worker._validate_output_dir(
            fallback, "N" * 250 + ".epub"
        )
        self.assertFalse(ok)
        self.assertIn("límite de Windows", reason)

    def test_worker_shares_budget_across_files(self):
        from types import SimpleNamespace

        second = self.tmp / "novela2.epub"
        _make_epub(second)
        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": True,
            "output_custom_dirs": [],
            "output_custom_enabled": [],
            "source_languages": {str(self.source): "Japanese", str(second): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 0.10,
            },
        }
        seen_budgets = []

        def fake_pipeline(input_file, output_path, config, **kwargs):
            seen_budgets.append(kwargs.get("max_budget_usd"))
            Path(output_path).write_bytes(b"epub-falso")
            cost = 0.06 if len(seen_budgets) == 1 else 0.04
            return SimpleNamespace(
                status=STATUS_DONE,
                error=None,
                total=1,
                failed=0,
                report=SimpleNamespace(total_usd=cost),
            )

        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker(
            [str(self.source), str(second)], options, signals
        )
        with mock.patch(
            "src.light_novel_pipeline.run_light_novel_translation",
            side_effect=fake_pipeline,
        ):
            worker.run()
        batch = received[0]
        self.assertEqual(batch.status, STATUS_DONE)
        self.assertEqual(len(seen_budgets), 2)
        self.assertAlmostEqual(seen_budgets[0], 0.10)
        self.assertAlmostEqual(seen_budgets[1], 0.04)
        self.assertTrue((self.tmp / "novela_es.epub").is_file())
        self.assertTrue((self.tmp / "novela2_es.epub").is_file())


    def test_worker_unlimited_budget_passes_none(self):
        from types import SimpleNamespace

        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": True,
            "output_custom_dirs": [],
            "output_custom_enabled": [],
            "source_languages": {str(self.source): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": None,
            },
        }
        seen = []

        def fake_pipeline(input_file, output_path, config, **kwargs):
            seen.append(kwargs.get("max_budget_usd"))
            Path(output_path).write_bytes(b"epub-falso")
            return SimpleNamespace(
                status=STATUS_DONE,
                error=None,
                total=1,
                failed=0,
                report=SimpleNamespace(total_usd=0.0),
            )

        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker([str(self.source)], options, signals)
        with mock.patch(
            "src.light_novel_pipeline.run_light_novel_translation",
            side_effect=fake_pipeline,
        ):
            worker.run()
        self.assertEqual(seen, [None])
        self.assertEqual(received[0].status, STATUS_DONE)

    def test_worker_mid_batch_cancel_marks_remaining_cancelled(self):
        from types import SimpleNamespace

        second = self.tmp / "novela2.epub"
        _make_epub(second)
        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": True,
            "output_custom_dirs": [],
            "output_custom_enabled": [],
            "source_languages": {str(self.source): "Japanese", str(second): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 1.0,
            },
        }
        calls = []
        worker_ref = []

        def fake_pipeline(input_file, output_path, config, **kwargs):
            calls.append(Path(input_file).name)
            if worker_ref:
                worker_ref[0]._stop_event.set()
            return SimpleNamespace(
                status=STATUS_CANCELLED,
                error="Cancelado por el usuario",
                total=0,
                failed=0,
                report=SimpleNamespace(total_usd=0.0),
            )

        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker(
            [str(self.source), str(second)], options, signals
        )
        worker_ref.append(worker)
        with mock.patch(
            "src.light_novel_pipeline.run_light_novel_translation",
            side_effect=fake_pipeline,
        ):
            worker.run()
        batch = received[0]
        self.assertEqual(batch.status, STATUS_CANCELLED)
        self.assertEqual(calls, ["novela.epub"])
        self.assertEqual(
            [result.status for result in batch.files],
            [STATUS_CANCELLED, STATUS_CANCELLED],
        )

    def test_worker_maps_partial_and_failed_light_novel_results(self):
        from types import SimpleNamespace

        second = self.tmp / "novela2.epub"
        _make_epub(second)
        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": True,
            "output_custom_dirs": [],
            "output_custom_enabled": [],
            "source_languages": {str(self.source): "Japanese", str(second): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 1.0,
            },
        }
        seen = []

        def fake_pipeline(input_file, output_path, config, **kwargs):
            seen.append(Path(input_file).name)
            if Path(input_file).name == "novela.epub":
                Path(output_path).write_bytes(b"epub-falso")
                return SimpleNamespace(
                    status=STATUS_PARTIAL,
                    error=None,
                    total=2,
                    failed=1,
                    report=SimpleNamespace(total_usd=0.01),
                )
            return SimpleNamespace(
                status=STATUS_FAILED,
                error="fallo simulado",
                total=2,
                failed=2,
                report=SimpleNamespace(total_usd=0.0),
            )

        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker(
            [str(self.source), str(second)], options, signals
        )
        with mock.patch(
            "src.light_novel_pipeline.run_light_novel_translation",
            side_effect=fake_pipeline,
        ):
            worker.run()
        batch = received[0]
        self.assertEqual(batch.status, STATUS_PARTIAL)
        self.assertEqual(
            [result.status for result in batch.files],
            [STATUS_PARTIAL, STATUS_FAILED],
        )
        self.assertEqual(batch.files[1].error, "fallo simulado")
        self.assertEqual(seen, ["novela.epub", "novela2.epub"])


    def test_worker_preserves_partial_error_mode_degradado(self):
        from types import SimpleNamespace

        config = resolve_preset("google_100", [])
        options = {
            "model": "Novela ligera",
            "output_same": True,
            "output_custom_dirs": [],
            "output_custom_enabled": [],
            "source_languages": {str(self.source): "Japanese"},
            "max_workers": 1,
            "light_novel": {
                "config": config,
                "provider_credentials": {},
                "provider_base_urls": {},
                "max_budget_usd": 1.0,
            },
        }
        message = "Se guardó el EPUB en modo degradado: fallaron funciones de IA sin respaldo."

        def fake_pipeline(input_file, output_path, config, **kwargs):
            Path(output_path).write_bytes(b"epub-falso")
            return SimpleNamespace(
                status=STATUS_PARTIAL,
                error=message,
                total=3,
                failed=0,
                report=SimpleNamespace(total_usd=0.0),
            )

        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker([str(self.source)], options, signals)
        with mock.patch(
            "src.light_novel_pipeline.run_light_novel_translation",
            side_effect=fake_pipeline,
        ):
            worker.run()
        batch = received[0]
        self.assertEqual(batch.status, STATUS_PARTIAL)
        self.assertEqual(batch.files[0].status, STATUS_PARTIAL)
        self.assertEqual(batch.files[0].error, message)


class AppLightNovelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(tempfile.gettempdir()) / f"facilepub-ln-app-{os.getpid()}-{uuid.uuid4().hex}"
        self.tmp.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.source = self.tmp / "novela.epub"
        _make_epub(self.source)
        self.store = FakeSecretStore(
            {
                "deepseek": "sk-prueba-deepseek-1234",
                "alibaba": "sk-prueba-alibaba-5678",
                "gemini": "",
            }
        )
        self.patches = [
            mock.patch.object(gui_pyside, "get_google_request_usage", return_value=(0, 200000, "2026-01-01")),
            mock.patch.object(Path, "home", return_value=self.tmp),
        ]
        for patch in self.patches:
            patch.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def make_app(self):
        app = gui_pyside.App(secret_store=self.store)
        self.addCleanup(self._close_app, app)
        return app

    @staticmethod
    def _close_app(app):
        app.current_worker = None
        app._closing = True
        try:
            app.close()
            app.deleteLater()
            QApplication.processEvents()
        except Exception:
            pass

    def test_button_enabled_only_with_files(self):
        app = self.make_app()
        self.assertFalse(app.light_novel_btn.isEnabled())
        app.file_paths.append(str(self.source))
        app._set_controls_enabled(True)
        self.assertTrue(app.light_novel_btn.isEnabled())
        app.file_paths.clear()
        app._set_controls_enabled(True)
        self.assertFalse(app.light_novel_btn.isEnabled())

    def test_cached_japanese_label_is_normalized_for_light_novel(self):
        app = self.make_app()
        key = app._analysis_key(str(self.source))
        self.assertIsNotNone(key)
        with app._analysis_lock:
            app._analysis_cache[key] = {"lang": "日本語 (JA)", "chars": 100}
        self.assertEqual(app._light_novel_source_language(str(self.source)), "Japanese")

    def test_usable_providers_require_key_and_alibaba_base_url(self):
        app = self.make_app()
        app.ai_provider_settings = {}
        usable, credentials, base_urls = app._collect_usable_ai_providers()
        self.assertEqual(usable, ["deepseek"])
        self.assertIn("deepseek", credentials)
        self.assertNotIn("alibaba", usable)
        app.ai_provider_settings = {
            "alibaba": {"base_url": "https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1"}
        }
        usable, credentials, base_urls = app._collect_usable_ai_providers()
        self.assertEqual(usable, ["alibaba", "deepseek"])
        self.assertEqual(
            base_urls["alibaba"],
            "https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1",
        )

    def test_open_light_novel_builds_options_and_persists_non_secret_config(self):
        app = self.make_app()
        app.file_paths.append(str(self.source))
        app.ai_provider_settings = {
            "alibaba": {"base_url": "https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1"}
        }
        config = resolve_preset(
            "hybrid_balanced", ["deepseek", "alibaba"], preferred_provider="deepseek"
        )
        fake_selection = LightNovelSelection(
            config=config,
            preferred_provider="deepseek",
            max_budget_usd=None,
            estimate_usd=0.0123,
            custom=False,
        )
        dialog_calls = []

        class FakeDialog:
            def __init__(self, parent, **kwargs):
                dialog_calls.append(kwargs)

            def exec_(self):
                return QDialog.Accepted

            def selection(self):
                return fake_selection

        worker_calls = []

        class FakeWorker:
            def __init__(self, files, options, signals):
                self.files = files
                self.options = options
                self.signals = signals
                self.started = False
                worker_calls.append(self)

            def start(self):
                self.started = True

        with mock.patch.object(light_novel_dialog, "LightNovelDialog", FakeDialog), \
             mock.patch.object(gui_pyside, "TranslatorWorker", FakeWorker):
            app.open_light_novel()

        self.assertEqual(len(dialog_calls), 1)
        dialog_kwargs = dialog_calls[0]
        self.assertEqual(dialog_kwargs["configured_providers"], ["alibaba", "deepseek"])
        self.assertGreater(dialog_kwargs["book_stats"].characters, 0)
        self.assertIsNone(dialog_kwargs["saved_config"])
        self.assertIsNone(dialog_kwargs["max_budget_usd"])

        self.assertEqual(len(worker_calls), 1)
        worker = worker_calls[0]
        self.assertEqual(worker.files, [str(self.source)])
        self.assertTrue(worker.started)
        self.assertIs(app.current_worker, worker)
        light_options = worker.options["light_novel"]
        self.assertEqual(light_options["config"].preset_id, "hybrid_balanced")
        self.assertIn("deepseek", light_options["provider_credentials"])
        self.assertEqual(
            light_options["provider_base_urls"]["alibaba"],
            "https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1",
        )
        # selection.max_budget_usd None significa "Sin límite".
        self.assertIsNone(light_options["max_budget_usd"])
        self.assertEqual(
            light_options["checkpoint_dir"],
            str(app.data_dir / "checkpoints"),
        )
        self.assertEqual(
            worker.options["fallback_output_dirs"][0],
            str(Path(gui_pyside.__file__).resolve().parents[1]),
        )
        self.assertIn(str(app.data_dir), worker.options["fallback_output_dirs"])
        self.assertEqual(app.light_novel_budget_usd, float("inf"))

        config_path = self.tmp / ".facilepub_config.json"
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["light_novel_config"]["preset_id"], "hybrid_balanced")
        self.assertEqual(saved["light_novel_preferred_provider"], "deepseek")
        self.assertEqual(saved["light_novel_budget_usd"], "unlimited")
        raw = config_path.read_text(encoding="utf-8")
        self.assertNotIn("sk-prueba-deepseek-1234", raw)
        self.assertNotIn("sk-prueba-alibaba-5678", raw)

    def test_unlimited_budget_marker_roundtrips(self):
        config = resolve_preset("google_100", [])
        config_path = self.tmp / ".facilepub_config.json"
        config_path.write_text(
            json.dumps(
                {
                    "light_novel_config": config.to_dict(),
                    "light_novel_preferred_provider": "alibaba",
                    "light_novel_budget_usd": "unlimited",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        app = self.make_app()
        self.assertEqual(app.light_novel_budget_usd, float("inf"))
        self.assertEqual(app.light_novel_preferred_provider, "alibaba")
        self.assertEqual(app.light_novel_config["preset_id"], "google_100")
        app.save_preferences()
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["light_novel_budget_usd"], "unlimited")

    def test_open_light_novel_rejects_pdf_in_batch(self):
        app = self.make_app()
        pdf = self.tmp / "extra.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        app.file_paths.extend([str(self.source), str(pdf)])
        with mock.patch.object(gui_pyside.QMessageBox, "warning") as warning:
            app.open_light_novel()
        warning.assert_called_once()
        self.assertIsNone(app.current_worker)


if __name__ == "__main__":
    unittest.main()

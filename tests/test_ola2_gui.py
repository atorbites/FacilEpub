"""Pruebas de las mejoras de la Ola 2 en la GUI (análisis, preview, arranque)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from ebooklib import epub
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

from src import gui_pyside
from src.epub_viewer import extract_epub_content, get_epub_metadata


def _mkdtemp() -> Path:
    path = Path(tempfile.gettempdir()) / f"facilepub-ola2-{os.getpid()}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


# Texto japonés de dominio público (Natsume Sōseki, «吾輩は猫である»).
JAPANESE_TEXT = (
    "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"
    "何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
    "吾輩はここで始めて人間というものを見た。しかもあとで聞くとそれは書生という"
    "人間中で一番獰悪な種族であったそうだ。この書生というのは時々我々を捕えて煮て食うという話である。"
)


def _make_japanese_epub(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("ola2-test")
    book.set_title("Libro de prueba")
    book.set_language("ja")
    chapter = epub.EpubHtml(title="Capítulo 1", file_name="chap_01.xhtml", lang="ja")
    chapter.content = (
        "<html><body>" + "".join(f"<p>{JAPANESE_TEXT}</p>" for _ in range(2)) + "</body></html>"
    )
    book.add_item(chapter)
    book.toc = (epub.Link("chap_01.xhtml", "Capítulo 1", "chap1"),)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book, {"version": "3.0"})


class HelperFunctionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_analyze_document_detects_japanese_and_counts_chars(self):
        path = self.tmp / "novela.epub"
        _make_japanese_epub(path)
        result = gui_pyside.analyze_document(str(path))
        self.assertEqual(result["lang"], "日本語 (JA)")
        self.assertGreater(result["chars"], 200)
        self.assertEqual(result["chars"], gui_pyside.count_document_characters(str(path)))

    def test_langdetect_calls_are_serialized(self):
        state = {"active": 0, "max": 0}
        lock = threading.Lock()

        def fake_detect(sample):
            with lock:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.03)
            with lock:
                state["active"] -= 1
            return "ja"

        with mock.patch.object(gui_pyside, "detect", side_effect=fake_detect):
            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(gui_pyside._detect_language_code, ["x"] * 4))
        self.assertEqual(results, ["ja"] * 4)
        self.assertEqual(state["max"], 1)

    def test_viewer_reuses_book_for_content_and_metadata(self):
        path = self.tmp / "libro.epub"
        _make_japanese_epub(path)
        book = epub.read_epub(str(path))
        reader_calls = []
        real_read = epub.read_epub

        def counting_read(*args, **kwargs):
            reader_calls.append(args)
            return real_read(*args, **kwargs)

        with mock.patch.object(epub, "read_epub", side_effect=counting_read):
            title, chapters = extract_epub_content(str(path), book=book)
            metadata = get_epub_metadata(str(path), book=book)
        self.assertEqual(reader_calls, [])
        self.assertEqual(len(chapters), 1)
        self.assertEqual(metadata.get("language"), "ja")

    def test_estimate_google_requests_reflects_batching(self):
        text = gui_pyside.estimate_google_request_usage(120_000)
        n = int(text.split("≈")[1].split()[0])
        self.assertGreater(n, 10)
        self.assertLess(n, 60)


class AppOla2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = _mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.patches = [
            mock.patch.object(
                gui_pyside, "get_google_request_usage", return_value=(0, 200000, "2026-01-01")
            ),
            mock.patch.object(Path, "home", return_value=self.tmp),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])
        self.window = gui_pyside.App()

    def tearDown(self):
        try:
            self.window.current_worker = None
            self.window._shutdown_analysis_pool()
            self.window.hide()
            self.window.deleteLater()
            self.qapp.processEvents()
        except Exception:
            pass

    def _wait_until(self, predicate, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.qapp.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.qapp.processEvents()
        return predicate()

    def test_model_combo_defaults_to_google_and_includes_ollama(self):
        self.assertEqual(self.window.model_combo.currentText(), "Google")
        self.assertGreaterEqual(self.window.model_combo.findText("Ollama"), 0)

    def test_startup_does_not_probe_ollama_synchronously(self):
        with mock.patch("src.ollama_translator.check_ollama_available") as check:
            win = gui_pyside.App()
            self.assertEqual(check.call_count, 0)
            win._shutdown_analysis_pool()
            win.deleteLater()
            self.qapp.processEvents()

    def test_long_filename_elides_without_widening_layout(self):
        label = gui_pyside._ElidedLabel("No file selected")
        self.addCleanup(label.deleteLater)
        label.show()
        label.resize(140, 24)
        self.qapp.processEvents()
        full = "Selected: " + "N" * 300
        label.setText(full)
        self.qapp.processEvents()
        self.assertEqual(label.toolTip(), full)
        self.assertEqual(
            label.sizePolicy().horizontalPolicy(),
            gui_pyside.QSizePolicy.Ignored,
        )
        self.assertEqual(label.minimumSizeHint().width(), 0)
        self.assertLessEqual(label.sizeHint().width(), 280)
        self.assertNotEqual(label.text(), full)

    def test_long_file_name_does_not_widen_tree_column(self):
        long_path = self.tmp / ("N" * 120 + ".epub")
        long_path.write_bytes(b"x")
        before = self.window.doc_tree.columnWidth(0)
        with mock.patch.object(
            gui_pyside,
            "analyze_document",
            return_value={"lang": "日本語 (JA)", "chars": 1},
        ):
            self.window.add_file_to_list(str(long_path))
            self.assertTrue(
                self._wait_until(lambda: not self.window._analysis_pending)
            )
        item = self.window.doc_tree.topLevelItem(0)
        self.assertIsNotNone(item)
        self.assertEqual(item.toolTip(0), str(long_path))
        self.assertEqual(self.window.doc_tree.columnWidth(0), before)
        self.assertEqual(
            self.window.doc_tree.textElideMode(),
            gui_pyside.Qt.TextElideMode.ElideMiddle,
        )
        self.assertIsInstance(self.window.file_label, gui_pyside._ElidedLabel)

    def test_analysis_is_cached_and_not_repeated(self):
        f1 = self.tmp / "uno.epub"
        f2 = self.tmp / "dos.epub"
        f1.write_bytes(b"x")
        f2.write_bytes(b"x")
        calls = []

        def fake_analyze(path):
            calls.append(path)
            return {"lang": "日本語 (JA)", "chars": 1234}

        with mock.patch.object(gui_pyside, "analyze_document", side_effect=fake_analyze):
            self.window.add_file_to_list(str(f1))
            self.assertTrue(self._wait_until(lambda: not self.window._analysis_pending))
            self.assertTrue(
                self._wait_until(
                    lambda: "日本語 (JA)"
                    in (self.window.doc_tree.topLevelItem(0).text(1) or "")
                )
            )
            self.assertEqual(calls, [str(f1)])
            self.assertEqual(
                self.window._analysis_language_for_path(str(f1)), "日本語 (JA)"
            )

            self.window.add_file_to_list(str(f2))
            self.assertTrue(self._wait_until(lambda: not self.window._analysis_pending))
            self.assertTrue(
                self._wait_until(
                    lambda: "日本語 (JA)"
                    in (self.window.doc_tree.topLevelItem(1).text(1) or "")
                )
            )
            self.assertEqual(sorted(calls), sorted([str(f1), str(f2)]))

            # Reordenar y reconstruir el árbol no debe reanalizar lo ya cacheado.
            self.window.file_paths.reverse()
            self.window.refresh_doc_tree()
            self.assertTrue(self._wait_until(lambda: not self.window._analysis_pending))
            self.assertEqual(len(calls), 2)
            self.assertIn("日本語 (JA)", self.window.doc_tree.topLevelItem(0).text(1))
            self.assertIn("日本語 (JA)", self.window.doc_tree.topLevelItem(1).text(1))

    def test_add_files_refreshes_tree_once(self):
        files = [str(self.tmp / "a.epub"), str(self.tmp / "b.epub")]
        for f in files:
            Path(f).write_bytes(b"x")
        with mock.patch.object(
            QFileDialog, "getOpenFileNames", return_value=(files, "")
        ), mock.patch.object(gui_pyside.App, "refresh_doc_tree") as refresh:
            self.window.add_files()
        self.assertEqual(refresh.call_count, 1)
        self.assertEqual(self.window.file_paths, files)

    def test_preview_runs_in_background_and_resets(self):
        self.window.file_paths = [str(self.tmp / "libro.epub")]
        payloads = []
        self.window.signals.preview.disconnect()
        original_show = self.window.show_preview_dialog

        def capture(payload):
            payloads.append(payload)
            original_show(payload)

        self.window.signals.preview.connect(capture)

        def slow_preview(path):
            time.sleep(0.15)
            return "Texto de muestra suficientemente largo para la prueba."

        with mock.patch.object(
            self.window, "get_preview_text", side_effect=slow_preview
        ), mock.patch.object(
            gui_pyside, "translate_text_to_spanish", return_value=["TRADUCCIÓN"]
        ) as translate, mock.patch.object(
            gui_pyside, "_detect_language_code", return_value="es"
        ), mock.patch.object(QDialog, "exec", return_value=0):
            t0 = time.monotonic()
            self.window.start_preview()
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.1)
            self.assertFalse(self.window.preview_btn.isEnabled())
            self.assertTrue(self._wait_until(lambda: len(payloads) == 1))

        self.assertEqual(payloads[0]["original"], "Texto de muestra suficientemente largo para la prueba.")
        self.assertIn("translations", payloads[0])
        self.assertGreaterEqual(translate.call_count, 1)
        self.assertFalse(self.window._preview_running)
        self.assertTrue(self.window.preview_btn.isEnabled())


if __name__ == "__main__":
    unittest.main()

"""Pruebas headless del ciclo de vida de la GUI (Ola 1)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

from PySide6.QtWidgets import QApplication, QMessageBox

import src.ollama_translator as ollama_translator
from src import gui_pyside
from src.results import (
    BatchResult,
    FileResult,
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARTIAL,
)


class _DummyEvent:
    def __init__(self):
        self.accepted = False
        self.ignored = False

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True


class _DummyWorker:
    def __init__(self, alive_after_join=False):
        self.cancelled = False
        self.join_timeouts = []
        self._alive = True
        self._alive_after_join = alive_after_join

    def is_alive(self):
        return self._alive

    def cancel(self):
        self.cancelled = True

    def join(self, timeout=None):
        self.join_timeouts.append(timeout)
        if not self._alive_after_join:
            self._alive = False


class GuiLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(tempfile.gettempdir()) / f"facilepub-gui-{os.getpid()}-{uuid.uuid4().hex}"
        self.tmp.mkdir(parents=True)
        self.patches = [
            mock.patch.object(ollama_translator, "check_ollama_available", return_value=False),
            mock.patch.object(
                gui_pyside, "get_google_request_usage", return_value=(0, 200000, "2026-01-01")
            ),
            mock.patch.object(Path, "home", return_value=self.tmp),
        ]
        for p in self.patches:
            p.start()
        self.window = gui_pyside.App()

    def tearDown(self):
        try:
            self.window.current_worker = None
            self.window.hide()
            self.window.deleteLater()
            self.qapp.processEvents()
        finally:
            for p in reversed(self.patches):
                p.stop()
            shutil.rmtree(self.tmp, ignore_errors=True)

    def _patched_dialogs(self):
        info = mock.patch.object(QMessageBox, "information")
        warn = mock.patch.object(QMessageBox, "warning")
        return info, warn

    def test_done_batch_shows_success_dialog(self):
        result = BatchResult(
            status=STATUS_DONE,
            files=[FileResult("a.epub", STATUS_DONE, output_path="a_es.epub")],
        )
        info_patch, warn_patch = self._patched_dialogs()
        with info_patch as info, warn_patch as warn:
            self.window.current_worker = _DummyWorker()
            self.window.on_finished(result)
        info.assert_called_once()
        warn.assert_not_called()
        self.assertIn("con éxito", info.call_args[0][2])
        self.assertIsNone(self.window.current_worker)
        self.assertFalse(self.window.cancel_btn.isEnabled())

    def test_cancelled_batch_does_not_report_success(self):
        result = BatchResult(
            status=STATUS_CANCELLED,
            files=[FileResult("a.epub", STATUS_CANCELLED, error="Cancelado por el usuario")],
            cancelled=True,
        )
        info_patch, warn_patch = self._patched_dialogs()
        with info_patch as info, warn_patch as warn:
            self.window.current_worker = _DummyWorker()
            self.window.on_finished(result)
        info.assert_called_once()
        warn.assert_not_called()
        msg = info.call_args[0][2]
        self.assertIn("cancelada", msg.lower())
        self.assertNotIn("éxito", msg.lower())

    def test_partial_batch_uses_warning(self):
        result = BatchResult(
            status=STATUS_PARTIAL,
            files=[
                FileResult("a.epub", STATUS_DONE, output_path="a_es.epub"),
                FileResult("b.epub", STATUS_FAILED, error="fallo B"),
            ],
        )
        info_patch, warn_patch = self._patched_dialogs()
        with info_patch as info, warn_patch as warn:
            self.window.current_worker = _DummyWorker()
            self.window.on_finished(result)
        warn.assert_called_once()
        info.assert_not_called()
        msg = warn.call_args[0][2]
        self.assertIn("b.epub", msg)
        self.assertNotIn("éxito", msg.lower())

    def test_failed_batch_uses_warning(self):
        result = BatchResult(
            status=STATUS_FAILED,
            files=[FileResult("a.epub", STATUS_FAILED, error="boom")],
        )
        info_patch, warn_patch = self._patched_dialogs()
        with info_patch as info, warn_patch as warn:
            self.window.current_worker = _DummyWorker()
            self.window.on_finished(result)
        warn.assert_called_once()
        info.assert_not_called()
        self.assertNotIn("éxito", warn.call_args[0][2].lower())

    def test_cancel_keeps_controls_disabled_until_finished(self):
        worker = _DummyWorker()
        self.window.current_worker = worker
        # Simula el estado real durante una traducción: controles congelados.
        self.window._set_controls_enabled(False)
        self.window.cancel_btn.setEnabled(True)
        self.window.cancel_translation()
        self.assertTrue(worker.cancelled)
        self.assertFalse(self.window.translate_btn.isEnabled())
        self.assertFalse(self.window.add_files_btn.isEnabled())
        self.assertFalse(self.window.cancel_btn.isEnabled())

    def test_second_start_is_rejected_while_worker_active(self):
        self.window.current_worker = _DummyWorker()
        with mock.patch.object(QMessageBox, "warning") as warn:
            self.window.start_translation()
        warn.assert_called_once()
        self.window.current_worker = None

    def test_close_event_asks_and_cancels_running_worker(self):
        worker = _DummyWorker(alive_after_join=False)
        self.window.current_worker = worker
        event = _DummyEvent()
        with mock.patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ) as question, mock.patch.object(QMessageBox, "information") as info:
            self.window.closeEvent(event)
        question.assert_called_once()
        self.assertTrue(worker.cancelled)
        self.assertEqual(worker.join_timeouts, [5.0])
        self.assertTrue(event.accepted)
        self.assertFalse(event.ignored)
        info.assert_not_called()
        self.window._closing = False

    def test_close_event_declined_keeps_app_open(self):
        worker = _DummyWorker()
        self.window.current_worker = worker
        event = _DummyEvent()
        with mock.patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.No
        ):
            self.window.closeEvent(event)
        self.assertTrue(event.ignored)
        self.assertFalse(event.accepted)
        self.assertFalse(worker.cancelled)
        self.window.current_worker = None

    def test_close_event_warns_when_worker_does_not_stop_in_time(self):
        worker = _DummyWorker(alive_after_join=True)
        self.window.current_worker = worker
        event = _DummyEvent()
        with mock.patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ), mock.patch.object(QMessageBox, "information") as info:
            self.window.closeEvent(event)
        info.assert_called_once()
        self.assertTrue(event.accepted)
        self.window._closing = False
        self.window.current_worker = None

    def test_invalid_finish_payload_is_not_success(self):
        info_patch, warn_patch = self._patched_dialogs()
        with info_patch as info, warn_patch as warn:
            self.window.current_worker = _DummyWorker()
            self.window.on_finished("batch_done")
        warn.assert_called_once()
        info.assert_not_called()
        self.assertNotIn("éxito", warn.call_args[0][2].lower())

    def test_on_finished_ignored_while_closing(self):
        self.window._closing = True
        result = BatchResult(
            status=STATUS_DONE,
            files=[FileResult("a.epub", STATUS_DONE, output_path="a_es.epub")],
        )
        info_patch, warn_patch = self._patched_dialogs()
        with info_patch as info, warn_patch as warn:
            self.window.current_worker = _DummyWorker()
            self.window.on_finished(result)
        info.assert_not_called()
        warn.assert_not_called()
        self.assertIsNone(self.window.current_worker)
        self.window._closing = False

    def test_apply_ollama_status_updates_labels(self):
        self.window._apply_ollama_status(
            {
                "available": True,
                "error": None,
                "models": {
                    "qwen2.5:14b": {"installed": False, "vram": "~16-20GB"},
                    "qwen2.5:7b": {"installed": True, "vram": "~8-10GB"},
                },
            }
        )
        self.assertIn("Conectado", self.window.ollama_status_label.text())
        self.assertIn("Instalado", self.window.ollama_qwen_7b_status_label.text())
        self.assertEqual(self.window.ollama_qwen_model_combo.currentText(), "qwen2.5:7b")


if __name__ == "__main__":
    unittest.main()

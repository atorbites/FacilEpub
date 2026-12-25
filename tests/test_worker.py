"""Pruebas del worker por archivos y de los estados de lote (Ola 1)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

from PySide6.QtWidgets import QApplication

from src import gui_pyside
from src.gui_pyside import TranslatorWorker, WorkerSignals
from src.results import (
    BatchResult,
    TranslationOutcome,
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARTIAL,
)


def _mkdtemp() -> Path:
    path = Path(tempfile.gettempdir()) / f"facilepub-worker-{os.getpid()}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def _options(files, **overrides):
    options = {
        'model': 'Argos',
        'output_same': True,
        'output_custom_dirs': [],
        'output_custom_enabled': [],
        'source_languages': {str(f): 'English' for f in files},
        'max_workers': 1,
    }
    options.update(overrides)
    return options


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = _mkdtemp()
        self.files = []
        for name in ("a.epub", "b.epub"):
            p = self.tmp / name
            p.write_bytes(b"not a real epub")
            self.files.append(p)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, files=None, options=None):
        files = files or self.files
        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker([str(f) for f in files], options or _options(files), signals)
        worker.run()
        self.assertEqual(len(received), 1)
        return worker, received[0]

    def test_one_failure_does_not_abort_the_batch(self):
        calls = []

        def fake_translate(input_file, output_path, **kwargs):
            calls.append(Path(input_file).name)
            if Path(input_file).name == "a.epub":
                return TranslationOutcome(status=STATUS_FAILED, error="fallo simulado A")
            Path(str(output_path)).write_bytes(b"output")
            return TranslationOutcome(
                status=STATUS_DONE, output_path=str(output_path), total=1, failed=0
            )

        with mock.patch.object(gui_pyside, "translate_epub", side_effect=fake_translate):
            _, batch = self._run()

        self.assertIsInstance(batch, BatchResult)
        self.assertEqual(batch.status, STATUS_PARTIAL)
        self.assertEqual(calls, ["a.epub", "b.epub"])
        self.assertEqual([f.status for f in batch.files], [STATUS_FAILED, STATUS_DONE])
        self.assertEqual(batch.files[0].error, "fallo simulado A")
        self.assertTrue((self.tmp / "b_es.epub").is_file())
        self.assertFalse((self.tmp / "a_es.epub").exists())

    def test_cancel_before_start_marks_all_files_cancelled(self):
        calls = []

        def fake_translate(*args, **kwargs):
            calls.append(args)
            return TranslationOutcome(status=STATUS_DONE)

        signals = WorkerSignals()
        received = []
        signals.finished.connect(received.append)
        worker = TranslatorWorker([str(f) for f in self.files], _options(self.files), signals)
        worker._stop_event.set()
        with mock.patch.object(gui_pyside, "translate_epub", side_effect=fake_translate):
            worker.run()

        self.assertEqual(calls, [])
        batch = received[0]
        self.assertEqual(batch.status, STATUS_CANCELLED)
        self.assertTrue(all(f.status == STATUS_CANCELLED for f in batch.files))
        self.assertTrue(batch.cancelled)

    def test_cancel_during_first_file_skips_the_next(self):
        calls = []

        def fake_translate(input_file, output_path, **kwargs):
            calls.append(Path(input_file).name)
            stop_event = kwargs.get("stop_event")
            if stop_event is not None:
                stop_event.set()
            return TranslationOutcome(
                status=STATUS_CANCELLED, error="Cancelado por el usuario"
            )

        with mock.patch.object(gui_pyside, "translate_epub", side_effect=fake_translate):
            _, batch = self._run()

        self.assertEqual(calls, ["a.epub"])
        self.assertEqual(batch.status, STATUS_CANCELLED)
        self.assertTrue(all(f.status == STATUS_CANCELLED for f in batch.files))

    def test_done_outcome_without_output_file_is_failed(self):
        def fake_translate(input_file, output_path, **kwargs):
            # Dice "done" pero no escribe el archivo: el worker no debe confiar.
            return TranslationOutcome(
                status=STATUS_DONE, output_path=str(output_path), total=1, failed=0
            )

        with mock.patch.object(gui_pyside, "translate_epub", side_effect=fake_translate):
            _, batch = self._run(files=[self.files[0]])

        self.assertEqual(batch.status, STATUS_FAILED)
        self.assertIn(
            "no se encontró el archivo de salida", batch.files[0].error.lower()
        )

    def test_unsupported_file_type_is_failed(self):
        txt = self.tmp / "nota.txt"
        txt.write_text("hola", encoding="utf-8")
        calls = []
        with mock.patch.object(
            gui_pyside, "translate_epub", side_effect=lambda *a, **k: calls.append(a)
        ):
            _, batch = self._run(files=[txt])

        self.assertEqual(calls, [])
        self.assertEqual(batch.status, STATUS_FAILED)
        self.assertIn("no soportado", batch.files[0].error.lower())

    def test_no_output_directory_is_failed(self):
        options = _options([self.files[0]], output_same=False)
        calls = []
        with mock.patch.object(
            gui_pyside, "translate_epub", side_effect=lambda *a, **k: calls.append(a)
        ):
            _, batch = self._run(files=[self.files[0]], options=options)

        self.assertEqual(calls, [])
        self.assertEqual(batch.status, STATUS_FAILED)
        self.assertIn("carpeta de salida", batch.files[0].error.lower())


if __name__ == "__main__":
    unittest.main()

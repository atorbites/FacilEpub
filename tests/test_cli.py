"""Pruebas de los códigos de salida y mensajes del CLI (Ola 1)."""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

from src import main as cli
from src.results import (
    TranslationOutcome,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARTIAL,
)


def _mkdtemp() -> Path:
    path = Path(tempfile.gettempdir()) / f"facilepub-cli-{os.getpid()}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, argv):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), \
             mock.patch.object(cli, "detect_document_language", return_value="English"):
            rc = cli.main_cli()
        return rc, out.getvalue()

    def test_no_input_returns_2(self):
        rc, out = self._run(["facilepub"])
        self.assertEqual(rc, 2)
        self.assertIn("Please provide an input file", out)

    def test_missing_file_returns_1(self):
        rc, out = self._run(["facilepub", str(self.tmp / "no.existe.epub")])
        self.assertEqual(rc, 1)
        self.assertIn("does not exist", out)

    def test_unsupported_type_returns_1(self):
        path = self.tmp / "nota.txt"
        path.write_text("hola", encoding="utf-8")
        rc, out = self._run(["facilepub", str(path)])
        self.assertEqual(rc, 1)
        self.assertIn("Unsupported file type", out)

    def test_epub_success_returns_0(self):
        src = self.tmp / "libro.epub"
        src.write_bytes(b"input")
        out_path = self.tmp / "libro_es.epub"

        def fake_translate(input_file, output_path, **kwargs):
            Path(output_path).write_bytes(b"fake-epub")
            return TranslationOutcome(
                status=STATUS_DONE, output_path=str(output_path), total=2, failed=0
            )

        with mock.patch.object(cli, "translate_epub", side_effect=fake_translate):
            rc, out = self._run(["facilepub", str(src)])

        self.assertEqual(rc, 0)
        self.assertIn("completed successfully", out)
        self.assertTrue(out_path.is_file())

    def test_epub_failed_returns_1_without_success_message(self):
        src = self.tmp / "libro.epub"
        src.write_bytes(b"input")

        def fake_translate(input_file, output_path, **kwargs):
            return TranslationOutcome(status=STATUS_FAILED, error="fallo del motor")

        with mock.patch.object(cli, "translate_epub", side_effect=fake_translate):
            rc, out = self._run(["facilepub", str(src)])

        self.assertEqual(rc, 1)
        self.assertNotIn("completed successfully", out)
        self.assertIn("fallo del motor", out)
        self.assertFalse((self.tmp / "libro_es.epub").exists())

    def test_epub_partial_returns_2(self):
        src = self.tmp / "libro.epub"
        src.write_bytes(b"input")

        def fake_translate(input_file, output_path, **kwargs):
            Path(output_path).write_bytes(b"fake-epub")
            return TranslationOutcome(
                status=STATUS_PARTIAL,
                output_path=str(output_path),
                total=4,
                failed=1,
                error="Traducción parcial: 1 de 4 segmentos quedaron sin traducir.",
            )

        with mock.patch.object(cli, "translate_epub", side_effect=fake_translate):
            rc, out = self._run(["facilepub", str(src)])

        self.assertEqual(rc, 2)
        self.assertNotIn("completed successfully", out)
        self.assertIn("partial", out.lower())
        self.assertTrue((self.tmp / "libro_es.epub").is_file())

    def test_epub_done_without_output_file_returns_1(self):
        src = self.tmp / "libro.epub"
        src.write_bytes(b"input")

        def fake_translate(input_file, output_path, **kwargs):
            # Dice "done" pero no crea el archivo: el CLI no debe cantar éxito.
            return TranslationOutcome(
                status=STATUS_DONE, output_path=str(output_path), total=1, failed=0
            )

        with mock.patch.object(cli, "translate_epub", side_effect=fake_translate):
            rc, out = self._run(["facilepub", str(src)])

        self.assertEqual(rc, 1)
        self.assertNotIn("completed successfully", out)
        self.assertIn("no se encontró el archivo de salida", out.lower())

    def test_pdf_without_text_returns_1(self):
        src = self.tmp / "documento.pdf"
        src.write_bytes(b"%PDF-falso")
        with mock.patch.object(cli, "extract_text_from_pdf", return_value=[]):
            rc, out = self._run(["facilepub", str(src)])

        self.assertEqual(rc, 1)
        self.assertIn("Could not extract any text", out)


if __name__ == "__main__":
    unittest.main()

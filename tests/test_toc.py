"""Pruebas del fallback de TOC de ebooklib (Ola 0)."""
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

from ebooklib import epub

from src.gui_pyside import (
    collect_text_chapter_titles,
    flatten_epub_toc,
    get_epub_toc,
)


class _TocAttributeBook:
    """Imita a ebooklib 0.17.1: sin get_toc(), solo el atributo toc."""

    def __init__(self, toc):
        self.toc = toc


class _GetTocBook:
    toc = []

    def __init__(self, toc):
        self._toc = toc

    def get_toc(self):
        return self._toc


class _BrokenGetTocBook:
    toc = ["fallback"]

    def get_toc(self):
        raise RuntimeError("get_toc no disponible")


class TocTests(unittest.TestCase):
    def test_uses_toc_attribute_when_get_toc_is_absent(self):
        book = _TocAttributeBook(["entrada"])
        self.assertEqual(get_epub_toc(book), ["entrada"])

    def test_prefers_get_toc_when_available(self):
        book = _GetTocBook(["entrada"])
        self.assertEqual(get_epub_toc(book), ["entrada"])

    def test_falls_back_when_get_toc_raises(self):
        self.assertEqual(get_epub_toc(_BrokenGetTocBook()), ["fallback"])

    def test_flatten_nested_toc(self):
        section = SimpleNamespace(title="Parte I", href=None)
        chapter = SimpleNamespace(title="Capitulo", href="chap.xhtml")
        self.assertEqual(
            flatten_epub_toc([(section, [chapter])]),
            [("Parte I", None), ("Capitulo", "chap.xhtml")],
        )

    def test_collect_text_chapter_titles_from_real_epub(self):
        # Se crea el directorio a mano (en vez de TemporaryDirectory) para que
        # funcione también en entornos con restricciones de permisos en 0o700.
        tmp = Path(tempfile.gettempdir()) / f"facilepub-toc-test-{os.getpid()}-{uuid.uuid4().hex}"
        tmp.mkdir(parents=True)
        try:
            path = tmp / "toc-test.epub"
            book = epub.EpubBook()
            book.set_identifier("facilepub-test-001")
            book.set_title("Libro de prueba")
            book.set_language("es")
            book.add_author("Prueba")

            capitulo = epub.EpubHtml(
                title="Capitulo Uno", file_name="chap_01.xhtml", lang="es"
            )
            capitulo.content = (
                "<html><body><h1>Capitulo Uno</h1>"
                "<p>Texto con x = y.</p></body></html>"
            )
            solo_imagen = epub.EpubHtml(
                title="Solo Imagen", file_name="chap_02.xhtml", lang="es"
            )
            solo_imagen.content = "<html><body><img src='x.png'/></body></html>"
            apendice = epub.EpubHtml(
                title="Apendice", file_name="chap_03.xhtml", lang="es"
            )
            apendice.content = "<html><body><p>Notas finales.</p></body></html>"

            for item in (capitulo, solo_imagen, apendice):
                book.add_item(item)
            book.toc = (
                epub.Link("chap_01.xhtml", "Capitulo Uno", "cap1"),
                epub.Link("chap_02.xhtml", "Solo Imagen", "cap2"),
                epub.Link("chap_03.xhtml", "Apendice", "cap3"),
            )
            book.add_item(epub.EpubNcx())
            book.add_item(epub.EpubNav())
            book.spine = ["nav", capitulo, solo_imagen, apendice]
            epub.write_epub(str(path), book, {"version": "3.0"})

            read_back = epub.read_epub(str(path))
            titles = collect_text_chapter_titles(read_back)
            self.assertEqual(titles, ["Capitulo Uno", "Apendice"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

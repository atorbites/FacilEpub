"""Pruebas de integridad del EPUB: escritura atómica, validación y estados (Ola 1)."""
import base64
import os
import shutil
import tempfile
import threading
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest import mock

from ebooklib import epub

from src import epub_handler
from src.epub_handler import (
    create_epub_from_texts,
    translate_epub,
    validate_epub_file,
)
from src.results import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARTIAL,
)


def _mkdtemp() -> Path:
    path = Path(tempfile.gettempdir()) / f"facilepub-ola1-{os.getpid()}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return path


def _fake_translate(texts, stats=None, **kwargs):
    if stats is not None:
        stats.total = len(texts)
    return [f"TRADUCIDO {t}" for t in texts]


def _make_epub_with_ncx(path: Path, ncx_uid: str = "ncx", with_image: bool = False) -> None:
    book = epub.EpubBook()
    book.set_identifier("facilepub-ola1")
    book.set_title("Libro de prueba")
    book.set_language("en")
    book.add_author("Tester")
    chapter = epub.EpubHtml(title="Capitulo 1", file_name="chap_01.xhtml", lang="en")
    chapter.content = (
        "<html><body><h1>Chapter 1</h1>"
        "<p>Hello paragraph 0</p><p>Hello paragraph 1</p>"
        "</body></html>"
    )
    book.add_item(chapter)
    book.toc = (epub.Link("chap_01.xhtml", "Capitulo 1", "chap1"),)
    if with_image:
        img = epub.EpubImage()
        img.id = "img1"
        img.file_name = "image/test.png"
        img.media_type = "image/png"
        img.content = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        )
        book.add_item(img)
    book.add_item(epub.EpubNcx(uid=ncx_uid))
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book, {"version": "3.0"})


def _make_epub3_without_ncx(path: Path, dangling_toc: bool = False) -> None:
    """Crea un EPUB3 válido con nav.xhtml y sin NCX (como un libro real moderno)."""
    toc_attr = ' toc="ncx"' if dangling_toc else ""
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles></container>'
    )
    nav = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title></head>'
        '<body><nav epub:type="toc"><ol><li><a href="chap_01.xhtml">Capitulo 1</a></li>'
        '</ol></nav></body></html>'
    )
    chapter = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Cap</title></head>'
        '<body><h1>Chapter 1</h1><p>Hello paragraph 0</p>'
        '<p>Hello paragraph 1</p></body></html>'
    )
    opf = f'''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">facilepub-ola1</dc:identifier>
    <dc:title>Libro de prueba</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="chap1" href="chap_01.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine{toc_attr}>
    <itemref idref="chap1"/>
  </spine>
</package>'''
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/nav.xhtml", nav)
        zf.writestr("OEBPS/chap_01.xhtml", chapter)


def _temp_artifacts(directory: Path):
    return [p.name for p in directory.iterdir() if ".tmp.epub" in p.name]


class EpubIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_nav_only_epub_output_is_valid_and_gets_ncx(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub3_without_ncx(src)

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=_fake_translate
        ):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(outcome.output_path, str(out))
        validate_epub_file(out)
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
            self.assertTrue(any(n.lower().endswith(".ncx") for n in names))
            opf_name = [n for n in names if n.endswith(".opf")][0]
            opf_xml = zf.read(opf_name).decode("utf-8")
            self.assertIn('toc="ncx"', opf_xml)
        book = epub.read_epub(str(out))
        self.assertGreater(len(book.spine), 0)
        self.assertEqual(_temp_artifacts(self.tmp), [])

    def test_existing_ncx_is_not_duplicated(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src)

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=_fake_translate
        ):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        with zipfile.ZipFile(out) as zf:
            ncx_names = [n for n in zf.namelist() if n.lower().endswith(".ncx")]
        self.assertEqual(len(ncx_names), 1, ncx_names)
        validate_epub_file(out)

    def test_ncx_with_nonstandard_id_is_normalized(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src, ncx_uid="toc.ncx")

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=_fake_translate
        ):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        validate_epub_file(out)
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
            self.assertEqual(
                len([n for n in names if n.lower().endswith(".ncx")]), 1, names
            )
            opf_name = [n for n in names if n.endswith(".opf")][0]
            opf = zf.read(opf_name).decode("utf-8")
            self.assertIn('toc="toc.ncx"', opf)

    def test_images_are_stored_without_recompressing(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src, with_image=True)

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=_fake_translate
        ):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        validate_epub_file(out)
        with zipfile.ZipFile(out) as zf:
            infos = {i.filename: i for i in zf.infolist()}
            img_info = next(i for n, i in infos.items() if n.endswith("test.png"))
            self.assertEqual(img_info.compress_type, zipfile.ZIP_STORED)
            xhtml_info = next(i for n, i in infos.items() if n.endswith("chap_01.xhtml"))
            self.assertEqual(xhtml_info.compress_type, zipfile.ZIP_DEFLATED)

    def test_atomic_write_failure_preserves_previous_output(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src)
        out.write_bytes(b"OLD-OUTPUT")

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=_fake_translate
        ), mock.patch.object(
            epub_handler.epub, "write_epub", side_effect=OSError("disco lleno")
        ):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertIn("disco lleno", outcome.error or "")
        self.assertEqual(out.read_bytes(), b"OLD-OUTPUT")
        self.assertEqual(_temp_artifacts(self.tmp), [])

    def test_silent_write_failure_is_detected(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src)
        out.write_bytes(b"OLD-OUTPUT")

        # Simula el IOError que ebooklib 0.17.1 atrapa y descarta en write_epub.
        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=_fake_translate
        ), mock.patch.object(epub_handler.epub, "write_epub", return_value=None):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertIn("no generó", (outcome.error or "").lower())
        self.assertEqual(out.read_bytes(), b"OLD-OUTPUT")
        self.assertEqual(_temp_artifacts(self.tmp), [])

    def test_cancelled_translation_does_not_touch_output(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src)
        out.write_bytes(b"OLD-OUTPUT")
        stop_event = threading.Event()

        def fake_cancelled(texts, stats=None, stop_event=None, **kwargs):
            if stats is not None:
                stats.total = len(texts)
            if stop_event is not None:
                stop_event.set()
            return list(texts)

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=fake_cancelled
        ):
            outcome = translate_epub(
                str(src), str(out), logger=lambda m: None, stop_event=stop_event
            )

        self.assertEqual(outcome.status, STATUS_CANCELLED)
        self.assertEqual(out.read_bytes(), b"OLD-OUTPUT")
        self.assertEqual(_temp_artifacts(self.tmp), [])

    def test_failed_translation_does_not_write(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src)

        def fake_failed(texts, stats=None, **kwargs):
            if stats is not None:
                stats.total = len(texts)
                stats.record_failure(len(texts))
            return list(texts)

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=fake_failed
        ):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertFalse(out.exists())
        self.assertTrue(outcome.error)
        self.assertEqual(_temp_artifacts(self.tmp), [])

    def test_partial_translation_writes_and_reports_partial(self):
        src = self.tmp / "entrada.epub"
        out = self.tmp / "salida.epub"
        _make_epub_with_ncx(src)

        def fake_partial(texts, stats=None, **kwargs):
            if stats is not None:
                stats.total = len(texts)
                stats.record_failure(1)
            return [f"TRADUCIDO {t}" for t in texts]

        with mock.patch.object(
            epub_handler, "translate_text_to_spanish", side_effect=fake_partial
        ):
            outcome = translate_epub(str(src), str(out), logger=lambda m: None)

        self.assertEqual(outcome.status, STATUS_PARTIAL, outcome.error)
        self.assertTrue(out.exists())
        self.assertEqual(outcome.failed, 1)
        self.assertGreaterEqual(outcome.total, 3)
        self.assertIn("parcial", (outcome.error or "").lower())
        validate_epub_file(out)
        self.assertEqual(_temp_artifacts(self.tmp), [])

    def test_create_epub_from_texts_returns_done_and_validates(self):
        out = self.tmp / "creado.epub"
        outcome = create_epub_from_texts(
            ["Hola mundo", "Segundo capitulo"], "Libro", str(out), logger=lambda m: None
        )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(outcome.output_path, str(out))
        validate_epub_file(out)
        book = epub.read_epub(str(out))
        self.assertGreater(len(book.spine), 0)

    def test_create_epub_from_texts_failure_returns_failed(self):
        out = self.tmp / "no_existe" / "creado.epub"
        outcome = create_epub_from_texts(
            ["Hola"], "Libro", str(out), logger=lambda m: None
        )
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertTrue(outcome.error)
        self.assertFalse(out.exists())

    def test_validate_rejects_corrupt_and_missing_files(self):
        bad = self.tmp / "bad.epub"
        bad.write_bytes(b"not a zip")
        with self.assertRaises(ValueError):
            validate_epub_file(bad)
        with self.assertRaises(ValueError):
            validate_epub_file(self.tmp / "missing.epub")

    def test_validate_rejects_dangling_spine_toc(self):
        bad = self.tmp / "dangling.epub"
        _make_epub3_without_ncx(bad, dangling_toc=True)
        with self.assertRaises(ValueError) as ctx:
            validate_epub_file(bad)
        self.assertIn("spine@toc", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

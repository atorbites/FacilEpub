"""Pruebas del Hito 4: bloque japonés y no pérdida de texto.

Construyen un EPUB con furigana, gaiji inline, varias imágenes en un párrafo,
un párrafo solo-imagen, CSS vertical, una página solo-imagen y un documento
fuera del TOC. Verifican que:

* las lecturas ``rt`` no llegan al texto a traducir;
* cada imagen se representa con un marcador único y se restaura exactamente;
* no se pierden caracteres base, segmentos ni imágenes al extraer/aplicar/escribir;
* el texto queda horizontal sin tocar las páginas solo-imagen;
* metadatos, autor/editorial y recursos se conservan.
"""

import base64
import re
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from bs4 import BeautifulSoup
from ebooklib import epub

from src.epub_handler import validate_epub_file
from src.light_novel_epub import (
    apply_metadata,
    apply_translations,
    extract_light_novel,
    write_light_novel_epub,
)

TITLE = "Libro Japonés Vertical"
AUTHOR = "Autora Japonesa"
PUBLISHER = "Editorial Japonesa"

# PNG 1x1 válido para los gaiji.
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)

CSS = """
@charset "UTF-8";
.vrtl {
  -webkit-writing-mode: vertical-rl;
  -epub-writing-mode:   vertical-rl;
}
.hltr {
  -webkit-writing-mode: horizontal-tb;
  -epub-writing-mode: horizontal-tb;
}
.nota { color: #123456; background-image: url(../images/gaiji.png); }
.gaiji { width: 1em; }
"""

MARKER_RE = re.compile(r"\[\[\[IMG:(\d+)\]\]\]")
READINGS = ("かんじ", "かな", "そと")

# Texto base (sin lecturas) y marcadores esperados en el orden de extracción.
EXPECTED_SOURCES = [
    "第一章",
    "最初の文。",
    "漢字と仮名。",
    "前[[[IMG:1]]]後。",
    "[[[IMG:1]]]中[[[IMG:2]]]",
    "第二章",
    "強調の文。",
    "引用の文。",
    "要素の文。",
    "目次の外。",
    "外の文。",
]


def _make_rich_epub(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("facilepub-hito4-rich")
    book.set_title(TITLE)
    book.set_language("ja")
    book.add_author(AUTHOR)
    book.add_metadata("DC", "publisher", PUBLISHER)
    book.direction = "rtl"

    css_item = epub.EpubItem(
        uid="maincss",
        file_name="style/main.css",
        media_type="text/css",
        content=CSS.encode("utf-8"),
    )
    book.add_item(css_item)

    image = epub.EpubImage()
    image.id = "gaiji"
    image.file_name = "images/gaiji.png"
    image.media_type = "image/png"
    image.content = PNG_BYTES
    book.add_item(image)

    chap1 = epub.EpubHtml(title="Capítulo 1", file_name="chap_01.xhtml", lang="ja")
    chap1.content = (
        '<html class="vrtl"><head><title>Cap 1</title>'
        '<link rel="stylesheet" type="text/css" href="style/main.css"/></head><body>'
        "<h1>第一章</h1>"
        '<p id="p1">最初の文。</p>'
        '<p id="p_ruby"><ruby>漢字<rt>かんじ</rt></ruby>と'
        '<ruby>仮名<rt>かな</rt></ruby>。</p>'
        '<p id="p_img">前<img src="images/gaiji.png" alt="gaiji"/>後。</p>'
        '<p id="p_two"><img src="images/gaiji.png" alt="uno"/>中'
        '<img src="images/gaiji.png" alt="dos"/></p>'
        '<p id="p_only_image"><img src="images/gaiji.png" alt="solo"/></p>'
        '<img id="direct_img" src="images/gaiji.png" alt="directo"/>'
        "</body></html>"
    )
    chap2 = epub.EpubHtml(title="Capítulo 2", file_name="chap_02.xhtml", lang="ja")
    chap2.content = (
        '<html class="vrtl"><head><title>Cap 2</title>'
        '<link rel="stylesheet" type="text/css" href="style/main.css"/></head><body>'
        "<h2>第二章</h2>"
        "<p>強調の<em>文</em>。</p>"
        "<blockquote><p>引用の文。</p></blockquote>"
        "<ul><li>要素の文。</li></ul>"
        "</body></html>"
    )
    extra = epub.EpubHtml(title="Extra", file_name="extra.xhtml", lang="ja")
    extra.content = (
        '<html class="hltr"><head><title>Extra</title>'
        '<link rel="stylesheet" type="text/css" href="style/main.css"/></head><body>'
        "<p>目次の外。</p>"
        "<p><ruby>外<rt>そと</rt></ruby>の文。</p>"
        "</body></html>"
    )
    image_only = epub.EpubHtml(
        title="Ilustración", file_name="image_only.xhtml", lang="ja"
    )
    image_only.content = (
        '<html><head><title>Ilustración</title>'
        '<link rel="stylesheet" type="text/css" href="style/main.css"/></head><body>'
        '<div class="main"><svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
        'width="100%" height="100%" viewBox="0 0 10 10">'
        '<image width="10" height="10" xlink:href="images/gaiji.png"/></svg></div>'
        "</body></html>"
    )

    for item in (chap1, chap2, extra, image_only):
        book.add_item(item)

    book.toc = (
        epub.Link("chap_01.xhtml", "Capítulo 1", "c1"),
        epub.Link("chap_02.xhtml", "Capítulo 2", "c2"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", image_only, extra, chap1, chap2]
    epub.write_epub(str(path), book, {"version": "3.0"})


def _zip_text(path: Path, suffix: str) -> str:
    with zipfile.ZipFile(path) as zf:
        matches = [name for name in zf.namelist() if name.endswith(suffix)]
        if len(matches) != 1:
            raise AssertionError(f"Se esperaba un {suffix!r} y hay {matches!r}")
        return zf.read(matches[0]).decode("utf-8")


def _zip_bytes(path: Path, suffix: str) -> bytes:
    with zipfile.ZipFile(path) as zf:
        matches = [name for name in zf.namelist() if name.endswith(suffix)]
        if len(matches) != 1:
            raise AssertionError(f"Se esperaba un {suffix!r} y hay {matches!r}")
        return zf.read(matches[0])


def _base_text_without_markers(text: str) -> str:
    return MARKER_RE.sub("", text)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _chapter_images(chapter):
    return [
        (img.get("src"), img.get("alt"))
        for img in chapter.soup.find_all("img")
    ]


def _node_base_text(node) -> str:
    """Texto visible del nodo sin lecturas rt/rp (implementación de prueba)."""
    soup = BeautifulSoup(str(node), "html.parser")
    for tag in soup(["rt", "rp", "script", "style"]):
        tag.decompose()
    return _squash(soup.get_text())


class _RichEpubTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="facilepub-hito4-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = self.tmp / "entrada.epub"
        _make_rich_epub(self.src)


class ExtractionAndNoLossTests(_RichEpubTestCase):
    def test_extraction_removes_furigana_adds_markers_and_skips_image_only_nodes(self):
        novela = extract_light_novel(str(self.src))

        self.assertEqual(
            [segment.source_text for segment in novela.segments],
            EXPECTED_SOURCES,
        )
        self.assertEqual(
            [chapter.title for chapter in novela.chapters],
            ["Capítulo 1", "Capítulo 2", "[No TOC] extra.xhtml"],
        )
        # La página solo-imagen no genera capítulo de texto.
        self.assertFalse(
            any(
                (getattr(chapter.item, "file_name", "") or "") == "image_only.xhtml"
                for chapter in novela.chapters
            )
        )
        # Las lecturas no llegan al texto que se envía a traducir.
        joined = "\n".join(segment.source_text for segment in novela.segments)
        for reading in READINGS:
            self.assertNotIn(reading, joined)
        # El texto base sí se conserva.
        self.assertIn("漢字", novela.segments[2].source_text)
        self.assertIn("外の文。", novela.segments[10].source_text)

        # Cada imagen de un nodo extraído tiene exactamente un marcador.
        expected_markers = {
            3: ["1"],
            4: ["1", "2"],
        }
        for segment in novela.segments:
            self.assertEqual(
                MARKER_RE.findall(segment.source_text),
                expected_markers.get(segment.id, []),
                segment.id,
            )
        # Todo el texto base (sin lecturas) llegó a source_text.
        for segment in novela.segments:
            node = novela._nodes[segment.id]
            source_without_markers = _squash(
                _base_text_without_markers(segment.source_text)
            )
            self.assertEqual(source_without_markers, _node_base_text(node), segment.id)

    def test_apply_restores_images_in_order_and_keeps_all_text(self):
        novela = extract_light_novel(str(self.src))
        before_images = {
            chapter.index: _chapter_images(chapter)
            for chapter in novela.chapters
        }
        translations = {
            segment.id: f"ES {segment.source_text}"
            for segment in novela.segments
        }

        applied = apply_translations(novela, translations)

        self.assertEqual(applied, list(range(len(novela.segments))))
        self.assertEqual(novela.warnings, [])
        for segment in novela.segments:
            node = novela._nodes[segment.id]
            self.assertEqual(
                _squash(node.get_text()),
                _squash(_base_text_without_markers(translations[segment.id])),
                segment.id,
            )
            self.assertNotIn("[[[IMG:", node.get_text(), segment.id)
        for chapter in novela.chapters:
            self.assertEqual(_chapter_images(chapter), before_images[chapter.index])

        # Imagen restaurada en la posición relativa que marcó la traducción.
        p_img = novela.chapters[0].soup.find(id="p_img")
        self.assertEqual(p_img.find_all("img")[0]["alt"], "gaiji")
        html = str(p_img)
        self.assertLess(html.index("ES 前"), html.index("<img"))
        self.assertLess(html.index("<img"), html.index("後。"))
        # Dos imágenes en el mismo párrafo conservan orden y atributos.
        p_two = novela.chapters[0].soup.find(id="p_two")
        alts = [img.get("alt") for img in p_two.find_all("img")]
        self.assertEqual(alts, ["uno", "dos"])
        html_two = str(p_two)
        self.assertLess(html_two.index('alt="uno"'), html_two.index("中"))
        self.assertLess(html_two.index("中"), html_two.index('alt="dos"'))
        # El párrafo solo-imagen y la imagen directa del body siguen intactos.
        p_only = novela.chapters[0].soup.find(id="p_only_image")
        self.assertEqual(p_only.find("img")["alt"], "solo")
        self.assertEqual(
            novela.chapters[0].soup.find(id="direct_img")["alt"], "directo"
        )
        # Furigana fuera del capítulo traducido.
        self.assertIsNone(novela.chapters[0].soup.find("rt"))
        self.assertIsNone(novela.chapters[0].soup.find("rp"))
        serialized = str(novela.chapters[0].soup)
        for reading in READINGS:
            self.assertNotIn(reading, serialized)

    def test_write_reload_preserves_segments_text_images_and_removes_furigana(self):
        source_before = self.src.read_bytes()
        novela = extract_light_novel(str(self.src))
        translations = {
            segment.id: f"ES {segment.source_text}"
            for segment in novela.segments
        }
        apply_translations(novela, translations)
        apply_metadata(
            novela,
            title="Título en Español",
            toc_titles={0: "Capítulo Uno", 1: "Capítulo Dos"},
            language="es",
        )
        out = self.tmp / "salida.epub"
        write_light_novel_epub(novela, str(out))

        self.assertTrue(out.is_file())
        validate_epub_file(out)
        self.assertEqual(self.src.read_bytes(), source_before)

        reloaded = extract_light_novel(str(out))
        self.assertEqual(len(reloaded.segments), len(novela.segments))
        for original, result in zip(novela.segments, reloaded.segments):
            self.assertEqual(result.source_text, translations[original.id], original.id)
            self.assertFalse(
                any(reading in result.source_text for reading in READINGS),
                original.id,
            )
        for chapter in reloaded.chapters:
            self.assertIsNone(chapter.soup.find("rt"))
            self.assertIsNone(chapter.soup.find("rp"))
        # Todas las imágenes (incluidas las de nodos no extraídos) siguen ahí.
        self.assertEqual(
            _chapter_images(reloaded.chapters[0]),
            [
                ("images/gaiji.png", "gaiji"),
                ("images/gaiji.png", "uno"),
                ("images/gaiji.png", "dos"),
                ("images/gaiji.png", "solo"),
                ("images/gaiji.png", "directo"),
            ],
        )
        self.assertEqual(_zip_bytes(out, "images/gaiji.png"), PNG_BYTES)

    def test_untranslated_text_chapter_still_loses_only_furigana_and_keeps_base(self):
        novela = extract_light_novel(str(self.src))
        # Solo se traducen los capítulos del TOC; el extra queda fuera.
        translations = {
            segment.id: f"ES {segment.source_text}"
            for segment in novela.segments
            if segment.id < 9
        }
        apply_translations(novela, translations)
        out = self.tmp / "parcial.epub"
        write_light_novel_epub(novela, str(out))

        extra = _zip_text(out, "extra.xhtml")
        self.assertNotIn("そと", extra)
        self.assertNotIn("<rt", extra)
        self.assertIn("目次の外。", extra)
        self.assertIn("外の文。", extra)
        # La página solo-imagen no se reescribe.
        self.assertEqual(
            _zip_bytes(out, "image_only.xhtml"),
            _zip_bytes(self.src, "image_only.xhtml"),
        )


class MarkerValidationTests(_RichEpubTestCase):
    def _fresh(self):
        return extract_light_novel(str(self.src))

    def test_missing_duplicated_wrong_or_stray_markers_are_rejected(self):
        cases = [
            (3, "SOLO TEXTO", "falta"),
            (3, "A [[[IMG:1]]] B [[[IMG:1]]]", "repite"),
            (4, "A [[[IMG:2]]] B [[[IMG:1]]]", "orden"),
            (4, "A [[[IMG:1]]] B", "falta"),
            (4, "A [[[IMG:1]]] B [[[IMG:2]]] C [[[IMG:3]]]", "sobra"),
            (1, "TEXTO [[[IMG:1]]]", "inesperado"),
        ]
        for segment_id, translation, expected_word in cases:
            with self.subTest(segment_id=segment_id, translation=translation):
                novela = self._fresh()
                chapter = novela.chapters[0]
                images_before = _chapter_images(chapter)
                node_before = str(novela._nodes[segment_id])

                applied = apply_translations(novela, {segment_id: translation})

                self.assertEqual(applied, [])
                self.assertIsNone(novela.segments[segment_id].translation)
                self.assertEqual(_chapter_images(chapter), images_before)
                self.assertEqual(str(novela._nodes[segment_id]), node_before)
                self.assertTrue(
                    any(
                        "marcador" in warning.lower()
                        and expected_word in warning.lower()
                        for warning in novela.warnings
                    ),
                    (expected_word, novela.warnings),
                )

    def test_translation_markup_is_still_escaped_while_marker_restores_image(self):
        novela = self._fresh()
        translated = "<b>NO</b> [[[IMG:1]]] & <script>alert(1)</script>"
        applied = apply_translations(novela, {3: translated})

        self.assertEqual(applied, [3])
        p_img = novela.chapters[0].soup.find(id="p_img")
        self.assertIsNone(p_img.find("b"))
        self.assertIsNone(p_img.find("script"))
        self.assertIsNotNone(p_img.find("img"))
        self.assertIn("<b>NO</b>", p_img.get_text())
        self.assertIn("<script>alert(1)</script>", p_img.get_text())
        content = novela.chapters[0].item.get_content().decode("utf-8")
        self.assertIn("&lt;b&gt;NO&lt;/b&gt;", content)
        self.assertIn("gaiji.png", content)


class VerticalAndMetadataTests(_RichEpubTestCase):
    def _translated_book(self):
        novela = extract_light_novel(str(self.src))
        translations = {
            segment.id: f"ES {segment.source_text}"
            for segment in novela.segments
        }
        apply_translations(novela, translations)
        apply_metadata(
            novela,
            title="Título en Español",
            toc_titles={0: "Capítulo Uno", 1: "Capítulo Dos"},
            language="es",
        )
        return novela

    def test_vertical_css_is_neutralized_and_image_only_page_remains_intact(self):
        novela = self._translated_book()
        out = self.tmp / "salida.epub"
        write_light_novel_epub(novela, str(out))

        validate_epub_file(out)
        css = _zip_text(out, "style/main.css")
        self.assertNotIn("vertical-rl", css.lower())
        self.assertIn("writing-mode: horizontal-tb", css.lower())
        # El resto del CSS se conserva.
        self.assertIn(".nota", css)
        self.assertIn("#123456", css)
        self.assertIn("url(../images/gaiji.png)", css)

        for name in ("chap_01.xhtml", "chap_02.xhtml", "extra.xhtml"):
            html = _zip_text(out, name)
            self.assertNotIn("vertical-rl", html.lower(), name)
            self.assertIn("horizontal-tb", html.lower(), name)
            soup = BeautifulSoup(html, "html.parser")
            for tag in (soup.find("html"), soup.find("body")):
                self.assertIn("horizontal-tb", tag.get("style", ""), name)
            self.assertEqual(soup.find("html").get("lang"), "es", name)
            self.assertEqual(soup.find("html").get("xml:lang"), "es", name)

        # La página solo-imagen no se reescribe ni recibe estilos forzados.
        image_only = _zip_bytes(out, "image_only.xhtml")
        self.assertEqual(
            image_only, _zip_bytes(self.src, "image_only.xhtml")
        )
        image_soup = BeautifulSoup(image_only, "html.parser")
        self.assertIsNotNone(image_soup.find("svg"))
        self.assertIsNotNone(image_soup.find("image"))
        self.assertEqual(
            image_soup.find("image").get("xlink:href"), "images/gaiji.png"
        )
        # Las ilustraciones inline del texto también se conservan.
        chap1 = BeautifulSoup(_zip_text(out, "chap_01.xhtml"), "html.parser")
        self.assertEqual(len(chap1.find_all("img")), 5)

    def test_spine_direction_and_metadata_are_updated_without_losing_others(self):
        novela = self._translated_book()
        out = self.tmp / "salida.epub"
        write_light_novel_epub(novela, str(out))

        with zipfile.ZipFile(out) as zf:
            opf_name = next(n for n in zf.namelist() if n.endswith(".opf"))
            opf = zf.read(opf_name).decode("utf-8")
        self.assertIn('page-progression-direction="ltr"', opf)
        self.assertNotIn('page-progression-direction="rtl"', opf)

        reloaded = epub.read_epub(str(out))
        self.assertEqual(
            [value for value, _attrs in reloaded.get_metadata("DC", "title")],
            ["Título en Español"],
        )
        self.assertEqual(
            [value for value, _attrs in reloaded.get_metadata("DC", "language")],
            ["es"],
        )
        self.assertEqual(
            [value for value, _attrs in reloaded.get_metadata("DC", "creator")],
            [AUTHOR],
        )
        self.assertEqual(
            [value for value, _attrs in reloaded.get_metadata("DC", "publisher")],
            [PUBLISHER],
        )
        titles = []

        def walk(entries):
            for entry in entries or []:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    titles.append(getattr(entry[0], "title", None))
                    walk(entry[1])
                else:
                    titles.append(getattr(entry, "title", None))

        walk(reloaded.toc)
        self.assertEqual(titles, ["Capítulo Uno", "Capítulo Dos"])
        self.assertEqual(reloaded.direction, "ltr")


if __name__ == "__main__":
    unittest.main()

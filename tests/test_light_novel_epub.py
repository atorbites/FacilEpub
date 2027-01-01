"""Pruebas de la integración EPUB del modo novela ligera (Hitos 2 y 4).

Construyen un EPUB pequeño con ebooklib (2 capítulos en el TOC, un documento
con texto fuera del TOC, un nodo con imagen inline y un nodo con furigana) y
verifican extracción (sin lecturas furigana y con marcadores de gaiji),
aplicación segura de traducciones, metadatos, escritura atómica/validada y
regeneración de NCX/nav. Sin red.
"""

import base64
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup
from ebooklib import epub

from src import epub_handler
from src import light_novel_epub as ln_epub
from src.epub_handler import validate_epub_file
from src.light_novel_core import BookStats
from src.light_novel_epub import (
    LightNovelChapter,
    LightNovelEpub,
    TocEntry,
    apply_metadata,
    apply_translations,
    book_stats,
    extract_light_novel,
    write_light_novel_epub,
)

TITLE = "Libro de prueba"
LANGUAGE = "ja"
AUTHOR = "Autora de Prueba"
PUBLISHER = "Editorial Prueba"
TOC_TITLES = ("Capítulo 1", "Capítulo 2")

# PNG 1x1 válido para el gaiji inline.
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)

# Textos de origen esperados en el orden de extracción (TOC y luego el extra).
EXPECTED_SOURCES = [
    "Capítulo uno",
    "Primer párrafo.",
    "Texto con [[[IMG:1]]] imagen inline.",
    "漢字 con furigana.",
    "Capítulo dos",
    "Segundo párrafo.",
    "Cita directa.",
    "Elemento de lista.",
    "Extra",
    "Texto fuera del TOC.",
]


def _full_translations():
    """Traducciones para todos los nodos, preservando el marcador de imagen."""
    return {
        0: "UNO",
        1: "PARRAFO UNO NUEVO",
        2: "IMAGEN [[[IMG:1]]] APLICADA",
        3: "FURIGANA TRADUCIDO",
        4: "DOS",
        5: "PARRAFO DOS NUEVO",
        6: "CITA NUEVA",
        7: "ELEMENTO NUEVO",
        8: "EXTRA NUEVO",
        9: "FUERA DEL TOC NUEVO",
    }


def _local_name(tag):
    return tag.rsplit("}", 1)[-1]


def _make_epub(path):
    """EPUB de prueba: 2 capítulos en TOC + 1 documento extra fuera del TOC."""
    book = epub.EpubBook()
    book.set_identifier("facilepub-ln-epub-test")
    book.set_title(TITLE)
    book.set_language(LANGUAGE)
    book.add_author(AUTHOR)
    book.add_metadata("DC", "publisher", PUBLISHER)

    image = epub.EpubImage()
    image.id = "gaiji"
    image.file_name = "images/gaiji.png"
    image.media_type = "image/png"
    image.content = PNG_BYTES
    book.add_item(image)

    chapter1 = epub.EpubHtml(title="Capítulo 1", file_name="chap_01.xhtml", lang=LANGUAGE)
    chapter1.content = (
        "<html><head><title>Cap 1</title></head><body>"
        '<h1 id="t1">Capítulo uno</h1>'
        '<p id="p1">Primer párrafo.</p>'
        '<p id="pimg">Texto con <img src="images/gaiji.png" alt="gaiji"/> '
        "imagen inline.</p>"
        '<p id="pruby"><ruby>漢字<rt>かんじ</rt></ruby> con furigana.</p>'
        "</body></html>"
    )
    chapter2 = epub.EpubHtml(title="Capítulo 2", file_name="chap_02.xhtml", lang=LANGUAGE)
    chapter2.content = (
        "<html><head><title>Cap 2</title></head><body>"
        "<h2>Capítulo dos</h2>"
        "<p>Segundo párrafo.</p>"
        "<blockquote>Cita directa.</blockquote>"
        "<ul><li>Elemento de lista.</li></ul>"
        "</body></html>"
    )
    extra = epub.EpubHtml(title="Extra", file_name="extra.xhtml", lang=LANGUAGE)
    extra.content = (
        "<html><head><title>Extra</title></head><body>"
        "<h1>Extra</h1>"
        "<p>Texto fuera del TOC.</p>"
        "</body></html>"
    )

    for item in (chapter1, chapter2, extra):
        book.add_item(item)

    book.toc = (
        epub.Link("chap_01.xhtml", TOC_TITLES[0], "c1"),
        epub.Link("chap_02.xhtml", TOC_TITLES[1], "c2"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    # El extra va antes en el spine a propósito: la extracción debe respetar el
    # orden del TOC y añadirlo después.
    book.spine = ["nav", extra, chapter1, chapter2]
    epub.write_epub(str(path), book, {"version": "3.0"})


def _write_nav_only_epub(path):
    """EPUB3 con TOC anidado en nav.xhtml y sin NCX (caso real moderno)."""
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" '
        'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles></container>'
    )
    nav = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">'
        "<head><title>Nav</title></head><body>"
        '<nav epub:type="toc"><ol>'
        '<li><a href="part_01.xhtml">Parte I</a>'
        "<ol><li><a href=\"chap_01.xhtml\">Capítulo 1</a></li></ol></li>"
        '<li><a href="chap_02.xhtml">Capítulo 2</a></li>'
        "</ol></nav></body></html>"
    )
    part = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Parte</title>'
        '</head><body><h1>Parte I</h1><p>Texto de la parte.</p></body></html>'
    )
    chap1 = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Cap 1</title>'
        '</head><body><h1>Capítulo uno</h1><p>Primer párrafo.</p></body></html>'
    )
    chap2 = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Cap 2</title>'
        '</head><body><h1>Capítulo dos</h1><p>Segundo párrafo.</p></body></html>'
    )
    opf = f'''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">facilepub-ln-nav-only</dc:identifier>
    <dc:title>Libro Nav</dc:title>
    <dc:language>ja</dc:language>
    <dc:creator>Autora Nav</dc:creator>
    <dc:publisher>Editorial Nav</dc:publisher>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="part1" href="part_01.xhtml" media-type="application/xhtml+xml"/>
    <item id="chap1" href="chap_01.xhtml" media-type="application/xhtml+xml"/>
    <item id="chap2" href="chap_02.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="part1"/>
    <itemref idref="chap1"/>
    <itemref idref="chap2"/>
  </spine>
</package>'''
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/nav.xhtml", nav)
        zf.writestr("OEBPS/part_01.xhtml", part)
        zf.writestr("OEBPS/chap_01.xhtml", chap1)
        zf.writestr("OEBPS/chap_02.xhtml", chap2)


def _zip_names(path):
    with zipfile.ZipFile(path) as zf:
        return zf.namelist()


def _zip_text(path, suffix):
    with zipfile.ZipFile(path) as zf:
        matches = [name for name in zf.namelist() if name.endswith(suffix)]
        if len(matches) != 1:
            raise AssertionError(f"Se esperaba un {suffix!r} y hay {matches!r}")
        return zf.read(matches[0]).decode("utf-8")


def _opf_metadata(path):
    """Metadatos DC del OPF como {nombre: [(texto, attrs), ...]}."""
    opf_name = next(name for name in _zip_names(path) if name.endswith(".opf"))
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read(opf_name))
    dc = "{http://purl.org/dc/elements/1.1/}"
    result = {}
    for element in root.iter():
        if element.tag.startswith(dc):
            name = element.tag[len(dc):]
            result.setdefault(name, []).append((element.text or "", dict(element.attrib)))
    return result


def _ncx_values(path):
    """(nombre, texto crudo, textos <text>) del NCX del EPUB."""
    ncx_names = [name for name in _zip_names(path) if name.lower().endswith(".ncx")]
    if len(ncx_names) != 1:
        raise AssertionError(f"Se esperaba un NCX y hay {ncx_names!r}")
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(ncx_names[0]).decode("utf-8")
    root = ET.fromstring(raw)
    texts = [
        (element.text or "").strip()
        for element in root.iter()
        if _local_name(element.tag) == "text"
    ]
    return ncx_names[0], raw, texts


def _toc_titles_from_book(book):
    """Títulos del TOC de ebooklib en orden (aplanando secciones)."""
    titles = []

    def walk(entries):
        for entry in entries or []:
            if isinstance(entry, (tuple, list)):
                link, children = entry[0], entry[1]
                titles.append(getattr(link, "title", None))
                walk(children)
            else:
                titles.append(getattr(entry, "title", None))

    walk(book.toc)
    return titles


class _EpubTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="facilepub-ln-epub-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = self.tmp / "entrada.epub"
        _make_epub(self.src)

    def _temp_epub_artifacts(self):
        return [p.name for p in self.tmp.iterdir() if ".tmp.epub" in p.name]


class ExtractionTests(_EpubTestCase):
    def test_extract_metadata_toc_chapters_segments_and_non_toc(self):
        novela = extract_light_novel(str(self.src), logger=lambda _msg: None)

        self.assertIsInstance(novela, LightNovelEpub)
        self.assertEqual(novela.source_path, str(self.src))
        # Título e idioma reales de metadatos (no el idioma por defecto "en").
        self.assertEqual(novela.title, TITLE)
        self.assertEqual(novela.language, LANGUAGE)
        self.assertEqual(novela.warnings, [])

        self.assertEqual([c.index for c in novela.chapters], [0, 1, 2])
        self.assertEqual(
            [c.title for c in novela.chapters],
            ["Capítulo 1", "Capítulo 2", "[No TOC] extra.xhtml"],
        )
        self.assertEqual(
            [c.segment_ids for c in novela.chapters],
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]],
        )
        for chapter in novela.chapters:
            self.assertIsInstance(chapter, LightNovelChapter)
            self.assertIsInstance(chapter.item, epub.EpubHtml)
            self.assertIsInstance(chapter.soup, BeautifulSoup)

        self.assertEqual([s.id for s in novela.segments], list(range(10)))
        self.assertEqual(
            [s.chapter_index for s in novela.segments],
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
        )
        self.assertEqual(
            [s.source_text for s in novela.segments], EXPECTED_SOURCES
        )
        for segment in novela.segments:
            self.assertEqual(segment.category, "narration")
            self.assertIsNone(segment.translation)
            self.assertIsNone(segment.method)
            self.assertIsNone(segment.error)

        # TOC aplanado y en orden.
        self.assertEqual([e.index for e in novela.toc_entries], [0, 1])
        self.assertEqual(
            [e.source_title for e in novela.toc_entries], list(TOC_TITLES)
        )
        self.assertEqual(
            [e.link.href for e in novela.toc_entries],
            ["chap_01.xhtml", "chap_02.xhtml"],
        )
        for entry in novela.toc_entries:
            self.assertIsInstance(entry, TocEntry)

        # El documento extra (que iba antes en el spine) se añade al final.
        self.assertEqual(novela.chapters[2].item.file_name, "extra.xhtml")

        # nav.xhtml no es contenido.
        self.assertFalse(
            any(
                (getattr(c.item, "file_name", "") or "").lower().endswith("nav.xhtml")
                for c in novela.chapters
            )
        )
        self.assertEqual(len(novela.chapters), 3)

        # Las lecturas rt no llegan al texto a traducir; el texto base sí.
        self.assertNotIn("かんじ", novela.segments[3].source_text)
        self.assertIn("漢字", novela.segments[3].source_text)
        # La imagen inline se representa con un marcador en su posición.
        self.assertEqual(
            novela.segments[2].source_text,
            "Texto con [[[IMG:1]]] imagen inline.",
        )

    def test_one_beautifulsoup_parse_per_content_document(self):
        real_soup = BeautifulSoup
        parsed_markup = []

        def counting_soup(markup, parser=None, **kwargs):
            parsed_markup.append(markup)
            return real_soup(markup, parser or "html.parser", **kwargs)

        with mock.patch.object(
            ln_epub, "BeautifulSoup", side_effect=counting_soup
        ) as patched:
            novela = extract_light_novel(str(self.src))

        # 3 documentos de contenido; el nav ni siquiera se parsea.
        self.assertEqual(patched.call_count, 3)
        self.assertEqual(len(parsed_markup), 3)
        self.assertEqual(len(set(parsed_markup)), 3)
        self.assertEqual(len(novela.chapters), 3)


class ApplyTranslationsTests(_EpubTestCase):
    def setUp(self):
        super().setUp()
        self.novela = extract_light_novel(str(self.src))

    def test_applies_markers_restores_images_and_removes_furigana(self):
        chapter0 = self.novela.chapters[0]
        images_before = [
            (img.get("src"), img.get("alt"))
            for img in chapter0.soup.find_all("img")
        ]

        applied = apply_translations(self.novela, _full_translations())

        self.assertEqual(applied, list(range(10)))
        self.assertEqual(self.novela.segments[0].translation, "UNO")
        self.assertEqual(self.novela.segments[1].translation, "PARRAFO UNO NUEVO")
        self.assertEqual(
            self.novela.segments[2].translation, "IMAGEN [[[IMG:1]]] APLICADA"
        )
        self.assertEqual(self.novela.segments[3].translation, "FURIGANA TRADUCIDO")
        self.assertEqual(self.novela.segments[4].translation, "DOS")
        self.assertEqual(self.novela.segments[9].translation, "FUERA DEL TOC NUEVO")

        # Sin avisos: los marcadores se restauraron correctamente.
        self.assertEqual(self.novela.warnings, [])

        # Nodos normales: se conserva la etiqueta contenedora y no quedan restos.
        h1 = chapter0.soup.find(id="t1")
        self.assertEqual(h1.name, "h1")
        self.assertEqual(h1.get_text(), "UNO")
        p1 = chapter0.soup.find(id="p1")
        self.assertEqual(p1.name, "p")
        self.assertEqual(p1.get_text(), "PARRAFO UNO NUEVO")
        serialized0 = str(chapter0.soup)
        self.assertNotIn("Capítulo uno", serialized0)
        self.assertNotIn("Primer párrafo.", serialized0)

        # La imagen inline se restaura en su lugar, sin dejar el marcador.
        image_node = chapter0.soup.find(id="pimg")
        self.assertEqual(len(image_node.find_all("img")), 1)
        self.assertEqual(image_node.find("img")["src"], "images/gaiji.png")
        self.assertEqual(image_node.find("img")["alt"], "gaiji")
        self.assertNotIn("[[[IMG:", str(image_node))
        self.assertNotIn("[[[IMG:", image_node.get_text())
        serialized_img = str(image_node)
        self.assertLess(serialized_img.index("IMAGEN "), serialized_img.index("<img"))
        self.assertLess(serialized_img.index("<img"), serialized_img.index(" APLICADA"))
        # El nodo con furigana se tradujo y ya no contiene lecturas rt/rp.
        ruby_node = chapter0.soup.find(id="pruby")
        self.assertEqual(ruby_node.get_text(), "FURIGANA TRADUCIDO")
        self.assertIsNone(ruby_node.find("rt"))
        self.assertIsNone(ruby_node.find("rp"))
        self.assertEqual(
            [
                (img.get("src"), img.get("alt"))
                for img in chapter0.soup.find_all("img")
            ],
            images_before,
        )

        # Resto de etiquetas traducibles.
        chapter1 = self.novela.chapters[1]
        self.assertEqual(chapter1.soup.find("h2").get_text(), "DOS")
        self.assertEqual(chapter1.soup.find("p").get_text(), "PARRAFO DOS NUEVO")
        self.assertEqual(chapter1.soup.find("blockquote").get_text(), "CITA NUEVA")
        self.assertEqual(chapter1.soup.find("li").get_text(), "ELEMENTO NUEVO")
        serialized1 = str(chapter1.soup)
        for old in (
            "Capítulo dos",
            "Segundo párrafo.",
            "Cita directa.",
            "Elemento de lista.",
        ):
            self.assertNotIn(old, serialized1)

        extra = self.novela.chapters[2]
        self.assertEqual(extra.soup.find("h1").get_text(), "EXTRA NUEVO")
        self.assertEqual(extra.soup.find("p").get_text(), "FUERA DEL TOC NUEVO")
        self.assertNotIn("Texto fuera del TOC.", str(extra.soup))

        # El contenido del ítem se sincroniza al aplicar (sin esperar a write).
        content0 = chapter0.item.get_content().decode("utf-8")
        self.assertIn("PARRAFO UNO NUEVO", content0)
        self.assertNotIn("Primer párrafo.", content0)
        self.assertNotIn("Capítulo uno", content0)
        self.assertIn("IMAGEN", content0)
        self.assertIn("APLICADA", content0)
        self.assertIn("<img", content0)
        self.assertIn("gaiji.png", content0)
        self.assertNotIn("imagen inline.", content0)
        self.assertNotIn("かんじ", content0)
        self.assertNotIn("<rt>", content0)
        content1 = chapter1.item.get_content().decode("utf-8")
        self.assertIn("CITA NUEVA", content1)
        self.assertNotIn("Cita directa.", content1)
        content_extra = extra.item.get_content().decode("utf-8")
        self.assertIn("FUERA DEL TOC NUEVO", content_extra)
        self.assertNotIn("Texto fuera del TOC.", content_extra)

    def test_missing_or_empty_translations_do_not_touch_nodes_or_chapters(self):
        original_contents = {
            c.index: c.item.get_content() for c in self.novela.chapters
        }

        applied = apply_translations(
            self.novela, {0: "SOLO UNO", 1: "   ", 999: "ID DESCONOCIDO"}
        )

        self.assertEqual(applied, [0])
        self.assertEqual(self.novela.segments[0].translation, "SOLO UNO")
        self.assertIsNone(self.novela.segments[1].translation)
        self.assertEqual(self.novela.chapters[0].soup.find(id="t1").get_text(), "SOLO UNO")
        # La traducción vacía no borra el nodo; la ausente tampoco se toca.
        self.assertEqual(
            self.novela.chapters[0].soup.find(id="p1").get_text(), "Primer párrafo."
        )
        self.assertEqual(self.novela.warnings, [])
        # Los capítulos sin traducciones aplicadas conservan sus bytes originales.
        self.assertEqual(self.novela.chapters[1].item.get_content(), original_contents[1])
        self.assertEqual(self.novela.chapters[2].item.get_content(), original_contents[2])

    def test_translation_text_is_inserted_as_text_not_markup(self):
        translated = "<b>NO</b> & <script>alert(1)</script>"
        applied = apply_translations(self.novela, {0: translated})

        self.assertEqual(applied, [0])
        h1 = self.novela.chapters[0].soup.find(id="t1")
        self.assertEqual(h1.get_text(), translated)
        # El texto traducido no se interpreta como HTML.
        self.assertIsNone(h1.find("b"))
        self.assertIsNone(h1.find("script"))
        content = self.novela.chapters[0].item.get_content().decode("utf-8")
        self.assertIn("&lt;b&gt;NO&lt;/b&gt;", content)
        self.assertNotIn("<b>NO</b>", content)

    def test_translation_missing_or_wrong_marker_is_not_applied(self):
        image_node = self.novela.chapters[0].soup.find(id="pimg")
        image_html_before = str(image_node)
        cases = [
            ("IMAGEN SIN MARCADOR", "falta"),
            ("A [[[IMG:1]]] B [[[IMG:1]]]", "repite"),
            ("A [[[IMG:2]]] B", "desconocido"),
            ("[[[IMG:1]]]", "vac"),
        ]
        for translation, expected_word in cases:
            with self.subTest(translation=translation):
                novela = extract_light_novel(str(self.src))
                node = novela.chapters[0].soup.find(id="pimg")
                before = str(node)
                images_before = [
                    (img.get("src"), img.get("alt"))
                    for img in novela.chapters[0].soup.find_all("img")
                ]
                applied = apply_translations(novela, {2: translation})
                self.assertEqual(applied, [])
                self.assertIsNone(novela.segments[2].translation)
                self.assertEqual(str(node), before)
                self.assertEqual(
                    [
                        (img.get("src"), img.get("alt"))
                        for img in novela.chapters[0].soup.find_all("img")
                    ],
                    images_before,
                )
                self.assertTrue(
                    any(
                        "Segmento 2" in warning
                        and "marcador" in warning.lower()
                        and expected_word in warning.lower()
                        for warning in novela.warnings
                    ),
                    novela.warnings,
                )

    def test_stray_marker_in_segment_without_images_is_not_applied(self):
        applied = apply_translations(
            self.novela, {1: "TEXTO [[[IMG:1]]] INESPERADO"}
        )
        self.assertEqual(applied, [])
        self.assertIsNone(self.novela.segments[1].translation)
        self.assertEqual(
            self.novela.chapters[0].soup.find(id="p1").get_text(),
            "Primer párrafo.",
        )
        self.assertTrue(
            any(
                "marcador" in warning.lower() and "inesperado" in warning.lower()
                for warning in self.novela.warnings
            ),
            self.novela.warnings,
        )

    def test_apply_rebuilds_missing_node_map_for_manually_built_books(self):
        # Simula un LightNovelEpub reconstruido sin el mapa interno de nodos.
        self.novela._nodes = {}
        applied = apply_translations(self.novela, {0: "RECONSTRUIDO"})
        self.assertEqual(applied, [0])
        self.assertEqual(
            self.novela.chapters[0].soup.find(id="t1").get_text(), "RECONSTRUIDO"
        )


class MetadataTests(_EpubTestCase):
    def setUp(self):
        super().setUp()
        self.novela = extract_light_novel(str(self.src))

    def test_updates_title_language_and_toc_without_duplicates(self):
        apply_metadata(
            self.novela,
            title="Título Nuevo",
            toc_titles={0: "Capítulo I", 1: "Capítulo II"},
            language="es",
        )
        book = self.novela.book
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "title")],
            ["Título Nuevo"],
        )
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "language")],
            ["es"],
        )
        self.assertEqual(book.title, "Título Nuevo")
        self.assertEqual(book.language, "es")
        self.assertEqual(
            [getattr(entry.link, "title", None) for entry in self.novela.toc_entries],
            ["Capítulo I", "Capítulo II"],
        )
        # Los enlaces reales de book.toc son los mismos objetos actualizados.
        self.assertEqual(book.toc[0].title, "Capítulo I")
        self.assertEqual(book.toc[1].title, "Capítulo II")

        # Autor, editorial y demás metadatos se conservan.
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "creator")],
            [AUTHOR],
        )
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "publisher")],
            [PUBLISHER],
        )

        # La instantánea de origen no se pisa.
        self.assertEqual(self.novela.title, TITLE)
        self.assertEqual(self.novela.language, LANGUAGE)
        self.assertEqual(
            [entry.source_title for entry in self.novela.toc_entries],
            list(TOC_TITLES),
        )

        # Repetir apply_metadata no duplica metadatos.
        apply_metadata(
            self.novela,
            title="Título Final",
            toc_titles={0: "Capítulo Primero", 1: "Capítulo Segundo"},
            language="es",
        )
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "title")],
            ["Título Final"],
        )
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "language")],
            ["es"],
        )
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "creator")],
            [AUTHOR],
        )
        self.assertEqual(
            [getattr(entry.link, "title", None) for entry in self.novela.toc_entries],
            ["Capítulo Primero", "Capítulo Segundo"],
        )

    def test_without_title_keeps_title_and_applies_default_language(self):
        apply_metadata(self.novela, toc_titles={0: "Cap I", 1: "Cap II"})
        book = self.novela.book
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "title")],
            [TITLE],
        )
        self.assertEqual(
            [value for value, _attrs in book.get_metadata("DC", "language")],
            ["es"],
        )
        self.assertEqual(
            [getattr(entry.link, "title", None) for entry in self.novela.toc_entries],
            ["Cap I", "Cap II"],
        )

    def test_out_of_range_toc_index_is_ignored(self):
        apply_metadata(self.novela, toc_titles={0: "Cap I", 99: "No existe"})
        self.assertEqual(self.novela.toc_entries[0].link.title, "Cap I")
        self.assertEqual(self.novela.toc_entries[1].link.title, TOC_TITLES[1])


class WriteTests(_EpubTestCase):
    def _prepare_for_write(self):
        novela = extract_light_novel(str(self.src))
        apply_translations(novela, _full_translations())
        apply_metadata(
            novela,
            title="Título Nuevo",
            toc_titles={0: "Capítulo I", 1: "Capítulo II"},
            language="es",
        )
        return novela

    def test_write_is_validated_and_updates_content_ncx_nav_and_opf(self):
        source_before = self.src.read_bytes()
        novela = self._prepare_for_write()
        out = self.tmp / "salida.epub"
        messages = []

        write_light_novel_epub(novela, str(out), logger=messages.append)

        self.assertTrue(out.is_file())
        validate_epub_file(out)
        self.assertTrue(messages)
        # El original no se modifica y no quedan temporales.
        self.assertEqual(self.src.read_bytes(), source_before)
        self.assertEqual(self._temp_epub_artifacts(), [])

        # NCX regenerado con título nuevo y títulos del índice nuevos.
        ncx_name, ncx_raw, ncx_texts = _ncx_values(out)
        self.assertTrue(ncx_name.lower().endswith(".ncx"))
        self.assertIn("Título Nuevo", ncx_texts)
        self.assertIn("Capítulo I", ncx_texts)
        self.assertIn("Capítulo II", ncx_texts)
        self.assertNotIn(TITLE, ncx_raw)
        self.assertNotIn("Capítulo 1", ncx_raw)
        self.assertNotIn("Capítulo 2", ncx_raw)

        # nav.xhtml regenerado con los títulos nuevos.
        nav_raw = _zip_text(out, "nav.xhtml")
        self.assertIn("Título Nuevo", nav_raw)
        self.assertIn("Capítulo I", nav_raw)
        self.assertIn("Capítulo II", nav_raw)
        self.assertNotIn(TITLE, nav_raw)
        self.assertNotIn("Capítulo 1", nav_raw)

        # Metadatos del OPF: un solo título/idioma y autor/editorial intactos.
        metadata = _opf_metadata(out)
        self.assertEqual(
            [value for value, _attrs in metadata["title"]], ["Título Nuevo"]
        )
        self.assertEqual(
            [value for value, _attrs in metadata["language"]], ["es"]
        )
        self.assertEqual(
            [value for value, _attrs in metadata["creator"]], [AUTHOR]
        )
        self.assertEqual(
            [value for value, _attrs in metadata["publisher"]], [PUBLISHER]
        )

        # Contenido traducido; imagen restaurada y furigana fuera.
        content0 = _zip_text(out, "chap_01.xhtml")
        self.assertIn("UNO", content0)
        self.assertIn("PARRAFO UNO NUEVO", content0)
        self.assertNotIn("Capítulo uno", content0)
        self.assertNotIn("Primer párrafo.", content0)
        self.assertIn("IMAGEN", content0)
        self.assertIn("APLICADA", content0)
        self.assertIn("<img", content0)
        self.assertIn("gaiji.png", content0)
        self.assertNotIn("imagen inline.", content0)
        self.assertNotIn("<rt>", content0)
        self.assertNotIn("かんじ", content0)
        self.assertNotIn("[[[IMG:", content0)

        content1 = _zip_text(out, "chap_02.xhtml")
        self.assertIn("DOS", content1)
        self.assertIn("PARRAFO DOS NUEVO", content1)
        self.assertIn("CITA NUEVA", content1)
        self.assertIn("ELEMENTO NUEVO", content1)
        for old in (
            "Capítulo dos",
            "Segundo párrafo.",
            "Cita directa.",
            "Elemento de lista.",
        ):
            self.assertNotIn(old, content1)
        content_extra = _zip_text(out, "extra.xhtml")
        self.assertIn("EXTRA NUEVO", content_extra)
        self.assertIn("FUERA DEL TOC NUEVO", content_extra)
        self.assertNotIn("Texto fuera del TOC.", content_extra)

        # Relectura con ebooklib: metadatos, TOC y texto coherentes.
        reloaded = epub.read_epub(str(out))
        self.assertEqual(
            [value for value, _attrs in reloaded.get_metadata("DC", "title")],
            ["Título Nuevo"],
        )
        self.assertEqual(
            [value for value, _attrs in reloaded.get_metadata("DC", "language")],
            ["es"],
        )
        self.assertEqual(_toc_titles_from_book(reloaded), ["Capítulo I", "Capítulo II"])
        reloaded_chap1 = next(
            item
            for item in reloaded.get_items()
            if getattr(item, "file_name", "") == "chap_01.xhtml"
        )
        self.assertIn("PARRAFO UNO NUEVO", reloaded_chap1.get_content().decode("utf-8"))

    def test_long_output_filename_uses_short_temporary_path(self):
        # Causa del fallo real: destino de 248 caracteres, temporal >260.
        # El destino cabe en Windows, pero el temporal no puede incluir su stem.
        novela = extract_light_novel(str(self.src))
        target_length = 250
        available = target_length - len(str(self.tmp)) - 1
        self.assertGreater(available, 40, "carpeta de prueba demasiado larga")
        filename = "N" * (available - len(".epub")) + ".epub"
        dest = self.tmp / filename
        self.assertEqual(len(str(dest)), target_length)
        self.assertLess(target_length, 260)

        write_light_novel_epub(novela, str(dest))

        self.assertTrue(dest.is_file())
        validate_epub_file(dest)
        self.assertEqual(self._temp_epub_artifacts(), [])

    def test_write_failure_preserves_destination_and_source(self):
        novela = extract_light_novel(str(self.src))
        source_before = self.src.read_bytes()
        dest = self.tmp / "destino.epub"
        dest.write_bytes(b"OLD-OUTPUT")

        with mock.patch.object(
            ln_epub.epub, "write_epub", side_effect=OSError("disco lleno")
        ):
            with self.assertRaises(IOError) as ctx:
                write_light_novel_epub(novela, str(dest))

        self.assertIn("disco lleno", str(ctx.exception))
        self.assertEqual(dest.read_bytes(), b"OLD-OUTPUT")
        self.assertEqual(self.src.read_bytes(), source_before)
        self.assertEqual(self._temp_epub_artifacts(), [])

    def test_silent_write_failure_does_not_replace_destination(self):
        novela = extract_light_novel(str(self.src))
        dest = self.tmp / "destino.epub"
        dest.write_bytes(b"OLD-OUTPUT")

        # ebooklib 0.17.1 atrapa IOError en write_epub y no genera el temporal.
        with mock.patch.object(ln_epub.epub, "write_epub", return_value=None):
            with self.assertRaises(IOError) as ctx:
                write_light_novel_epub(novela, str(dest))

        self.assertIn("no generó", str(ctx.exception).lower())
        self.assertEqual(dest.read_bytes(), b"OLD-OUTPUT")
        self.assertEqual(self._temp_epub_artifacts(), [])

    def test_validation_failure_preserves_destination_and_source(self):
        novela = extract_light_novel(str(self.src))
        source_before = self.src.read_bytes()
        dest = self.tmp / "destino.epub"
        dest.write_bytes(b"OLD-OUTPUT")

        # La validación es la de epub_handler, que _write_epub_atomically usa
        # antes de reemplazar el destino.
        with mock.patch.object(
            epub_handler, "validate_epub_file", side_effect=ValueError("validación fallida")
        ):
            with self.assertRaises(ValueError) as ctx:
                write_light_novel_epub(novela, str(dest))

        self.assertIn("validación fallida", str(ctx.exception))
        self.assertEqual(dest.read_bytes(), b"OLD-OUTPUT")
        self.assertEqual(self.src.read_bytes(), source_before)
        self.assertEqual(self._temp_epub_artifacts(), [])


class NavOnlyEpubTests(unittest.TestCase):
    """TOC anidado en nav.xhtml, sin NCX: se debe regenerar NCX/nav al escribir."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="facilepub-ln-nav-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = self.tmp / "nav_only.epub"
        _write_nav_only_epub(self.src)

    def test_nav_only_epub_extracts_nested_toc_and_writes_valid_ncx(self):
        novela = extract_light_novel(str(self.src))

        # TOC aplanado: Section (Parte I) + Link (Capítulo 1) + Link (Capítulo 2).
        self.assertEqual(
            [entry.source_title for entry in novela.toc_entries],
            ["Parte I", "Capítulo 1", "Capítulo 2"],
        )
        self.assertEqual(
            [entry.index for entry in novela.toc_entries], [0, 1, 2]
        )
        # El documento de la sección y los capítulos se resuelven en orden.
        self.assertEqual(
            [chapter.title for chapter in novela.chapters],
            ["Parte I", "Capítulo 1", "Capítulo 2"],
        )
        self.assertEqual(
            [chapter.segment_ids for chapter in novela.chapters],
            [[0, 1], [2, 3], [4, 5]],
        )
        self.assertEqual(novela.title, "Libro Nav")
        self.assertEqual(novela.language, "ja")
        self.assertFalse(
            any(
                (getattr(c.item, "file_name", "") or "").lower().endswith("nav.xhtml")
                for c in novela.chapters
            )
        )

        apply_metadata(
            novela,
            title="Libro Nuevo",
            toc_titles={0: "Parte Primera", 1: "Capítulo Uno", 2: "Capítulo Dos"},
        )
        out = self.tmp / "salida_nav.epub"
        write_light_novel_epub(novela, str(out))

        validate_epub_file(out)
        ncx_name, ncx_raw, ncx_texts = _ncx_values(out)
        self.assertTrue(ncx_name.lower().endswith(".ncx"))
        self.assertIn("Libro Nuevo", ncx_texts)
        self.assertIn("Parte Primera", ncx_texts)
        self.assertIn("Capítulo Uno", ncx_texts)
        self.assertIn("Capítulo Dos", ncx_texts)
        self.assertNotIn("Parte I", ncx_raw)
        self.assertNotIn("Capítulo 1", ncx_raw)

        nav_raw = _zip_text(out, "nav.xhtml")
        self.assertIn("Libro Nuevo", nav_raw)
        self.assertIn("Parte Primera", nav_raw)
        self.assertIn("Capítulo Uno", nav_raw)
        self.assertIn("Capítulo Dos", nav_raw)
        self.assertNotIn("Parte I", nav_raw)

        metadata = _opf_metadata(out)
        self.assertEqual(
            [value for value, _attrs in metadata["title"]], ["Libro Nuevo"]
        )
        # language por defecto de apply_metadata.
        self.assertEqual(
            [value for value, _attrs in metadata["language"]], ["es"]
        )
        self.assertEqual(
            [value for value, _attrs in metadata["creator"]], ["Autora Nav"]
        )
        self.assertEqual(
            [value for value, _attrs in metadata["publisher"]], ["Editorial Nav"]
        )

        reloaded = epub.read_epub(str(out))
        self.assertEqual(
            _toc_titles_from_book(reloaded),
            ["Parte Primera", "Capítulo Uno", "Capítulo Dos"],
        )
        self.assertEqual(
            [value for value, _attrs in reloaded.get_metadata("DC", "title")],
            ["Libro Nuevo"],
        )


class BookStatsTests(_EpubTestCase):
    def test_book_stats_sums_source_text_and_segments(self):
        novela = extract_light_novel(str(self.src))
        stats = book_stats(novela)

        self.assertIsInstance(stats, BookStats)
        self.assertEqual(
            stats.characters, sum(len(s.source_text) for s in novela.segments)
        )
        self.assertEqual(stats.segments, len(novela.segments))
        self.assertEqual(stats.segments, 10)
        self.assertGreater(stats.characters, 0)
        # Se dejan sin fijar para que el núcleo use su reparto conservador.
        self.assertIsNone(stats.voice_characters)
        self.assertIsNone(stats.voice_segments)


if __name__ == "__main__":
    unittest.main()

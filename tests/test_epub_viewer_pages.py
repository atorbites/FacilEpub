"""Pruebas del visor EPUB: todas las páginas con texto, incluidas las ajenas al TOC."""

import base64
import unittest
from pathlib import Path

from ebooklib import epub

from src.epub_viewer import extract_epub_content, extract_item_content


def _make_viewer_epub(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("facilepub-viewer-pages")
    book.set_title("Libro del Visor")
    book.set_language("ja")
    book.add_author("Autora Visor")

    image = epub.EpubImage()
    image.id = "img1"
    image.file_name = "images/gaiji.png"
    image.media_type = "image/png"
    image.content = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
    )
    book.add_item(image)

    front = epub.EpubHtml(title="", file_name="front.xhtml", lang="ja")
    front.content = (
        "<html><head><title>Portada</title></head><body>"
        "<p>Portada interior.</p>"
        "</body></html>"
    )
    chap1a = epub.EpubHtml(title="Capítulo Uno", file_name="chap_1a.xhtml", lang="ja")
    chap1a.content = (
        "<html><head><title>Cap 1</title></head><body>"
        "<h1>Capítulo Uno</h1>"
        "<p>Texto uno.</p>"
        "</body></html>"
    )
    chap1b = epub.EpubHtml(title="", file_name="chap_1b.xhtml", lang="ja")
    chap1b.content = (
        "<html><head><title>Cap 1 bis</title></head><body>"
        "<p>Texto dos.</p>"
        "<div>Directo en div.<p>Párrafo dentro de div.</p></div>"
        "<blockquote><p>Cita interior.</p></blockquote>"
        "</body></html>"
    )
    chap2 = epub.EpubHtml(title="Capítulo Dos", file_name="chap_2.xhtml", lang="ja")
    chap2.content = (
        "<html><head><title>Cap 2</title></head><body>"
        "<h2>Capítulo Dos</h2>"
        "<p>Texto <em>tres</em>.</p>"
        "</body></html>"
    )
    image_only = epub.EpubHtml(title="", file_name="image_only.xhtml", lang="ja")
    image_only.content = (
        "<html><head><title>Solo imagen</title></head><body>"
        '<div><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
        '<image width="10" height="10" href="images/gaiji.png"/></svg></div>'
        "</body></html>"
    )

    for item in (front, chap1a, chap1b, chap2, image_only):
        book.add_item(item)
    book.toc = (
        epub.Link("chap_1a.xhtml", "Capítulo Uno", "c1"),
        epub.Link("chap_2.xhtml", "Capítulo Dos", "c2"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", front, image_only, chap1a, chap1b, chap2]
    epub.write_epub(str(path), book, {"version": "3.0"})


class ViewerPagesTests(unittest.TestCase):
    def setUp(self):
        import shutil
        import tempfile

        self.tmp = Path(tempfile.mkdtemp(prefix="facilepub-viewer-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = self.tmp / "visor.epub"
        _make_viewer_epub(self.src)

    def test_viewer_includes_all_text_pages_in_spine_order(self):
        title, chapters = extract_epub_content(str(self.src))
        self.assertEqual(title, "Libro del Visor")

        # front, chap_1a, chap_1b y chap_2: se excluyen nav y la solo-imagen.
        self.assertEqual(len(chapters), 4)
        titles = [chapter_title for chapter_title, _content in chapters]
        self.assertIn("Capítulo Uno", titles)
        self.assertIn("Capítulo Dos", titles)
        self.assertEqual(len(set(titles)), 4)
        contents = [content for _title, content in chapters]
        joined = "\n".join(contents)

        for expected in (
            "Portada interior.",
            "Texto uno.",
            "Texto dos.",
            "Directo en div.",
            "Párrafo dentro de div.",
            "Cita interior.",
            "Texto tres.",
        ):
            self.assertIn(expected, joined)
        # Orden de lectura del spine.
        self.assertLess(joined.index("Portada interior."), joined.index("Texto uno."))
        self.assertLess(joined.index("Texto uno."), joined.index("Texto dos."))
        self.assertLess(joined.index("Texto dos."), joined.index("Texto tres."))
        # Sin duplicar el texto de párrafos anidados en contenedores.
        self.assertEqual(joined.count("Cita interior."), 1)
        self.assertEqual(joined.count("Párrafo dentro de div."), 1)
        self.assertEqual(joined.count("Directo en div."), 1)

    def test_extract_item_content_is_plain_text_and_skips_furigana(self):
        book = epub.read_epub(str(self.src))
        item = next(
            item
            for item in book.get_items()
            if getattr(item, "file_name", "") == "chap_2.xhtml"
        )
        content = extract_item_content(item)
        self.assertIn("Texto tres.", content)
        self.assertNotIn("<p>", content)

        ruby_book = epub.EpubBook()
        other = epub.EpubHtml(title="Ruby", file_name="ruby.xhtml", lang="ja")
        other.content = (
            "<html><body><p><ruby>漢字<rt>かんじ</rt></ruby>の文。</p></body></html>"
        )
        ruby_book.add_item(other)
        ruby_content = extract_item_content(other)
        self.assertIn("漢字の文。", ruby_content)
        self.assertNotIn("かんじ", ruby_content)


if __name__ == "__main__":
    unittest.main()

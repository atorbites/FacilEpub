"""Pruebas del formateo HTML del visor EPUB (Ola 0)."""
import unittest

from src.gui_pyside import EPUBViewerWindow, build_book_info_html


class ViewerFormatTests(unittest.TestCase):
    def render(self, content):
        # format_content_as_html no usa el estado de la ventana.
        return EPUBViewerWindow.format_content_as_html(None, content)

    def test_empty_content(self):
        self.assertEqual(self.render(""), "<p>Sin contenido disponible</p>")

    def test_equals_in_paragraph_is_not_a_heading(self):
        out = self.render("Una ecuacion x = y + 1 en medio del parrafo")
        self.assertEqual(out, "<p>Una ecuacion x = y + 1 en medio del parrafo</p>")

    def test_url_with_equals_is_preserved(self):
        out = self.render("Ver https://example.com/?a=1&b=2 para mas informacion")
        self.assertEqual(
            out, "<p>Ver https://example.com/?a=1&amp;b=2 para mas informacion</p>"
        )
        self.assertNotIn("<h3>", out)

    def test_heading_markers_become_h3(self):
        out = self.render("===========\nCapitulo Uno\n===========")
        self.assertEqual(out, "<h3>Capitulo Uno</h3>")

    def test_heading_with_equals_inside_title(self):
        out = self.render("=====\nA = B\n=====")
        self.assertEqual(out, "<h3>A = B</h3>")

    def test_h4_marker(self):
        out = self.render("--- Seccion ---")
        self.assertEqual(out, "<h4>Seccion</h4>")

    def test_quote_keeps_equals(self):
        out = self.render("> cita con a = b")
        self.assertEqual(out, "<blockquote>cita con a = b</blockquote>")

    def test_html_is_escaped(self):
        out = self.render("<script>alert(1)</script> & texto")
        self.assertEqual(out, "<p>&lt;script&gt;alert(1)&lt;/script&gt; &amp; texto</p>")

    def test_plain_equals_line_is_not_heading(self):
        out = self.render("==========")
        self.assertEqual(out, "<p>==========</p>")

    def test_mixed_blocks(self):
        content = (
            "Parrafo con x = y\n\n"
            "===========\nTitulo\n===========\n\n"
            "--- Sub ---\n\n"
            "> cita con a = b"
        )
        self.assertEqual(
            self.render(content),
            "<p>Parrafo con x = y</p>\n"
            "<h3>Titulo</h3>\n"
            "<h4>Sub</h4>\n"
            "<blockquote>cita con a = b</blockquote>",
        )


class BookInfoTests(unittest.TestCase):
    def test_metadata_is_escaped(self):
        out = build_book_info_html(
            {
                "title": "<i>Libro</i>",
                "author": "Autor <b>x</b>",
                "language": "es",
            }
        )
        self.assertTrue(out.startswith("<b>"))
        self.assertIn("&lt;i&gt;Libro&lt;/i&gt;", out)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", out)
        self.assertNotIn("<i>", out)
        self.assertIn(" | es", out)

    def test_unknown_metadata_defaults(self):
        self.assertEqual(build_book_info_html({}), "<b>Unknown</b>")


if __name__ == "__main__":
    unittest.main()

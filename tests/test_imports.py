"""Prueba de humo: los módulos principales se importan sin errores."""
import unittest


class ImportSmokeTests(unittest.TestCase):
    def test_core_modules_import(self):
        import src.epub_handler  # noqa: F401
        import src.epub_viewer  # noqa: F401
        import src.gui_pyside  # noqa: F401
        import src.main  # noqa: F401
        import src.ollama_translator  # noqa: F401
        import src.pdf_handler  # noqa: F401
        import src.translator  # noqa: F401


if __name__ == "__main__":
    unittest.main()

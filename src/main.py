import argparse
import os
from pathlib import Path
import time
import sys
import warnings

from .translator import translate_text_to_spanish
from .pdf_handler import extract_text_from_pdf
from .epub_handler import translate_epub, create_epub_from_texts
from .results import (
    TranslationStats,
    STATUS_PARTIAL,
    STATUS_CANCELLED,
    STATUS_FAILED,
    status_from_stats,
)

# Import language detection from GUI module
try:
    from .gui_pyside import detect_document_language
except ImportError:
    # Fallback if can't import from gui
    from langdetect import detect, LangDetectException
    
    def detect_document_language(file_path: str) -> str:
        """Detecta el idioma del documento."""
        return "English"  # Default fallback
# Suppress known FutureWarning from ebooklib about an internal search behavior
warnings.filterwarnings(
    "ignore",
    message=r".*This search incorrectly ignores the root element.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*pkg_resources is deprecated as an API.*",
    category=UserWarning,
)
try:
    # prefer PySide6 GUI if available
    from .gui_pyside import App
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    IS_PYSIDE = True
except Exception:
    from .gui import App
    IS_PYSIDE = False


def _configure_stdout():
    """Evita UnicodeEncodeError con rutas CJK cuando la salida está redirigida."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def launch_gui():
    """
    Launch the GUI application.
    """
    if IS_PYSIDE:
        # En Windows 11 + PySide6 6.10 el diálogo nativo de Windows cierra el
        # proceso (ucrtbase.dll, 0xc0000409). Forzamos los diálogos de Qt.
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
        q_app = QApplication(sys.argv)
        window = App()
        window.show()
        sys.exit(q_app.exec())
    else:
        # Fallback for non-pyside GUI
        app = App()
        app.mainloop()

def main_cli() -> int:
    """
    Main function to run the translation CLI.

    Códigos de salida:
        0 = traducción completa y archivo de salida verificado
        1 = error (no se guardó ninguna salida nueva)
        2 = traducción parcial (salida guardada con advertencias) o uso incorrecto
    """
    parser = argparse.ArgumentParser(
        description="Translate EPUB or PDF files to Spanish.",
        epilog="""
How to run:
1. Install dependencies:
   pip install -r requirements.txt

2. Run the GUI:
   python -m src.main --gui
   or
   python -m src.main (without arguments)

3. Run the CLI:
   python -m src.main "path/to/your/file.epub"
   or
   python -m src.main "path/to/your/file.pdf"
"""
    )
    parser.add_argument("input_file", nargs='?', type=str, help="The absolute path to the EPUB or PDF file to translate.")
    parser.add_argument("--gui", action="store_true", help="Launch the GUI instead of CLI mode.")
    
    args = parser.parse_args()
    
    # If --gui flag is set, launch GUI
    if args.gui:
        launch_gui()
        return 0
    
    # If no input file, show error
    if not args.input_file:
        print("Error: Please provide an input file or use --gui to launch the GUI.")
        parser.print_help()
        return 2
    
    input_path = Path(args.input_file)
    
    if not input_path.is_file():
        print(f"Error: The file '{input_path}' does not exist.")
        return 1

    print("-" * 50)
    print(f"Starting translation for: {input_path.name}")
    print("-" * 50)
    
    start_time = time.time()

    # Create the output path
    output_filename = f"{input_path.stem}_es.epub"
    output_path = input_path.parent / output_filename

    file_extension = input_path.suffix.lower()
    
    # Detect source language
    source_language = detect_document_language(str(input_path))
    if source_language not in ["Error", "Desconocido", "No determinado"]:
        print(f"Detected language: {source_language}")
    else:
        source_language = "English"
        print("Could not detect language, assuming English")

    partial = False
    if file_extension == '.epub':
        outcome = translate_epub(
            str(input_path), str(output_path), logger=print,
            source_language=source_language,
        )
        if outcome.status == STATUS_CANCELLED:
            print("Error: la traducción se canceló; no se guardó ningún archivo.")
            return 1
        if outcome.status == STATUS_FAILED:
            print(f"Error: {outcome.error or 'no se pudo traducir el EPUB.'}")
            return 1
        if not output_path.is_file():
            print(f"Error: no se encontró el archivo de salida '{output_path}'.")
            return 1
        partial = outcome.status == STATUS_PARTIAL
        if partial:
            print(
                f"Advertencia: traducción parcial ({outcome.failed} de {outcome.total} "
                "segmentos sin traducir)."
            )

    elif file_extension == '.pdf':
        # 1. Extract text from PDF
        print("Step 1/3: Extracting text from PDF...")
        pdf_pages_text = extract_text_from_pdf(str(input_path))
        
        if not pdf_pages_text:
            print("Could not extract any text from the PDF.")
            return 1
        
        print(f"Successfully extracted text from {len(pdf_pages_text)} pages.")
            
        # 2. Translate the text
        print("\nStep 2/3: Translating extracted text...")
        stats = TranslationStats(total=len(pdf_pages_text))
        translated_pages = translate_text_to_spanish(
            pdf_pages_text, logger=print, source_language=source_language, stats=stats
        )
        trans_status = status_from_stats(stats, cancelled=False)
        if trans_status == STATUS_FAILED:
            detail = stats.error or (
                f"la traducción falló ({stats.failed} de {stats.total} segmentos sin traducir)."
            )
            print(f"Error: {detail}")
            return 1
        if not translated_pages:
            print("Translation failed.")
            return 1
        partial = trans_status == STATUS_PARTIAL
        if partial:
            print(
                f"Advertencia: traducción parcial ({stats.failed} de {stats.total} "
                "segmentos sin traducir)."
            )

        # 3. Create a new EPUB with the translated text
        print("\nStep 3/3: Creating translated EPUB file...")
        book_title = input_path.stem
        outcome = create_epub_from_texts(
            translated_pages, book_title, str(output_path), logger=print
        )
        if outcome.status == STATUS_FAILED or not output_path.is_file():
            print(f"Error: {outcome.error or 'no se pudo crear el EPUB de salida.'}")
            return 1

    else:
        print(f"Error: Unsupported file type '{file_extension}'. Please provide an EPUB or PDF file.")
        return 1

    end_time = time.time()
    total_time = end_time - start_time

    print("-" * 50)
    if partial:
        print("Translation finished with warnings (partial translation).")
    else:
        print("Translation process completed successfully!")
    print(f"Translated file saved at: {output_path}")
    print(f"Total time taken: {total_time:.2f} seconds")
    print("-" * 50)
    return 2 if partial else 0

def main():
    """
    Main function to run the application.
    It will run the GUI if no arguments are provided or if --gui is passed,
    otherwise it will run the CLI.
    """
    if len(sys.argv) > 1:
        _configure_stdout()
        sys.exit(main_cli())
    else:
        launch_gui()

if __name__ == "__main__":
    main()

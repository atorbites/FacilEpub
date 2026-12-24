import argparse
import os
from pathlib import Path
import time
import sys
import warnings

from .translator import translate_text_to_spanish
from .pdf_handler import extract_text_from_pdf
from .epub_handler import translate_epub, create_epub_from_texts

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

def main_cli():
    """
    Main function to run the translation CLI.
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
        return
    
    # If no input file, show error
    if not args.input_file:
        print("Error: Please provide an input file or use --gui to launch the GUI.")
        parser.print_help()
        return
    
    input_path = Path(args.input_file)
    
    if not input_path.is_file():
        print(f"Error: The file '{input_path}' does not exist.")
        return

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

    if file_extension == '.epub':
        translate_epub(str(input_path), str(output_path), source_language=source_language)
        
    elif file_extension == '.pdf':
        # 1. Extract text from PDF
        print("Step 1/3: Extracting text from PDF...")
        pdf_pages_text = extract_text_from_pdf(str(input_path))
        
        if not pdf_pages_text:
            print("Could not extract any text from the PDF.")
            return
        
        print(f"Successfully extracted text from {len(pdf_pages_text)} pages.")
            
        # 2. Translate the text
        print("\nStep 2/3: Translating extracted text...")
        translated_pages = translate_text_to_spanish(pdf_pages_text, source_language=source_language)
        
        if not translated_pages:
            print("Translation failed.")
            return

        # 3. Create a new EPUB with the translated text
        print("\nStep 3/3: Creating translated EPUB file...")
        book_title = input_path.stem
        create_epub_from_texts(translated_pages, book_title, str(output_path))

    else:
        print(f"Error: Unsupported file type '{file_extension}'. Please provide an EPUB or PDF file.")
        return

    end_time = time.time()
    total_time = end_time - start_time

    print("-" * 50)
    print("Translation process completed successfully!")
    print(f"Translated file saved at: {output_path}")
    print(f"Total time taken: {total_time:.2f} seconds")
    print("-" * 50)

def main():
    """
    Main function to run the application.
    It will run the GUI if no arguments are provided or if --gui is passed,
    otherwise it will run the CLI.
    """
    if len(sys.argv) > 1:
        main_cli()
    else:
        launch_gui()

if __name__ == "__main__":
    main()

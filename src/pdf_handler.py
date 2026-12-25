from typing import List

def extract_text_from_pdf(file_path: str) -> List[str]:
    """
    Extracts text from a PDF file, page by page.

    Args:
        file_path: The path to the PDF file.

    Returns:
        A list of strings, where each string is the text content of a page.
    """
    texts = []
    try:
        # Import perezoso: PyMuPDF tarda ~45 ms en importarse y solo se necesita
        # cuando de verdad se procesa un PDF (mejora el arranque de la GUI).
        import fitz  # PyMuPDF
        with fitz.open(file_path) as doc:
            for page in doc:
                texts.append(page.get_text())
    except Exception as e:
        print(f"Error reading PDF file {file_path}: {e}")
    return texts

if __name__ == '__main__':
    # This is for testing purposes.
    # You would need to create a dummy PDF file named 'sample.pdf'
    # with some text to test this script directly.
    # For example:
    # try:
    #     text_pages = extract_text_from_pdf('sample.pdf')
    #     if text_pages:
    #         print(f"Successfully extracted {len(text_pages)} pages.")
    #         print("Text from first page:")
    #         print(text_pages[0][:200] + "...") # Print first 200 chars
    #     else:
    #         print("No text could be extracted, or the file was empty.")
    # except FileNotFoundError:
    #     print("Please create a 'sample.pdf' file to run this test.")
    pass

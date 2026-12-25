"""
EPUB Viewer Module - Permite visualizar el contenido de archivos EPUB de forma legible.
"""

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from typing import List, Tuple
import re


def extract_epub_content(file_path: str, book=None) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Extrae el contenido completo del EPUB de forma estructurada.
    
    Retorna:
        - Título del libro
        - Lista de tuplas (título_capítulo, contenido_html_limpio)

    Si se pasa ``book`` (un EpubBook ya leído) se reutiliza en lugar de volver
    a leer el archivo.
    """
    try:
        if book is None:
            book = epub.read_epub(file_path)
        
        # Obtener título del libro
        book_title = book.get_metadata('DC', 'title')
        if book_title:
            book_title = book_title[0][0] if isinstance(book_title, list) else str(book_title)
        else:
            book_title = "Untitled"
        
        chapters = []
        
        # Obtener tabla de contenidos
        try:
            toc = book.get_toc() if hasattr(book, 'get_toc') else getattr(book, 'toc', [])
        except:
            toc = []
        
        # Mapear capítulos del TOC
        processed_items = set()
        
        def process_toc(toc_entries, depth=0):
            for entry in toc_entries:
                try:
                    # Parse TOC entry
                    if isinstance(entry, tuple) and len(entry) >= 2:
                        link = entry[0]
                        title = getattr(link, 'title', str(link))
                        href = getattr(link, 'href', None)
                        children = entry[1] if len(entry) > 1 else None
                    else:
                        link = entry
                        title = getattr(link, 'title', str(link))
                        href = getattr(link, 'href', None)
                        children = None
                    
                    if not href:
                        if children:
                            process_toc(children, depth + 1)
                        continue
                    
                    # Obtener el item del EPUB
                    fname = href.split('#')[0]
                    if not fname or fname in processed_items:
                        if children:
                            process_toc(children, depth + 1)
                        continue
                    
                    try:
                        item = book.get_item_with_href(fname)
                    except:
                        item = None
                    
                    if item is None:
                        for doc in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
                            if getattr(doc, 'file_name', '') == fname or getattr(doc, 'id', '') == fname:
                                item = doc
                                break
                    
                    if item and item not in processed_items:
                        content = extract_item_content(item, title)
                        if content:
                            processed_items.add(item)
                            chapters.append((title if title else f"Chapter {len(chapters) + 1}", content))
                    
                    # Procesar sub-capítulos
                    if children:
                        process_toc(children, depth + 1)
                        
                except Exception as e:
                    print(f"Error procesando TOC entry: {e}")
                    continue
        
        if toc:
            process_toc(toc)
        
        # Si no hay capítulos del TOC, agregar todos los documentos
        if not chapters:
            try:
                for idx, item in enumerate(book.get_items_of_type(ebooklib.ITEM_DOCUMENT)):
                    if item not in processed_items:
                        try:
                            content = extract_item_content(item, None)
                            if content and content.strip():
                                processed_items.add(item)
                                chapters.append((f"Chapter {len(chapters) + 1}", content))
                        except Exception as e:
                            print(f"Error extrayendo documento {idx}: {e}")
            except Exception as e:
                print(f"Error accediendo a documentos: {e}")
        
        # Si aun no hay capitulos, raise error
        if not chapters:
            raise Exception("No se encontraron capitulos en el EPUB")
        
        return book_title, chapters
        
    except Exception as e:
        raise Exception(f"Error leyendo EPUB: {str(e)}")


def extract_item_content(item, title=None) -> str:
    """
    Extrae el contenido legible de un item EPUB.
    Mejora: mejor manejo de decodificación para EPUBs con caracteres especiales.
    """
    try:
        content = item.get_content()
        if isinstance(content, (bytes, bytearray)):
            # Intentar decodificación con múltiples encodings
            decodings = ['utf-8', 'utf-16', 'cp1252', 'iso-8859-1', 'shift_jis']
            decoded = False
            for encoding in decodings:
                try:
                    content = content.decode(encoding)
                    decoded = True
                    break
                except:
                    continue
            if not decoded:
                # Último fallback: ignorar errores
                content = content.decode('utf-8', errors='ignore')
        
        # Parse HTML
        soup = BeautifulSoup(content, 'html.parser')
        
        # Remover scripts y estilos
        for script in soup(['script', 'style']):
            script.decompose()
        
        # Extraer texto con estructura
        text_parts = []
        
        # Procesar headings y párrafos manteniendo estructura
        for element in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'div', 'blockquote', 'li']):
            text = element.get_text(strip=True)
            if text:
                if element.name in ['h1', 'h2', 'h3']:
                    text_parts.append(f"\n{'=' * len(text)}\n{text}\n{'=' * len(text)}\n")
                elif element.name in ['h4', 'h5', 'h6']:
                    text_parts.append(f"\n--- {text} ---\n")
                elif element.name == 'blockquote':
                    text_parts.append(f"\n> {text}\n")
                else:
                    text_parts.append(f"{text}\n")
        
        result = '\n'.join(text_parts).strip()
        return result if result else None
        
    except Exception as e:
        print(f"Error extracting item content: {e}")
        return None


def get_epub_metadata(file_path: str, book=None) -> dict:
    """
    Obtiene metadatos del EPUB (título, autor, descripción, etc.)

    Si se pasa ``book`` ya leído, no se vuelve a abrir el archivo.
    """
    try:
        if book is None:
            book = epub.read_epub(file_path)
        
        metadata = {
            'title': 'Unknown',
            'author': 'Unknown',
            'language': 'Unknown',
            'publisher': 'Unknown',
            'description': 'No description',
        }
        
        # Título
        title = book.get_metadata('DC', 'title')
        if title:
            metadata['title'] = title[0][0] if isinstance(title, list) else str(title)
        
        # Autor
        creator = book.get_metadata('DC', 'creator')
        if creator:
            metadata['author'] = creator[0][0] if isinstance(creator, list) else str(creator)
        
        # Idioma
        lang = book.get_metadata('DC', 'language')
        if lang:
            metadata['language'] = lang[0][0] if isinstance(lang, list) else str(lang)
        
        # Descripción
        desc = book.get_metadata('DC', 'description')
        if desc:
            metadata['description'] = desc[0][0] if isinstance(desc, list) else str(desc)
        
        # Publisher
        pub = book.get_metadata('DC', 'publisher')
        if pub:
            metadata['publisher'] = pub[0][0] if isinstance(pub, list) else str(pub)
        
        return metadata
        
    except Exception as e:
        return {'error': str(e)}

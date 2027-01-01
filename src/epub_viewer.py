"""
EPUB Viewer Module - Permite visualizar el contenido de archivos EPUB de forma legible.
"""

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString
from typing import List, Optional, Tuple
from urllib.parse import unquote
import re


_HEADING_TAGS = {
    "h1": 3,
    "h2": 3,
    "h3": 3,
    "h4": 2,
    "h5": 2,
    "h6": 2,
}
_BLOCK_TAGS = frozenset(
    {
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "li",
        "ul",
        "ol",
        "div",
        "section",
        "article",
        "header",
        "footer",
        "aside",
        "main",
        "nav",
        "figure",
        "figcaption",
        "table",
        "thead",
        "tbody",
        "tr",
        "td",
        "th",
        "dl",
        "dt",
        "dd",
        "pre",
        "hr",
    }
)
_SKIP_TAGS = frozenset(
    {"script", "style", "noscript", "head", "title", "rt", "rp"}
)


def _local_name(name) -> str:
    if not isinstance(name, str):
        return ""
    return name.rsplit("}", 1)[-1].rsplit(":", 1)[-1].strip().lower()


def _normalise_href(href) -> str:
    if href is None:
        return ""
    value = unquote(str(href)).split("#", 1)[0].strip()
    if not value:
        return ""
    return value.replace("\\", "/")


def _item_key(item) -> str:
    value = getattr(item, "file_name", None) or getattr(item, "id", None) or ""
    return _normalise_href(value)


def _is_nav_item(item) -> bool:
    if isinstance(item, epub.EpubNav):
        return True
    try:
        properties = getattr(item, "properties", None) or []
        if isinstance(properties, str):
            properties = properties.split()
        if any(str(prop).strip().lower() == "nav" for prop in properties):
            return True
    except Exception:
        pass
    file_name = str(getattr(item, "file_name", "") or "").replace("\\", "/").lower()
    return file_name.rsplit("/", 1)[-1] in {"nav.xhtml", "nav.htm"}


def _toc_title_map(book) -> dict:
    """Título TOC por documento normalizado (sin fragmento)."""
    titles = {}
    try:
        toc = book.get_toc() if hasattr(book, "get_toc") else getattr(book, "toc", [])
    except Exception:
        toc = getattr(book, "toc", []) or []

    def record(link):
        if link is None:
            return
        href = getattr(link, "href", None) or getattr(link, "file_name", None)
        title = getattr(link, "title", None)
        key = _normalise_href(href)
        if key and isinstance(title, str) and title.strip():
            titles.setdefault(key, title.strip())

    def walk(entries):
        if entries is None or isinstance(entries, (str, bytes)):
            return
        if hasattr(entries, "href") or hasattr(entries, "title"):
            record(entries)
            return
        try:
            iterator = iter(entries)
        except TypeError:
            return
        for entry in iterator:
            if entry is None or isinstance(entry, (str, bytes)):
                continue
            if isinstance(entry, (list, tuple)):
                if len(entry) >= 2:
                    link, children = entry[0], entry[1]
                    if hasattr(link, "href") or hasattr(link, "title"):
                        record(link)
                    else:
                        walk(link)
                    walk(children)
                else:
                    walk(entry)
            elif hasattr(entry, "href") or hasattr(entry, "title"):
                record(entry)
            else:
                walk(entry)

    walk(toc)
    return titles


def _ordered_document_items(book) -> List:
    """Documentos del libro en orden de lectura (spine y luego el resto)."""
    ordered = []
    seen = set()

    def add(item):
        if item is None or id(item) in seen:
            return
        try:
            if item.get_type() != ebooklib.ITEM_DOCUMENT and not isinstance(
                item, epub.EpubHtml
            ):
                return
        except Exception:
            return
        seen.add(id(item))
        ordered.append(item)

    spine = getattr(book, "spine", None) or []
    getter = getattr(book, "get_item_with_id", None)
    for entry in spine:
        idref = entry[0] if isinstance(entry, (tuple, list)) and entry else entry
        item = None
        if callable(getter) and idref is not None:
            try:
                item = getter(str(idref))
            except Exception:
                item = None
        if item is None:
            for candidate in getattr(book, "items", None) or []:
                if str(getattr(candidate, "id", "")) == str(idref):
                    item = candidate
                    break
        add(item)
    try:
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            add(item)
    except Exception:
        pass
    return ordered


def extract_epub_content(file_path: str, book=None) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Extrae el contenido completo del EPUB de forma estructurada.

    Recorre todos los documentos de texto en el orden del spine (no solo los
    que aparecen en el TOC), excluyendo el documento de navegación y las
    páginas que solo contienen imágenes. Los documentos ajenos al TOC reciben
    un título de respaldo para que puedan seleccionarse en el visor.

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
        book_title = book.get_metadata("DC", "title")
        if book_title:
            book_title = (
                book_title[0][0] if isinstance(book_title, list) else str(book_title)
            )
        else:
            book_title = "Untitled"

        chapters: List[Tuple[str, str]] = []
        toc_titles = _toc_title_map(book)

        for item in _ordered_document_items(book):
            if _is_nav_item(item):
                continue
            content = extract_item_content(item)
            if not content:
                continue
            key = _item_key(item)
            title = toc_titles.get(key)
            if not title:
                item_title = getattr(item, "title", None)
                if (
                    isinstance(item_title, str)
                    and item_title.strip()
                    and item_title.strip() != book_title
                ):
                    title = item_title.strip()
            if not title:
                title = f"Página {len(chapters) + 1}"
            chapters.append((title, content))

        if not chapters:
            raise Exception("No se encontraron capitulos en el EPUB")

        return book_title, chapters

    except Exception as e:
        raise Exception(f"Error leyendo EPUB: {str(e)}")


def _normalise_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _all_text(element) -> str:
    """Texto visible del elemento (incluye hijos inline, excluye rt/rp/script)."""
    parts: List[str] = []

    def walk(node):
        try:
            children = list(getattr(node, "children", []) or [])
        except Exception:
            return
        for child in children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                parts.append(str(child))
                continue
            name = _local_name(getattr(child, "name", ""))
            if not name:
                parts.append(str(child))
                continue
            if name in _SKIP_TAGS:
                continue
            if name == "br":
                parts.append(" ")
                continue
            walk(child)

    walk(element)
    return _normalise_spaces("".join(parts)).strip()


def _split_inline_and_blocks(element) -> Tuple[str, List]:
    """Separa el texto inline propio de los bloques hijos, en orden."""
    parts: List[str] = []
    blocks: List = []

    def collect(node):
        try:
            children = list(getattr(node, "children", []) or [])
        except Exception:
            return
        for child in children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                parts.append(str(child))
                continue
            name = _local_name(getattr(child, "name", ""))
            if not name:
                parts.append(str(child))
                continue
            if name in _SKIP_TAGS:
                continue
            if name == "br":
                parts.append(" ")
                continue
            if name in _BLOCK_TAGS:
                blocks.append(child)
                continue
            collect(child)

    collect(element)
    return _normalise_spaces("".join(parts)).strip(), blocks


def extract_item_content(item, title=None) -> Optional[str]:
    """Extrae el contenido legible de un item EPUB como texto estructurado.

    Usa el orden del documento y evita duplicar el texto de párrafos anidados:
    los contenedores aportan su texto inline directo y luego se recorren sus
    bloques hijos. Los encabezados se marcan con ``=``/``---`` para que el
    visor los formatee; las citas directas con ``>``. Las lecturas furigana
    (``rt``/``rp``) no se muestran.
    """
    try:
        content = item.get_content()
        if isinstance(content, (bytes, bytearray)):
            decodings = ["utf-8", "utf-16", "cp1252", "iso-8859-1", "shift_jis"]
            for encoding in decodings:
                try:
                    content = content.decode(encoding)
                    break
                except Exception:
                    continue
            else:
                content = content.decode("utf-8", errors="ignore")
        elif content is None:
            return None
        elif not isinstance(content, str):
            content = str(content)

        soup = BeautifulSoup(content, "html.parser")
        for tag in soup(["script", "style", "noscript", "rt", "rp"]):
            tag.decompose()
        root = soup.body or soup
        blocks: List[str] = []

        def emit(element) -> None:
            name = _local_name(getattr(element, "name", ""))
            if name in _HEADING_TAGS:
                text = _all_text(element)
                if not text:
                    return
                if _HEADING_TAGS[name] == 3:
                    marker = "=" * max(3, len(text))
                    blocks.append(f"{marker}\n{text}\n{marker}")
                else:
                    blocks.append(f"--- {text} ---")
                return
            if name in ("p", "pre"):
                text = _all_text(element)
                if text:
                    blocks.append(text)
                return
            if name == "hr":
                return
            own, children = _split_inline_and_blocks(element)
            if name == "blockquote":
                if own:
                    blocks.append(f"> {own}")
            elif own:
                blocks.append(own)
            for child in children:
                emit(child)

        emit(root)
        result = "\n\n".join(blocks).strip()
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
            "title": "Unknown",
            "author": "Unknown",
            "language": "Unknown",
            "publisher": "Unknown",
            "description": "No description",
        }

        # Título
        title = book.get_metadata("DC", "title")
        if title:
            metadata["title"] = (
                title[0][0] if isinstance(title, list) else str(title)
            )

        # Autor
        creator = book.get_metadata("DC", "creator")
        if creator:
            metadata["author"] = (
                creator[0][0] if isinstance(creator, list) else str(creator)
            )

        # Idioma
        lang = book.get_metadata("DC", "language")
        if lang:
            metadata["language"] = lang[0][0] if isinstance(lang, list) else str(lang)

        # Descripción
        desc = book.get_metadata("DC", "description")
        if desc:
            metadata["description"] = (
                desc[0][0] if isinstance(desc, list) else str(desc)
            )

        # Publisher
        pub = book.get_metadata("DC", "publisher")
        if pub:
            metadata["publisher"] = pub[0][0] if isinstance(pub, list) else str(pub)

        return metadata

    except Exception as e:
        return {"error": str(e)}

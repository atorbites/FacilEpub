"""Integración EPUB del modo novela ligera (Hito 2).

Este módulo es la capa que conecta un EPUB real con el motor de funciones IA:

* ``extract_light_novel`` lee el libro una sola vez con ebooklib, parsea cada
  documento con BeautifulSoup una sola vez y produce ``Segment`` secuenciales.
* ``apply_translations`` aplica traducciones sobre los nodos ya en memoria sin
  volver a leer el EPUB ni reparsearlo.
* ``apply_metadata`` actualiza título, idioma y títulos del índice conservando
  autor/editorial y sin duplicar metadatos DC.
* ``write_light_novel_epub`` sincroniza lo aplicado y escribe de forma atómica y
  validada reutilizando las garantías de ``epub_handler`` (Ola 2).
* ``book_stats`` alimenta el estimador de costos de ``light_novel_core``.

Decisiones de conservación (Hito 2):

* No se toca el marcado al extraer: no se quitan furigana/``rt``, CSS ni
  formato. Esa limpieza pertenece al Hito 4. Solo se lee el texto de las
  etiquetas traducibles del modo clásico.
* ``apply_translations`` sustituye el contenido de una etiqueta normal por el
  texto traducido manteniendo la etiqueta contenedora. Si el nodo contiene
  ``img``, ``svg``, ``math``, ``audio`` o ``video``, no se toca y se registra un
  aviso: perder esos elementos no es aceptable y su protección con marcadores
  llegará en el Hito 4.
* Solo se reserializan los capítulos en los que se aplicó alguna traducción. El
  resto conserva sus bytes originales.

Uso típico (orquestador)::

    novela = extract_light_novel(entrada, logger=log)
    stats = book_stats(novela)
    ...
    apply_translations(novela, traducciones_por_id)
    apply_metadata(novela, title=titulo_es, toc_titles=titulos_es, language="es")
    write_light_novel_epub(novela, salida, logger=log)

Notas de contrato:

* ``LightNovelEpub.title`` y ``LightNovelEpub.language`` son la instantánea de
  los metadatos de origen (los que se usan como idioma de entrada). Los cambios
  de salida se guardan en ``epub.book`` y no se reflejan en esos campos.
* ``write_light_novel_epub`` devuelve ``None`` y propaga ``IOError``/``ValueError``
  si la escritura o la validación fallan, igual que ``_write_epub_atomically``.
  El destino solo se reemplaza tras validar el temporal; si falla, el archivo
  existente y el EPUB original quedan intactos.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional
from urllib.parse import unquote

import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub

# Helpers de la Ola 2 reutilizados tal cual. ``_ensure_ncx`` ya llama a
# ``_ensure_toc_uids`` y ``_write_epub_atomically`` valida con
# ``validate_epub_file`` antes de reemplazar el destino; no se duplica esa
# lógica aquí. Se importan también para que estén disponibles para los
# consumidores y las pruebas de integración.
from .epub_handler import (
    _ensure_ncx,
    _ensure_toc_uids,
    _write_epub_atomically,
    validate_epub_file,
)
from .light_novel_core import BookStats
from .light_novel_models import Segment

__all__ = [
    "LightNovelChapter",
    "LightNovelEpub",
    "TocEntry",
    "apply_metadata",
    "apply_translations",
    "book_stats",
    "extract_light_novel",
    "write_light_novel_epub",
]

# Mismas etiquetas traducibles que ``translate_epub`` del modo clásico.
TEXT_TAGS: tuple[str, ...] = (
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "blockquote",
)

# Un nodo dentro de estos ancestros no es texto de lectura.
_IGNORED_ANCESTOR_TAGS = frozenset({"style", "script", "head", "title"})

# Elementos no textuales que no deben perderse al reemplazar el contenido de
# un nodo. Su protección con marcadores es Hito 4; aquí se omiten con aviso.
_PROTECTED_INLINE_TAGS = frozenset({"img", "svg", "math", "audio", "video"})

_NO_TOC_PREFIX = "[No TOC]"

_DC_NS = getattr(epub, "NAMESPACES", {}).get(
    "DC", "http://purl.org/dc/elements/1.1/"
)

_MISSING = object()


# ---------------------------------------------------------------------------
# Modelos de datos
# ---------------------------------------------------------------------------


@dataclass
class LightNovelChapter:
    """Capítulo (documento XHTML) con su sopa y sus segmentos asociados."""

    index: int
    title: str
    item: Any
    soup: Any
    segment_ids: list[int]


@dataclass
class TocEntry:
    """Entrada aplanada del índice; ``link`` es el objeto de ebooklib."""

    index: int
    source_title: str
    link: Any


@dataclass
class LightNovelEpub:
    """Estado en memoria del EPUB de novela ligera.

    ``_nodes`` es estado interno: asocia cada id de ``Segment`` con el nodo
    BeautifulSoup que se extrajo. Se guarda aquí para no volver a parsear el
    documento al aplicar traducciones. No forma parte de la API pública.
    """

    book: Any
    source_path: str
    title: str
    language: str
    chapters: list[LightNovelChapter]
    segments: list[Segment]
    toc_entries: list[TocEntry]
    warnings: list[str]
    # Estado interno, no forma parte del constructor ni de la API pública.
    _nodes: dict[int, Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------


def _log(logger: Optional[Callable[[str], None]], message: str) -> None:
    if logger is None:
        return
    try:
        logger(message)
    except Exception:
        # Un logger defectuoso no debe interrumpir la extracción/escritura.
        pass


def _add_warning(warnings: list[str], message: str) -> None:
    """Añade un aviso sin duplicarlo (las operaciones pueden repetirse)."""
    if message not in warnings:
        warnings.append(message)


def _local_tag_name(name: Any) -> str:
    """Nombre local de una etiqueta, sin namespace y en minúsculas."""
    if not isinstance(name, str):
        return ""
    name = name.rsplit("}", 1)[-1]
    name = name.rsplit(":", 1)[-1]
    return name.strip().lower()


def _is_nav_item(item: Any) -> bool:
    """Indica si el ítem es el documento de navegación (no es contenido)."""
    if isinstance(item, epub.EpubNav):
        return True
    properties = getattr(item, "properties", None) or []
    if isinstance(properties, str):
        properties = properties.split()
    if any(str(prop).strip().lower() == "nav" for prop in properties):
        return True
    # Algunos EPUB no marcan properties="nav" pero el archivo se llama nav.xhtml.
    file_name = str(getattr(item, "file_name", "") or "").replace("\\", "/").lower()
    return file_name.rsplit("/", 1)[-1] in {"nav.xhtml", "nav.htm"}


def _item_key(item: Any) -> Optional[str]:
    value = getattr(item, "file_name", None) or getattr(item, "id", None)
    return str(value) if value else None


def _normalise_href(href: Any) -> str:
    """Normaliza un href del TOC (sin fragmento, sin escape URL, con ``/``)."""
    if href is None:
        return ""
    value = unquote(str(href)).split("#", 1)[0].strip()
    if not value:
        return ""
    value = value.replace("\\", "/")
    return posixpath.normpath(value)


def _iter_toc_links(entries: Any) -> Iterator[Any]:
    """Aplana el TOC de ebooklib tolerando Link, Section, EpubHtml y anidados.

    Un TOC puede ser una lista/tupla de enlaces, o contener pares
    ``(Section|Link|EpubHtml, [hijos])``. Se recorre en el mismo orden en que
    ebooklib lo escribirá en el NCX/nav.
    """
    if entries is None or isinstance(entries, (str, bytes)):
        return
    if hasattr(entries, "title") or hasattr(entries, "href") or hasattr(
        entries, "file_name"
    ):
        yield entries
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
                if link is not None:
                    yield from _iter_toc_links(link)
                if children:
                    yield from _iter_toc_links(children)
            else:
                yield from _iter_toc_links(entry)
        elif hasattr(entry, "title") or hasattr(entry, "href") or hasattr(
            entry, "file_name"
        ):
            yield entry
        else:
            # Iterable anidado sin atributos de enlace.
            yield from _iter_toc_links(entry)


def _extract_toc_entries(book: Any) -> list[TocEntry]:
    toc = getattr(book, "toc", None) or []
    get_toc = getattr(book, "get_toc", None)
    if callable(get_toc):
        try:
            toc = get_toc() or toc
        except Exception:
            pass
    entries: list[TocEntry] = []
    for link in _iter_toc_links(toc):
        raw_title = getattr(link, "title", None)
        title = "" if raw_title is None else str(raw_title)
        entries.append(TocEntry(index=len(entries), source_title=title, link=link))
    return entries


def _first_dc_value(book: Any, name: str) -> str:
    try:
        values = book.get_metadata("DC", name) or []
    except Exception:
        values = []
    for item in values:
        try:
            value = item[0]
        except (TypeError, IndexError):
            continue
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _inside_ignored_tags(node: Any) -> bool:
    parent = getattr(node, "parent", None)
    while parent is not None:
        name = _local_tag_name(getattr(parent, "name", ""))
        if name in _IGNORED_ANCESTOR_TAGS:
            return True
        parent = getattr(parent, "parent", None)
    return False


def _node_text(node: Any) -> str:
    """Texto legible de un nodo sin alterar el marcado.

    A diferencia de ``get_text(strip=True)`` (que concatena nodos hijos sin
    separador y pierde espacios en ``Hola <em>mundo</em>``), se parte del texto
    tal cual y solo se colapsan los espacios ASCII. Así no se pegan palabras ni
    se añaden espacios donde el original no los tenía (importante en japonés),
    y se conservan las lecturas ``rt`` para que Hito 4 las trate.
    """
    raw = node.get_text("", strip=False)
    return re.sub(r"[ \t\r\n\f\v]+", " ", raw).strip()


def _has_translatable_ancestor(node: Any) -> bool:
    """True si algún ancestro del nodo ya es un tag traducible.

    Un EPUB puede anidar tags traducibles (``blockquote > p``, ``li > p``).
    Extraer ambos duplicaría el texto y, al traducir el ancestro, el hijo
    quedaría desprendido y se contaría como fallo. Se traduce solo el ancestro
    exterior, salvo que ese ancestro esté protegido por una imagen u otro
    elemento no textual: en tal caso no se reemplazará, y el nodo interior
    (que puede no contener imágenes) sí debe traducirse. El Hito 4 se ocupará
    de conservar la estructura interna con marcadores.
    """
    parent = getattr(node, "parent", None)
    while parent is not None:
        name = getattr(parent, "name", None)
        if name in TEXT_TAGS and not _protected_inline_tags(parent):
            return True
        if name in (None, "[document]", "body", "html"):
            break
        parent = getattr(parent, "parent", None)
    return False


def _collect_text_nodes(soup: Any) -> list[tuple[Any, str]]:
    """Nodos traducibles de un documento, en orden, con su texto."""
    nodes: list[tuple[Any, str]] = []
    for node in soup.find_all(list(TEXT_TAGS)):
        if _inside_ignored_tags(node) or _has_translatable_ancestor(node):
            continue
        text = _node_text(node)
        if not text:
            continue
        nodes.append((node, text))
    return nodes


def _resolve_toc_item(book: Any, fname: str, items_by_href: Mapping[str, Any]) -> Any:
    """Resuelve el href normalizado de una entrada TOC a su ítem del libro."""
    getter = getattr(book, "get_item_with_href", None)
    candidates = []
    for candidate in (
        fname,
        _normalise_href(fname),
        unquote(fname),
        _normalise_href(unquote(fname)),
    ):
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        if callable(getter):
            try:
                item = getter(candidate)
            except Exception:
                item = None
            if item is not None:
                return item
        if candidate in items_by_href:
            return items_by_href[candidate]
    return None


def _nodes_for(epub: LightNovelEpub) -> dict[int, Any]:
    """Mapa id de segmento -> nodo, con reconstrucción tolerante si falta.

    ``extract_light_novel`` siempre rellena ``_nodes``. La reconstrucción
    permite que un ``LightNovelEpub`` montado a mano (con ``soup`` y
    ``segment_ids``) también funcione con ``apply_translations``.
    """
    nodes = getattr(epub, "_nodes", None)
    if nodes:
        return nodes
    rebuilt: dict[int, Any] = {}
    for chapter in getattr(epub, "chapters", None) or []:
        soup = getattr(chapter, "soup", None)
        if soup is None:
            continue
        try:
            soup_nodes = [node for node, _text in _collect_text_nodes(soup)]
        except Exception:
            continue
        for segment_id, node in zip(
            list(getattr(chapter, "segment_ids", None) or []), soup_nodes
        ):
            rebuilt[segment_id] = node
    if rebuilt:
        try:
            epub._nodes = rebuilt
        except Exception:
            pass
    return rebuilt


def _translation_value(mapping: Any, key: int) -> Any:
    """Busca una traducción por id entero, tolerando claves numéricas en texto.

    El contrato es ``Mapping[int, str]``; se aceptan además claves ``"0"`` (por
    ejemplo, tras un round-trip JSON) y listas indexadas por id.
    """
    if mapping is None:
        return None
    if isinstance(mapping, (list, tuple)):
        if isinstance(key, int) and 0 <= key < len(mapping):
            return mapping[key]
        return None
    try:
        if key in mapping:
            return mapping[key]
    except Exception:
        pass
    try:
        getter = getattr(mapping, "get")
        return getter(str(key))
    except Exception:
        return None


def _protected_inline_tags(node: Any) -> list[str]:
    """Elementos no textuales presentes en el nodo (él mismo o descendientes)."""
    found: list[str] = []
    if node is None:
        return found
    own_name = _local_tag_name(getattr(node, "name", ""))
    if own_name in _PROTECTED_INLINE_TAGS:
        found.append(own_name)
    try:
        descendants = node.find_all(True)
    except Exception:
        descendants = []
    for descendant in descendants:
        name = _local_tag_name(getattr(descendant, "name", ""))
        if name in _PROTECTED_INLINE_TAGS and name not in found:
            found.append(name)
    return found


def _sync_chapter(chapter: LightNovelChapter) -> None:
    item = getattr(chapter, "item", None)
    soup = getattr(chapter, "soup", None)
    if item is None or soup is None:
        return
    item.set_content(str(soup).encode("utf-8"))


def _sync_chapters(epub: LightNovelEpub, chapter_indices: set[int]) -> None:
    for chapter in getattr(epub, "chapters", None) or []:
        if getattr(chapter, "index", None) in chapter_indices:
            _sync_chapter(chapter)


def _sync_translated_chapters(epub: LightNovelEpub) -> None:
    """Sincroniza los capítulos que tienen alguna traducción marcada.

    Solo esos capítulos se reserializan; los no traducidos conservan sus bytes
    originales (incluidos furigana/``rt``, CSS y formato).
    """
    segments = {
        segment.id: segment for segment in getattr(epub, "segments", None) or []
    }
    for chapter in getattr(epub, "chapters", None) or []:
        segment_ids = list(getattr(chapter, "segment_ids", None) or [])
        if any(
            getattr(segments.get(segment_id), "translation", None) is not None
            for segment_id in segment_ids
        ):
            _sync_chapter(chapter)


def _set_dc_metadata(book: Any, name: str, value: str) -> None:
    """Sustituye una propiedad DC por un único valor, conservando atributos.

    No usa ``book.set_title``/``book.set_language`` porque esos métodos hacen
    ``append`` y duplicarían el metadato al actualizar un libro leído. Se
    conservan los atributos del primer valor existente (p. ej. un ``id``) y el
    resto de metadatos (autor, editorial, identificador...) queda intacto.
    """
    metadata = getattr(book, "metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}
        try:
            book.metadata = metadata
        except Exception:
            return
    dc = metadata.get(_DC_NS)
    if not isinstance(dc, dict):
        dc = {}
        metadata[_DC_NS] = dc
    existing = dc.get(name) or []
    attrs = None
    if existing:
        first = existing[0]
        if (
            isinstance(first, (tuple, list))
            and len(first) >= 2
            and isinstance(first[1], dict)
        ):
            # Se conserva también un dict vacío (forma habitual tras leer OPF).
            attrs = dict(first[1])
    dc[name] = [(value, attrs)]


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------


def extract_light_novel(
    file_path: str, logger: Optional[Callable[[str], None]] = None
) -> LightNovelEpub:
    """Lee un EPUB y extrae sus capítulos y segmentos traducibles.

    - Una lectura del libro (``epub.read_epub``) y un único parseo de
      BeautifulSoup por documento de contenido.
    - Recorre todos los documentos de texto, no solo los del TOC: primero los
      documentos referenciados por el TOC en su orden (aplanado) y después los
      documentos con texto no listados en el TOC, en el orden del libro.
    - No trata ``nav.xhtml`` (ni ítems ``EpubNav``/``properties="nav"``) como
      contenido.
    - Los ids de ``Segment`` son secuenciales 0..n-1; cada capítulo guarda sus
      ``segment_ids``.
    - El texto de cada segmento se toma del nodo y solo se colapsan espacios
      ASCII (no se pegan palabras alrededor de etiquetas inline). No se modifica
      el marcado ni se quitan furigana/``rt``.
    """
    _log(logger, f"Leyendo EPUB: {file_path}")
    book = epub.read_epub(str(file_path))

    title = _first_dc_value(book, "title") or str(getattr(book, "title", "") or "")
    language = _first_dc_value(book, "language") or str(
        getattr(book, "language", "") or ""
    )
    toc_entries = _extract_toc_entries(book)

    all_doc_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
    parsed: dict[str, tuple[Any, Any, list[tuple[Any, str]]]] = {}
    items_by_href: dict[str, Any] = {}
    warnings_list: list[str] = []

    # Fase única de parseo: un BeautifulSoup por documento (el nav se omite).
    for item in all_doc_items:
        key = _item_key(item)
        if not key:
            continue
        if _is_nav_item(item):
            continue
        file_name = getattr(item, "file_name", None) or key
        soup = None
        nodes: list[tuple[Any, str]] = []
        try:
            raw = item.get_content()
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8", errors="ignore")
            elif raw is None:
                raw = ""
            elif not isinstance(raw, str):
                raw = str(raw)
            soup = BeautifulSoup(raw, "html.parser")
            nodes = _collect_text_nodes(soup)
        except Exception as exc:
            _add_warning(
                warnings_list,
                f"No se pudo analizar el documento {file_name!r}: {exc}",
            )
            soup = None
            nodes = []
        parsed[key] = (item, soup, nodes)
        items_by_href[key] = item
        normalized = _normalise_href(key)
        if normalized:
            items_by_href.setdefault(normalized, item)
        item_id = getattr(item, "id", None)
        if item_id:
            items_by_href.setdefault(str(item_id), item)

    chapters: list[LightNovelChapter] = []
    segments: list[Segment] = []
    node_map: dict[int, Any] = {}
    processed_keys: set[str] = set()

    def _add_chapter(
        chapter_title: str, item: Any, soup: Any, parsed_nodes: list[tuple[Any, str]]
    ) -> None:
        chapter_index = len(chapters)
        segment_ids: list[int] = []
        for node, text in parsed_nodes:
            segment_id = len(segments)
            segments.append(
                Segment(
                    id=segment_id,
                    chapter_index=chapter_index,
                    source_text=text,
                )
            )
            node_map[segment_id] = node
            segment_ids.append(segment_id)
        chapters.append(
            LightNovelChapter(
                index=chapter_index,
                title=chapter_title,
                item=item,
                soup=soup,
                segment_ids=segment_ids,
            )
        )

    # 1) Capítulos en el orden del TOC.
    for toc_entry in toc_entries:
        link = toc_entry.link
        href = getattr(link, "href", None) or getattr(link, "file_name", None)
        fname = _normalise_href(href)
        if not fname:
            continue
        item = _resolve_toc_item(book, fname, items_by_href)
        if item is None:
            continue
        key = _item_key(item)
        if not key or key in processed_keys:
            continue
        parsed_doc = parsed.get(key)
        if parsed_doc is None or parsed_doc[1] is None or not parsed_doc[2]:
            continue
        processed_keys.add(key)
        raw_title = getattr(link, "title", None)
        toc_title = "" if raw_title is None else str(raw_title).strip()
        fallback_title = getattr(item, "file_name", None) or fname
        _add_chapter(
            toc_title or fallback_title, item, parsed_doc[1], parsed_doc[2]
        )

    # 2) Documentos con texto que no aparecen en el TOC.
    non_toc_count = 0
    for item in all_doc_items:
        key = _item_key(item)
        if not key or key in processed_keys:
            continue
        parsed_doc = parsed.get(key)
        if parsed_doc is None or parsed_doc[1] is None or not parsed_doc[2]:
            continue
        processed_keys.add(key)
        file_name = getattr(item, "file_name", None) or key
        _add_chapter(
            f"{_NO_TOC_PREFIX} {file_name}", item, parsed_doc[1], parsed_doc[2]
        )
        non_toc_count += 1

    result = LightNovelEpub(
        book=book,
        source_path=str(file_path),
        title=title,
        language=language,
        chapters=chapters,
        segments=segments,
        toc_entries=toc_entries,
        warnings=warnings_list,
    )
    result._nodes = node_map
    _log(
        logger,
        f"Extracción lista: {len(chapters)} capítulos "
        f"({non_toc_count} fuera del TOC), {len(segments)} segmentos.",
    )
    return result


def apply_translations(
    epub: LightNovelEpub, translations: Mapping[int, str]
) -> list[int]:
    """Aplica traducciones a los nodos extraídos y devuelve los ids aplicados.

    - Si falta una traducción para un segmento, su nodo no se toca.
    - Si el nodo contiene ``img``, ``svg``, ``math``, ``audio`` o ``video``, no
      se reemplaza ni se borra nada: el segmento queda sin traducir y se añade
      un aviso a ``epub.warnings``.
    - En nodos normales se conserva la etiqueta contenedora y se sustituye su
      contenido (hijos incluidos) por el texto traducido. El capítulo afectado
      se serializa de nuevo en su ``item`` para que la escritura posterior lo
      refleje, sin tocar los capítulos no traducidos.

    Los ids se devuelven en el orden de ``epub.segments``.
    """
    if not translations:
        return []
    nodes = _nodes_for(epub)
    warnings_list = getattr(epub, "warnings", None)
    if warnings_list is None:
        warnings_list = []
        try:
            epub.warnings = warnings_list
        except Exception:
            pass

    applied: list[int] = []
    touched_chapters: set[int] = set()

    for segment in list(getattr(epub, "segments", None) or []):
        translated = _translation_value(translations, segment.id)
        if translated is None:
            continue
        if not isinstance(translated, str) or not translated.strip():
            # Una traducción vacía no debe borrar el contenido original.
            continue

        node = nodes.get(segment.id)
        if node is None:
            _add_warning(
                warnings_list,
                f"Segmento {segment.id}: no se encontró su nodo en el documento; "
                "no se aplicó la traducción.",
            )
            continue

        protected = _protected_inline_tags(node)
        if protected:
            _add_warning(
                warnings_list,
                f"Segmento {segment.id}: no se aplicó la traducción para conservar "
                f"elementos no textuales ({', '.join(protected)}).",
            )
            continue

        # Un nodo desprendido del árbol (p. ej. porque se tradujo antes un
        # contenedor ancestro) ya no forma parte del capítulo: no se modifica.
        parent = getattr(node, "parent", _MISSING)
        if parent is None:
            _add_warning(
                warnings_list,
                f"Segmento {segment.id}: el nodo ya no está en el documento "
                "(por ejemplo, por traducir antes un contenedor); no se aplicó.",
            )
            continue

        try:
            node.clear()
            node.append(translated)
        except Exception as exc:
            _add_warning(
                warnings_list,
                f"Segmento {segment.id}: no se pudo reemplazar el texto ({exc}).",
            )
            continue

        segment.translation = translated
        applied.append(segment.id)
        chapter_index = getattr(segment, "chapter_index", None)
        if chapter_index is not None:
            touched_chapters.add(chapter_index)

    if touched_chapters:
        _sync_chapters(epub, touched_chapters)
    return applied


def apply_metadata(
    epub: LightNovelEpub,
    *,
    title: Optional[str] = None,
    toc_titles: Optional[Mapping[int, str]] = None,
    language: str = "es",
) -> None:
    """Actualiza título, idioma de salida y títulos del índice.

    - ``title`` sustituye el ``dc:title`` de salida (un solo valor, sin
      duplicar metadatos) y actualiza ``book.title`` para que el NCX y el nav
      regenerados usen el título nuevo.
    - ``language`` sustituye el ``dc:language`` y ``book.language``. Su valor
      por defecto es ``"es"``.
    - ``toc_titles`` mapea ``TocEntry.index`` (TOC aplanado) al título nuevo;
      se actualizan los objetos ``Link``/``Section`` del TOC para que el
      NCX/nav regenerados al escribir muestren los títulos nuevos.
    - Autor, editorial, identificador y demás metadatos se conservan.

    ``LightNovelEpub.title``/``language`` no se modifican: siguen siendo la
    instantánea de los metadatos de origen.
    """
    book = getattr(epub, "book", None)
    if book is None:
        raise ValueError("LightNovelEpub no tiene libro de ebooklib asociado")

    if title is not None:
        new_title = str(title).strip()
        if new_title:
            _set_dc_metadata(book, "title", new_title)
            try:
                book.title = new_title
            except Exception:
                pass

    if language is not None:
        new_language = str(language).strip()
        if new_language:
            _set_dc_metadata(book, "language", new_language)
            try:
                book.language = new_language
            except Exception:
                pass

    if toc_titles:
        try:
            book_links = list(_iter_toc_links(getattr(book, "toc", None) or []))
        except Exception:
            book_links = []
        for entry in getattr(epub, "toc_entries", None) or []:
            entry_index = getattr(entry, "index", None)
            if entry_index is None:
                continue
            translated = _translation_value(toc_titles, entry_index)
            if not isinstance(translated, str) or not translated.strip():
                continue
            new_toc_title = translated.strip()

            targets: list[Any] = []
            link = getattr(entry, "link", None)
            if link is not None:
                targets.append(link)
            if 0 <= entry_index < len(book_links):
                book_link = book_links[entry_index]
                if book_link is not None and all(book_link is not t for t in targets):
                    targets.append(book_link)

            updated = False
            for target in targets:
                try:
                    target.title = new_toc_title
                    updated = True
                except Exception:
                    continue
            if not updated:
                _add_warning(
                    getattr(epub, "warnings", []),
                    f"No se pudo actualizar el título del TOC {entry_index}.",
                )


def write_light_novel_epub(
    epub: LightNovelEpub,
    output_path: str,
    logger: Optional[Callable[[str], None]] = None,
) -> None:
    """Escribe el EPUB de salida de forma atómica y validada.

    Reutiliza ``_ensure_toc_uids``/``_ensure_ncx`` (garantizan un NCX que
    ebooklib sepa enlazar y regeneran su contenido desde ``book.toc``, con los
    títulos nuevos) y ``_write_epub_atomically`` (temporal + validación con
    ``validate_epub_file`` + reemplazo atómico). Si la escritura o la validación
    fallan, se propaga ``IOError``/``ValueError``, el temporal se elimina y el
    destino existente (y el EPUB original) quedan intactos.

    Antes de escribir se sincronizan los capítulos con traducciones aplicadas;
    no se escribe ningún EPUB parcial. Devuelve ``None``.
    """
    book = getattr(epub, "book", None)
    if book is None:
        raise ValueError("LightNovelEpub no tiene libro de ebooklib asociado")

    _log(logger, f"Preparando EPUB de salida: {output_path}")

    # Sincroniza solo lo traducido (los capítulos intactos conservan sus bytes).
    _sync_translated_chapters(epub)

    # Asegura uids en el TOC y un NCX real que ebooklib regenere con los títulos
    # actuales. _ensure_ncx también llama a _ensure_toc_uids; la llamada previa
    # es explícita y barata.
    _ensure_toc_uids(getattr(book, "toc", None) or [])
    if _ensure_ncx(book):
        _log(logger, "Se añadió o normalizó el NCX para que la salida sea válida.")

    # Evita el error de ebooklib con ítems sin contenido (NoneType has no len).
    for item in getattr(book, "items", None) or []:
        try:
            if item.get_content() is None:
                item.set_content(b"")
        except Exception:
            continue

    _write_epub_atomically(str(output_path), book)
    _log(logger, f"EPUB escrito y validado: {output_path}")


def book_stats(epub: LightNovelEpub) -> BookStats:
    """Estadísticas para el estimador: caracteres de origen y segmentos.

    ``voice_characters``/``voice_segments`` quedan en ``None`` para que el
    núcleo aplique su reparto conservador por defecto hasta que exista
    clasificación real.
    """
    segments = list(getattr(epub, "segments", None) or [])
    return BookStats(
        characters=sum(
            len(getattr(segment, "source_text", "") or "") for segment in segments
        ),
        segments=len(segments),
    )

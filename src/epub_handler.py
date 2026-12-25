import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from typing import List, Callable, Optional
import os
import uuid
import warnings
import zipfile
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    from .translator import translate_text_to_spanish
except ImportError:
    from translator import translate_text_to_spanish

try:
    from .results import (
        TranslationStats,
        TranslationOutcome,
        STATUS_CANCELLED,
        STATUS_DONE,
        STATUS_FAILED,
        STATUS_PARTIAL,
        status_from_stats,
    )
except ImportError:
    from results import (
        TranslationStats,
        TranslationOutcome,
        STATUS_CANCELLED,
        STATUS_DONE,
        STATUS_FAILED,
        STATUS_PARTIAL,
        status_from_stats,
    )


_EPUB_WRITE_LOCK = threading.Lock()
_IMAGE_ZIP_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp')


class _StoreImagesZipFile(zipfile.ZipFile):
    """ZipFile que guarda las imágenes sin recomprimir (ZIP_STORED)."""

    def writestr(self, zinfo_or_arcname, data, compress_type=None, compresslevel=None):
        name = (
            zinfo_or_arcname.filename
            if isinstance(zinfo_or_arcname, zipfile.ZipInfo)
            else str(zinfo_or_arcname)
        )
        if compress_type is None and name.lower().endswith(_IMAGE_ZIP_EXTENSIONS):
            compress_type = zipfile.ZIP_STORED
        if compresslevel is not None:
            return super().writestr(
                zinfo_or_arcname, data,
                compress_type=compress_type, compresslevel=compresslevel,
            )
        return super().writestr(zinfo_or_arcname, data, compress_type=compress_type)


class _ZipfileModuleProxy:
    """Proxy de zipfile para que ebooklib escriba con _StoreImagesZipFile."""

    ZipFile = _StoreImagesZipFile

    def __getattr__(self, name):
        return getattr(zipfile, name)


def _ebooklib_write_epub(tmp_path, book) -> None:
    """Escribe con ebooklib sin recomprimir imágenes (antes ~0,6 s/libro)."""
    with _EPUB_WRITE_LOCK:
        original_zipfile = epub.zipfile
        epub.zipfile = _ZipfileModuleProxy()
        try:
            epub.write_epub(str(tmp_path), book, {"version": "3.0"})
        finally:
            epub.zipfile = original_zipfile


def _local_name(tag: str) -> str:
    """Devuelve el nombre local de una etiqueta XML (sin namespace)."""
    return tag.rsplit("}", 1)[-1]


def validate_epub_file(path) -> None:
    """Valida que ``path`` sea un EPUB estructuralmente válido y releíble.

    Comprueba el ZIP, el contenedor, el manifiesto y el spine (incluido que
    ``spine@toc`` apunte a un ítem real, el fallo típico de EPUB3 sin NCX), y
    que ebooklib pueda releer el archivo. Lanza ``ValueError`` si algo falla.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"El archivo de salida no existe: {p}")
    if p.stat().st_size <= 0:
        raise ValueError(f"El archivo de salida está vacío: {p}")

    try:
        with zipfile.ZipFile(p, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ValueError(f"El EPUB contiene una entrada ZIP corrupta: {bad}")
            names = set(zf.namelist())
            if "META-INF/container.xml" not in names:
                raise ValueError("El EPUB no contiene META-INF/container.xml")

            container_root = ET.fromstring(zf.read("META-INF/container.xml"))
            rootfile = next(
                (e for e in container_root.iter() if _local_name(e.tag) == "rootfile"),
                None,
            )
            if rootfile is None:
                raise ValueError("El contenedor del EPUB no declara ningún rootfile")
            opf_path = rootfile.attrib.get("full-path")
            if not opf_path or opf_path not in names:
                raise ValueError(f"El OPF del EPUB no existe en el ZIP: {opf_path!r}")

            opf_root = ET.fromstring(zf.read(opf_path))
            manifest = next(
                (e for e in opf_root.iter() if _local_name(e.tag) == "manifest"), None
            )
            spine = next(
                (e for e in opf_root.iter() if _local_name(e.tag) == "spine"), None
            )
            if manifest is None or spine is None:
                raise ValueError("El OPF no contiene manifest o spine")

            manifest_ids = {
                item.attrib.get("id")
                for item in manifest
                if _local_name(item.tag) == "item" and item.attrib.get("id")
            }
            if not manifest_ids:
                raise ValueError("El manifiesto del EPUB está vacío")
            idrefs = [
                item.attrib.get("idref")
                for item in spine
                if _local_name(item.tag) == "itemref"
            ]
            if not idrefs:
                raise ValueError("El spine del EPUB está vacío")
            missing = [idref for idref in idrefs if idref not in manifest_ids]
            if missing:
                raise ValueError(
                    "El spine referencia ítems inexistentes en el manifiesto: "
                    + ", ".join(str(m) for m in missing)
                )
            toc_id = spine.attrib.get("toc")
            if toc_id and toc_id not in manifest_ids:
                raise ValueError(
                    f"spine@toc apunta a un ítem inexistente en el manifiesto: {toc_id!r}"
                )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"El EPUB no es un ZIP válido: {exc}") from exc
    except ET.ParseError as exc:
        raise ValueError(f"El EPUB contiene XML inválido: {exc}") from exc

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            epub.read_epub(str(p))
    except Exception as exc:
        raise ValueError(f"El EPUB generado no se puede releer con ebooklib: {exc}") from exc


def _is_ncx_item(item) -> bool:
    """Indica si un ítem del libro es un NCX (EpubNcx o leído como EpubItem)."""
    file_name = (getattr(item, 'file_name', '') or '').lower()
    media_type = (getattr(item, 'media_type', '') or '').lower()
    return (
        isinstance(item, epub.EpubNcx)
        or file_name.endswith('.ncx')
        or media_type == 'application/x-dtbncx+xml'
    )


def _has_ncx_item(book) -> bool:
    """Indica si el libro ya tiene un NCX (aunque ebooklib lo lea como EpubItem)."""
    return any(_is_ncx_item(item) for item in book.get_items())


def _ensure_toc_uids(entries) -> None:
    """Asigna un ``uid`` a las entradas del TOC que no lo tengan.

    Al leer un EPUB3 con navegación ``nav.xhtml`` (sin NCX), ebooklib crea
    enlaces con ``uid=None``; al generar un NCX, ``_get_ncx`` usa ese uid como
    atributo ``id`` del ``navPoint`` y falla con ``TypeError``. Asignar uids
    únicos y válidos antes de escribir evita ese fallo.
    """
    used = set()

    def _link_and_children(entry):
        if isinstance(entry, tuple) and len(entry) >= 2:
            return entry[0], entry[1]
        return entry, None

    def _collect(items):
        for entry in items or []:
            link, children = _link_and_children(entry)
            uid = getattr(link, 'uid', None)
            if uid:
                used.add(uid)
            if children:
                _collect(children)

    def _fill(items):
        for entry in items or []:
            link, children = _link_and_children(entry)
            if not getattr(link, 'uid', None):
                index = 1
                while f"nav-{index}" in used:
                    index += 1
                try:
                    link.uid = f"nav-{index}"
                    used.add(link.uid)
                except Exception:
                    pass
            if children:
                _fill(children)

    _collect(entries)
    _fill(entries)


def _ensure_ncx(book) -> bool:
    """Garantiza que el libro tenga un NCX que ebooklib sepa enlazar.

    ebooklib 0.17.1 escribe siempre ``spine toc="ncx"`` y solo reconoce como
    NCX las instancias de ``EpubNcx``. Al leer un EPUB, su reader convierte el
    NCX en un ``EpubItem`` genérico (aunque conserve el media type), por lo que
    el writer escribe ``toc="ncx"`` aunque el manifiesto tenga otro id (p. ej.
    ``toc.ncx``). En ese caso se reemplaza por un ``EpubNcx`` real conservando
    id y nombre de archivo. Si el libro no tiene NCX, se añade uno.

    Devuelve True si se añadió o normalizó un NCX.
    """
    toc = getattr(book, 'toc', None) or []
    _ensure_toc_uids(toc)
    ncx_items = [item for item in book.get_items() if _is_ncx_item(item)]
    if any(isinstance(item, epub.EpubNcx) for item in ncx_items):
        return False
    if ncx_items:
        old = ncx_items[0]
        old_id = getattr(old, 'id', None) or 'ncx'
        old_file = getattr(old, 'file_name', None) or 'toc.ncx'
        for item in ncx_items:
            try:
                book.items.remove(item)
            except ValueError:
                pass
        book.add_item(epub.EpubNcx(uid=old_id, file_name=old_file))
        return True
    book.add_item(epub.EpubNcx())
    return True


def _write_epub_atomically(output_path: str, book) -> None:
    """Escribe el EPUB en un temporal, lo valida y reemplaza el destino.

    Si la escritura o la validación fallan, el archivo de destino existente
    queda intacto y el temporal se elimina. No confía en ``epub.write_epub``:
    ebooklib 0.17.1 atrapa y descarta ``IOError``.
    """
    target = Path(output_path)
    # El temporal debe tener un nombre corto: incluir el stem del destino puede
    # superar el límite de 260 caracteres de Windows cuando el EPUB de entrada
    # tiene un nombre largo, aunque el destino final sí quepa. EbookLib atrapa
    # el IOError de apertura y parece que "no generó" el archivo.
    tmp_path = target.with_name(
        f".facilepub-{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp.epub"
    )
    try:
        try:
            _ebooklib_write_epub(tmp_path, book)
        except Exception as exc:
            raise IOError(f"No se pudo escribir el EPUB temporal: {exc}") from exc
        if not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
            raise IOError(
                "EbookLib no generó el archivo de salida (posible error de permisos o de disco)."
            )
        validate_epub_file(tmp_path)
        try:
            os.replace(tmp_path, target)
        except OSError as exc:
            raise IOError(
                f"No se pudo reemplazar el archivo de salida '{target}': {exc}"
            ) from exc
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass

def translate_epub(
    file_path: str,
    output_path: str,
    logger: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
    thread_status_callback: Optional[Callable[[dict], None]] = None,
    stop_event: Optional[object] = None,
    model: str = 'Google',
    source_language: str = 'English',
    max_workers: Optional[int] = None
) -> TranslationOutcome:
    """
    Translates the content of an EPUB file to Spanish and saves it to a new file.

    Args:
        file_path: Path to the input EPUB file.
        output_path: Path to save the translated EPUB file.
        logger: An optional callable to log progress messages.
        model: Translation model to use
        source_language: Source language of the document (default 'English')

    Returns:
        TranslationOutcome con el estado real (done/partial/cancelled/failed),
        la ruta de salida si se guardó y el error si lo hubo. El archivo de
        salida solo se reemplaza tras escribirlo en un temporal y validarlo.
    """
    if logger is None:
        logger = lambda message: print(message)

    stats = TranslationStats()

    try:
        book = epub.read_epub(file_path)
        all_doc_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
        logger(f"Found {len(all_doc_items)} content documents in EPUB.")

        # TOC -> (título, href) en orden; tolerante a versiones de ebooklib.
        try:
            if hasattr(book, 'get_toc') and callable(getattr(book, 'get_toc')):
                toc = book.get_toc()
            else:
                toc = getattr(book, 'toc', []) or []
        except Exception:
            toc = []

        def _flatten_toc(entries, out):
            for e in entries:
                try:
                    if isinstance(e, tuple) and len(e) >= 2:
                        # (Link, [subitems])
                        link = e[0]
                        title = getattr(link, 'title', str(link))
                        href = getattr(link, 'href', None)
                        out.append((title, href))
                        if len(e) > 1 and e[1]:
                            _flatten_toc(e[1], out)
                    else:
                        # single Link
                        link = e
                        title = getattr(link, 'title', str(link))
                        href = getattr(link, 'href', None)
                        out.append((title, href))
                except Exception:
                    continue

        flat = []
        try:
            _flatten_toc(toc, flat)
        except Exception:
            flat = []

        # Fase 1 (una sola pasada de BeautifulSoup por documento): recopilar los
        # nodos traducibles y decidir qué documentos tienen texto. Antes se
        # parseaba cada capítulo hasta 4 veces (TOC, no-TOC, conteo y colección).
        text_tags = ['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote']
        parsed_docs = {}   # item_key -> (item, soup, [(tag, texto), ...])
        items_by_href = {}
        for item in all_doc_items:
            item_key = getattr(item, 'file_name', None) or getattr(item, 'id', None)
            if not item_key:
                continue
            is_nav = isinstance(item, epub.EpubNav) or 'nav' in (
                getattr(item, 'properties', None) or []
            )
            soup = None
            nodes = []
            try:
                raw = item.get_content()
                if isinstance(raw, (bytes, bytearray)):
                    raw = raw.decode('utf-8', errors='ignore')
                soup = BeautifulSoup(raw, 'html.parser')
                if not is_nav:
                    for t in soup.find_all(text_tags):
                        if t.parent and t.parent.name in ['style', 'script', '[document]', 'head', 'title']:
                            continue
                        txt = t.get_text(strip=True)
                        if txt:
                            nodes.append((t, txt))
            except Exception:
                soup = None
                nodes = []
            parsed_docs[item_key] = (item, soup, nodes)
            items_by_href.setdefault(item_key, item)
            if getattr(item, 'id', None):
                items_by_href.setdefault(item.id, item)

        # Resolver TOC -> items y construir la lista de capítulos (conservando el
        # orden del TOC y omitiendo entradas sin texto o documentos de navegación).
        chapters = []        # [(title, item)]
        chapter_soups = {}
        chapter_nodes = {}   # ch_idx -> [(tag, texto), ...]
        processed_keys = set()
        for title, href in flat:
            if not href:
                continue
            fname = href.split('#')[0]
            item = None
            try:
                item = book.get_item_with_href(fname)
            except Exception:
                item = None
            if item is None:
                item = items_by_href.get(fname)
            if item is None:
                continue
            item_key = getattr(item, 'file_name', None) or getattr(item, 'id', None)
            if not item_key or item_key in processed_keys:
                continue
            parsed = parsed_docs.get(item_key)
            if parsed is None or not parsed[2]:
                continue
            processed_keys.add(item_key)
            ch_idx = len(chapters)
            chapters.append((title if title else fname, item))
            chapter_soups[ch_idx] = parsed[1]
            chapter_nodes[ch_idx] = parsed[2]

        logger(f"Found {len(chapters)} textual chapters in TOC to translate.")

        # Incluir documentos con texto que no estén en el TOC (p. ej. páginas de
        # continuación de un capítulo).
        non_toc_count = 0
        for item in all_doc_items:
            item_key = getattr(item, 'file_name', None) or getattr(item, 'id', None)
            if not item_key or item_key in processed_keys:
                continue
            parsed = parsed_docs.get(item_key)
            if parsed is None or not parsed[2]:
                continue
            processed_keys.add(item_key)
            ch_idx = len(chapters)
            file_name = getattr(item, 'file_name', getattr(item, 'id', 'unknown'))
            chapters.append((f"[No TOC] {file_name}", item))
            chapter_soups[ch_idx] = parsed[1]
            chapter_nodes[ch_idx] = parsed[2]
            non_toc_count += 1

        logger(f"Total chapters to translate (including non-TOC content): {len(chapters)}")
        total_nodes_all_chapters = sum(len(chapter_nodes.get(i, [])) for i in range(len(chapters)))
        logger(f"Total text sections to translate: {total_nodes_all_chapters}")

        all_translatable_data = []  # List of (chapter_idx, tag_obj, text)
        for ch_idx in range(len(chapters)):
            for tag, txt in chapter_nodes.get(ch_idx, []):
                all_translatable_data.append((ch_idx, tag, txt))

        # Fase 2: Traducción paralela continua de TODO el libro
        all_texts = [d[2] for d in all_translatable_data]
        stats.total = len(all_texts)
        chapter_progress_counters = {i: 0 for i in range(len(chapters))}
        global_processed = [0] # List for closure reference

        def bulk_progress_cb(done, total):
            global_processed[0] = done
            if progress_callback:
                # Emitir progreso global simplificado
                progress_callback(0, 0, 1, done, total, 1, 1)

        translated_texts = translate_text_to_spanish(
            all_texts,
            logger=logger,
            progress_callback=bulk_progress_cb,
            status_callback=thread_status_callback,
            stop_event=stop_event,
            model=model,
            source_language=source_language,
            max_workers=max_workers,
            stats=stats,
        )

        cancelled = bool((stop_event is not None and stop_event.is_set()) or stats.cancelled)
        if cancelled:
            logger("Traducción cancelada por el usuario; no se guarda el EPUB.")
            return TranslationOutcome(
                status=STATUS_CANCELLED,
                total=stats.total,
                failed=stats.failed,
                error="Cancelado por el usuario",
            )

        status = status_from_stats(stats, cancelled=False)
        if status == STATUS_FAILED:
            err = stats.error or (
                f"La traducción falló: {stats.failed} de {stats.total} segmentos sin traducir."
            )
            logger(f"Error: {err}")
            return TranslationOutcome(
                status=STATUS_FAILED,
                total=stats.total,
                failed=stats.failed,
                error=err,
            )

        # Fase 3: Aplicación de resultados y guardado
        for i, (ch_idx, tag, _) in enumerate(all_translatable_data):
            if i < len(translated_texts):
                new_text = translated_texts[i]
                if tag.string: tag.string.replace_with(new_text)
                else:
                    tag.clear()
                    tag.append(new_text)

        for ch_idx, soup in chapter_soups.items():
            chapters[ch_idx][1].set_content(str(soup).encode('utf-8'))

        # Asegurar que NINGÚN ítem del libro tenga contenido None antes de escribir
        # Esto previene el error 'NoneType' has no len() en ebooklib
        for item in book.items:
            try:
                if item.get_content() is None:
                    item.set_content(b"")
            except Exception:
                continue

        if stop_event is not None and stop_event.is_set():
            logger("Traducción cancelada por el usuario; no se guarda el EPUB.")
            return TranslationOutcome(
                status=STATUS_CANCELLED,
                total=stats.total,
                failed=stats.failed,
                error="Cancelado por el usuario",
            )

        if _ensure_ncx(book):
            logger("Info: se añadió o normalizó el NCX para que la salida sea válida.")

        logger(f"Saving translated EPUB to {output_path}...")
        _write_epub_atomically(output_path, book)
        logger("Translation complete.")

        if status == STATUS_PARTIAL:
            msg = (
                f"Traducción parcial: {stats.failed} de {stats.total} "
                "segmentos quedaron sin traducir."
            )
            logger(f"Advertencia: {msg}")
            return TranslationOutcome(
                status=STATUS_PARTIAL,
                output_path=str(output_path),
                total=stats.total,
                failed=stats.failed,
                error=msg,
            )
        return TranslationOutcome(
            status=STATUS_DONE,
            output_path=str(output_path),
            total=stats.total,
            failed=stats.failed,
        )

    except Exception as e:
        logger(f"An error occurred while processing the EPUB file: {e}")
        return TranslationOutcome(
            status=STATUS_FAILED,
            total=stats.total,
            failed=stats.failed,
            error=str(e),
        )

def create_epub_from_texts(
    texts: List[str], 
    title: str, 
    output_path: str,
    logger: Optional[Callable[[str], None]] = None
) -> TranslationOutcome:
    """
    Creates a new EPUB file from a list of texts.

    Args:
        texts: A list of strings, where each is the content for a chapter.
        title: The title of the book.
        output_path: Path to save the new EPUB file.
        logger: An optional callable to log progress messages.
    """
    if logger is None:
        logger = lambda message: print(message)

    try:
        book = epub.EpubBook()
        book.set_identifier('id123456')
        book.set_title(title)
        book.set_language('es')

        chapters = []
        for i, text_content in enumerate(texts):
            chapter_title = f'Chapter {i+1}'
            chapter = epub.EpubHtml(title=chapter_title, file_name=f'chap_{i+1}.xhtml', lang='es')

            html_content = f"<h1>{chapter_title}</h1>"

            # Build paragraphs removing empty lines (do not deduplicate)
            raw_paragraphs = [p.strip() for p in text_content.split('\n')]
            for p in raw_paragraphs:
                if not p:
                    continue
                html_content += f"<p>{p}</p>"

            # Ensure chapter content is stored as bytes
            try:
                chapter.set_content(html_content.encode('utf-8'))
            except Exception:
                # fallback to assigning string content
                chapter.content = html_content
            book.add_item(chapter)
            chapters.append(chapter)

        book.toc = chapters
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())

        style = 'BODY {color: black;}'
        # ensure css content is bytes
        try:
            nav_css = epub.EpubItem(uid="style_nav", file_name="style/nav.css", media_type="text/css", content=style.encode('utf-8'))
        except Exception:
            nav_css = epub.EpubItem(uid="style_nav", file_name="style/nav.css", media_type="text/css", content=style)
        book.add_item(nav_css)

        book.spine = ['nav'] + chapters

        _ensure_ncx(book)
        logger(f"Creating EPUB file at {output_path}...")
        _write_epub_atomically(output_path, book)
        logger("EPUB creation complete.")
        return TranslationOutcome(
            status=STATUS_DONE,
            output_path=str(output_path),
            total=len(texts),
            failed=0,
        )

    except Exception as e:
        logger(f"An error occurred while creating the EPUB file: {e}")
        return TranslationOutcome(
            status=STATUS_FAILED,
            total=len(texts),
            failed=len(texts),
            error=str(e),
        )

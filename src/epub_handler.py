import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from typing import List, Callable, Optional
import os
import uuid
import warnings
import zipfile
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
    tmp_path = target.with_name(
        f".{target.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.epub"
    )
    try:
        try:
            epub.write_epub(str(tmp_path), book, {"version": "3.0"})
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

        # Build TOC-based chapter list (preserve epub's own index order). We'll map each toc entry
        # to the corresponding document item and skip entries that contain no text (e.g., image-only).
        # ebooklib versions differ: some expose `get_toc()` while others have a `toc` attribute.
        try:
            if hasattr(book, 'get_toc') and callable(getattr(book, 'get_toc')):
                toc = book.get_toc()
            else:
                toc = getattr(book, 'toc', []) or []
        except Exception:
            toc = []

        # flatten toc entries to (title, href) pairs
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

        # Resolve href -> item and filter out entries without textual content
        chapters = []  # list of (title, item)
        for title, href in flat:
            if not href:
                continue
            fname = href.split('#')[0]
            try:
                item = book.get_item_with_href(fname)
            except Exception:
                item = None
            if item is None:
                # fallback: try to find by file_name attribute
                for it in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
                    if getattr(it, 'file_name', '') == fname or getattr(it, 'id', '') == fname:
                        item = it
                        break
            if item is None:
                continue
            # check if item has visible text
            try:
                content = item.get_content()
                if isinstance(content, (bytes, bytearray)):
                    content = content.decode('utf-8', errors='ignore')
                soup = BeautifulSoup(content, 'html.parser')
                # find any paragraph-like text
                found = False
                for p in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'blockquote']):
                    if p.get_text(strip=True):
                        found = True
                        break
                if not found:
                    continue
                chapters.append((title if title else fname, item))
            except Exception:
                continue

        logger(f"Found {len(chapters)} textual chapters in TOC to translate.")
        for i, (title, item) in enumerate(chapters):
            file_name = getattr(item, 'file_name', getattr(item, 'id', 'unknown'))

        # Also include chapters NOT in TOC but with valid textual content
        # (some EPUBs have content sections that aren't referenced in TOC)
        # Use file_name/id as key instead of id() for better reliability
        processed_item_keys = set()
        for _, item in chapters:
            item_key = getattr(item, 'file_name', None) or getattr(item, 'id', None)
            if item_key:
                processed_item_keys.add(item_key)
        
        all_doc_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
        
        non_toc_count = 0
        for item in all_doc_items:
            item_key = getattr(item, 'file_name', None) or getattr(item, 'id', None)
            file_name = getattr(item, 'file_name', getattr(item, 'id', 'unknown'))
            
            if item_key and item_key in processed_item_keys:
                continue  # already added from TOC
            
            try:
                content = item.get_content()
                if isinstance(content, (bytes, bytearray)):
                    content = content.decode('utf-8', errors='ignore')
                soup = BeautifulSoup(content, 'html.parser')
                # find any paragraph-like text
                found = False
                p_count = 0
                for p in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'blockquote']):
                    p_count += 1
                    if p.get_text(strip=True):
                        found = True
                        break
                
                if found:
                    chapters.append((f"[No TOC] {file_name}", item))
                    if item_key:
                        processed_item_keys.add(item_key)
                    non_toc_count += 1
            except Exception as e:
                continue
        
        logger(f"Total chapters to translate (including non-TOC content): {len(chapters)}")

        # Pre-calculate total nodes across all chapters for global progress tracking
        total_nodes_all_chapters = 0
        chapter_node_counts = []  # store node count per chapter
        for ch_idx_calc, (_, ch_item) in enumerate(chapters):
            try:
                raw = ch_item.get_content()
                if isinstance(raw, (bytes, bytearray)):
                    raw = ch_item.get_content().decode('utf-8', errors='ignore')
                soup = BeautifulSoup(raw, 'html.parser')
                tags = soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote'])
                node_count = 0
                for t in tags:
                    if t.parent and t.parent.name in ['style', 'script', '[document]', 'head', 'title']:
                        continue
                    txt = t.get_text(strip=True)
                    if txt:
                        node_count += 1
                chapter_node_counts.append(node_count)
                total_nodes_all_chapters += node_count
            except Exception as e:
                logger(f"Warning: Error precalculating chapter {ch_idx_calc}: {e}")
                chapter_node_counts.append(0)
        
        logger(f"Total text sections to translate: {total_nodes_all_chapters}")

        # Fase 1: Recolección masiva de nodos de todos los capítulos
        all_translatable_data = [] # List of (chapter_idx, tag_obj, text)
        chapter_soups = {} # Cache of soups to apply changes later
        
        for ch_idx, (_, ch_item) in enumerate(chapters):
            raw = ch_item.get_content().decode('utf-8', errors='ignore')
            soup = BeautifulSoup(raw, 'html.parser')
            chapter_soups[ch_idx] = soup
            tags = soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote'])
            for t in tags:
                if t.parent and t.parent.name in ['style', 'script', '[document]', 'head', 'title']: continue
                txt = t.get_text(strip=True)
                if txt: all_translatable_data.append((ch_idx, t, txt))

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

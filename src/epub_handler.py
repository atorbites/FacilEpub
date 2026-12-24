import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from typing import List, Callable, Optional

try:
    from .translator import translate_text_to_spanish
except ImportError:
    from translator import translate_text_to_spanish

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
):
    """
    Translates the content of an EPUB file to Spanish and saves it to a new file.

    Args:
        file_path: Path to the input EPUB file.
        output_path: Path to save the translated EPUB file.
        logger: An optional callable to log progress messages.
        model: Translation model to use
        source_language: Source language of the document (default 'English')
    """
    if logger is None:
        logger = lambda message: print(message)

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
            max_workers=max_workers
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

            # Ensure the chapter item does not have None content to avoid write errors later
            item_id = getattr(ch_item, 'id', 'unknown')
            file_name = getattr(ch_item, 'file_name', 'unknown')
            content_is_none = False
            try:
                current_content = None
                try:
                    current_content = ch_item.get_content()
                except Exception:
                    current_content = getattr(ch_item, 'content', None)
                if current_content is None:
                    content_is_none = True
            except Exception:
                content_is_none = True

            if content_is_none:
                logger(f"Info: Item id='{item_id}' name='{file_name}' has no content. Setting empty bytes to avoid write errors.")
                try:
                    # safest attempt to ensure it's not None
                    if hasattr(ch_item, 'set_content') and callable(getattr(ch_item, 'set_content')):
                        ch_item.set_content(b"")
                    else:
                        ch_item.content = b""
                except Exception as e_set:
                    logger(f"Error: Failed to set empty content for item id='{item_id}'. Error: {e_set}")
            else:
                logger(f"Debug: Item id='{item_id}' name='{file_name}' has valid content.")

        # Asegurar que NINGÚN ítem del libro tenga contenido None antes de escribir
        # Esto previene el error 'NoneType' has no len() en ebooklib
        for item in book.items:
            try:
                if item.get_content() is None:
                    item.set_content(b"")
            except Exception:
                continue

        logger(f"Saving translated EPUB to {output_path}...")
        epub.write_epub(output_path, book, {"version": "3.0"})
        logger("Translation complete.")

    except Exception as e:
        # Decide whether this looks like an upstream 5xx server error.
        msg = str(e) if e is not None else ''
        is_server_5xx = False
        try:
            if '500' in msg or '5xx' in msg or 'Internal Server Error' in msg:
                is_server_5xx = True
        except Exception:
            is_server_5xx = False

        # If this is not a 5xx server error and we have a book object, try to write an _error EPUB
        try:
            if not is_server_5xx and 'book' in locals() and book is not None:
                import os
                base, ext = os.path.splitext(output_path)
                if not ext:
                    ext = '.epub'
                error_path = f"{base}_error{ext}"
                try:
                    epub.write_epub(error_path, book, {"version": "3.0"})
                    logger(f"Wrote error EPUB to {error_path} due to exception.")
                except Exception as e_write:
                    logger(f"Failed to write error EPUB to {error_path}: {e_write}")
        except Exception:
            # swallow errors while attempting to write error file
            pass

        logger(f"An error occurred while processing the EPUB file: {e}")
        raise e

def create_epub_from_texts(
    texts: List[str], 
    title: str, 
    output_path: str,
    logger: Optional[Callable[[str], None]] = None
):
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

        logger(f"Creating EPUB file at {output_path}...")
        epub.write_epub(output_path, book, {"version": "3.0"})
        logger("EPUB creation complete.")

    except Exception as e:
        logger(f"An error occurred while creating the EPUB file: {e}")

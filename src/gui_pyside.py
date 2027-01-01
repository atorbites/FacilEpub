from PySide6.QtWidgets import (
    QApplication, QWidget, QMainWindow, QFileDialog, QPushButton, QLabel,
    QVBoxLayout, QHBoxLayout, QTextEdit, QProgressBar, QCheckBox,
    QSplitter, QTextBrowser, QMessageBox, QAbstractItemView, QComboBox,
    QTreeWidget, QTreeWidgetItem, QSpinBox, QDialog, QSizePolicy, QHeaderView
)
from PySide6.QtCore import Qt, QObject, Signal, QSize
from PySide6.QtGui import QIcon, QColor
import copy
import html
import random
import re
import sys
import threading
import os
from pathlib import Path
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from PySide6 import QtWidgets
from bs4 import BeautifulSoup

from .translator import (
    translate_text_to_spanish,
    get_google_request_usage,
    set_google_rate_delay,
    get_google_rate_delay,
    GOOGLE_RATE_LIMIT_DELAY,
    GOOGLE_MAX_CHUNK_CHARS,
)
from .pdf_handler import extract_text_from_pdf
from .epub_handler import translate_epub, create_epub_from_texts
from .epub_viewer import extract_epub_content, get_epub_metadata
from .ollama_translator import check_ollama_available, is_ollama_model_installed, get_ollama_model_vram_estimate, pull_ollama_model
from .secret_store import SecretStore
from .app_data import (
    CONFIG_FILENAME,
    PROVIDER_LOG_FILENAME,
    SECRETS_FILENAME,
    is_writable_directory,
    resolve_app_data_dir,
)
from .ai_providers_dialog import AIProvidersDialog
from .light_novel_failure_dialog import (
    ACTION_CLOSE,
    ACTION_RETRY_CONFIG,
    ACTION_RETRY_GOOGLE,
    ACTION_RETRY_SAME,
    LightNovelFailureDialog,
)
from .results import (
    BatchResult,
    FileResult,
    TranslationStats,
    STATUS_DONE,
    STATUS_PARTIAL,
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_LABELS,
    status_from_stats,
    summarize_batch,
)
import ebooklib
from ebooklib import epub
from langdetect import detect, LangDetectException


# ========== Diálogos de archivos ==========
# En este equipo (Windows 11 26200 + PySide6 6.10.2) el diálogo nativo de
# Windows hace crashear el proceso (ucrtbase.dll, código 0xc0000409) al
# abrirse, incluso con un script mínimo. Por eso usamos siempre el diálogo
# propio de Qt, que no pasa por el shell de Windows.
FILE_DIALOG_OPTIONS = QFileDialog.Option.DontUseNativeDialog


class _ElidedLabel(QLabel):
    """QLabel de una línea que elide el texto para no ensanchar el layout.

    El nombre completo queda en el tooltip. El ancho mínimo es cero: los
    nombres de archivo largos no deben forzar el ancho de la ventana ni de la
    columna izquierda.
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self.setTextFormat(Qt.PlainText)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full_text = str(text or "")
        self.setToolTip(self._full_text)
        self._apply_elision()

    def fullText(self) -> str:
        return self._full_text

    def _apply_elision(self) -> None:
        width = self.width()
        if width <= 0:
            super().setText("")
            return
        super().setText(
            self.fontMetrics().elidedText(
                self._full_text, Qt.TextElideMode.ElideMiddle, width
            )
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_elision()

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(min(hint.width(), 280), hint.height())

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(0, hint.height())


# ========== Utilidades de TOC y metadatos de EPUB ==========
def get_epub_toc(book):
    """Devuelve el TOC de un EpubBook sea cual sea la versión de ebooklib.

    ebooklib 0.17.1 expone el atributo ``book.toc``; otras versiones ofrecen
    ``get_toc()``. Se usa ``get_toc()`` si existe y se cae al atributo.
    """
    get_toc = getattr(book, 'get_toc', None)
    if callable(get_toc):
        try:
            toc = get_toc()
            if toc:
                return toc
        except Exception:
            pass
    return getattr(book, 'toc', None) or []


def flatten_epub_toc(entries):
    """Aplana el TOC (posiblemente anidado) a una lista de (título, href)."""
    flat = []

    def _walk(items):
        for entry in items or []:
            try:
                if isinstance(entry, tuple) and len(entry) >= 2:
                    link, children = entry[0], entry[1]
                else:
                    link, children = entry, None
                title = getattr(link, 'title', str(link))
                href = getattr(link, 'href', None)
                flat.append((title, href))
                if children:
                    _walk(children)
            except Exception:
                continue

    _walk(entries)
    return flat


def collect_text_chapter_titles(book):
    """Títulos del TOC que apuntan a documentos con texto (para la UI)."""
    chapter_titles = []
    for title, href in flatten_epub_toc(get_epub_toc(book)):
        if not href:
            continue
        fname = href.split('#')[0]
        try:
            item = book.get_item_with_href(fname)
        except Exception:
            item = None
        if item is None:
            for candidate in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
                if (getattr(candidate, 'file_name', '') == fname
                        or getattr(candidate, 'id', '') == fname):
                    item = candidate
                    break
        if item is None:
            continue
        try:
            content = item.get_content()
            if isinstance(content, (bytes, bytearray)):
                content = content.decode('utf-8', errors='ignore')
            soup = BeautifulSoup(content, 'html.parser')
            has_text = any(
                node.get_text(strip=True)
                for node in soup.find_all(['p', 'h1', 'h2', 'h3', 'li', 'blockquote'])
            )
            if has_text:
                chapter_titles.append(title if title else fname)
        except Exception:
            continue
    return chapter_titles


def build_book_info_html(metadata: dict) -> str:
    """Construye la línea de metadatos del visor con el texto escapado."""
    title = html.escape(str(metadata.get('title', 'Unknown')))
    info = f"<b>{title}</b>"
    author = metadata.get('author')
    if author and author != 'Unknown':
        info += f" | {html.escape(str(author))}"
    language = metadata.get('language')
    if language and language != 'Unknown':
        info += f" | {html.escape(str(language))}"
    return info


# ========== Language Detection and Character Counting ==========
_LANGDETECT_LOCK = threading.Lock()
_LANGUAGE_NAMES = {
    'en': 'English (EN)',
    'es': 'Español (ES)',
    'ja': '日本語 (JA)',
    'zh-cn': '中文简化 (ZH)',
    'zh-tw': '中文繁體 (ZH)',
    'fr': 'Français (FR)',
    'de': 'Deutsch (DE)',
    'it': 'Italiano (IT)',
    'pt': 'Português (PT)',
    'ru': 'Русский (RU)',
    'ko': '한국어 (KO)',
    'ar': 'العربية (AR)',
}


def _map_language_code(lang_code: str) -> str:
    return _LANGUAGE_NAMES.get(lang_code, lang_code.upper())


# Nombres canónicos (en inglés) para prompts, Google y QA. langdetect se
# muestra en la GUI con etiquetas como "日本語 (JA)"; el pipeline necesita un
# nombre de idioma que Google y los prompts entiendan.
_CANONICAL_LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "ja": "Japanese",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ko": "Korean",
    "ar": "Arabic",
    "nl": "Dutch",
    "pl": "Polish",
    "sv": "Swedish",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "hi": "Hindi",
    "uk": "Ukrainian",
    "cs": "Czech",
    "ro": "Romanian",
    "el": "Greek",
    "he": "Hebrew",
    "da": "Danish",
    "fi": "Finnish",
    "no": "Norwegian",
}


def _canonical_language_name(value) -> str:
    """Convierte etiquetas de la GUI ('日本語 (JA)', 'JA', etc.) a inglés."""
    text = str(value or "").strip()
    if not text:
        return ""
    for code, label in _LANGUAGE_NAMES.items():
        if text == label:
            return _CANONICAL_LANGUAGE_NAMES.get(code, text.split(" (")[0].strip())
    match = re.search(r"\(([A-Za-z][A-Za-z-]{1,})\)\s*$", text)
    if match:
        code = match.group(1).strip().lower()
        if code in _CANONICAL_LANGUAGE_NAMES:
            return _CANONICAL_LANGUAGE_NAMES[code]
        return text.split(" (")[0].strip() or text
    lowered = text.lower()
    if lowered in _CANONICAL_LANGUAGE_NAMES:
        return _CANONICAL_LANGUAGE_NAMES[lowered]
    return text


def _detect_language_code(sample: str) -> str:
    """langdetect no es seguro en frío con varios hilos; serializamos la carga."""
    with _LANGDETECT_LOCK:
        return detect(sample)


def detect_document_language(file_path: str) -> str:
    """Detecta el idioma del documento. Mejora: lee más contenido para mejor precisión."""
    try:
        if file_path.lower().endswith('.pdf'):
            pages = extract_text_from_pdf(file_path)
            if pages:
                # Leer hasta 10 páginas para mejor detección en PDFs
                sample = ' '.join(pages[:min(10, len(pages))])
            else:
                return "Desconocido"
        else:  # EPUB
            try:
                book = epub.read_epub(file_path)
                items = [item for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)]
                texts = []
                # Leer hasta 15 documentos para mejor detección de idioma
                for item in items[:min(15, len(items))]:
                    try:
                        content = item.get_content()
                        if isinstance(content, (bytes, bytearray)):
                            try:
                                content = content.decode('utf-8')
                            except:
                                content = content.decode('utf-8', errors='ignore')
                        soup = BeautifulSoup(content, 'html.parser')
                        text = soup.get_text()
                        if text.strip():
                            texts.append(text)
                    except:
                        continue
                sample = ' '.join(texts)
            except:
                return "Desconocido"
        
        # Reducir requisito mínimo de caracteres para idiomas como japonés
        if not sample or len(sample.strip()) < 30:
            return "No determinado"
        
        lang_code = _detect_language_code(sample)
        return _map_language_code(lang_code)
    except LangDetectException:
        return "No determinado"
    except Exception as e:
        return "Error"


def count_document_characters(file_path: str) -> int:
    """Cuenta el total de caracteres en el documento."""
    try:
        if file_path.lower().endswith('.pdf'):
            pages = extract_text_from_pdf(file_path)
            total_text = ' '.join(pages)
        else:  # EPUB
            try:
                book = epub.read_epub(file_path)
                items = [item for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)]
                texts = []
                for item in items:
                    try:
                        content = item.get_content().decode('utf-8', errors='ignore')
                        soup = BeautifulSoup(content, 'html.parser')
                        text = soup.get_text()
                        texts.append(text)
                    except:
                        continue
                total_text = ' '.join(texts)
            except:
                return 0
        return len(total_text)
    except Exception:
        return 0


def analyze_document(file_path: str) -> dict:
    """Analiza un EPUB/PDF una sola vez y devuelve {'lang': str, 'chars': int}.

    Antes la GUI leía y parseaba cada archivo dos veces (idioma y conteo) en
    hilos independientes; ahora es una sola lectura/parseo por archivo.
    """
    lang = "Error"
    chars = 0
    try:
        if file_path.lower().endswith('.pdf'):
            pages = extract_text_from_pdf(file_path)
            sample = ' '.join(pages[:min(10, len(pages))]) if pages else ''
            chars = len(' '.join(pages)) if pages else 0
        else:
            book = epub.read_epub(file_path)
            items = [item for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)]
            sample_parts = []
            all_parts = []
            for item in items:
                try:
                    content = item.get_content()
                    if content is None:
                        continue
                    if isinstance(content, (bytes, bytearray)):
                        content = content.decode('utf-8', errors='ignore')
                    soup = BeautifulSoup(content, 'html.parser')
                    text = soup.get_text()
                    if text.strip():
                        all_parts.append(text)
                        if len(sample_parts) < 15:
                            sample_parts.append(text)
                except Exception:
                    continue
            sample = ' '.join(sample_parts)
            chars = len(' '.join(all_parts))

        if not sample or len(sample.strip()) < 30:
            lang = "No determinado"
        else:
            try:
                lang = _map_language_code(_detect_language_code(sample))
            except LangDetectException:
                lang = "No determinado"
    except Exception:
        lang = "Error"
    return {'lang': lang, 'chars': chars}


def format_char_count(count: int) -> str:
    """Formatea el contador de caracteres."""
    if count == 0:
        return "0 chr"
    elif count < 1000:
        return f"{count} chr"
    elif count < 1000000:
        return f"{count / 1000:.1f}K chr"
    else:
        return f"{count / 1000000:.1f}M chr"


def estimate_google_request_usage(char_count: int) -> str:
    """Estimación aproximada de solicitudes Google necesarias para el documento.

    Con el batching de la Ola 2 cada petición agrupa párrafos hasta
    GOOGLE_MAX_CHUNK_CHARS (4.500); se descuenta un margen para separadores.
    """
    if char_count <= 0:
        return "0 solicitudes"
    budget = max(1000, int(GOOGLE_MAX_CHUNK_CHARS * 0.9))
    requests = max(1, (char_count + budget - 1) // budget)
    return f"≈{requests} solicitudes (est.)"


class WorkerSignals(QObject):
    log = Signal(str, str)  # message, color
    progress = Signal(object)  # payload: {'index':int,'percent':int} or {'index':int,'chapter':int,'percent':int}
    chapters = Signal(object)  # payload: {'index': int, 'chapters': [titles]}
    preview = Signal(object)  # payload dict with original and translations
    usage = Signal(int, int, str)  # count, limit, date
    thread_status = Signal(dict)  # payload: {'id': int, 'status': str, 'model': str, 'elapsed': float}
    finished = Signal(object)  # BatchResult con el estado real del lote
    epub_viewer = Signal(dict)  # payload: {'book_title': str, 'chapters': list, 'metadata': dict, 'file_path': str}
    ollama_status = Signal(object)  # resultado de la sonda de Ollama (hilo -> GUI)
    ollama_download_done = Signal(bool)  # fin de la descarga de un modelo


class TranslatorWorker(threading.Thread):
    def __init__(self, files, options, signals: WorkerSignals):
        # Daemon: si la ventana se cierra y el worker no ha terminado en el
        # tiempo de espera de closeEvent, el proceso no queda vivo en segundo
        # plano. La escritura atómica protege la salida anterior.
        super().__init__(daemon=True, name="FacilEpubTranslator")
        # files: list of paths to process
        raw_files = files if isinstance(files, (list, tuple)) else [files]
        self.files = []
        seen_files = set()
        for f in raw_files:
            try:
                p = Path(f).resolve()
                if p not in seen_files:
                    seen_files.add(p)
                    self.files.append(f)
            except:
                self.files.append(f)
        self.options = options
        self.signals = signals
        self._stop_event = threading.Event()
        # Presupuesto compartido por todo el lote en modo novela ligera.
        ln_options = options.get('light_novel') if isinstance(options, dict) else None
        self._ln_budget_total = None
        self._ln_spent = 0.0
        if isinstance(ln_options, dict):
            budget = ln_options.get('max_budget_usd')
            if isinstance(budget, (int, float)) and not isinstance(budget, bool):
                self._ln_budget_total = float(budget)

    def cancel(self):
        self._stop_event.set()

    def _output_dirs(self, input_path: Path):
        """Directorios de salida únicos y resueltos para un archivo."""
        out_dirs = []
        if self.options.get('output_same', True):
            out_dirs.append(str(input_path.parent))
        custom_dirs = self.options.get('output_custom_dirs', []) or []
        custom_enabled = self.options.get('output_custom_enabled', []) or []
        for d, en in zip(custom_dirs, custom_enabled):
            if en and d:
                out_dirs.append(d)
        seen_paths = set()
        uniq = []
        for d in out_dirs:
            if not d:
                continue
            try:
                p = Path(d).resolve()
            except Exception:
                continue
            if p not in seen_paths:
                seen_paths.add(p)
                uniq.append(p)
        return uniq

    def _fallback_output_dirs(self):
        """Carpetas de respaldo cuando ninguna de las elegidas es utilizable."""
        candidates = []
        raw_dirs = self.options.get("fallback_output_dirs") if isinstance(self.options, dict) else None
        if raw_dirs is not None:
            for raw in raw_dirs or []:
                if not raw:
                    continue
                try:
                    candidate = Path(raw).expanduser().resolve()
                except Exception:
                    continue
                if candidate not in candidates:
                    candidates.append(candidate)
        else:
            root = Path(__file__).resolve().parents[1]
            candidates.append(root)
        return candidates

    def _validate_output_dir(self, directory: Path, output_filename: str):
        """Comprueba escritura y longitudes antes de gastar tokens de IA."""
        target = directory / output_filename
        if os.name == "nt":
            if len(str(target)) >= 260:
                return False, "la ruta final supera el límite de Windows (260)"
            temp_name = f".facilepub-{os.getpid()}-{'0' * 8}.tmp.epub"
            if len(str(directory)) + 1 + len(temp_name) >= 260:
                return False, "la ruta de la carpeta no deja espacio para el temporal"
        try:
            if not is_writable_directory(directory):
                return False, "sin permisos de escritura"
        except Exception as exc:
            return False, f"no se pudo comprobar la escritura ({type(exc).__name__})"
        return True, ""

    def _select_output_dirs(self, input_path: Path, output_filename: str):
        """Devuelve (carpetas válidas, carpetas descartadas, usó_respaldo)."""
        requested = self._output_dirs(input_path)
        valid = []
        skipped = []
        for directory in requested:
            ok, reason = self._validate_output_dir(directory, output_filename)
            if ok:
                valid.append(directory)
            else:
                skipped.append((directory, reason))
        used_fallback = False
        if requested and not valid:
            for directory in self._fallback_output_dirs():
                if directory in requested:
                    continue
                ok, _reason = self._validate_output_dir(directory, output_filename)
                if ok:
                    valid = [directory]
                    used_fallback = True
                    break
        return valid, skipped, used_fallback

    def _process_one(self, idx: int, file: str) -> FileResult:
        """Procesa un archivo aislado: un fallo no aborta el resto del lote."""
        input_path = Path(file)
        output_filename = f"{input_path.stem}_es.epub"
        ext = input_path.suffix.lower()

        def logger(msg):
            self.signals.log.emit(str(msg), "black")

        def thread_status_cb(data):
            self.signals.thread_status.emit(data)

        try:
            uniq_out_paths, skipped_dirs, used_fallback = self._select_output_dirs(
                input_path, output_filename
            )
            self.signals.thread_status.emit({'status': 'clear'})
            self.signals.progress.emit(0)
            self.signals.log.emit(
                f"Processing ({idx}/{len(self.files)}): {input_path.name}", "black"
            )

            model = self.options.get('model', 'Google')
            if model == 'Google':
                rate_delay = self.options.get('google_rate_delay', GOOGLE_RATE_LIMIT_DELAY)
                set_google_rate_delay(rate_delay)

            source_language = self.options.get('source_languages', {}).get(file, "English")
            self.signals.log.emit(
                f"Starting translation for {input_path.name}...", "blue"
            )

            for directory, reason in skipped_dirs:
                self.signals.log.emit(
                    f"No se puede usar la carpeta de salida {directory}: {reason}.",
                    "red",
                )
            if used_fallback and uniq_out_paths:
                self.signals.log.emit(
                    "No se pudo escribir en las carpetas de salida elegidas; "
                    f"se guardará la salida en la carpeta alternativa: {uniq_out_paths[0]}",
                    "blue",
                )
            if not uniq_out_paths:
                logger("No valid output directory specified.")
                return FileResult(
                    input_path=file,
                    status=STATUS_FAILED,
                    error=(
                        "No hay una carpeta de salida válida y escribible; "
                        "no se inició la traducción."
                    ),
                )
            if ext not in ('.epub', '.pdf'):
                logger("Unsupported file type")
                return FileResult(
                    input_path=file,
                    status=STATUS_FAILED,
                    error=f"Tipo de archivo no soportado: {ext or '(sin extensión)'}",
                )

            light_novel_options = (
                self.options.get('light_novel')
                if isinstance(self.options, dict)
                else None
            )
            if ext == '.pdf' and light_novel_options:
                return FileResult(
                    input_path=file,
                    status=STATUS_FAILED,
                    error="El modo novela ligera solo procesa archivos EPUB.",
                )

            first_dir = uniq_out_paths[0]
            first_dir.mkdir(parents=True, exist_ok=True)
            first_out_path = first_dir / output_filename
            ln_failures = []
            ln_checkpoint_path = None

            if ext == '.epub':
                chapter_titles = []
                try:
                    book = epub.read_epub(str(input_path))
                    chapter_titles = collect_text_chapter_titles(book)
                except Exception:
                    chapter_titles = []
                try:
                    self.signals.chapters.emit({'index': idx - 1, 'chapters': chapter_titles})
                except Exception:
                    pass

                def epub_progress_cb(chapter_idx, processed, total,
                                     total_processed_global, total_nodes_all_chapters,
                                     current_chapter_num, total_chapters):
                    try:
                        chapter_pct = int(processed / total * 100) if total else 0
                        self.signals.progress.emit(
                            {'index': idx - 1, 'chapter': chapter_idx, 'percent': chapter_pct}
                        )
                        file_pct = (
                            int(total_processed_global / total_nodes_all_chapters * 100)
                            if total_nodes_all_chapters else 0
                        )
                        self.signals.progress.emit({'index': idx - 1, 'percent': file_pct})
                    except Exception:
                        pass

                if isinstance(light_novel_options, dict):
                    from .light_novel_pipeline import run_light_novel_translation

                    remaining_budget = None
                    if self._ln_budget_total is not None:
                        remaining_budget = max(
                            0.0, self._ln_budget_total - self._ln_spent
                        )

                    def ln_progress_cb(percent):
                        try:
                            self.signals.progress.emit(
                                {'index': idx - 1, 'percent': int(percent)}
                            )
                        except Exception:
                            pass

                    outcome = run_light_novel_translation(
                        str(input_path),
                        str(first_out_path),
                        light_novel_options['config'],
                        provider_credentials=light_novel_options.get(
                            'provider_credentials', {}
                        ),
                        provider_base_urls=light_novel_options.get(
                            'provider_base_urls', {}
                        ),
                        max_budget_usd=remaining_budget,
                        source_language=source_language,
                        logger=logger,
                        progress_callback=ln_progress_cb,
                        thread_status_callback=thread_status_cb,
                        stop_event=self._stop_event,
                        google_rate_delay=self.options.get('google_rate_delay'),
                        max_workers=self.options.get('max_workers'),
                        checkpoint_dir=light_novel_options.get('checkpoint_dir'),
                        retry_failed_only=bool(
                            light_novel_options.get('retry_failed_only')
                        ),
                        resume_checkpoint_path=light_novel_options.get(
                            'resume_checkpoint_path'
                        ),
                    )
                    report = getattr(outcome, 'report', None)
                    spent = float(getattr(report, 'total_usd', 0.0) or 0.0)
                    self._ln_spent += spent
                    ln_failures = list(getattr(outcome, 'failures', []) or [])
                    ln_checkpoint_path = getattr(outcome, 'checkpoint_path', None)
                else:
                    outcome = translate_epub(
                        str(input_path),
                        str(first_out_path),
                        logger=logger,
                        progress_callback=epub_progress_cb,
                        thread_status_callback=thread_status_cb,
                        stop_event=self._stop_event,
                        model=model,
                        source_language=source_language,
                        max_workers=self.options.get('max_workers'),
                    )
                base_status = outcome.status
                error = outcome.error
                total = outcome.total
                failed = outcome.failed
            else:
                logger("Extracting text from PDF...")
                pages = extract_text_from_pdf(str(input_path))
                if not pages:
                    return FileResult(
                        input_path=file,
                        status=STATUS_FAILED,
                        error="No se pudo extraer texto del PDF (¿cifrado, escaneado o corrupto?).",
                    )
                logger(f"Extracted {len(pages)} pages")

                def progress_cb(processed, total):
                    pct = int(processed / total * 100) if total else 0
                    self.signals.progress.emit({'index': idx - 1, 'percent': pct})

                stats = TranslationStats(total=len(pages))
                translated = translate_text_to_spanish(
                    pages,
                    logger=logger,
                    progress_callback=progress_cb,
                    status_callback=thread_status_cb,
                    stop_event=self._stop_event,
                    model=model,
                    source_language=source_language,
                    max_workers=self.options.get('max_workers'),
                    stats=stats,
                )
                cancelled = bool(self._stop_event.is_set() or stats.cancelled)
                if cancelled:
                    return FileResult(
                        input_path=file,
                        status=STATUS_CANCELLED,
                        error="Cancelado por el usuario",
                        total=stats.total,
                        failed=stats.failed,
                    )
                base_status = status_from_stats(stats, cancelled=False)
                error = stats.error
                total = stats.total
                failed = stats.failed
                if base_status == STATUS_FAILED:
                    err = error or (
                        f"La traducción falló: {failed} de {total} segmentos sin traducir."
                    )
                    logger(f"Error: {err}")
                    return FileResult(
                        input_path=file,
                        status=STATUS_FAILED,
                        error=err,
                        total=total,
                        failed=failed,
                    )
                outcome = create_epub_from_texts(
                    translated,
                    input_path.stem,
                    str(first_out_path),
                    logger=logger,
                )
                if outcome.status == STATUS_FAILED:
                    return FileResult(
                        input_path=file,
                        status=STATUS_FAILED,
                        error=outcome.error,
                        total=total,
                        failed=failed,
                    )

            if base_status == STATUS_CANCELLED:
                return FileResult(
                    input_path=file,
                    status=STATUS_CANCELLED,
                    error=error or "Cancelado por el usuario",
                    total=total,
                    failed=failed,
                    failures=list(ln_failures),
                    checkpoint_path=ln_checkpoint_path,
                )
            if base_status == STATUS_FAILED:
                err = error or "La traducción falló."
                logger(f"Error: {err}")
                return FileResult(
                    input_path=file,
                    status=STATUS_FAILED,
                    error=err,
                    total=total,
                    failed=failed,
                    failures=list(ln_failures),
                    checkpoint_path=ln_checkpoint_path,
                )
            if not first_out_path.is_file():
                return FileResult(
                    input_path=file,
                    status=STATUS_FAILED,
                    error="No se encontró el archivo de salida tras la traducción.",
                    total=total,
                    failed=failed,
                    failures=list(ln_failures),
                    checkpoint_path=ln_checkpoint_path,
                )

            self.signals.log.emit(f"Saved: {first_out_path}", "green")
            copies = []
            copy_errors = [
                f"{directory}: {reason}" for directory, reason in skipped_dirs
            ]
            for other_dir in uniq_out_paths[1:]:
                try:
                    other_dir.mkdir(parents=True, exist_ok=True)
                    other_path = other_dir / output_filename
                    shutil.copy2(first_out_path, other_path)
                    copies.append(str(other_path))
                    self.signals.log.emit(f"Saved: {other_path}", "green")
                except Exception as exc:
                    copy_errors.append(f"{other_dir}: {exc}")
                    self.signals.log.emit(f"Error copiando a {other_dir}: {exc}", "red")

            status = base_status
            if copy_errors:
                if status == STATUS_DONE:
                    status = STATUS_PARTIAL
                copy_msg = "No se pudo escribir en: " + "; ".join(copy_errors)
                error = f"{error}; {copy_msg}" if error else copy_msg

            if status == STATUS_PARTIAL:
                detail = f" ({failed}/{total} segmentos sin traducir)" if failed else ""
                self.signals.log.emit(
                    f"Advertencia: {input_path.name} se guardó parcialmente{detail}.",
                    "blue",
                )

            if model == 'Google':
                self.signals.usage.emit(*get_google_request_usage())
            self.signals.progress.emit({'index': idx - 1, 'percent': 100})
            return FileResult(
                input_path=file,
                status=status,
                output_path=str(first_out_path),
                error=error,
                total=total,
                failed=failed,
                copies=copies,
                failures=list(ln_failures),
                checkpoint_path=ln_checkpoint_path,
            )
        except Exception as e:
            self.signals.log.emit(f"Error: {e}", "red")
            return FileResult(
                input_path=file,
                status=STATUS_FAILED,
                error=str(e),
                failures=list(locals().get("ln_failures") or []),
                checkpoint_path=locals().get("ln_checkpoint_path"),
            )

    def run(self):
        results = []
        cancel_logged = False
        try:
            for idx, file in enumerate(self.files, start=1):
                if self._stop_event.is_set():
                    if not cancel_logged:
                        self.signals.log.emit("Cancelled by user.", "red")
                        cancel_logged = True
                    results.append(
                        FileResult(
                            input_path=file,
                            status=STATUS_CANCELLED,
                            error="Cancelado por el usuario",
                        )
                    )
                    continue
                result = self._process_one(idx, file)
                results.append(result)
                if result.status == STATUS_CANCELLED and not cancel_logged:
                    cancel_logged = True
                    self.signals.log.emit("Cancelled by user.", "red")
            batch = BatchResult(files=results, cancelled=cancel_logged)
            batch.status = batch.combine_status()
            self.signals.finished.emit(batch)
        except Exception as e:
            self.signals.log.emit(f"Error: {e}", "red")
            batch = BatchResult(files=results, error=str(e))
            batch.status = batch.combine_status()
            self.signals.finished.emit(batch)

class EPUBViewerWindow(QMainWindow):
    """Ventana independiente para visualizar el contenido de un EPUB."""
    
    def __init__(self, book_title, chapters, metadata, file_path):
        super().__init__()
        self.book_title = book_title
        self.chapters = chapters
        self.metadata = metadata
        self.file_path = file_path
        self.current_chapter = 0
        
        # Configurar ventana
        self.setWindowTitle(f"EPUB Viewer - {book_title}")
        self.resize(1000, 700)
        
        # Crear interfaz
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        
        # Metadatos del libro
        info_layout = QHBoxLayout()
        info_text = build_book_info_html(metadata)
        info_label = QLabel(info_text)
        info_label.setStyleSheet("font-size: 12px; padding: 8px; background-color: #f0f0f0; border-radius: 4px;")
        info_layout.addWidget(info_label)
        layout.addLayout(info_layout)
        
        # Selector de capítulos
        nav_layout = QHBoxLayout()
        nav_layout.addWidget(QLabel("Capítulo:"))
        
        self.chapter_combo = QComboBox()
        for i, (title, _) in enumerate(chapters):
            self.chapter_combo.addItem(title, i)
        self.chapter_combo.currentIndexChanged.connect(self.on_chapter_changed)
        nav_layout.addWidget(self.chapter_combo, stretch=1)
        
        # Botones de navegación
        self.prev_btn = QPushButton("← Anterior")
        self.prev_btn.clicked.connect(self.show_previous_chapter)
        nav_layout.addWidget(self.prev_btn)
        
        self.next_btn = QPushButton("Siguiente →")
        self.next_btn.clicked.connect(self.show_next_chapter)
        nav_layout.addWidget(self.next_btn)
        
        layout.addLayout(nav_layout)
        
        # Área de texto para el contenido
        self.content_display = QTextEdit()
        self.content_display.setReadOnly(True)
        self.content_display.setStyleSheet("QTextEdit { font-family: 'Segoe UI', Arial; font-size: 11pt; line-height: 1.6; }")
        layout.addWidget(self.content_display)
        
        # Barra de estado
        status_layout = QHBoxLayout()
        self.status_label = QLabel("")
        status_layout.addWidget(self.status_label)
        status_layout.addStretch()
        layout.addLayout(status_layout)
        
        # Mostrar primer capítulo
        self.show_chapter(0)
    
    def on_chapter_changed(self, index):
        """Llamado cuando cambia el capítulo en el combo."""
        chapter_idx = self.chapter_combo.currentData()
        if chapter_idx is not None:
            self.show_chapter(chapter_idx)
    
    def show_chapter(self, chapter_idx):
        """Muestra un capítulo específico."""
        if 0 <= chapter_idx < len(self.chapters):
            self.current_chapter = chapter_idx
            title, content = self.chapters[chapter_idx]
            
            # Mostrar contenido con formato
            display_html = f"""
            <html>
            <head>
                <style>
                    body {{ font-family: 'Segoe UI', Arial; font-size: 11pt; line-height: 1.6; margin: 20px; }}
                    h1, h2, h3 {{ color: #333; margin-top: 20px; margin-bottom: 10px; }}
                    p {{ margin-bottom: 10px; text-align: justify; }}
                    blockquote {{ margin-left: 20px; border-left: 3px solid #ccc; padding-left: 10px; color: #666; }}
                </style>
            </head>
            <body>
                <h2>{html.escape(str(title))}</h2>
                <hr>
                {self.format_content_as_html(content)}
            </body>
            </html>
            """
            self.content_display.setHtml(display_html)
            
            # Actualizar estado
            self.status_label.setText(f"Capítulo {chapter_idx + 1} de {len(self.chapters)}")
            
            # Actualizar botones
            self.prev_btn.setEnabled(chapter_idx > 0)
            self.next_btn.setEnabled(chapter_idx < len(self.chapters) - 1)
            
            # Actualizar combo sin triggerear el evento
            self.chapter_combo.blockSignals(True)
            self.chapter_combo.setCurrentIndex(chapter_idx)
            self.chapter_combo.blockSignals(False)
    
    def show_previous_chapter(self):
        """Muestra el capítulo anterior."""
        if self.current_chapter > 0:
            self.show_chapter(self.current_chapter - 1)
    
    def show_next_chapter(self):
        """Muestra el siguiente capítulo."""
        if self.current_chapter < len(self.chapters) - 1:
            self.show_chapter(self.current_chapter + 1)
    
    def format_content_as_html(self, content):
        """Formatea el contenido de texto como HTML."""
        if not content:
            return "<p>Sin contenido disponible</p>"
        
        # Escapar HTML especial (el módulo html se importa arriba)
        content = html.escape(content)
        
        # Reemplazar saltos de línea dobles con párrafos
        blocks = content.split('\n\n')
        paragraphs = []
        
        for raw_block in blocks:
            line = raw_block.strip()
            if not line:
                continue
            
            # Encabezado principal: el extractor lo marca con líneas de '=' arriba
            # y abajo. No se interpreta cualquier '=' (URLs, fórmulas...) como título.
            heading_match = re.fullmatch(r'=+\n(.+?)\n=+', line, flags=re.DOTALL)
            if heading_match:
                paragraphs.append(f"<h3>{heading_match.group(1).strip()}</h3>")
            # Detectar citas
            elif line.startswith('&gt; '):
                paragraphs.append(f"<blockquote>{line.removeprefix('&gt; ')}</blockquote>")
            # Encabezados secundarios: '--- título ---'
            elif line.startswith('--- ') and line.endswith(' ---') and '\n' not in line:
                title = line[4:-4].strip()
                paragraphs.append(f"<h4>{title}</h4>")
            else:
                paragraphs.append(f"<p>{line}</p>")
        
        return '\n'.join(paragraphs)


class App(QMainWindow):
    analysis_finished = Signal(str, str)  # ruta del archivo, texto de análisis

    def __init__(self, secret_store=None):
        super().__init__()
        self.setWindowTitle("FacilEpub - PySide6")
        self.resize(1000, 700)
        
        # Lista para guardar referencias de ventanas abiertas (evitar garbage collection)
        self.epub_viewers = []
        self.current_worker = None
        self._closing = False
        self._preview_running = False
        self._ollama_available = False
        # Caché y pool acotado para el análisis de archivos (idioma + caracteres)
        self._analysis_cache = {}
        self._analysis_pending = set()
        self._analysis_lock = threading.Lock()
        self._analysis_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="facil-epub-analysis"
        )
        # Carpeta de datos escribible. La carpeta del perfil puede estar
        # bloqueada por permisos; se prueban alternativas antes de fallar.
        self.data_dir = resolve_app_data_dir()
        self.config_path = self.data_dir / CONFIG_FILENAME
        self._migrate_legacy_secret_file()
        # Almacén cifrado de API keys (DPAPI en Windows) y ajustes no secretos
        # de proveedores de IA. Se inicializa antes de load_preferences().
        self.secret_store = (
            secret_store
            if secret_store is not None
            else self._create_secret_store(self.data_dir / SECRETS_FILENAME)
        )
        self.ai_provider_settings = {}
        self.light_novel_config = None
        self.light_novel_preferred_provider = None
        self.light_novel_budget_usd = None
        self._last_light_novel_run = None
        self._config_error_message = None

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        top_split = QSplitter(Qt.Horizontal)

        left_col = QWidget()
        left_layout = QVBoxLayout(left_col)

        self.file_label = _ElidedLabel("No file selected")
        left_layout.addWidget(self.file_label)

        # Buttons for batch selection
        btns_row = QHBoxLayout()
        btns_row.setSpacing(2)
        self.add_files_btn = QPushButton("Add Files")
        self.add_files_btn.setMaximumHeight(25)
        self.add_files_btn.clicked.connect(self.add_files)
        self.add_folder_btn = QPushButton("Add Folder")
        self.add_folder_btn.setMaximumHeight(25)
        self.add_folder_btn.clicked.connect(self.add_folder)
        btns_row.addWidget(self.add_files_btn)
        btns_row.addWidget(self.add_folder_btn)
        left_layout.addLayout(btns_row)

        self.select_btn = QPushButton("Seleccionar archivo")
        self.select_btn.clicked.connect(self.select_file)
        left_layout.addWidget(self.select_btn)

        self.translate_btn = QPushButton("Traducir")
        self.translate_btn.setEnabled(False)
        self.translate_btn.clicked.connect(self.start_translation)
        left_layout.addWidget(self.translate_btn)

        # Preview button (appears between Traducir and Cancelar)
        self.preview_btn = QPushButton("Previsualizar")
        self.preview_btn.setEnabled(False)
        self.preview_btn.setToolTip("Traducir un fragmento de muestra con todos los motores")
        self.preview_btn.clicked.connect(self.start_preview)
        left_layout.addWidget(self.preview_btn)

        self.cancel_btn = QPushButton("Cancelar")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_translation)
        left_layout.addWidget(self.cancel_btn)

        # Options
        self.chk_remove_blank = QCheckBox("Eliminar páginas en blanco")
        left_layout.addWidget(self.chk_remove_blank)

        # Output directory manager
        out_label = QLabel("Salida de archivos:")
        left_layout.addWidget(out_label)

        self.out_same_chk = QCheckBox("Guardar en mismo directorio (añade _es)")
        self.out_same_chk.setChecked(True)
        left_layout.addWidget(self.out_same_chk)

        # up to 3 custom dirs: checkbox + lineedit + browse
        self.custom_dirs_widgets = []  # list of tuples (chk, edit, btn)
        for i in range(3):
            row = QHBoxLayout()
            chk = QCheckBox(f"Usar carpeta {i+1}")
            edit = QtWidgets.QLineEdit()
            edit.setPlaceholderText('Ruta carpeta de salida...')
            browse = QPushButton('...')
            def make_browse(e=edit):
                return lambda: self.browse_output_dir(e)
            browse.clicked.connect(make_browse(edit))
            row.addWidget(chk)
            row.addWidget(edit, stretch=1)
            row.addWidget(browse)
            left_layout.addLayout(row)
            self.custom_dirs_widgets.append((chk, edit, browse))

        # Selector de modelo de traducción (debajo de opciones)
        model_row = QHBoxLayout()
        model_row.setSpacing(3)
        self.model_label = QLabel("Modelo:")
        self.model_combo = QComboBox()
        
        # No se sondea Ollama de forma síncrona al arrancar (bloqueaba ~4 s la
        # ventana). El combo incluye todos los motores; al elegir Ollama se
        # comprueba su estado en segundo plano y se muestra el resultado.
        self.model_combo.addItems(["Ollama", "Google", "LibreTranslate", "Argos"])
        self.model_combo.setToolTip(
            "Motor de traducción. Ollama (local) se comprueba al seleccionarlo; "
            "Google es la alternativa en la nube."
        )
        google_index = self.model_combo.findText("Google")
        if google_index >= 0:
            self.model_combo.setCurrentIndex(google_index)
        
        model_row.addWidget(self.model_label)
        model_row.addWidget(self.model_combo, stretch=1)

        # Configure button for selected model
        self.configure_model_btn = QPushButton("⚙")
        self.configure_model_btn.setMaximumWidth(35)
        self.configure_model_btn.setToolTip(
            "Configurar URLs de LibreTranslate/Argos; las API keys de IA se "
            "configuran en Proveedores de IA"
        )
        self.configure_model_btn.clicked.connect(self.configure_model)
        model_row.addWidget(self.configure_model_btn)

        left_layout.addLayout(model_row)

        # Configuración de API keys de proveedores IA (DeepSeek, Gemini, Alibaba)
        self.ai_providers_btn = QPushButton("Proveedores de IA…")
        self.ai_providers_btn.setToolTip(
            "Configurar API keys de DeepSeek, Gemini y Alibaba Cloud (Qwen).\n"
            "Las claves se guardan cifradas y no se muestran completas."
        )
        self.ai_providers_btn.clicked.connect(self.open_ai_providers)
        left_layout.addWidget(self.ai_providers_btn)

        # Configuración y traducción con el modo novela ligera (Hito 2).
        self.light_novel_btn = QPushButton("Modo novela ligera…")
        self.light_novel_btn.setEnabled(False)
        self.light_novel_btn.setToolTip(
            "Configurar presets, funciones y costo estimado, y traducir EPUB "
            "con el modo novela ligera."
        )
        self.light_novel_btn.clicked.connect(self.open_light_novel)
        left_layout.addWidget(self.light_novel_btn)

        # Reintento selectivo de los lotes fallidos de la última ejecución.
        self.retry_ln_btn = QPushButton("Reintentar fallidos")
        self.retry_ln_btn.setEnabled(False)
        self.retry_ln_btn.setToolTip(
            "Reintentar solo los segmentos de novela ligera que quedaron sin "
            "traducir en la última ejecución, sin repetir lo ya pagado."
        )
        self.retry_ln_btn.clicked.connect(self._show_light_novel_failure_dialog)
        left_layout.addWidget(self.retry_ln_btn)

        # --- Ollama specific options (initially hidden) ---
        self.ollama_options_widget = QWidget()
        self.ollama_options_layout = QVBoxLayout(self.ollama_options_widget)
        self.ollama_options_layout.setContentsMargins(0, 0, 0, 0)
        
        self.ollama_status_label = QLabel("Ollama: No conectado")
        self.ollama_status_label.setStyleSheet("font-weight: bold;")
        self.ollama_options_layout.addWidget(self.ollama_status_label)

        ollama_model_selection_layout = QHBoxLayout()
        ollama_model_selection_layout.addWidget(QLabel("Modelo Qwen:"))
        self.ollama_qwen_model_combo = QComboBox()
        self.ollama_qwen_model_combo.addItems(["qwen2.5:7b", "qwen2.5:14b"]) # 7b as default
        self.ollama_qwen_model_combo.setToolTip("Selecciona el modelo Qwen para Ollama. 14b es más grande y requiere más VRAM.")
        ollama_model_selection_layout.addWidget(self.ollama_qwen_model_combo, stretch=1)
        self.ollama_options_layout.addLayout(ollama_model_selection_layout)

        # Labels and buttons for qwen2.5:14b
        ollama_14b_layout = QHBoxLayout()
        self.ollama_qwen_14b_status_label = QLabel("qwen2.5:14b: No instalado (VRAM: ~16-20GB)")
        self.ollama_qwen_14b_status_label.setStyleSheet("color: red;")
        self.ollama_qwen_14b_download_btn = QPushButton("Descargar 14b")
        self.ollama_qwen_14b_download_btn.clicked.connect(lambda: self.download_ollama_model("qwen2.5:14b"))
        self.ollama_qwen_14b_download_btn.setMaximumWidth(120)
        ollama_14b_layout.addWidget(self.ollama_qwen_14b_status_label)
        ollama_14b_layout.addWidget(self.ollama_qwen_14b_download_btn)
        self.ollama_options_layout.addLayout(ollama_14b_layout)

        # Labels and buttons for qwen2.5:7b
        ollama_7b_layout = QHBoxLayout()
        self.ollama_qwen_7b_status_label = QLabel("qwen2.5:7b: No instalado (VRAM: ~8-10GB)")
        self.ollama_qwen_7b_status_label.setStyleSheet("color: red;")
        self.ollama_qwen_7b_download_btn = QPushButton("Descargar 7b")
        self.ollama_qwen_7b_download_btn.clicked.connect(lambda: self.download_ollama_model("qwen2.5:7b"))
        self.ollama_qwen_7b_download_btn.setMaximumWidth(120)
        ollama_7b_layout.addWidget(self.ollama_qwen_7b_status_label)
        ollama_7b_layout.addWidget(self.ollama_qwen_7b_download_btn)
        self.ollama_options_layout.addLayout(ollama_7b_layout)

        left_layout.addWidget(self.ollama_options_widget)
        self.ollama_options_widget.hide() # Initially hidden

        # --- End Ollama specific options ---

        self.google_usage_label = QLabel("")
        self.google_usage_label.setWordWrap(True)
        self.google_usage_label.setStyleSheet("color: gray; font-size: 11px;")
        left_layout.addWidget(self.google_usage_label)

        self.model_combo.currentTextChanged.connect(self.update_google_usage_label)
        self.model_combo.currentTextChanged.connect(self.update_ollama_ui) # Connect to new slot

        left_layout.addStretch()

        top_split.addWidget(left_col)
        top_split.setSizes([200, 600])  # Panel izquierdo más estrecho


        # Eliminar vista previa y expandir items destacados
        # mid_col eliminado, lista de items ocupa más espacio

        right_col = QWidget()
        right_layout = QVBoxLayout(right_col)
        right_layout.addWidget(QLabel("Archivos detectados y procesables"))
        self.move_up_btn = QPushButton()
        self.move_up_btn.setMaximumWidth(30)
        self.move_up_btn.setMaximumHeight(24)
        up_icon = QIcon.fromTheme("go-up")
        if not up_icon.isNull():
            self.move_up_btn.setIcon(up_icon)
        else:
            self.move_up_btn.setText("↑")
        self.move_up_btn.setToolTip("Subir archivo seleccionado")
        self.move_up_btn.clicked.connect(self.move_selected_up)
        self.move_down_btn = QPushButton()
        self.move_down_btn.setMaximumWidth(30)
        self.move_down_btn.setMaximumHeight(24)
        down_icon = QIcon.fromTheme("go-down")
        if not down_icon.isNull():
            self.move_down_btn.setIcon(down_icon)
        else:
            self.move_down_btn.setText("↓")
        self.move_down_btn.setToolTip("Bajar archivo seleccionado")
        self.move_down_btn.clicked.connect(self.move_selected_down)
        self.sort_btn = QPushButton()
        self.sort_btn.setMaximumWidth(30)
        self.sort_btn.setMaximumHeight(24)
        az_icon = QIcon.fromTheme("format-justify-fill")
        if not az_icon.isNull():
            self.sort_btn.setIcon(az_icon)
        else:
            self.sort_btn.setText("A-Z")
        self.sort_btn.setToolTip("Ordenar alfabéticamente (A-Z)")
        self.sort_btn.clicked.connect(self.sort_items)
        self.remove_btn = QPushButton()
        self.remove_btn.setMaximumWidth(30)
        self.remove_btn.setMaximumHeight(24)
        rem_icon = QIcon.fromTheme("edit-delete")
        if not rem_icon.isNull():
            self.remove_btn.setIcon(rem_icon)
        else:
            self.remove_btn.setText("Remover")
        self.remove_btn.setToolTip("Remover archivo(s) seleccionados")
        self.remove_btn.clicked.connect(self.remove_selected_files)
        self.read_epub_btn = QPushButton()
        self.read_epub_btn.setMaximumWidth(30)
        self.read_epub_btn.setMaximumHeight(24)
        read_icon = QIcon.fromTheme("document-open")
        if not read_icon.isNull():
            self.read_epub_btn.setIcon(read_icon)
        else:
            self.read_epub_btn.setText("📖")
        self.read_epub_btn.setToolTip("Ver contenido del EPUB")
        self.read_epub_btn.clicked.connect(self.open_epub_viewer)
        btn_col = QVBoxLayout()
        btn_col.setSpacing(2)
        btn_col.addWidget(self.move_up_btn)
        btn_col.addWidget(self.move_down_btn)
        btn_col.addWidget(self.sort_btn)
        btn_col.addWidget(self.remove_btn)
        btn_col.addWidget(self.read_epub_btn)
        btn_col.addStretch()
        list_row = QHBoxLayout()
        list_row.setSpacing(2)
        self.doc_tree = QTreeWidget()
        self.doc_tree.setColumnCount(4)
        self.doc_tree.setHeaderLabels(['Archivo', 'Idioma | Caracteres', 'Progreso', 'Estado'])
        self.doc_tree.setColumnWidth(0, 240)
        self.doc_tree.setColumnWidth(1, 200)
        self.doc_tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.doc_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.doc_tree.setUniformRowHeights(False)
        # Columnas: el nombre se elide dentro de su ancho; el estado ocupa el
        # espacio restante sin que un nombre largo desplace la interfaz.
        header = self.doc_tree.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        list_row.addWidget(self.doc_tree, stretch=1)
        list_row.addLayout(btn_col)
        right_layout.addLayout(list_row)
        # keep references to progress bars per file and per chapter
        self.doc_progress_bars = []
        self.chapter_progress_bars = {}
        self.file_paths = []
        # track progress status for each file for global aggregation
        self.file_progress_status = {}  # {idx: {'percent': int, 'status': str}}
        top_split.addWidget(right_col)

        main_layout.addWidget(top_split)

        # Progress and logs
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        main_layout.addWidget(self.progress)

        # Bottom area split: Log and Thread Status
        bottom_splitter = QSplitter(Qt.Horizontal)
        
        # Log side
        log_container = QWidget()
        log_vbox = QVBoxLayout(log_container)
        log_vbox.setContentsMargins(0, 0, 0, 0)
        log_vbox.addWidget(QLabel("Registro de Actividad"))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        log_vbox.addWidget(self.log)
        
        # Thread status side
        thread_container = QWidget()
        thread_vbox = QVBoxLayout(thread_container)
        thread_vbox.setContentsMargins(0, 0, 0, 0)
        thread_vbox.addWidget(QLabel("Estado de Bloques (Pendientes / Traducidos)"))
        
        # Control de hilos manual
        threads_ctrl_layout = QHBoxLayout()
        threads_ctrl_layout.addWidget(QLabel("Hilos máx:"))
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 20)
        self.threads_spin.setValue(2)
        self.threads_spin.setToolTip("Controla cuántos bloques se traducen simultáneamente.\n"
                                      "Google: recomendado 1-2 para evitar bloqueos.\n"
                                      "Ollama: 1 (recursos locales).")
        threads_ctrl_layout.addWidget(self.threads_spin)
        
        # Control de velocidad (delay entre requests para Google)
        threads_ctrl_layout.addWidget(QLabel("Delay:"))
        self.rate_delay_spin = QSpinBox()
        self.rate_delay_spin.setRange(100, 5000)
        self.rate_delay_spin.setSingleStep(100)
        self.rate_delay_spin.setValue(int(round(GOOGLE_RATE_LIMIT_DELAY * 1000)))
        self.rate_delay_spin.setSuffix(" ms")
        self.rate_delay_spin.setToolTip("Delay mínimo entre peticiones a Google (en milisegundos).\n"
                                         "100-300 = rápido (más riesgo de bloqueo)\n"
                                         "600 = recomendado\n"
                                         "1000+ = muy conservador")
        self.rate_delay_spin.valueChanged.connect(self._on_rate_delay_changed)
        threads_ctrl_layout.addWidget(self.rate_delay_spin)
        
        threads_ctrl_layout.addStretch()
        thread_vbox.addLayout(threads_ctrl_layout)

        self.thread_tree = QTreeWidget()
        self.thread_tree.setColumnCount(3)
        self.thread_tree.setHeaderLabels(["Bloque", "Modelo", "Estado / Tiempo"])
        self.thread_tree.setColumnWidth(0, 280)
        self.thread_tree.setColumnWidth(1, 120)
        self.thread_tree.setUniformRowHeights(False)
        self.thread_tree.setAlternatingRowColors(True)
        thread_vbox.addWidget(self.thread_tree)
        self.thread_items = {}      # chunk_id -> QTreeWidgetItem
        self._completed_count = 0   # cuántos items completados (para ordenar)
        self._total_chunks = 0      # total de chunks registrados

        bottom_splitter.addWidget(log_container)
        bottom_splitter.addWidget(thread_container)
        main_layout.addWidget(bottom_splitter, stretch=1)

        self.signals = WorkerSignals()
        self.signals.log.connect(self.append_log)
        self.signals.progress.connect(self.on_progress)
        self.signals.chapters.connect(self.on_chapters)
        self.signals.finished.connect(self.on_finished)
        self.signals.preview.connect(self.show_preview_dialog)
        self.signals.usage.connect(self.on_google_usage_update)
        self.signals.thread_status.connect(self.update_thread_status)
        self.signals.epub_viewer.connect(self.show_epub_viewer_window)
        self.signals.ollama_status.connect(self._apply_ollama_status)
        self.signals.ollama_download_done.connect(self._on_ollama_download_done)
        self.analysis_finished.connect(self._apply_analysis)

        # load preferences
        self.load_preferences()
        self.update_google_usage_label()
        self._update_ai_providers_button()
        if self.data_dir != Path.home():
            try:
                self.signals.log.emit(
                    f"Los datos de la aplicación se guardan en {self.data_dir} "
                    "(la carpeta del perfil no permite escritura).",
                    "blue",
                )
            except Exception:
                pass

        self.input_file = None

    def _apply_analysis(self, path, text):
        """Actualiza la fila del archivo (por ruta) con el resultado del análisis."""
        try:
            idx = self.file_paths.index(path)
            item = self.doc_tree.topLevelItem(idx)
            if item is not None:
                item.setText(1, text)
        except (ValueError, RuntimeError, AttributeError):
            pass

    def update_thread_status(self, data):
        """Panel unificado: todos los bloques en una sola lista.
        Orden: ✅ Completados (arriba) → 🔄 En progreso → ⏳ Pendientes (abajo).
        Auto-scroll para mantener visible la zona de actividad."""
        status = data.get('status')
        
        # --- LIMPIAR ---
        if status == 'clear':
            self.thread_tree.clear()
            self.thread_items = {}
            self._completed_count = 0
            self._total_chunks = 0
            return
        
        # --- REGISTRO DE CHUNKS: poblar lista única (todos como pendientes) ---
        if status == 'register_chunks':
            self.thread_tree.clear()
            self.thread_items = {}
            self._completed_count = 0
            
            chunks = data.get('chunks', [])
            model = data.get('model', '')
            self._total_chunks = len(chunks)
            
            for chunk in chunks:
                chunk_id = chunk['id']
                preview = chunk.get('text_preview', '')
                char_count = chunk.get('char_count', 0)
                item_count = chunk.get('item_count', 0)
                
                item = QTreeWidgetItem(self.thread_tree)
                item.setText(0, f"Bloque #{chunk_id}  «{preview}»")
                item.setText(1, f"{item_count} textos, {char_count} chars")
                item.setText(2, "⏳ Pendiente")
                item.setToolTip(0, f"ID: {chunk_id}\nModelo: {model}\nTextos: {item_count}\nCaracteres: {char_count}\nVista previa: {preview}")
                item.setData(0, Qt.UserRole, chunk_id)  # guardar ID para búsqueda inversa
                
                self.thread_items[chunk_id] = item
            
            # Auto-scroll al tope (todos pendientes)
            self.thread_tree.scrollToTop()
            return
        
        # --- EN PROGRESO: colorear y reordenar detrás de completados ---
        if status == 'running':
            chunk_id = data.get('id')
            item = self.thread_items.get(chunk_id)
            if item:
                item.setText(2, "🔄 En progreso...")
                item.setForeground(2, QColor("#E67E22"))  # naranja
                # Mover detrás del último completado (si no está ya ahí)
                self._move_item_to_group(item, after_completed=True)
                self._scroll_to_action()
            return
        
        # --- FINALIZADO: mover al tope (zona de completados) ---
        if status == 'finished':
            chunk_id = data.get('id')
            item = self.thread_items.get(chunk_id)
            if item:
                elapsed = data.get('elapsed', 0)
                is_error = data.get('error', False)
                
                if is_error:
                    status_text = f"⚠️ Error ({elapsed:.1f}s)"
                    item.setForeground(2, QColor("#E74C3C"))  # rojo
                else:
                    status_text = f"✅ Listo ({elapsed:.1f}s)"
                    item.setForeground(2, QColor("#27AE60"))  # verde
                
                item.setText(2, status_text)
                
                # Mover al tope de la zona de completados
                self._move_item_to_group(item, after_completed=False, is_finished=True)
                self._completed_count += 1
                self._scroll_to_action()
            return
    
    def _move_item_to_group(self, item, after_completed=False, is_finished=False):
        """Reordena un item dentro de la lista unificada.
        - Si is_finished: lo mueve al índice 0 (tope de completados).
        - Si after_completed: lo mueve justo después del último completado.
        """
        root = self.thread_tree.invisibleRootItem()
        current_idx = -1
        for i in range(root.childCount()):
            if root.child(i) is item:
                current_idx = i
                break
        if current_idx < 0:
            return
        
        taken = root.takeChild(current_idx)
        
        if is_finished:
            # Insertar al principio (tope de completados)
            root.insertChild(0, taken)
        elif after_completed:
            # Insertar justo después del último completado
            target = self._completed_count
            if target > root.childCount():
                target = root.childCount()
            root.insertChild(target, taken)
    
    def _scroll_to_action(self):
        """Auto-scroll para mostrar el primer item no completado (zona de acción)."""
        root = self.thread_tree.invisibleRootItem()
        for i in range(root.childCount()):
            item = root.child(i)
            text = item.text(2)
            if "Listo" not in text and "Error" not in text:
                # Este es el primer item no completado — hacerlo visible
                self.thread_tree.scrollToItem(item, QAbstractItemView.PositionAtCenter)
                return
        # Si todos están completados, scroll al final
        if root.childCount() > 0:
            self.thread_tree.scrollToBottom()
    def append_log(self, message, color="black"):
        self.log.append(message)

    def _on_rate_delay_changed(self, value):
        """Aplica el delay seleccionado (ms) al rate limiter de Google."""
        delay = value / 1000.0  # milisegundos → segundos
        set_google_rate_delay(delay)
        self.update_google_usage_label()

    def update_google_usage_label(self):
        try:
            count, limit, date = get_google_request_usage()
            if hasattr(self, 'model_combo') and self.model_combo.currentText() == 'Google':
                delay_ms = int(round(get_google_rate_delay() * 1000))
                self.google_usage_label.setText(
                    f"Google: {count} requests hoy ({date})\n"
                    f"Delay: {delay_ms}ms | Límite diario: {limit:,} chars"
                )
            else:
                self.google_usage_label.setText("")
        except Exception:
            self.google_usage_label.setText("")

    def on_google_usage_update(self, count: int, limit: int, date: str):
        try:
            if hasattr(self, 'model_combo') and self.model_combo.currentText() == 'Google':
                delay_ms = int(round(get_google_rate_delay() * 1000))
                self.google_usage_label.setText(
                    f"Google: {count} requests hoy ({date})\n"
                    f"Delay: {delay_ms}ms | Límite diario: {limit:,} chars"
                )
            else:
                self.google_usage_label.setText("")
        except Exception:
            self.google_usage_label.setText("")

    def select_file(self):
        fname, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo", os.getcwd(),
            "EPUB/PDF (*.epub *.pdf)", options=FILE_DIALOG_OPTIONS
        )
        if not fname:
            return
        # set single selection as a convenience and also add to list
        self.add_file_to_list(fname)
        self.file_label.setText(f"Selected: {os.path.basename(fname)}")
        # enable preview when at least one file
        if self.file_paths:
            self.preview_btn.setEnabled(True)

    def _set_controls_enabled(self, enabled: bool):
        """Habilita o deshabilita los controles que no deben cambiar en caliente."""
        widgets = [
            self.translate_btn, self.select_btn, self.add_files_btn,
            self.add_folder_btn, self.preview_btn, self.move_up_btn,
            self.move_down_btn, self.sort_btn, self.remove_btn,
            self.read_epub_btn, self.model_combo, self.configure_model_btn,
            self.threads_spin, self.rate_delay_spin, self.out_same_chk,
            self.chk_remove_blank, self.doc_tree, self.ollama_options_widget,
            self.light_novel_btn,
        ]
        for w in widgets:
            try:
                w.setEnabled(enabled)
            except Exception:
                pass
        for chk, edit, browse in self.custom_dirs_widgets:
            for w in (chk, edit, browse):
                try:
                    w.setEnabled(enabled)
                except Exception:
                    pass
        if enabled:
            self.translate_btn.setEnabled(bool(self.file_paths))
            self.preview_btn.setEnabled(bool(self.file_paths))
            self.light_novel_btn.setEnabled(bool(self.file_paths))
            if self.model_combo.currentText() == "Ollama":
                self.threads_spin.setEnabled(False)

    def _reset_run_ui(self):
        """Devuelve la interfaz al estado inactivo tras terminar o fallar un lote."""
        self.progress.setVisible(False)
        self._set_controls_enabled(True)
        self.cancel_btn.setText("Cancelar")
        self.cancel_btn.setEnabled(False)
        if self.model_combo.currentText() == "Ollama":
            self.check_ollama_models_status()

    def start_translation(self):
        # No permitir un segundo worker mientras el anterior siga vivo.
        if getattr(self, 'current_worker', None) is not None:
            QMessageBox.warning(
                self, "FacilEpub",
                "Ya hay una traducción en curso. Espera a que termine o cancélala.",
            )
            return

        files = list(self.file_paths)
        if not files:
            QMessageBox.warning(self, "Aviso", "No hay archivos en la lista")
            return

        custom_dirs = [w[1].text().strip() for w in self.custom_dirs_widgets]
        custom_enabled = [w[0].isChecked() for w in self.custom_dirs_widgets]

        # Idioma de origen desde la caché de análisis (nunca "Pendiente de análisis...").
        source_langs = {p: self._analysis_language_for_path(p) for p in self.file_paths}

        model = self.model_combo.currentText() if hasattr(self, 'model_combo') else 'Google'

        options = {
            'remove_blank': self.chk_remove_blank.isChecked(),
            'model': model,
            'output_same': self.out_same_chk.isChecked(),
            'output_custom_dirs': custom_dirs,
            'output_custom_enabled': custom_enabled,
            'source_languages': source_langs,
            'ollama_model': self.ollama_qwen_model_combo.currentText() if model == "Ollama" else None,
            'max_workers': self.threads_spin.value(),
            'google_rate_delay': self.rate_delay_spin.value() / 1000.0 if hasattr(self, 'rate_delay_spin') else get_google_rate_delay(),
            'fallback_output_dirs': [
                str(Path(__file__).resolve().parents[1]),
                str(self.data_dir),
            ],
        }

        if model == "Ollama":
            try:
                selected_ollama_model = options['ollama_model']
                if not is_ollama_model_installed(selected_ollama_model):
                    QMessageBox.warning(self, "Modelo Ollama no instalado",
                                        f"El modelo '{selected_ollama_model}' no está instalado en Ollama. "
                                        "Por favor, descárgalo o selecciona otro modelo.")
                    return
            except Exception as e:
                self.signals.log.emit(f"Error verificando modelo Ollama: {e}", "red")
                QMessageBox.critical(self, "Error de Ollama", "No se pudo verificar el estado de Ollama. Asegúrate de que esté corriendo.")
                return

        # persist preferences (includes model)
        self.save_preferences()

        self._closing = False
        self.progress.setVisible(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_controls_enabled(False)
        self.cancel_btn.setText("Cancelar")
        self.cancel_btn.setEnabled(True)

        # initialize progress tracking for all files
        self.file_progress_status = {i: {'percent': 0, 'status': 'En espera'} for i in range(len(files))}
        self.retry_ln_btn.setEnabled(False)

        self.worker = TranslatorWorker(files, options, self.signals)
        self.current_worker = self.worker
        self.worker.start()

    def on_finished(self, result):
        """Gestiona el final real del lote (BatchResult) y actualiza la UI."""
        if not isinstance(result, BatchResult):
            # Nunca se anuncia éxito sin un resultado estructurado y validado.
            result = BatchResult(
                status=STATUS_FAILED,
                error="Señal de finalización inválida.",
            )

        if getattr(self, '_closing', False):
            # La ventana se está cerrando: no mostrar diálogos ni actualizar UI.
            self.current_worker = None
            return

        self.current_worker = None
        self._reset_run_ui()

        # Reflejar el estado real en la lista de archivos.
        for i, fr in enumerate(result.files):
            try:
                if i >= len(self.file_paths):
                    break
                item = self.doc_tree.topLevelItem(i)
                if item is not None:
                    item.setText(3, STATUS_LABELS.get(fr.status, fr.status))
                    item.setToolTip(3, fr.error or "")
                if fr.status in (STATUS_DONE, STATUS_PARTIAL) and i < len(self.doc_progress_bars):
                    self.doc_progress_bars[i].setValue(100)
            except Exception:
                pass

        level, title, message = summarize_batch(result)
        if level == "success":
            self.signals.log.emit(message, "green")
            QMessageBox.information(self, title, message)
        elif level == "info":
            self.signals.log.emit(message, "blue")
            QMessageBox.information(self, title, message)
        else:
            self.signals.log.emit(message, "red")
            QMessageBox.warning(self, title, message)

        # Novela ligera: ofrecer reintento selectivo si quedaron lotes fallidos.
        self._on_light_novel_finished(result)
        self._refresh_retry_button()

    def _shutdown_analysis_pool(self):
        try:
            self._analysis_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def closeEvent(self, event):
        """Pide confirmación y evita dejar un worker oculto al cerrar la ventana."""
        worker = getattr(self, 'current_worker', None)
        if worker is None or not worker.is_alive():
            self._closing = True
            self._shutdown_analysis_pool()
            event.accept()
            return

        reply = QMessageBox.question(
            self,
            "FacilEpub",
            "Hay una traducción en curso. ¿Quieres cancelarla y salir?\n\n"
            "El archivo en curso no se guardará y las traducciones anteriores no se modifican.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            event.ignore()
            return

        self._closing = True
        worker.cancel()
        self.signals.log.emit("Cancelando antes de cerrar...", "red")
        worker.join(timeout=5.0)
        if worker.is_alive():
            QMessageBox.information(
                self,
                "FacilEpub",
                "La petición en curso no ha terminado todavía. La aplicación se cerrará y no se "
                "guardará el archivo en curso; la salida anterior no se modifica.",
            )
        self._shutdown_analysis_pool()
        event.accept()

    def sort_items(self):
        self.file_paths.sort(key=lambda x: x.lower())
        self.refresh_doc_tree()

    def on_progress(self, payload):
        # unified handler for dict payloads from both EPUB and PDF
        try:
            if not isinstance(payload, dict):
                # fallback for legacy int (shouldn't happen now)
                self.progress.setValue(int(payload))
                return

            idx = int(payload.get('index', 0))
            pct = int(payload.get('percent', 0))

            # update progress tracking for this file
            if idx in self.file_progress_status:
                self.file_progress_status[idx]['percent'] = pct
                self.file_progress_status[idx]['status'] = 'Completado' if pct >= 100 else f'{pct}% Traduciendo'

            # chapter-level update (EPUB only)
            if 'chapter' in payload:
                ch = int(payload.get('chapter', 0))
                try:
                    bars = self.chapter_progress_bars.get(idx, [])
                    if 0 <= ch < len(bars):
                        bars[ch].setValue(pct)
                        item = self.doc_tree.topLevelItem(idx)
                        if item and item.childCount() > ch:
                            child = item.child(ch)
                            if child:
                                # State shows: chapter progress and completion indicator
                                status_text = f"{pct}% {'✓' if pct >= 100 else '↻'}"
                                child.setText(3, status_text)
                except Exception:
                    pass

            # file-level update (both EPUB and PDF)
            try:
                if 0 <= idx < len(self.doc_progress_bars):
                    self.doc_progress_bars[idx].setValue(pct)
                    item = self.doc_tree.topLevelItem(idx)
                    if item:
                        status = self.file_progress_status.get(idx, {}).get('status', 'En espera')
                        item.setText(3, status)
            except Exception:
                pass

            # calculate and update global progress bar as average of all files
            try:
                if self.file_progress_status:
                    total_pct = sum(f['percent'] for f in self.file_progress_status.values())
                    avg_pct = int(total_pct / len(self.file_progress_status))
                    self.progress.setValue(avg_pct)
            except Exception:
                pass

        except Exception:
            return

    def cancel_translation(self):
        worker = getattr(self, 'current_worker', None)
        if worker is None:
            return
        worker.cancel()
        self.cancel_btn.setEnabled(False)
        self.signals.log.emit(
            "Cancelando... se esperará a que termine la petición en curso.",
            "red",
        )

    # batch helpers
    def update_ollama_ui(self, current_text):
        if current_text == "Ollama":
            self.ollama_options_widget.show()
            self.check_ollama_models_status()
            # Forzar 1 solo hilo para Ollama local
            self.threads_spin.setValue(1)
            self.threads_spin.setEnabled(False)
        else:
            self.ollama_options_widget.hide()
            self.threads_spin.setEnabled(True)
            if self.threads_spin.value() == 1:
                self.threads_spin.setValue(8) # Restaurar default para nubes

    def check_ollama_models_status(self):
        """Comprueba Ollama en un hilo y envía el resultado a la GUI por señal."""
        def _check():
            payload = {'available': False, 'error': None, 'models': {}}
            try:
                available = check_ollama_available()
                payload['available'] = bool(available)
                if available:
                    for model_name in ("qwen2.5:14b", "qwen2.5:7b"):
                        payload['models'][model_name] = {
                            'installed': bool(is_ollama_model_installed(model_name)),
                            'vram': get_ollama_model_vram_estimate(model_name),
                        }
            except Exception as e:
                payload['error'] = str(e)
            self.signals.ollama_status.emit(payload)

        threading.Thread(target=_check, daemon=True).start()

    def _apply_ollama_status(self, payload):
        """Actualiza la UI de Ollama en el hilo GUI a partir del resultado de la sonda."""
        try:
            if not isinstance(payload, dict):
                payload = {'available': False, 'error': 'Respuesta inválida'}
            self._ollama_available = bool(payload.get('available')) and not payload.get('error')
            error = payload.get('error')
            if error:
                self.signals.log.emit(f"Error checking Ollama models: {error}", "red")
                self.ollama_status_label.setText("Ollama: Error de conexión")
                self.ollama_status_label.setStyleSheet("font-weight: bold; color: red;")
                self.ollama_qwen_model_combo.setEnabled(False)
                self.ollama_qwen_14b_download_btn.setEnabled(False)
                self.ollama_qwen_7b_download_btn.setEnabled(False)
                return

            if not payload.get('available'):
                self.signals.log.emit("Ollama server not found. Please ensure 'ollama serve' is running.", "red")
                self.ollama_status_label.setText("Ollama: No conectado")
                self.ollama_status_label.setStyleSheet("font-weight: bold; color: red;")
                self.ollama_qwen_model_combo.setEnabled(False)
                self.ollama_qwen_14b_download_btn.setEnabled(False)
                self.ollama_qwen_7b_download_btn.setEnabled(False)
                return

            self.signals.log.emit("Ollama server is running.", "blue")
            self.ollama_status_label.setText("Ollama: Conectado")
            self.ollama_status_label.setStyleSheet("font-weight: bold; color: green;")
            self.ollama_qwen_model_combo.setEnabled(True)

            models = payload.get('models', {})
            info_14 = models.get("qwen2.5:14b", {})
            installed_14 = bool(info_14.get('installed'))
            vram_14 = info_14.get('vram', '')
            self.ollama_qwen_14b_status_label.setText(
                f"qwen2.5:14b: {'Instalado' if installed_14 else 'No instalado'} (VRAM: {vram_14})"
            )
            self.ollama_qwen_14b_status_label.setStyleSheet(
                f"color: {'green' if installed_14 else 'red'};"
            )
            self.ollama_qwen_14b_download_btn.setText("Actualizar 14b" if installed_14 else "Descargar 14b")
            self.ollama_qwen_14b_download_btn.setEnabled(True)

            info_7 = models.get("qwen2.5:7b", {})
            installed_7 = bool(info_7.get('installed'))
            vram_7 = info_7.get('vram', '')
            self.ollama_qwen_7b_status_label.setText(
                f"qwen2.5:7b: {'Instalado' if installed_7 else 'No instalado'} (VRAM: {vram_7})"
            )
            self.ollama_qwen_7b_status_label.setStyleSheet(
                f"color: {'green' if installed_7 else 'red'};"
            )
            self.ollama_qwen_7b_download_btn.setText("Actualizar 7b" if installed_7 else "Descargar 7b")
            self.ollama_qwen_7b_download_btn.setEnabled(True)

            if installed_7 and not installed_14:
                self.ollama_qwen_model_combo.setCurrentText("qwen2.5:7b")
            elif installed_14 and not installed_7:
                self.ollama_qwen_model_combo.setCurrentText("qwen2.5:14b")
        except Exception as e:
            self.signals.log.emit(f"Error checking Ollama models: {e}", "red")
            self.ollama_status_label.setText("Ollama: Error de conexión")
            self.ollama_status_label.setStyleSheet("font-weight: bold; color: red;")
            self.ollama_qwen_model_combo.setEnabled(False)
            self.ollama_qwen_14b_download_btn.setEnabled(False)
            self.ollama_qwen_7b_download_btn.setEnabled(False)

    def download_ollama_model(self, model_name: str):
        self.signals.log.emit(f"Iniciando descarga de modelo Ollama: {model_name}. Esto puede tardar...", "blue")
        # Deshabilitar botones durante la descarga (hilo GUI)
        self.ollama_qwen_14b_download_btn.setEnabled(False)
        self.ollama_qwen_7b_download_btn.setEnabled(False)
        self.ollama_qwen_model_combo.setEnabled(False)

        def _download():
            success = False
            try:
                success = bool(pull_ollama_model(model_name, logger=lambda msg: self.signals.log.emit(msg, "blue")))
                if success:
                    self.signals.log.emit(f"Modelo {model_name} descargado exitosamente.", "green")
                else:
                    self.signals.log.emit(f"Fallo la descarga del modelo {model_name}.", "red")
            except Exception as e:
                self.signals.log.emit(f"Error durante la descarga de {model_name}: {e}", "red")
            finally:
                self.signals.ollama_download_done.emit(success)

        threading.Thread(target=_download, daemon=True).start()

    def _on_ollama_download_done(self, success: bool):
        """Slot en el hilo GUI: refresca el estado de Ollama tras una descarga."""
        self.ollama_qwen_model_combo.setEnabled(True)
        self.check_ollama_models_status()

    def add_files(self):
        fnames, _ = QFileDialog.getOpenFileNames(
            self, "Add files", os.getcwd(),
            "EPUB/PDF (*.epub *.pdf)", options=FILE_DIALOG_OPTIONS
        )
        changed = False
        for f in fnames:
            if self.add_file_to_list(f, refresh=False):
                changed = True
        if changed:
            try:
                self.refresh_doc_tree()
            except Exception:
                pass

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select folder", os.getcwd(),
            options=QFileDialog.Option.ShowDirsOnly | FILE_DIALOG_OPTIONS
        )
        if not folder:
            return
        changed = False
        for root, _, files in os.walk(folder):
            for name in files:
                if name.lower().endswith(('.epub', '.pdf')):
                    if self.add_file_to_list(os.path.join(root, name), refresh=False):
                        changed = True
        if changed:
            try:
                self.refresh_doc_tree()
            except Exception:
                pass

    def add_file_to_list(self, path, refresh=True):
        # avoid duplicates
        if path in self.file_paths:
            return False
        self.file_paths.append(path)
        # enable translate once we have at least one file
        if self.file_paths:
            self.translate_btn.setEnabled(True)
            self.preview_btn.setEnabled(True)
            self.light_novel_btn.setEnabled(True)
        if refresh:
            try:
                self.refresh_doc_tree()
            except Exception:
                pass
        return True

    def remove_selected_files(self):
        selected = self.doc_tree.selectedItems()
        if not selected:
            return
        rows = sorted({self.doc_tree.indexOfTopLevelItem(item) for item in selected}, reverse=True)
        for r in rows:
            if 0 <= r < len(self.file_paths):
                del self.file_paths[r]
        # disable translate/preview if empty
        if not self.file_paths:
            self.translate_btn.setEnabled(False)
            self.preview_btn.setEnabled(False)
            self.light_novel_btn.setEnabled(False)
        try:
            self.refresh_doc_tree()
        except Exception:
            pass

    def browse_output_dir(self, edit_widget: QtWidgets.QLineEdit):
        folder = QFileDialog.getExistingDirectory(
            self, 'Seleccionar carpeta de salida', os.getcwd(),
            options=QFileDialog.Option.ShowDirsOnly | FILE_DIALOG_OPTIONS
        )
        if folder:
            edit_widget.setText(folder)

    @staticmethod
    def _analysis_key(path: str):
        try:
            st = os.stat(path)
            return (os.path.abspath(path), st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    @staticmethod
    def _analysis_display(result: dict) -> str:
        if result.get('lang') == 'Error':
            return "Error en análisis"
        chars = result.get('chars', 0)
        return (
            f"{result.get('lang', 'Error')} | {format_char_count(chars)}\n"
            f"{estimate_google_request_usage(chars)}"
        )

    def _analyze_and_update(self, path: str, key) -> None:
        """Tarea del pool: una lectura/parseo del archivo y resultado a caché."""
        try:
            result = analyze_document(path)
        except Exception:
            result = {'lang': 'Error', 'chars': 0}
        display = self._analysis_display(result)
        result['display'] = display
        with self._analysis_lock:
            if key is not None:
                self._analysis_cache[key] = result
                self._analysis_pending.discard(key)
        self.analysis_finished.emit(path, display)

    def _analysis_language_for_path(self, path: str) -> str:
        key = self._analysis_key(path)
        if key is not None:
            with self._analysis_lock:
                cached = self._analysis_cache.get(key)
            if cached and cached.get('lang') not in (
                None, '', 'Error', 'No determinado', 'Desconocido'
            ):
                return cached['lang']
        return "English"

    def refresh_doc_tree(self):
        """Rebuild the document progress tree to match the current file order."""
        try:
            self.doc_tree.clear()
            self.doc_progress_bars = []
            self.chapter_progress_bars = {}

            for i, path in enumerate(self.file_paths):
                item = QTreeWidgetItem(self.doc_tree)
                item.setData(0, Qt.UserRole, path)

                filename = os.path.basename(path)
                parent_dir = os.path.dirname(path)
                parent_name = os.path.basename(parent_dir)
                display_path = f"{parent_name}/\n{filename}"
                item.setText(0, display_path)
                item.setToolTip(0, path)
                item.setText(3, 'En espera')

                key = self._analysis_key(path)
                cached = None
                submit = False
                if key is not None:
                    with self._analysis_lock:
                        cached = self._analysis_cache.get(key)
                        if cached is None and key not in self._analysis_pending:
                            self._analysis_pending.add(key)
                            submit = True
                if cached is not None:
                    item.setText(1, cached.get('display', 'Pendiente de análisis...'))
                elif key is None:
                    item.setText(1, "Error en análisis")
                else:
                    item.setText(1, "Pendiente de análisis...")

                pb = QProgressBar()
                pb.setRange(0, 100)
                pb.setValue(0)
                pb.setTextVisible(True)
                self.doc_tree.setItemWidget(item, 2, pb)
                self.doc_progress_bars.append(pb)

                if submit:
                    try:
                        self._analysis_executor.submit(self._analyze_and_update, path, key)
                    except Exception:
                        with self._analysis_lock:
                            self._analysis_pending.discard(key)
        except Exception:
            pass

    def on_chapters(self, payload):
        """Create child rows per chapter when worker emits chapter list."""
        try:
            if not isinstance(payload, dict):
                return
            idx = int(payload.get('index', 0))
            chapters = payload.get('chapters', []) or []
            # ensure top-level exists
            if idx < 0 or idx >= self.doc_tree.topLevelItemCount():
                return
            parent = self.doc_tree.topLevelItem(idx)
            # clear existing children
            for _ in range(parent.childCount()):
                parent.removeChild(parent.child(0))
            bars = []
            for ci, title in enumerate(chapters):
                child = QTreeWidgetItem(parent)
                child.setText(0, title if title else f"Chapter {ci+1}")
                child.setText(3, 'En espera')
                pb = QProgressBar()
                pb.setRange(0, 100)
                pb.setValue(0)
                pb.setTextVisible(True)
                self.doc_tree.setItemWidget(child, 2, pb)
                bars.append(pb)
            self.chapter_progress_bars[idx] = bars
        except Exception:
            pass

    def move_selected_up(self):
        selected = self.doc_tree.selectedItems()
        if not selected:
            return
        rows = sorted({self.doc_tree.indexOfTopLevelItem(item) for item in selected})
        for row in rows:
            if row == 0:
                continue
            self.file_paths[row-1], self.file_paths[row] = self.file_paths[row], self.file_paths[row-1]
        self.refresh_doc_tree()

    def move_selected_down(self):
        selected = self.doc_tree.selectedItems()
        if not selected:
            return
        rows = sorted({self.doc_tree.indexOfTopLevelItem(item) for item in selected}, reverse=True)
        count = len(self.file_paths)
        for row in rows:
            if row >= count-1:
                continue
            self.file_paths[row], self.file_paths[row+1] = self.file_paths[row+1], self.file_paths[row]
        self.refresh_doc_tree()

    # --- Preview logic ---
    def get_preview_text(self, file_path: str) -> str:
        """Extrae una muestra (~3500 caracteres) sin parsear todo el libro.

        Para EPUB elige un documento entre el 20 % y el 60 % del spine y solo
        parsea los documentos necesarios hasta reunir la muestra.
        """
        try:
            if file_path.lower().endswith('.pdf'):
                pages = extract_text_from_pdf(file_path)
                if not pages:
                    return ''
                total = len(pages)
                start_min = max(0, int(total * 0.2))
                start_max = max(start_min, int(total * 0.8) - 1)
                start = random.randint(start_min, start_max) if start_max >= start_min else start_min
                sel = [pages[start]]
                if start + 1 < total:
                    sel.append(pages[start + 1])
                return '\n\n'.join(p for p in sel if p.strip())

            book = epub.read_epub(file_path)
            items = [
                it for it in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)
                if not isinstance(it, epub.EpubNav)
            ]
            if not items:
                return ''
            n = len(items)
            lo = max(0, int(n * 0.2))
            hi = max(lo, int(n * 0.6))
            start = random.randint(lo, hi) if hi >= lo else 0
            limit = 3500
            sel = []
            chars = 0
            for offset in range(n):
                item = items[(start + offset) % n]
                try:
                    content = item.get_content()
                    if content is None:
                        continue
                    if isinstance(content, (bytes, bytearray)):
                        content = content.decode('utf-8', errors='ignore')
                    soup = BeautifulSoup(content, 'html.parser')
                except Exception:
                    continue
                doc_paras = [
                    p.get_text(strip=True)
                    for p in soup.find_all(['p', 'li', 'blockquote'])
                    if p.get_text(strip=True)
                ]
                if not doc_paras:
                    doc_paras = [ln.strip() for ln in soup.get_text('\n').splitlines() if ln.strip()]
                for txt in doc_paras:
                    sel.append(txt)
                    chars += len(txt)
                    if chars >= limit:
                        break
                if chars >= limit:
                    break
            return '\n\n'.join(sel)
        except Exception as e:
            self.signals.log.emit(f"Preview extraction error: {e}", "red")
            return ''

    def start_preview(self):
        """Previsualiza sin bloquear el hilo GUI (extracción, idioma y traducción en un hilo)."""
        if getattr(self, '_preview_running', False):
            return
        sel = self.doc_tree.selectedItems()
        if sel:
            file_path = sel[0].data(0, Qt.UserRole)
        elif self.file_paths:
            file_path = self.file_paths[0]
        else:
            QMessageBox.warning(self, "Aviso", "No hay archivos para previsualizar")
            return

        models = [self.model_combo.itemText(i) for i in range(self.model_combo.count())]
        # No incluir Ollama en la previsualización si no sabemos que esté disponible:
        # evita una espera de hasta 5 s por el chequeo de conexión fallido.
        if "Ollama" in models and not getattr(self, '_ollama_available', False):
            models.remove("Ollama")
        self._preview_running = True
        try:
            self.preview_btn.setEnabled(False)
        except Exception:
            pass
        self.signals.log.emit(
            f"Preparando previsualización de {os.path.basename(file_path)}...", "blue"
        )

        def worker():
            payload = None
            try:
                preview_text = self.get_preview_text(file_path)
                if not preview_text:
                    self.signals.log.emit(
                        "Previsualización: no se pudo extraer texto de muestra.", "red"
                    )
                    return
                source_language = self._analysis_language_for_path(file_path)
                if source_language == "English":
                    try:
                        mapped = _map_language_code(_detect_language_code(preview_text))
                        if mapped not in ("Error", "No determinado"):
                            source_language = mapped
                    except Exception:
                        pass
                results = {}
                for model in models:
                    try:
                        translated = translate_text_to_spanish(
                            [preview_text],
                            logger=lambda m: self.signals.log.emit(m, 'black'),
                            model=model,
                            source_language=source_language,
                        )
                        results[model] = translated[0] if translated else ''
                    except Exception as e:
                        results[model] = f"Error: {e}"
                payload = {'original': preview_text, 'translations': results, 'file': file_path}
            except Exception as e:
                self.signals.log.emit(f"Preview error: {e}", "red")
            finally:
                if payload is not None:
                    self.signals.preview.emit(payload)
                else:
                    self.signals.preview.emit({
                        'original': '', 'translations': {}, 'file': file_path,
                        'error': 'No se pudo extraer texto de muestra del archivo seleccionado',
                    })

        threading.Thread(target=worker, daemon=True).start()

    def show_preview_dialog(self, payload):
        # payload: {'original': str, 'translations': {model: text}, 'file': path}
        self._preview_running = False
        try:
            self.preview_btn.setEnabled(bool(self.file_paths))
        except Exception:
            pass
        if payload.get('error'):
            QMessageBox.warning(self, "Aviso", payload.get('error', 'No se pudo previsualizar'))
            return
        from PySide6.QtWidgets import QDialog, QScrollArea

        dlg = QDialog(self)
        dlg.setWindowTitle("Previsualización de traducciones")
        dlg.resize(900, 600)
        layout = QVBoxLayout(dlg)
        info = QLabel(f"Archivo: {os.path.basename(payload.get('file',''))}")
        layout.addWidget(info)

        scroll = QScrollArea()
        inner = QWidget()
        h = QHBoxLayout(inner)

        # original column
        orig_col = QVBoxLayout()
        orig_col.addWidget(QLabel("Original"))
        orig_text = QTextEdit()
        orig_text.setReadOnly(True)
        orig_text.setPlainText(payload.get('original',''))
        orig_col.addWidget(orig_text)
        h.addLayout(orig_col)

        # translations columns
        for model, text in payload.get('translations', {}).items():
            col = QVBoxLayout()
            col.addWidget(QLabel(model))
            te = QTextEdit()
            te.setReadOnly(True)
            te.setPlainText(text)
            col.addWidget(te)
            h.addLayout(col)

        inner.setLayout(h)
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)

        btn_close = QPushButton("Cerrar")
        btn_close.clicked.connect(dlg.accept)
        layout.addWidget(btn_close)

        dlg.exec()

    def open_epub_viewer(self):
        """Abre un visor para el contenido del EPUB seleccionado."""
        sel = self.doc_tree.selectedItems()
        if not sel:
            QMessageBox.warning(self, "Aviso", "Por favor selecciona un archivo EPUB")
            return
        
        file_path = sel[0].data(0, Qt.UserRole)
        
        # Verificar que sea un EPUB
        if not file_path.lower().endswith('.epub'):
            QMessageBox.warning(self, "Error", "Por favor selecciona un archivo EPUB válido.\n(No se puede leer archivos PDF en el visor)")
            return
        
        try:
            self.signals.log.emit(f"Abriendo visor EPUB: {os.path.basename(file_path)}...", "blue")
            
            # Extraer contenido y metadatos en un thread separado para no bloquear UI
            def load_epub():
                try:
                    # Leer el EPUB una sola vez para contenido y metadatos
                    book = epub.read_epub(file_path)
                    book_title, chapters = extract_epub_content(file_path, book=book)
                    metadata = get_epub_metadata(file_path, book=book)
                    
                    if not chapters:
                        self.signals.log.emit(f"⚠️ No se encontraron capítulos en el EPUB", "orange")
                        return
                    
                    # Emitir signal para crear la ventana en el thread principal
                    self.signals.log.emit(f"✓ EPUB cargado: {len(chapters)} capítulos encontrados", "green")
                    payload = {
                        'book_title': book_title,
                        'chapters': chapters,
                        'metadata': metadata,
                        'file_path': file_path
                    }
                    self.signals.epub_viewer.emit(payload)
                    
                except Exception as inner_e:
                    error_msg = f"Error procesando EPUB: {str(inner_e)}"
                    self.signals.log.emit(error_msg, "red")
                    import traceback
                    self.signals.log.emit(traceback.format_exc(), "red")
            
            # Ejecutar en thread separado
            threading.Thread(target=load_epub, daemon=True).start()
            
        except Exception as e:
            self.signals.log.emit(f"Error: {str(e)}", "red")
            QMessageBox.critical(self, "Error", f"No se pudo abrir el EPUB:\n{str(e)}")
    
    def show_epub_viewer_window(self, payload):
        """Crea y muestra la ventana del visor EPUB (llamado desde thread principal via signal)."""
        try:
            book_title = payload.get('book_title', 'Unknown')
            chapters = payload.get('chapters', [])
            metadata = payload.get('metadata', {})
            file_path = payload.get('file_path', '')
            
            # Crear ventana del visor EN EL THREAD PRINCIPAL (desde la signal)
            viewer = EPUBViewerWindow(book_title, chapters, metadata, file_path)
            # Guardar referencia para evitar que Python la recoja por garbage collection
            # y cierre la ventana inmediatamente.
            try:
                self.epub_viewers.append(viewer)
            except Exception:
                # Si por algún motivo no existe la lista, crearla y añadir.
                self.epub_viewers = [viewer]
            viewer.show()
            
        except Exception as e:
            self.signals.log.emit(f"Error creando ventana del visor: {str(e)}", "red")
            QMessageBox.critical(self, "Error", f"No se pudo crear la ventana del visor:\n{str(e)}")

    @staticmethod
    def _create_secret_store(path=None):
        """Crea el almacén cifrado; si el sistema no lo permite, la app sigue
        funcionando pero las claves no se pueden guardar (degradación explícita)."""
        try:
            if path is None:
                return SecretStore()
            return SecretStore(path=path)
        except Exception:
            return None

    def _migrate_legacy_secret_file(self):
        """Copia el almacén antiguo del perfil si ahora usamos otra carpeta."""
        try:
            legacy_dir = Path.home()
            if self.data_dir == legacy_dir:
                return
            source = legacy_dir / SECRETS_FILENAME
            target = self.data_dir / SECRETS_FILENAME
            if target.exists() or not source.exists():
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
        except OSError:
            pass

    @staticmethod
    def _sanitize_model_configs(raw_configs):
        """Elimina api_key de las configuraciones antes de escribirlas."""
        sanitized = {}
        if isinstance(raw_configs, dict):
            for name, entry in raw_configs.items():
                if isinstance(entry, dict):
                    sanitized[name] = {
                        k: v for k, v in entry.items() if k != 'api_key'
                    }
                else:
                    sanitized[name] = entry
        return sanitized

    @staticmethod
    def _sanitize_ai_provider_settings(settings):
        """Solo persiste las URLs base conocidas, nunca claves ni otros datos."""
        clean = {}
        if isinstance(settings, dict):
            for provider in ('deepseek', 'gemini', 'alibaba'):
                entry = settings.get(provider)
                if isinstance(entry, dict):
                    base_url = entry.get('base_url')
                    if isinstance(base_url, str) and base_url.strip():
                        clean[provider] = {'base_url': base_url.strip()}
        return clean

    def _report_config_error(self, message: str):
        """Registra un fallo de configuración de forma visible, sin secretos."""
        self._config_error_message = message
        try:
            self.signals.log.emit(message, "red")
        except Exception:
            pass

    def _write_config_data(self, data):
        """Escribe el JSON de configuración de forma atómica (temporal + replace)."""
        import json
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        tmp = self.config_path.with_name(
            f".{self.config_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            tmp.write_text(payload, encoding='utf-8')
            os.replace(tmp, self.config_path)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def _migrate_legacy_api_keys(self) -> bool:
        """Mueve api_key de model_configs al almacén seguro y las quita del JSON.

        Devuelve True si hubo cambios que deban persistirse. Nunca escribe la
        clave en logs; si el almacén no está disponible, la quita igualmente
        del archivo plano para no dejar secretos legibles.
        """
        changed = False
        configs = getattr(self, 'model_configs', {})
        if not isinstance(configs, dict):
            self.model_configs = {}
            return False
        for provider_name, cfg in list(configs.items()):
            if not isinstance(cfg, dict):
                continue
            secret = cfg.get('api_key')
            if not secret:
                continue
            secret = str(secret).strip()
            stored = False
            if secret:
                if self.secret_store is not None:
                    try:
                        self.secret_store.set(str(provider_name).strip().lower(), secret)
                        stored = True
                    except Exception as e:
                        try:
                            self.signals.log.emit(
                                f"No se pudo migrar la clave de {provider_name} al almacén seguro "
                                f"({type(e).__name__}); se eliminará del archivo de configuración.",
                                "red",
                            )
                        except Exception:
                            pass
                else:
                    try:
                        self.signals.log.emit(
                            f"No hay almacén seguro disponible para {provider_name}; "
                            "se eliminará la API key antigua del archivo de configuración.",
                            "red",
                        )
                    except Exception:
                        pass
            if stored:
                try:
                    self.signals.log.emit(
                        f"API key de {provider_name} migrada al almacén seguro.", "blue"
                    )
                except Exception:
                    pass
            cfg.pop('api_key', None)
            changed = True
        return changed

    def _update_ai_providers_button(self):
        """Refleja en el botón cuántos proveedores IA tienen clave guardada."""
        default_tip = (
            "Configurar API keys de DeepSeek, Gemini y Alibaba Cloud (Qwen).\n"
            "Las claves se guardan cifradas y no se muestran completas."
        )
        try:
            configured = []
            read_error = False
            if self.secret_store is not None:
                for provider, label in (
                    ("deepseek", "DeepSeek"),
                    ("gemini", "Gemini"),
                    ("alibaba", "Alibaba"),
                ):
                    try:
                        masked = self.secret_store.masked(provider)
                    except Exception:
                        read_error = True
                        masked = None
                    if masked:
                        configured.append(label)
            if read_error:
                self.ai_providers_btn.setText("Proveedores de IA (revisar)")
                self.ai_providers_btn.setToolTip(
                    "No se pudo leer el almacén de claves.\n"
                    "Abre Proveedores de IA para ver el detalle."
                )
            elif configured:
                self.ai_providers_btn.setText(
                    f"Proveedores de IA ({len(configured)})"
                )
                self.ai_providers_btn.setToolTip(
                    "API keys configuradas: " + ", ".join(configured) + ".\n"
                    "Las claves se guardan cifradas y no se muestran completas."
                )
            else:
                self.ai_providers_btn.setText("Proveedores de IA…")
                self.ai_providers_btn.setToolTip(default_tip)
        except Exception:
            self.ai_providers_btn.setText("Proveedores de IA…")
            self.ai_providers_btn.setToolTip(default_tip)

    def open_ai_providers(self):
        """Abre la configuración de API keys de DeepSeek, Gemini y Alibaba."""
        try:
            dlg = AIProvidersDialog(
                self,
                secret_store=self.secret_store,
                provider_settings=self.ai_provider_settings,
                settings_changed_callback=self._save_ai_provider_settings,
                diagnostic_log_path=self.data_dir / PROVIDER_LOG_FILENAME,
            )
            dlg.exec_()
            self._update_ai_providers_button()
        except Exception as e:
            detail = str(e)
            if len(detail) > 300:
                detail = detail[:300] + "…"
            QMessageBox.critical(
                self,
                "Proveedores de IA",
                f"No se pudo abrir la configuración de proveedores:\n{detail}",
            )

    def _save_ai_provider_settings(self, settings):
        """Callback del diálogo: persiste solo la configuración no secreta."""
        self.ai_provider_settings = dict(settings or {})
        if not self.save_preferences():
            raise RuntimeError(
                "No se pudo guardar la configuración; revisa el archivo y sus permisos."
            )

    def _collect_usable_ai_providers(self):
        """Devuelve proveedores usables y credenciales solo en memoria.

        Un proveedor es usable si tiene API key y, en Alibaba, si además tiene
        Base URL configurada. Las claves nunca se registran ni se muestran.
        """
        usable = []
        credentials = {}
        base_urls = {}
        if self.secret_store is None:
            return usable, credentials, base_urls
        settings = self.ai_provider_settings if isinstance(self.ai_provider_settings, dict) else {}
        for provider in ("alibaba", "deepseek", "gemini"):
            try:
                key = self.secret_store.get(provider)
            except Exception:
                try:
                    self.signals.log.emit(
                        "No se pudo leer una API key del almacén cifrado; "
                        "el proveedor correspondiente no estará disponible.",
                        "red",
                    )
                except Exception:
                    pass
                continue
            if not key:
                continue
            entry = settings.get(provider)
            entry = entry if isinstance(entry, dict) else {}
            base_url = entry.get('base_url')
            if provider == "alibaba" and not base_url:
                continue
            usable.append(provider)
            credentials[provider] = key
            if base_url:
                base_urls[provider] = base_url
        return usable, credentials, base_urls

    def _light_novel_source_language(self, path: str) -> str:
        """Idioma detectado para el modo novela ligera (japonés por defecto)."""
        key = self._analysis_key(path)
        if key is not None:
            with self._analysis_lock:
                cached = self._analysis_cache.get(key)
            if cached:
                lang = cached.get('lang')
                if lang not in (None, '', 'Error', 'No determinado', 'Desconocido'):
                    canonical = _canonical_language_name(lang)
                    if canonical:
                        return canonical
        return "Japanese"

    def _light_novel_book_stats(self, files):
        """Extrae estadísticas para el estimador; no traduce ni llama a APIs."""
        from .light_novel_core import BookStats
        from .light_novel_epub import book_stats as epub_book_stats, extract_light_novel

        total_characters = 0
        total_segments = 0
        for path in files:
            try:
                epub = extract_light_novel(path)
                stats = epub_book_stats(epub)
                total_characters += max(0, int(stats.characters))
                total_segments += max(0, int(stats.segments))
            except Exception as exc:
                detail = str(exc)
                if len(detail) > 200:
                    detail = detail[:200] + "…"
                try:
                    self.signals.log.emit(
                        f"No se pudo analizar {Path(path).name} para estimar el modo "
                        f"novela ligera: {detail}",
                        "red",
                    )
                except Exception:
                    pass
        return BookStats(characters=total_characters, segments=total_segments)

    def open_light_novel(self):
        """Abre el diálogo del modo novela ligera y lanza el worker si se acepta."""
        if getattr(self, 'current_worker', None) is not None:
            QMessageBox.warning(
                self, "FacilEpub",
                "Ya hay una traducción en curso. Espera a que termine o cancélala.",
            )
            return
        files = list(self.file_paths)
        if not files:
            QMessageBox.warning(self, "Aviso", "No hay archivos en la lista")
            return
        non_epub = [Path(f).name for f in files if Path(f).suffix.lower() != '.epub']
        if non_epub:
            QMessageBox.warning(
                self,
                "Modo novela ligera",
                "Por ahora el modo novela ligera solo procesa archivos EPUB.\n"
                "Quita de la lista los que no sean EPUB o usa 'Traducir' para ellos.\n\n"
                + "\n".join(f"• {name}" for name in non_epub[:6]),
            )
            return

        from .light_novel_dialog import LightNovelDialog

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            book_stats = self._light_novel_book_stats(files)
            usable, credentials, base_urls = self._collect_usable_ai_providers()
        finally:
            QApplication.restoreOverrideCursor()

        dialog = LightNovelDialog(
            self,
            configured_providers=usable,
            book_stats=book_stats,
            saved_config=self.light_novel_config,
            preferred_provider=self.light_novel_preferred_provider,
            max_budget_usd=self.light_novel_budget_usd,
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        try:
            selection = dialog.selection()
        except Exception as exc:
            detail = str(exc)
            if len(detail) > 300:
                detail = detail[:300] + "…"
            QMessageBox.warning(
                self, "Modo novela ligera", f"Configuración no válida:\n{detail}"
            )
            return

        self.light_novel_config = selection.config.to_dict()
        self.light_novel_preferred_provider = selection.preferred_provider
        self.light_novel_budget_usd = (
            float('inf')
            if selection.max_budget_usd is None
            else float(selection.max_budget_usd)
        )
        self.save_preferences()

        custom_dirs = [w[1].text().strip() for w in self.custom_dirs_widgets]
        custom_enabled = [w[0].isChecked() for w in self.custom_dirs_widgets]
        source_langs = {p: self._light_novel_source_language(p) for p in files}
        options = {
            'model': 'Novela ligera',
            'output_same': self.out_same_chk.isChecked(),
            'output_custom_dirs': custom_dirs,
            'output_custom_enabled': custom_enabled,
            'source_languages': source_langs,
            'max_workers': self.threads_spin.value(),
            'google_rate_delay': (
                self.rate_delay_spin.value() / 1000.0
                if hasattr(self, 'rate_delay_spin')
                else get_google_rate_delay()
            ),
            'fallback_output_dirs': [
                str(Path(__file__).resolve().parents[1]),
                str(self.data_dir),
            ],
            'light_novel': {
                'config': selection.config,
                'provider_credentials': credentials,
                'provider_base_urls': base_urls,
                'max_budget_usd': selection.max_budget_usd,
                'checkpoint_dir': str(self.data_dir / 'checkpoints'),
            },
        }

        self._start_light_novel_worker(
            files,
            options,
            log_message=(
                f"Modo novela ligera: preset {selection.config.preset_id} "
                f"(estimado previo US${selection.estimate_usd:.6f})."
            ),
        )

    def _start_light_novel_worker(self, files, options, log_message=None):
        """Lanza el worker de novela ligera guardando el contexto de reintento."""
        self._closing = False
        self.progress.setVisible(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_controls_enabled(False)
        self.cancel_btn.setText("Cancelar")
        self.cancel_btn.setEnabled(True)
        self.retry_ln_btn.setEnabled(False)
        self.file_progress_status = {
            i: {'percent': 0, 'status': 'En espera'} for i in range(len(files))
        }
        self._last_light_novel_run = {
            "files": list(files),
            "options": copy.deepcopy(options),
            "failures": [],
            "checkpoint_path": None,
            "active": True,
        }
        if log_message:
            self.signals.log.emit(log_message, "blue")
        self.worker = TranslatorWorker(files, options, self.signals)
        self.current_worker = self.worker
        self.worker.start()

    @staticmethod
    def _light_novel_failures_from_result(result):
        """Extrae fallos y checkpoint de un BatchResult de novela ligera."""
        if not isinstance(result, BatchResult):
            return [], None
        failures = []
        checkpoint_path = None
        for file_result in result.files:
            entries = getattr(file_result, "failures", None) or []
            for entry in entries:
                if isinstance(entry, dict):
                    failures.append(entry)
            path = getattr(file_result, "checkpoint_path", None)
            if path:
                checkpoint_path = path
        return failures, checkpoint_path

    def _refresh_retry_button(self):
        context = getattr(self, "_last_light_novel_run", None)
        enabled = False
        if (
            isinstance(context, dict)
            and getattr(self, "current_worker", None) is None
        ):
            failures = context.get("failures") or []
            checkpoint_path = context.get("checkpoint_path")
            if (
                checkpoint_path
                and Path(checkpoint_path).is_file()
                and any(item.get("retryable") for item in failures)
            ):
                enabled = True
        try:
            self.retry_ln_btn.setEnabled(enabled)
        except Exception:
            pass

    def _on_light_novel_finished(self, result):
        """Guarda los fallos de la última ejecución y ofrece reintentar."""
        context = getattr(self, "_last_light_novel_run", None)
        if not isinstance(context, dict) or not context.get("active"):
            return
        context["active"] = False
        failures, checkpoint_path = self._light_novel_failures_from_result(result)
        context["failures"] = failures
        if checkpoint_path:
            context["checkpoint_path"] = checkpoint_path
        if not failures:
            self._last_light_novel_run = None
        self._refresh_retry_button()
        if (
            any(item.get("retryable") for item in failures)
            and context.get("checkpoint_path")
        ):
            self._show_light_novel_failure_dialog()

    def _show_light_novel_failure_dialog(self):
        """Muestra el diálogo de fallos de la última ejecución."""
        context = getattr(self, "_last_light_novel_run", None)
        if not isinstance(context, dict) or not context.get("failures"):
            return
        if getattr(self, "current_worker", None) is not None:
            QMessageBox.warning(
                self,
                "FacilEpub",
                "Ya hay una traducción en curso. Espera a que termine o cancélala.",
            )
            return
        dialog = LightNovelFailureDialog(self, context.get("failures") or [])
        dialog.exec_()
        action = getattr(dialog, "action", ACTION_CLOSE)
        if action in (
            ACTION_RETRY_SAME,
            ACTION_RETRY_GOOGLE,
            ACTION_RETRY_CONFIG,
        ):
            self._retry_light_novel(action)

    def _retry_light_novel(self, action):
        """Reintenta solo los segmentos sin traducir desde el checkpoint."""
        context = getattr(self, "_last_light_novel_run", None)
        if not isinstance(context, dict):
            return
        if getattr(self, "current_worker", None) is not None:
            QMessageBox.warning(
                self,
                "FacilEpub",
                "Ya hay una traducción en curso. Espera a que termine o cancélala.",
            )
            return
        failures = [
            item
            for item in (context.get("failures") or [])
            if isinstance(item, dict)
        ]
        retryable = [item for item in failures if item.get("retryable")]
        checkpoint_path = context.get("checkpoint_path")
        if not checkpoint_path or not Path(checkpoint_path).is_file():
            QMessageBox.warning(
                self,
                "Reintentar fallidos",
                "No se encontró el checkpoint de esta ejecución. No se puede "
                "reintentar solo lo fallido; repite la traducción completa si "
                "lo necesitas.",
            )
            self._refresh_retry_button()
            return
        files = list(context.get("files") or [])
        options = copy.deepcopy(context.get("options") or {})
        light = options.get("light_novel") if isinstance(options, dict) else None
        if not files or not isinstance(light, dict):
            return
        config = light.get("config")
        if action in (ACTION_RETRY_SAME, ACTION_RETRY_GOOGLE) and not retryable:
            QMessageBox.information(
                self,
                "Reintentar fallidos",
                "No hay segmentos de traducción reintentables en la última "
                "ejecución.",
            )
            return

        if action == ACTION_RETRY_CONFIG:
            from .light_novel_dialog import LightNovelDialog

            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                book_stats = self._light_novel_book_stats(files)
                usable, credentials, base_urls = self._collect_usable_ai_providers()
            finally:
                QApplication.restoreOverrideCursor()
            dialog = LightNovelDialog(
                self,
                configured_providers=usable,
                book_stats=book_stats,
                saved_config=config.to_dict() if config is not None else None,
                preferred_provider=self.light_novel_preferred_provider,
                max_budget_usd=self.light_novel_budget_usd,
            )
            if dialog.exec_() != QDialog.Accepted:
                return
            try:
                selection = dialog.selection()
            except Exception as exc:
                detail = str(exc)
                if len(detail) > 300:
                    detail = detail[:300] + "…"
                QMessageBox.warning(
                    self,
                    "Modo novela ligera",
                    f"Configuración no válida:\n{detail}",
                )
                return
            light["config"] = selection.config
            light["max_budget_usd"] = selection.max_budget_usd
            if credentials:
                merged_credentials = dict(
                    light.get("provider_credentials") or {}
                )
                merged_credentials.update(credentials)
                light["provider_credentials"] = merged_credentials
                merged_urls = dict(light.get("provider_base_urls") or {})
                merged_urls.update(base_urls)
                light["provider_base_urls"] = merged_urls
            self.light_novel_config = selection.config.to_dict()
            self.light_novel_preferred_provider = selection.preferred_provider
            self.light_novel_budget_usd = (
                float("inf")
                if selection.max_budget_usd is None
                else float(selection.max_budget_usd)
            )
            try:
                self.save_preferences()
            except Exception:
                pass
        else:
            usable, credentials, base_urls = self._collect_usable_ai_providers()
            if credentials:
                merged_credentials = dict(
                    light.get("provider_credentials") or {}
                )
                merged_credentials.update(credentials)
                light["provider_credentials"] = merged_credentials
                merged_urls = dict(light.get("provider_base_urls") or {})
                merged_urls.update(base_urls)
                light["provider_base_urls"] = merged_urls
            if action == ACTION_RETRY_GOOGLE:
                from .light_novel_core import FunctionSetting

                retry_functions = {
                    item.get("function") for item in retryable
                }
                new_config = config
                for function in ("voice", "narration"):
                    if function in retry_functions:
                        new_config = new_config.with_function(
                            function,
                            FunctionSetting(
                                method="google", model_id=None, fallback="none"
                            ),
                        )
                if new_config is config:
                    QMessageBox.warning(
                        self,
                        "Reintentar fallidos",
                        "Los fallos actuales no son de traducción de voz ni "
                        "narración; usa «Reintentar con otra configuración…».",
                    )
                    return
                light["config"] = new_config

        light["retry_failed_only"] = True
        light["resume_checkpoint_path"] = str(checkpoint_path)
        light.setdefault(
            "checkpoint_dir", str(self.data_dir / "checkpoints")
        )
        segment_count = sum(
            int(item.get("count") or len(item.get("segment_ids") or []))
            for item in retryable
        )
        if action == ACTION_RETRY_GOOGLE:
            detail = "con Google para los lotes fallidos"
        elif action == ACTION_RETRY_CONFIG:
            detail = "con la configuración elegida"
        else:
            detail = "con la misma configuración"
        self._start_light_novel_worker(
            files,
            options,
            log_message=(
                f"Reintento de fallidos {detail}: {segment_count} segmento(s) "
                "pendientes; no se repetirán las fases ya completadas."
            ),
        )

    def configure_model(self):
        """Configura URLs no secretas; las API keys van en Proveedores de IA."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle('Configurar traductores')
        dlg.setModal(True)
        v = QtWidgets.QVBoxLayout(dlg)

        tabs = QtWidgets.QTabWidget()

        # Google: el endpoint gratuito actual no usa API key.
        google_widget = QtWidgets.QWidget()
        g_layout = QtWidgets.QVBoxLayout(google_widget)
        g_note = QtWidgets.QLabel(
            'Google Translate gratuito no necesita API key.\n'
            'Las API keys de DeepSeek, Gemini y Alibaba se configuran en '
            '"Proveedores de IA".'
        )
        g_note.setWordWrap(True)
        g_layout.addWidget(g_note)
        tabs.addTab(google_widget, 'Google')

        # LibreTranslate (solo URL no secreta)
        libre_widget = QtWidgets.QWidget()
        l_layout = QtWidgets.QFormLayout(libre_widget)
        l_url = QtWidgets.QLineEdit()
        l_url.setPlaceholderText('URL base (ej. https://libretranslate.com)')
        l_url.setText(self.model_configs.get('LibreTranslate', {}).get('url', ''))
        l_layout.addRow('Base URL:', l_url)
        tabs.addTab(libre_widget, 'LibreTranslate')

        # Argos (local models info)
        argos_widget = QtWidgets.QWidget()
        a_layout = QtWidgets.QVBoxLayout(argos_widget)
        a_note = QtWidgets.QLabel('Argos usa modelos locales; normalmente no necesita URL.\nPuedes instalar modelos con argostranslate.')
        a_note.setWordWrap(True)
        a_layout.addWidget(a_note)
        tabs.addTab(argos_widget, 'Argos')

        v.addWidget(tabs)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        v.addWidget(btns)

        def on_save():
            cfg = dict(getattr(self, 'model_configs', {}) or {})
            google_cfg = cfg.get('Google') if isinstance(cfg.get('Google'), dict) else {}
            google_cfg = dict(google_cfg)
            google_cfg.pop('api_key', None)
            cfg['Google'] = google_cfg
            cfg['LibreTranslate'] = {'url': l_url.text().strip()}
            cfg['Argos'] = cfg.get('Argos', {})
            self.model_configs = cfg
            self.save_preferences()
            dlg.accept()

        btns.accepted.connect(on_save)
        btns.rejected.connect(dlg.reject)

        dlg.exec_()
    # preferences persistence
    def load_preferences(self):
        import json
        data = {}
        read_path = self.config_path
        if not read_path.exists():
            # Si el perfil no permite escritura y usamos una carpeta alternativa,
            # seguimos leyendo la configuración antigua para no perder ajustes.
            legacy_path = Path.home() / CONFIG_FILENAME
            if legacy_path != read_path and legacy_path.exists():
                read_path = legacy_path
        if not read_path.exists():
            self.model_configs = {}
            self.ai_provider_settings = {}
            return
        try:
            loaded = json.loads(read_path.read_text(encoding='utf-8'))
            if isinstance(loaded, dict):
                data = loaded
            else:
                self._report_config_error(
                    "El archivo de configuración no tiene el formato esperado; "
                    "se usarán valores por defecto."
                )
        except Exception as e:
            self._report_config_error(
                f"No se pudo leer el archivo de configuración ({type(e).__name__}); "
                "se usarán valores por defecto."
            )

        self.model_configs = (
            data.get('model_configs', {}) if isinstance(data.get('model_configs'), dict) else {}
        )
        self.ai_provider_settings = self._sanitize_ai_provider_settings(
            data.get('ai_provider_settings', {})
        )
        saved_ln_config = data.get('light_novel_config')
        self.light_novel_config = saved_ln_config if isinstance(saved_ln_config, dict) else None
        saved_pref = data.get('light_novel_preferred_provider')
        if isinstance(saved_pref, str) and saved_pref.strip().lower() in (
            "deepseek", "gemini", "alibaba",
        ):
            self.light_novel_preferred_provider = saved_pref.strip().lower()
        else:
            self.light_novel_preferred_provider = None
        saved_budget = data.get('light_novel_budget_usd')
        if saved_budget == 'unlimited':
            # Infinity no es JSON estándar; se guarda con una marca explícita.
            self.light_novel_budget_usd = float('inf')
        elif (
            isinstance(saved_budget, (int, float))
            and not isinstance(saved_budget, bool)
            and saved_budget >= 0
        ):
            self.light_novel_budget_usd = float(saved_budget)
        else:
            self.light_novel_budget_usd = None

        # La migración de secretos va primero y aislada de la carga de widgets:
        # un valor de preferencia inválido no debe dejar claves en texto plano.
        migrated = False
        try:
            migrated = self._migrate_legacy_api_keys()
        except Exception as e:
            self._report_config_error(
                f"Error al migrar API keys antiguas ({type(e).__name__}); "
                "revisa la configuración y vuelve a intentarlo."
            )
        if migrated:
            try:
                cleaned = dict(data)
                cleaned['model_configs'] = self._sanitize_model_configs(self.model_configs)
                cleaned['ai_provider_settings'] = self._sanitize_ai_provider_settings(
                    self.ai_provider_settings
                )
                self._write_config_data(cleaned)
            except Exception as e:
                self._report_config_error(
                    "No se pudo limpiar el archivo de configuración tras migrar las claves "
                    f"({type(e).__name__}); las claves antiguas podrían seguir en el JSON. "
                    "Revisa permisos y vuelve a abrir la aplicación."
                )

        # Preferencias de widgets. Un fallo aquí no revierte la migración ya hecha.
        try:
            self.chk_remove_blank.setChecked(data.get('remove_blank', False))
            model = data.get('model', None)
            if model and hasattr(self, 'model_combo'):
                idx = self.model_combo.findText(model)
                if idx >= 0:
                    self.model_combo.setCurrentIndex(idx)
            self.out_same_chk.setChecked(data.get('output_same', True))
            self.threads_spin.setValue(data.get('max_workers', 2))
            rate_delay = data.get('google_rate_delay', GOOGLE_RATE_LIMIT_DELAY)
            if hasattr(self, 'rate_delay_spin'):
                self.rate_delay_spin.setValue(int(round(rate_delay * 1000)))
                set_google_rate_delay(rate_delay)
            custom_dirs = data.get('output_custom_dirs', [])
            custom_enabled = data.get('output_custom_enabled', [])
            if not isinstance(custom_dirs, list):
                custom_dirs = []
            if not isinstance(custom_enabled, list):
                custom_enabled = []
            while len(custom_dirs) < 3:
                custom_dirs.append('')
            while len(custom_enabled) < 3:
                custom_enabled.append(False)
            for (chk, edit, _), d, en in zip(self.custom_dirs_widgets, custom_dirs, custom_enabled):
                try:
                    chk.setChecked(bool(en))
                    edit.setText(d or '')
                except Exception:
                    pass
        except Exception as e:
            self._report_config_error(
                f"Algunas preferencias no se pudieron cargar ({type(e).__name__}); "
                "se usarán los valores por defecto en esas opciones."
            )

    def save_preferences(self) -> bool:
        """Persiste preferencias y URLs no secretas; devuelve False si falla."""
        import json
        try:
            existing = {}
            if self.config_path.exists():
                try:
                    loaded = json.loads(self.config_path.read_text(encoding='utf-8'))
                    if isinstance(loaded, dict):
                        existing = loaded
                except Exception:
                    existing = {}

            for obsolete in ('remove_dup', 'global_dedupe'):
                existing.pop(obsolete, None)

            self.model_configs = self._sanitize_model_configs(
                getattr(self, 'model_configs', {}) or {}
            )
            self.ai_provider_settings = self._sanitize_ai_provider_settings(
                getattr(self, 'ai_provider_settings', {}) or {}
            )

            data = {
                'remove_blank': self.chk_remove_blank.isChecked(),
                'model_configs': self.model_configs,
                'ai_provider_settings': self.ai_provider_settings,
                'light_novel_config': (
                    self.light_novel_config
                    if isinstance(getattr(self, 'light_novel_config', None), dict)
                    else None
                ),
                'light_novel_preferred_provider': getattr(
                    self, 'light_novel_preferred_provider', None
                ),
                'light_novel_budget_usd': (
                    'unlimited'
                    if getattr(self, 'light_novel_budget_usd', None) == float('inf')
                    else getattr(self, 'light_novel_budget_usd', None)
                ),
                'output_same': bool(getattr(self, 'out_same_chk', QCheckBox()).isChecked()),
                'max_workers': self.threads_spin.value(),
                'output_custom_dirs': [
                    w[1].text().strip() for w in getattr(self, 'custom_dirs_widgets', [])
                ],
                'output_custom_enabled': [
                    bool(w[0].isChecked()) for w in getattr(self, 'custom_dirs_widgets', [])
                ],
            }
            if hasattr(self, 'model_combo'):
                data['model'] = self.model_combo.currentText()
            if hasattr(self, 'rate_delay_spin'):
                data['google_rate_delay'] = self.rate_delay_spin.value() / 1000.0

            existing.update(data)
            self._write_config_data(existing)
            return True
        except Exception as e:
            self._report_config_error(
                f"No se pudo guardar la configuración ({type(e).__name__}); "
                "comprueba el archivo y sus permisos."
            )
            return False


def main():
    app = QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()

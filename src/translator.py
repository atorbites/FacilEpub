import importlib
from typing import List, Callable, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import threading
import time
import random
import datetime
import json
import hashlib
import requests
from pathlib import Path
from collections import OrderedDict, deque

try:
    from .results import TranslationStats
except ImportError:  # ejecución directa: python src/translator.py
    from results import TranslationStats

# ============================================================
# CONFIGURACIÓN DE LÍMITES DE GOOGLE TRANSLATE (NO OFICIAL)
# ============================================================
# Google Translate sin API key tiene límites no documentados pero
# estrictos (aprox. 5 req/s y ~200k req/día por IP). Además, el
# endpoint HTML antiguo (https://translate.google.com/m) que usaba
# deep_translator quedó bloqueado: responde 429 y redirige a
# google.com/sorry (captcha) incluso desde una IP sin uso previo.
# Por eso hablamos directamente con el endpoint JSON público.
# ============================================================

GOOGLE_USAGE_FILE = Path.home() / '.facilepub_google_usage.json'
GOOGLE_CACHE_FILE = Path.home() / '.facilepub_translation_cache.json'
GOOGLE_DAILY_LIMIT = 200000  # caracteres estimados por día (límite blando)
GOOGLE_RATE_LIMIT_DELAY = 0.6  # segundos mínimos entre requests Google (ajustable)
GOOGLE_MAX_CHUNK_CHARS = 4500  # máximo caracteres por request (conservador)
GOOGLE_MAX_WORKERS = 2  # máximo hilos paralelos para Google (reduce rate-limiting)
GOOGLE_BATCH_SEPARATOR = "\n<<<|||>>>\n"  # separador entre párrafos en un lote
GOOGLE_BATCH_MAX_ITEMS = 150  # párrafos por chunk lógico de Google
GOOGLE_BREAKER_FAILURE_THRESHOLD = 5  # fallos reintentables seguidos antes de abortar
GOOGLE_BREAKER_BLOCK_SECONDS = 300.0  # tiempo que se recuerda un bloqueo de Google
CACHE_MAX_ENTRIES = 50000
CACHE_TRIM_TO = 40000
CACHE_SAVE_INTERVAL_SECONDS = 30.0
USAGE_SAVE_INTERVAL_SECONDS = 5.0

# Endpoints JSON públicos. El primero es el principal; el segundo se
# usa como respaldo automático si el primero responde 429 o 5xx.
GOOGLE_API_URL = "https://translate.googleapis.com/translate_a/single"
GOOGLE_FALLBACK_API_URL = "https://clients5.google.com/translate_a/t"
GOOGLE_API_TIMEOUT = 30
GOOGLE_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_THREAD_LOCAL = threading.local()
_USAGE_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_google_usage = None
_translation_cache: "OrderedDict[str, str]" = OrderedDict()
_cache_loaded = False
_cache_dirty = False
_cache_last_save = 0.0
_usage_dirty = False
_usage_last_save = 0.0
_GOOGLE_BREAKER_LOCK = threading.Lock()
_GOOGLE_BLOCKED_UNTIL = 0.0


def _atomic_write_json(path: Path, data, indent=None) -> None:
    """Escribe un JSON de forma atómica (temporal en el mismo directorio + replace)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8"
        )
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def reset_google_breaker_state() -> None:
    """Limpia el estado global del cortacircuitos de Google (útil en pruebas)."""
    global _GOOGLE_BLOCKED_UNTIL
    with _GOOGLE_BREAKER_LOCK:
        _GOOGLE_BLOCKED_UNTIL = 0.0


class GoogleCircuitOpenError(RuntimeError):
    """Se lanza cuando el cortacircuitos de Google decide abortar la traducción."""


class TranslationCancelledError(Exception):
    """Excepción interna para cortar peticiones cuando el usuario cancela."""


class GoogleCircuitBreaker:
    """Cortacircuitos y cooldown compartido entre los hilos de una traducción.

    Cuenta fallos reintentables consecutivos (429/5xx/red). Un éxito reinicia el
    contador. Al alcanzar el umbral se abre el circuito, se comparte un mensaje
    claro y se recuerda el bloqueo a nivel de módulo durante unos minutos para
    que la siguiente traducción no vuelva a insistir contra Google.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._failures = 0
        self._cooldown_until = 0.0
        self._open = False
        self._reason = None
        now = time.monotonic()
        with _GOOGLE_BREAKER_LOCK:
            remaining = _GOOGLE_BLOCKED_UNTIL - now
        if remaining > 0:
            self._open = True
            self._reason = (
                "Google está temporalmente bloqueado tras varios errores 429/5xx; "
                f"espera ~{int(remaining) + 1}s o usa Ollama/LibreTranslate."
            )

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures

    def check(self) -> None:
        if self._open:
            raise GoogleCircuitOpenError(self._reason or "Cortacircuitos de Google abierto.")

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0

    def record_failure(self, retry_delay: float = 0.0) -> None:
        global _GOOGLE_BLOCKED_UNTIL
        with self._lock:
            self._failures += 1
            if retry_delay > 0:
                self._cooldown_until = max(
                    self._cooldown_until, time.monotonic() + retry_delay
                )
            if self._failures >= GOOGLE_BREAKER_FAILURE_THRESHOLD:
                self._open = True
                self._reason = (
                    "Google bloqueó o limitó las peticiones (errores 429/5xx repetidos). "
                    "Se detuvo la traducción para no empeorar el bloqueo; "
                    "espera unos minutos o usa Ollama/LibreTranslate."
                )
                with _GOOGLE_BREAKER_LOCK:
                    _GOOGLE_BLOCKED_UNTIL = max(
                        _GOOGLE_BLOCKED_UNTIL,
                        time.monotonic() + GOOGLE_BREAKER_BLOCK_SECONDS,
                    )

    def wait_for_cooldown(self, stop_event=None) -> None:
        """Espera al cooldown compartido; sale antes si se cancela."""
        while True:
            with self._lock:
                remaining = self._cooldown_until - time.monotonic()
            if remaining <= 0:
                return
            wait_for = min(remaining, 0.5)
            if stop_event is not None:
                if stop_event.wait(wait_for):
                    return
            else:
                time.sleep(wait_for)


def _load_google_usage():
    global _google_usage
    if _google_usage is not None:
        current = _google_usage
    else:
        current = {'date': datetime.date.today().isoformat(), 'count': 0, 'chars': 0}
        try:
            if GOOGLE_USAGE_FILE.exists():
                data = json.loads(GOOGLE_USAGE_FILE.read_text(encoding='utf-8'))
                if data.get('date') == current['date'] and isinstance(data.get('count'), int):
                    current = data
        except Exception:
            current = {'date': datetime.date.today().isoformat(), 'count': 0, 'chars': 0}
        _google_usage = current
    today = datetime.date.today().isoformat()
    if current.get('date') != today:
        current = {'date': today, 'count': 0, 'chars': 0}
        _google_usage = current
    return current


def _save_google_usage():
    try:
        if _google_usage is None:
            return
        _atomic_write_json(GOOGLE_USAGE_FILE, _google_usage, indent=2)
    except Exception:
        pass


def flush_google_usage():
    """Persiste el contador de uso si hay cambios pendientes."""
    global _usage_dirty, _usage_last_save
    with _USAGE_LOCK:
        if not _usage_dirty:
            return
        _save_google_usage()
        _usage_dirty = False
        _usage_last_save = time.monotonic()


def get_google_request_usage():
    usage = _load_google_usage()
    return usage.get('count', 0), GOOGLE_DAILY_LIMIT, usage.get('date', datetime.date.today().isoformat())


def increment_google_request_count(amount: int = 1, chars: int = 0):
    """Incrementa el contador de requests y caracteres de Google en memoria.

    El volcado a disco se hace como mucho cada USAGE_SAVE_INTERVAL_SECONDS;
    flush_google_usage() fuerza el guardado al terminar una traducción.
    """
    global _usage_dirty, _usage_last_save
    with _USAGE_LOCK:
        usage = _load_google_usage()
        today = datetime.date.today().isoformat()
        if usage.get('date') != today:
            usage['date'] = today
            usage['count'] = 0
            usage['chars'] = 0
        usage['count'] = max(0, usage.get('count', 0) + amount)
        usage['chars'] = usage.get('chars', 0) + chars
        _usage_dirty = True
        now = time.monotonic()
        if now - _usage_last_save >= USAGE_SAVE_INTERVAL_SECONDS:
            _save_google_usage()
            _usage_dirty = False
            _usage_last_save = now
        return usage['count']


# ============================================================
# RATE LIMITER: Controla la velocidad de requests a Google
# ============================================================

class RateLimiter:
    """Limita la tasa de requests con un mínimo delay entre ellas."""
    
    def __init__(self, min_delay: float = GOOGLE_RATE_LIMIT_DELAY):
        self._min_delay = min_delay
        self._last_request_time = 0.0
        self._lock = threading.Lock()
    
    def wait(self):
        """Espera si es necesario para mantener el rate limit."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self._min_delay:
                sleep_time = self._min_delay - elapsed
                time.sleep(sleep_time)
            self._last_request_time = time.monotonic()
    
    def set_delay(self, delay: float):
        """Cambia el delay mínimo entre requests."""
        with self._lock:
            self._min_delay = max(0.1, delay)

    @property
    def min_delay(self) -> float:
        """Delay mínimo configurado actualmente (segundos)."""
        return self._min_delay


# Instancia global del rate limiter para Google
_google_rate_limiter = RateLimiter(GOOGLE_RATE_LIMIT_DELAY)
_google_block_warned = False


def _warn_google_block(exc: Exception, logger) -> None:
    """Avisa una sola vez por ejecución si Google bloquea la IP (HTTP 429)."""
    global _google_block_warned
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    if status != 429 or _google_block_warned:
        return
    _google_block_warned = True
    logger("Google está limitando/bloqueando esta IP (HTTP 429). "
           "Espera unos minutos, baja el delay o los hilos, o cambia a Ollama/LibreTranslate. "
           "Los bloques que fallen conservarán el texto original.")


# ============================================================
# CLIENTE GOOGLE (endpoint JSON público)
# ============================================================

def _google_session() -> requests.Session:
    """Sesión HTTP reutilizable por hilo (mantiene conexiones keep-alive)."""
    session = getattr(_THREAD_LOCAL, 'google_session', None)
    if session is None:
        session = requests.Session()
        session.headers.update({
            'User-Agent': GOOGLE_USER_AGENT,
            'Accept': '*/*',
            'Accept-Language': 'es-419,es;q=0.9,en;q=0.8',
        })
        _THREAD_LOCAL.google_session = session
    return session


def _extract_translation_gtx(payload) -> str:
    """Extrae el texto de una respuesta de translate_a/single."""
    if not isinstance(payload, list) or not payload:
        return ""
    parts = []
    for segment in payload[0] or []:
        if isinstance(segment, list) and segment and isinstance(segment[0], str):
            parts.append(segment[0])
    return "".join(parts)


def _extract_translation_clients5(payload) -> str:
    """Extrae el texto de una respuesta de clients5/translate_a/t."""
    if isinstance(payload, list) and payload and isinstance(payload[0], list) and payload[0]:
        value = payload[0][0]
        return value if isinstance(value, str) else ""
    return ""


def _google_request(text: str, source_lang: str, target_lang: str) -> str:
    """Traduce un texto probando primero el endpoint principal y luego el de respaldo.

    Lanza requests.HTTPError (con .response) si ambos fallan, para que el
    bucle de reintentos existente decida si conviene esperar.
    """
    session = _google_session()
    last_error = None
    endpoints = (
        (
            GOOGLE_API_URL,
            {'client': 'gtx', 'sl': source_lang, 'tl': target_lang, 'dt': 't'},
            _extract_translation_gtx,
        ),
        (
            GOOGLE_FALLBACK_API_URL,
            {'client': 'dict-chrome-ex', 'sl': source_lang, 'tl': target_lang},
            _extract_translation_clients5,
        ),
    )
    for url, params, extractor in endpoints:
        try:
            response = session.post(url, params=params, data={'q': text},
                                    timeout=GOOGLE_API_TIMEOUT)
        except requests.RequestException as exc:
            last_error = exc
            continue

        if response.status_code in (403, 404, 405, 429) or 500 <= response.status_code < 600:
            # Este endpoint nos está limitando/bloqueando o cambió: probar el siguiente.
            last_error = requests.HTTPError(
                f"{url} respondió HTTP {response.status_code}", response=response
            )
            continue
        if response.status_code != 200:
            raise requests.HTTPError(
                f"{url} respondió HTTP {response.status_code}", response=response
            )

        try:
            payload = response.json()
        except ValueError:
            last_error = requests.HTTPError(
                f"Respuesta no JSON de {url}: {response.text[:120]}", response=response
            )
            continue

        translated = extractor(payload).strip()
        if translated:
            return translated
        last_error = requests.HTTPError(
            f"Google devolvió una traducción vacía ({url})", response=response
        )

    if last_error is not None:
        raise last_error
    raise requests.RequestException("Google no devolvió ninguna respuesta")


_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?…])\s+')


def _split_long_text(text: str, limit: int) -> List[str]:
    """Divide un texto demasiado largo en trozos <= limit respetando frases."""
    if len(text) <= limit:
        return [text]
    pieces = []
    current = ""
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        while len(sentence) > limit:
            cut = sentence.rfind(' ', 0, limit)
            if cut <= 0:
                cut = limit
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current.strip())
    return [piece for piece in pieces if piece]


def google_translate_text(text: str, source_lang: str = 'auto', target_lang: str = 'es') -> str:
    """Traduce texto con el endpoint JSON público de Google.

    Sustituye a deep_translator.GoogleTranslator: su endpoint
    https://translate.google.com/m empezó a responder 429 + captcha
    (redirección a google.com/sorry) aunque la IP no hubiera usado Google.
    """
    if not text or not text.strip():
        return text

    parts = _split_long_text(text, GOOGLE_MAX_CHUNK_CHARS)
    if len(parts) == 1:
        return _google_request(parts[0], source_lang, target_lang)

    translated_parts = []
    for part in parts:
        try:
            translated_parts.append(_google_request(part, source_lang, target_lang))
        except Exception:
            # Si falla un trozo no perdemos el resto de la traducción.
            translated_parts.append(part)
    return ' '.join(translated_parts)


def google_pack_batches(texts: List[str], max_chars: int = GOOGLE_MAX_CHUNK_CHARS) -> List[List[int]]:
    """Agrupa índices de textos en lotes cuyo join con el separador <= max_chars."""
    batches: List[List[int]] = []
    current: List[int] = []
    current_len = 0
    sep_len = len(GOOGLE_BATCH_SEPARATOR)
    for idx, text in enumerate(texts):
        extra = len(text) + (sep_len if current else 0)
        if current and current_len + extra > max_chars:
            batches.append(current)
            current = [idx]
            current_len = len(text)
        else:
            current.append(idx)
            current_len += extra
    if current:
        batches.append(current)
    return batches


def google_split_batch(translated: str, expected: int) -> Optional[List[str]]:
    """Separa la respuesta de un lote por el separador; None si no coincide."""
    if expected <= 0:
        return []
    if expected == 1:
        text = (translated or "").strip()
        return [text] if text else None
    parts = re.split(r"\s*<<<\s*\|\|\|\s*>>>\s*", translated or "")
    parts = [part.strip() for part in parts]
    if len(parts) != expected or any(not part for part in parts):
        return None
    return parts


def set_google_rate_delay(delay_seconds: float):
    """Permite ajustar el delay entre requests de Google desde la GUI."""
    global GOOGLE_RATE_LIMIT_DELAY
    GOOGLE_RATE_LIMIT_DELAY = max(0.1, delay_seconds)
    _google_rate_limiter.set_delay(GOOGLE_RATE_LIMIT_DELAY)


def get_google_rate_delay() -> float:
    """Devuelve el delay mínimo configurado actualmente para Google (segundos)."""
    return GOOGLE_RATE_LIMIT_DELAY


# ============================================================
# CACHÉ DE TRADUCCIONES: Evita re-traducir textos ya procesados
# ============================================================

def _cache_key(text: str, source_lang: str, target_lang: str) -> str:
    """Genera una clave de caché basada en hash del texto + idiomas."""
    raw = f"{text.strip()}|{source_lang}|{target_lang}"
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def _load_cache():
    """Carga el caché de traducciones desde disco (lazy)."""
    global _translation_cache, _cache_loaded
    if _cache_loaded:
        return
    with _CACHE_LOCK:
        if _cache_loaded:
            return
        try:
            if GOOGLE_CACHE_FILE.exists():
                raw = json.loads(GOOGLE_CACHE_FILE.read_text(encoding='utf-8'))
                if isinstance(raw, dict):
                    _translation_cache = OrderedDict(raw)
                else:
                    _translation_cache = OrderedDict()
            else:
                _translation_cache = OrderedDict()
        except Exception:
            _translation_cache = OrderedDict()
        _cache_loaded = True


def _save_cache():
    """Guarda el caché a disco (LRU: máximo CACHE_MAX_ENTRIES entradas)."""
    global _cache_dirty, _cache_last_save
    try:
        with _CACHE_LOCK:
            if len(_translation_cache) > CACHE_MAX_ENTRIES:
                excess = len(_translation_cache) - CACHE_TRIM_TO
                for _ in range(excess):
                    _translation_cache.popitem(last=False)
            _atomic_write_json(GOOGLE_CACHE_FILE, _translation_cache)
            _cache_dirty = False
            _cache_last_save = time.monotonic()
    except Exception:
        pass


def cache_lookup(text: str, source_lang: str = "auto", target_lang: str = "es") -> Optional[str]:
    """Busca una traducción en caché (y la marca como reciente para el LRU)."""
    _load_cache()
    key = _cache_key(text, source_lang, target_lang)
    with _CACHE_LOCK:
        value = _translation_cache.get(key)
        if value is not None:
            _translation_cache.move_to_end(key)
        return value


def cache_store(text: str, translation: str, source_lang: str = "auto", target_lang: str = "es"):
    """Almacena una traducción en caché y la marca como reciente."""
    global _cache_dirty, _cache_last_save
    _load_cache()
    key = _cache_key(text, source_lang, target_lang)
    should_save = False
    with _CACHE_LOCK:
        _translation_cache[key] = translation
        _translation_cache.move_to_end(key)
        _cache_dirty = True
        now = time.monotonic()
        if now - _cache_last_save >= CACHE_SAVE_INTERVAL_SECONDS:
            _cache_last_save = now
            should_save = True
    if should_save:
        _save_cache()


def flush_cache():
    """Guarda el caché a disco explícitamente si hay cambios pendientes."""
    with _CACHE_LOCK:
        dirty = _cache_dirty
    if dirty:
        _save_cache()

try:
    from .ollama_translator import (
        check_ollama_available,
        translate_with_ollama,
        OLLAMA_API_URL
    )
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

def translate_text_to_spanish(
    texts: List[str],
    logger: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    status_callback: Optional[Callable[[dict], None]] = None,
    stop_event: Optional[threading.Event] = None,
    model: str = "Google",
    source_language: str = "English",
    ollama_url: str = None,
    ollama_model: str = "qwen2.5:7b", # New parameter for specific Ollama model
    max_workers: Optional[int] = None,
    stats: Optional[TranslationStats] = None,
) -> List[str]:
    """
    Translates a list of texts to Spanish using the specified model.

    Args:
        texts: A list of strings to be translated.
        logger: An optional callable to log progress messages.
        progress_callback: Optional callback for progress (current, total)
        stop_event: Optional threading.Event to cancel translation
        model: Translation model to use ("Google", "Ollama", "LibreTranslate", "Argos")
        source_language: Source language name (e.g., "English", "Japanese")
        ollama_url: Optional custom Ollama API URL
        ollama_model: Specific Ollama model to use (e.g., "qwen2.5:7b")
        stats: Optional TranslationStats; se rellena con total, fallidos,
            cancelación y error para que el llamador decida si guardar la salida.

    Returns:
        A list of translated strings in the same order as the input. Los textos
        que no se puedan traducir se devuelven en su idioma original y se
        contabilizan en ``stats.failed``.
    """
    if stats is None:
        stats = TranslationStats()
    stats.total = len(texts)
    stats.failed = 0
    stats.cancelled = False
    stats.error = None

    if not texts:
        return []

    if logger is None:
        # If no logger is provided, use a dummy lambda
        logger = lambda message: print(message)

    # Use a dictionary to maintain the original order
    text_map = {i: text for i, text in enumerate(texts)}
    translated_map = {}
    
    current_model_to_use = model # Usar una variable para el modelo actual
    api_url = ollama_url or OLLAMA_API_URL

    # Handle Ollama model
    if current_model_to_use == "Ollama":
        if not OLLAMA_AVAILABLE:
            logger("Ollama module not available, falling back to Google Translate")
            current_model_to_use = "Google"
        else:
            if not check_ollama_available(api_url):
                logger(f"Ollama not running at {api_url}, falling back to Google Translate")
                logger("Tip: Start Ollama with: ollama serve")
                current_model_to_use = "Google"

    try:
        if current_model_to_use == "Google":
            # No usamos deep_translator.GoogleTranslator: su endpoint (/m) está
            # bloqueado con 429/captcha. Ver google_translate_text().
            translator = None
        elif current_model_to_use == "LibreTranslate":
            from deep_translator import LibreTranslator
            translator = LibreTranslator(source='auto', target='es')
        elif current_model_to_use == "Argos":
            try:
                argos = importlib.import_module("argostranslate.translate")
                # Ensure language packages are installed: en->es
                def argos_translate(text):
                    return argos.translate(text, source_language.split(' ')[0].lower(), "es")
                # No thread pool for Argos (local, fast)
                result = []
                total_count = len(texts)
                for i, text in enumerate(texts):
                    if stop_event and stop_event.is_set():
                        stats.cancelled = True
                        logger("Translation cancelled by user.")
                        break
                    try:
                        result.append(argos_translate(text))
                    except Exception as e:
                        logger(f"Argos error at {i}: {e}")
                        result.append(text)
                        stats.record_failure()
                    if progress_callback:
                        try:
                            progress_callback(i+1, total_count)
                        except Exception:
                            pass
                return result
            except Exception as e:
                logger(f"ArgosTranslate not available or language pack missing: {e}. Falling back to Google.")
                translator = None
        elif current_model_to_use == "Ollama":
            translator = None # Ollama no requiere un objeto traductor persistente
        else:
            logger(f"Modelo desconocido: {current_model_to_use}, usando Google por defecto.")
            translator = None

        # ============================================================
        # FUNCIONES AUXILIARES DE REINTENTO Y DETECCIÓN DE ERRORES
        # ============================================================
        
        def _should_retry_exception(exc: Exception) -> float:
            """Determina si se debe reintentar y devuelve el delay sugerido (0 = no reintentar).
            Respeta la cabecera Retry-After cuando Google devuelve 429."""
            try:
                resp = getattr(exc, 'response', None)
                if resp is not None and hasattr(resp, 'status_code'):
                    status = int(getattr(resp, 'status_code', 0))
                    # El bloqueo de Google redirige a google.com/sorry (captcha).
                    if 'sorry/index' in (getattr(resp, 'url', '') or ''):
                        return 30.0
                    if status == 429:
                        # Respetar Retry-After si existe, pero acotado: un valor
                        # enorme dejaría la app colgada sin traducir nada.
                        retry_after = resp.headers.get('Retry-After', '30')
                        try:
                            seconds = float(retry_after)
                        except (TypeError, ValueError):
                            seconds = 30.0
                        return max(1.0, min(seconds, 60.0))
                    if 500 <= status < 600:
                        return 2.0  # backoff estándar para 5xx
                msg = str(exc).lower()
                if any(kw in msg for kw in ['429', 'too many requests', 'rate limit', 'quota']):
                    return 30.0  # rate limiting detectado en mensaje
                if any(kw in msg for kw in ['500', '503', 'internal server error', 'server error', 'timeout', 'timed out', 'connection']):
                    return 2.0
            except Exception:
                pass
            return 0.0  # no retry

        breaker = GoogleCircuitBreaker()

        def _google_request_with_retries(text: str) -> str:
            """Una petición a Google con rate limiter, reintentos y cortacircuitos."""
            attempts = 0
            max_attempts = 4
            while True:
                attempts += 1
                breaker.check()
                breaker.wait_for_cooldown(stop_event)
                if stop_event and stop_event.is_set():
                    raise TranslationCancelledError()
                breaker.check()
                _google_rate_limiter.wait()
                if stop_event and stop_event.is_set():
                    raise TranslationCancelledError()
                breaker.check()
                try:
                    request_start = time.monotonic()
                    translated = google_translate_text(text, source_lang='auto', target_lang='es')
                    elapsed = time.monotonic() - request_start
                    if logger and attempts > 1:
                        logger(f"Google request OK (attempt {attempts}, {elapsed:.2f}s)")
                    breaker.record_success()
                    return translated
                except Exception as e:
                    retry_delay = _should_retry_exception(e)
                    if retry_delay > 0:
                        breaker.record_failure(retry_delay)
                        breaker.check()  # lanza GoogleCircuitOpenError si se abrió
                    if retry_delay <= 0 or attempts >= max_attempts:
                        _warn_google_block(e, logger)
                        raise
                    logger(
                        f"Google rate-limit/error (attempt {attempts}/{max_attempts}). "
                        f"Reintentando tras el cooldown compartido ({retry_delay:.1f}s)..."
                    )

        def _do_translate_single_google(text: str) -> str:
            """Traduce un solo texto con Google, usando caché, rate limiter y cortacircuitos."""
            cached = cache_lookup(text, "auto", "es")
            if cached is not None:
                return cached
            translated = _google_request_with_retries(text)
            cache_store(text, translated)
            increment_google_request_count(1, len(text))
            return translated

        def _do_translate_single(text: str) -> str:
            """Traduce un solo texto con el modelo actual."""
            if current_model_to_use == 'Ollama':
                return translate_with_ollama(
                    text, source_lang=source_language, target_lang="Spanish",
                    url=api_url, model_name=ollama_model, logger=logger
                )
            elif current_model_to_use == 'Google':
                return _do_translate_single_google(text)
            elif current_model_to_use == 'LibreTranslate':
                return translator.translate(text)
            else:
                # Modelo desconocido: intentar con el cliente Google JSON.
                return google_translate_text(text, source_lang='auto', target_lang='es')

        # ============================================================
        # PROCESAMIENTO POR LOTES CON CHUNKING MEJORADO
        # ============================================================
        
        if current_model_to_use in ["Google", "LibreTranslate", "Ollama"] and len(texts) > 1:
            # Configurar chunking según modelo
            if current_model_to_use == "Ollama":
                max_chars = 12000
                max_items = 50
                max_threads = 1
                use_rate_limit = False
            elif current_model_to_use == "Google":
                max_chars = GOOGLE_MAX_CHUNK_CHARS
                max_items = GOOGLE_BATCH_MAX_ITEMS
                max_threads = GOOGLE_MAX_WORKERS
                use_rate_limit = True
            else:  # LibreTranslate
                max_chars = 4000
                max_items = 25
                max_threads = 2
                use_rate_limit = False

            # Crear chunks
            chunks_with_indices = []
            current_chunk = []
            current_chars = 0
            start_idx = 0

            chunk_sep_len = len(GOOGLE_BATCH_SEPARATOR) if current_model_to_use == "Google" else 0
            for i, text in enumerate(texts):
                text_len = len(text) + (chunk_sep_len if current_chunk else 0)
                if current_chunk and (current_chars + text_len > max_chars or len(current_chunk) >= max_items):
                    chunks_with_indices.append((start_idx, current_chunk))
                    start_idx = i
                    current_chunk = []
                    current_chars = 0
                    text_len = len(text)
                current_chunk.append(text)
                current_chars += text_len
            
            if current_chunk:
                chunks_with_indices.append((start_idx, current_chunk))

            translated_all = [None] * len(texts)
            
            # Limitar workers: Google usa max 2 para no disparar rate-limiting
            cpu_count = os.cpu_count() or 4
            default_workers = min(len(chunks_with_indices), max_threads)
            worker_count = max_workers if max_workers and max_workers > 0 else default_workers
            worker_count = min(worker_count, len(chunks_with_indices), max_threads)
            worker_count = max(1, worker_count)  # al menos 1
            
            if logger:
                logger(f"Traduciendo con {current_model_to_use}: {len(chunks_with_indices)} bloques, "
                       f"{worker_count} hilos, delay={_google_rate_limiter.min_delay}s"
                       if use_rate_limit else
                       f"Traduciendo con {current_model_to_use}: {len(chunks_with_indices)} bloques, "
                       f"{worker_count} hilos")

            # ============================================================
            # REGISTRO DE CHUNKS: Notificar a la GUI todos los bloques
            # antes de empezar a traducir para mostrar Pendientes/Traducidos
            # ============================================================
            if status_callback:
                chunk_infos = []
                for s, c in chunks_with_indices:
                    preview = c[0] if c else ""
                    if len(preview) > 80:
                        preview = preview[:77] + "..."
                    chunk_infos.append({
                        'id': s,
                        'text_preview': preview,
                        'char_count': sum(len(t) for t in c),
                        'item_count': len(c)
                    })
                status_callback({
                    'status': 'register_chunks',
                    'chunks': chunk_infos,
                    'total_chunks': len(chunks_with_indices),
                    'model': current_model_to_use
                })

            # Sistema de slots para UI
            available_slots = list(range(1, worker_count + 1))
            slot_lock = threading.Lock()
            
            def _translate_chunk_google(start_index: int, chunk: List[str]) -> List[str]:
                """Traduce un chunk con Google agrupando párrafos en lotes (1 petición por lote).

                Primero se sirven los textos en caché; los pendientes se empaquetan
                en lotes cuyo join con GOOGLE_BATCH_SEPARATOR no supere
                GOOGLE_MAX_CHUNK_CHARS. Si un lote no se puede separar o falla por
                un error no fatal, se cae a traducción individual de ese lote.
                """
                results: List[Optional[str]] = [None] * len(chunk)
                pending: List[tuple] = []
                for i, text in enumerate(chunk):
                    if stop_event and stop_event.is_set():
                        stats.cancelled = True
                        results[i] = text
                        continue
                    cached = cache_lookup(text, "auto", "es")
                    if cached is not None:
                        results[i] = cached
                    else:
                        pending.append((i, text))

                if pending:
                    pending_texts = [t for _, t in pending]
                    for idx_group in google_pack_batches(pending_texts):
                        batch = [pending[j] for j in idx_group]
                        if stop_event and stop_event.is_set():
                            stats.cancelled = True
                            for i, text in batch:
                                if results[i] is None:
                                    results[i] = text
                            continue
                        if len(batch) == 1:
                            i, text = batch[0]
                            try:
                                results[i] = _do_translate_single_google(text)
                            except (GoogleCircuitOpenError, TranslationCancelledError):
                                raise
                            except Exception as e:
                                logger(f"Error traduciendo texto en bloque {start_index}: {e}")
                                results[i] = text
                                stats.record_failure()
                            continue
                        combined = GOOGLE_BATCH_SEPARATOR.join(t for _, t in batch)
                        try:
                            translated_combined = _google_request_with_retries(combined)
                            parts = google_split_batch(translated_combined, len(batch))
                            if parts is None:
                                raise ValueError(
                                    "La respuesta por lotes no se pudo separar en el mismo número de segmentos"
                                )
                            for (i, text), part in zip(batch, parts):
                                results[i] = part
                                cache_store(text, part)
                            increment_google_request_count(1, len(combined))
                        except (GoogleCircuitOpenError, TranslationCancelledError):
                            raise
                        except Exception as e:
                            logger(
                                f"Error en lote Google (bloque {start_index}): {e}. "
                                "Se reintenta párrafo a párrafo."
                            )
                            for j, (i, text) in enumerate(batch):
                                if stop_event and stop_event.is_set():
                                    stats.cancelled = True
                                    for k, tk in batch[j:]:
                                        if results[k] is None:
                                            results[k] = tk
                                    break
                                try:
                                    results[i] = _do_translate_single_google(text)
                                except (GoogleCircuitOpenError, TranslationCancelledError):
                                    raise
                                except Exception as e2:
                                    logger(f"Error traduciendo texto en bloque {start_index}: {e2}")
                                    results[i] = text
                                    stats.record_failure()
                return [r if r is not None else chunk[i] for i, r in enumerate(results)]

            def _translate_chunk_generic(start_index: int, chunk: List[str]) -> List[str]:
                """Traduce un chunk con Ollama o LibreTranslate."""
                attempts = 0
                max_attempts = 3
                while True:
                    attempts += 1
                    try:
                        if current_model_to_use == "Ollama":
                            sep = "\n<<<|||>>>\n"
                            combined = sep.join(chunk)
                            translated_combined = translate_with_ollama(
                                combined, source_lang=source_language,
                                target_lang="Spanish", url=api_url,
                                model_name=ollama_model
                            )
                            if translated_combined == combined and any(c.strip() for c in chunk):
                                raise ConnectionError("Ollama no respondió correctamente")
                            res = translated_combined.split(sep)
                            if len(res) != len(chunk):
                                raise ValueError(f"Segmentos no coinciden: {len(res)} vs {len(chunk)}")
                            return res
                        elif current_model_to_use == "LibreTranslate":
                            return translator.translate_batch(chunk)
                        else:
                            return [_do_translate_single(t) for t in chunk]
                    except Exception as e:
                        retry_delay = _should_retry_exception(e)
                        if retry_delay <= 0 or attempts >= max_attempts:
                            raise
                        time.sleep(retry_delay + random.uniform(0, 1))

            def _worker_wrapper(start, chunk):
                t_start = time.monotonic()
                with slot_lock:
                    slot = available_slots.pop(0) if available_slots else start
                try:
                    if status_callback:
                        status_callback({'id': start, 'slot': slot, 'status': 'running', 
                                        'model': current_model_to_use})
                    if current_model_to_use == 'Google':
                        result = _translate_chunk_google(start, chunk)
                    else:
                        result = _translate_chunk_generic(start, chunk)
                    elapsed = time.monotonic() - t_start
                    if status_callback:
                        status_callback({'id': start, 'slot': slot, 'status': 'finished',
                                        'model': current_model_to_use, 'elapsed': elapsed})
                    return result
                except Exception:
                    elapsed = time.monotonic() - t_start
                    if status_callback:
                        status_callback({'id': start, 'slot': slot, 'status': 'finished',
                                        'model': current_model_to_use, 'elapsed': elapsed,
                                        'error': True})
                    raise
                finally:
                    with slot_lock:
                        available_slots.append(slot)
                        available_slots.sort()

            # Ejecutar con ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                future_to_chunk = {
                    executor.submit(_worker_wrapper, s, c): (s, c)
                    for s, c in chunks_with_indices
                }
                completed_chunks = 0
                total_chunks = len(chunks_with_indices)
                aborted = False

                for future in as_completed(future_to_chunk):
                    if stop_event and stop_event.is_set():
                        stats.cancelled = True
                        break
                    start, chunk = future_to_chunk[future]
                    try:
                        result_chunk = future.result()
                    except GoogleCircuitOpenError as e:
                        stats.error = str(e)
                        stats.failed = stats.total
                        logger(f"Traducción abortada: {e}")
                        aborted = True
                        break
                    except TranslationCancelledError:
                        stats.cancelled = True
                        break
                    except Exception as e:
                        logger(f"Error en bloque {start}: {e}")
                        # Fallback individual
                        for idx, text in enumerate(chunk):
                            if stop_event and stop_event.is_set():
                                stats.cancelled = True
                                break
                            try:
                                translated_all[start + idx] = _do_translate_single(text)
                            except GoogleCircuitOpenError as e2:
                                stats.error = str(e2)
                                stats.failed = stats.total
                                logger(f"Traducción abortada: {e2}")
                                aborted = True
                                break
                            except TranslationCancelledError:
                                stats.cancelled = True
                                break
                            except Exception:
                                translated_all[start + idx] = text
                                stats.record_failure()
                        # Emitir finished para este chunk (con error)
                        if status_callback:
                            status_callback({'id': start, 'status': 'finished',
                                            'model': current_model_to_use, 'elapsed': 0,
                                            'error': True})
                        if aborted:
                            break
                    else:
                        for idx, translated_text in enumerate(result_chunk):
                            if start + idx < len(translated_all):
                                translated_all[start + idx] = translated_text
                        completed_chunks += 1

                    if progress_callback and not aborted:
                        done = sum(1 for x in translated_all if x is not None)
                        progress_callback(done, len(texts))

            # Guardar caché/contador al finalizar (incluso si se abortó o canceló)
            if current_model_to_use == 'Google':
                flush_cache()
                flush_google_usage()

            if stats.error:
                return [t if t is not None else texts[i] for i, t in enumerate(translated_all)]

            if stop_event and stop_event.is_set():
                stats.cancelled = True
                return texts

            if stats.cancelled:
                return texts

            return [t if t is not None else texts[i] for i, t in enumerate(translated_all)]

        # ============================================================
        # FALLBACK: Traducción secuencial (pocos textos)
        # ============================================================
        results = []
        for i, text in enumerate(texts):
            if stop_event and stop_event.is_set():
                stats.cancelled = True
                if current_model_to_use == 'Google':
                    flush_cache()
                    flush_google_usage()
                return texts
            try:
                results.append(_do_translate_single(text))
            except GoogleCircuitOpenError as e:
                stats.error = str(e)
                stats.failed = stats.total
                logger(f"Traducción abortada: {e}")
                break
            except TranslationCancelledError:
                stats.cancelled = True
                break
            except Exception as e:
                logger(f"Error traduciendo texto {i}: {e}")
                results.append(text)
                stats.record_failure()
            if progress_callback:
                progress_callback(i + 1, len(texts))

        if len(results) < len(texts):
            results.extend(texts[len(results):])

        if current_model_to_use == 'Google':
            flush_cache()
            flush_google_usage()
        if stats.cancelled:
            return texts
        return results

    except Exception as e:
        stats.error = str(e)
        stats.failed = stats.total
        logger(f"An error occurred during the translation setup: {e}")
        if current_model_to_use == 'Google':
            try:
                flush_cache()
                flush_google_usage()
            except Exception:
                pass
        return texts

if __name__ == '__main__':
    # Example usage for testing
    english_texts = [
        "Hello, world!",
        "This is a test of the translation module.",
        "The quick brown fox jumps over the lazy dog.",
        "Programming is the art of telling a computer what to do.",
        "To be or not to be, that is the question."
    ]
    
    print("Original texts:")
    for text in english_texts:
        print(f"- {text}")

    # Using the logger with print
    translated = translate_text_to_spanish(english_texts, logger=print)

    print("\nTranslated texts:")
    if translated:
        for text in translated:
            print(f"- {text}")

"""Orquestador del modo novela ligera (Hito 2).

Coordina la extracción EPUB, las funciones deterministas, las funciones IA
(``light_novel_ai``), la traducción Google y la escritura atómica/validada.
Las claves de API solo se reciben en memoria y nunca se escriben en logs.
Las llamadas IA se reintentan de forma acotada y, si se indica una carpeta de
checkpoints, el progreso se guarda para poder reanudar sin repetir llamadas ya
pagadas.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ai_catalog import calculate_cost_usd, get_model
from .ai_providers import (
    AIProviderConfigError,
    AIProviderError,
    create_ai_client,
)
from .light_novel_ai import LightNovelAIError
from .light_novel_core import (
    AI_METHODS,
    FUNCTION_LABELS,
    FUNCTIONS,
    LightNovelConfig,
    effective_function_setting,
    estimate_cost,
)
from .light_novel_epub import (
    LightNovelEpub,
    apply_metadata,
    apply_translations,
    book_stats as epub_book_stats,
    extract_light_novel,
    write_light_novel_epub,
)
from .light_novel_models import (
    AIFunctionResult,
    AnalysisResult,
    CATEGORY_NO_TRANSLATE,
    Segment,
    UsageRecord,
)
from .light_novel_rules import (
    ReviewFinding,
    categories_for_function,
    classify_segments_rules,
    qa_rules,
    review_names_rules,
    select_ambiguous_for_rules_ai,
    select_sample,
    select_segments_containing_terms,
)
from .results import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARTIAL,
    TranslationStats,
)
from .translator import set_google_rate_delay, translate_text_to_spanish

TRANSLATION_BATCH_CHARS = 3500
TRANSLATION_BATCH_SEGMENTS = 40
CLASSIFICATION_BATCH_SEGMENTS = 60
CLASSIFICATION_BATCH_CHARS = 4000
REVIEW_BATCH_SEGMENTS = 40
REVIEW_BATCH_CHARS = 4000
MAX_CHAPTER_SUMMARIES_IN_CONTEXT = 6
MAX_CONTEXT_CHARS = 6000
MAX_REPORTED_FINDINGS = 5

# Reintentos acotados para fallos de IA que pueden ser transitorios (JSON
# incompleto, ids omitidos, timeout, 429/5xx). Cada intento consume tokens y
# se contabiliza en el presupuesto. Agotados los intentos se aplica el respaldo
# configurado para la función (o se registra la advertencia).
AI_MAX_ATTEMPTS = 3
AI_RETRY_DELAY_SECONDS = 0.5

# Checkpoint de traducción: permite reanudar sin repetir llamadas ya pagadas.
# Solo se reutiliza si el EPUB de entrada y la configuración efectiva coinciden.
CHECKPOINT_FORMAT = "facilepub-light-novel-checkpoint"
CHECKPOINT_VERSION = 1
CHECKPOINT_PHASES = (
    "analysis",
    "classification",
    "context",
    "translation",
    "name_review",
    "qa",
    "metadata",
)

PROVIDER_LABELS = {
    "deepseek": "DeepSeek",
    "gemini": "Gemini",
    "alibaba": "Alibaba Cloud (Qwen)",
}


class LightNovelPipelineError(RuntimeError):
    """Error controlado del orquestador."""


class BudgetExceededError(LightNovelPipelineError):
    """El gasto real de IA superó el presupuesto máximo."""


class _Cancelled(Exception):
    """Señal interna de cancelación (no se muestra al usuario)."""


@dataclass
class LightNovelReport:
    estimated_usd: float = 0.0
    max_budget_usd: Optional[float] = None
    total_usd: float = 0.0
    by_function_usd: Dict[str, float] = field(default_factory=dict)
    by_function_calls: Dict[str, int] = field(default_factory=dict)
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "estimated_usd": round(self.estimated_usd, 8),
            "max_budget_usd": self.max_budget_usd,
            "total_usd": round(self.total_usd, 8),
            "by_function_usd": {
                key: round(value, 8) for key, value in self.by_function_usd.items()
            },
            "by_function_calls": dict(self.by_function_calls),
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass
class LightNovelOutcome:
    """Resultado compatible con el worker de la GUI y con informes de costo."""

    status: str = STATUS_FAILED
    output_path: Optional[str] = None
    total: int = 0
    failed: int = 0
    applied: int = 0
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    findings: List[Dict[str, Any]] = field(default_factory=list)
    report: LightNovelReport = field(default_factory=LightNovelReport)


class _CostLedger:
    """Acumula uso real, costo estimado y controla el presupuesto."""

    def __init__(self, max_budget_usd: Optional[float]):
        self.max_budget_usd = max_budget_usd
        self.total_usd = 0.0
        self.by_function_usd: Dict[str, float] = defaultdict(float)
        self.by_function_calls: Dict[str, int] = defaultdict(int)
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._when = datetime.now(timezone.utc)
        self._records: List[UsageRecord] = []

    def add(self, result: AIFunctionResult, function: str) -> None:
        self.add_records(getattr(result, "usages", []) or [], function)

    def add_records(self, records: Iterable[UsageRecord], function: str) -> None:
        """Contabiliza registros de uso, aunque la llamada haya fallado al parsear."""
        for record in records or []:
            usage = record.usage
            cost = float(
                calculate_cost_usd(
                    record.model,
                    int(usage.input_tokens),
                    int(usage.output_tokens),
                    cached_input_tokens=int(usage.cached_input_tokens),
                    when=datetime.now(timezone.utc),
                )
            )
            self._records.append(record)
            self.total_usd += cost
            self.by_function_usd[function] += cost
            self.by_function_calls[function] += 1
            self.calls += 1
            self.input_tokens += int(usage.input_tokens)
            self.output_tokens += int(usage.output_tokens)
        if self.max_budget_usd is not None and self.total_usd > self.max_budget_usd + 1e-9:
            raise BudgetExceededError(
                "El costo real de IA "
                f"(US${self.total_usd:.6f}) superó el presupuesto máximo "
                f"(US${self.max_budget_usd:.6f}). No se guardó el EPUB."
            )

    def check_budget(self) -> None:
        if self.max_budget_usd is not None and self.total_usd > self.max_budget_usd + 1e-9:
            raise BudgetExceededError(
                "El costo real de IA superó el presupuesto máximo. No se guardó el EPUB."
            )

    def report(self, estimated_usd: float) -> LightNovelReport:
        return LightNovelReport(
            estimated_usd=estimated_usd,
            max_budget_usd=self.max_budget_usd,
            total_usd=self.total_usd,
            by_function_usd=dict(self.by_function_usd),
            by_function_calls=dict(self.by_function_calls),
            calls=self.calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iter_batches(
    segments: Sequence[Segment],
    *,
    max_segments: int,
    max_chars: int,
) -> List[List[Segment]]:
    batches: List[List[Segment]] = []
    current: List[Segment] = []
    current_chars = 0
    for segment in segments:
        length = len(segment.source_text)
        if current and (
            len(current) >= max_segments or current_chars + length > max_chars
        ):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(segment)
        current_chars += length
    if current:
        batches.append(current)
    return batches


def _chapter_batches(
    segments: Sequence[Segment],
    *,
    max_segments: int,
    max_chars: int,
) -> List[Tuple[int, List[Segment]]]:
    by_chapter: Dict[int, List[Segment]] = defaultdict(list)
    for segment in segments:
        by_chapter[segment.chapter_index].append(segment)
    result: List[Tuple[int, List[Segment]]] = []
    for chapter_index in sorted(by_chapter):
        for batch in _iter_batches(
            by_chapter[chapter_index], max_segments=max_segments, max_chars=max_chars
        ):
            result.append((chapter_index, batch))
    return result


def _clean_error(exc: BaseException, secrets: Iterable[str] = ()) -> str:
    message = str(exc) or type(exc).__name__
    for secret in secrets:
        if secret:
            message = message.replace(secret, "***")
    if len(message) > 500:
        message = message[:500] + "…"
    return message


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_config_signature(
    config: LightNovelConfig, source_language: str
) -> str:
    """Firma estable de la configuración efectiva (resuelve metadata)."""
    payload = {
        "source_language": source_language,
        "target_language": "es",
        "functions": {
            function: effective_function_setting(
                function, config.functions
            ).to_dict()
            for function in FUNCTIONS
        },
        "max_attempts": AI_MAX_ATTEMPTS,
    }
    raw = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _default_ai_engine_factory(client, model_id: str, source_language: str):
    from .light_novel_ai import LightNovelAI

    return LightNovelAI(client, model_id, source_language=source_language)


class _Runner:
    def __init__(
        self,
        file_path: str,
        output_path: str,
        config: LightNovelConfig,
        *,
        provider_credentials: Mapping[str, str],
        provider_base_urls: Optional[Mapping[str, str]],
        max_budget_usd: Optional[float],
        source_language: str,
        logger: Optional[Callable[[str], None]],
        progress_callback: Optional[Callable[[int], None]],
        thread_status_callback: Optional[Callable[[dict], None]],
        stop_event: Optional[object],
        ai_engine_factory: Optional[Callable[[Any, str, str], Any]],
        google_rate_delay: Optional[float],
        max_workers: Optional[int],
        checkpoint_dir: Optional[str] = None,
    ) -> None:
        self.file_path = file_path
        self.output_path = output_path
        self.config = config
        self.provider_credentials = {
            str(key).strip().lower(): str(value).strip()
            for key, value in (provider_credentials or {}).items()
            if value is not None
        }
        self.provider_base_urls = {
            str(key).strip().lower(): str(value).strip()
            for key, value in (provider_base_urls or {}).items()
            if value
        }
        self.max_budget_usd = max_budget_usd
        self.source_language = (source_language or "Japanese").strip() or "Japanese"
        self.logger = logger or (lambda message: None)
        self.progress_callback = progress_callback
        self.thread_status_callback = thread_status_callback
        self.stop_event = stop_event
        self.ai_engine_factory = ai_engine_factory or _default_ai_engine_factory
        self.google_rate_delay = google_rate_delay
        self.max_workers = max_workers

        self.ledger = _CostLedger(max_budget_usd)
        self.epub: Optional[LightNovelEpub] = None
        self.segments: List[Segment] = []
        self.analysis = AnalysisResult()
        self.chapter_summaries: Dict[int, str] = {}
        self.warnings: List[str] = []
        self.findings: List[ReviewFinding] = []
        self._clients: Dict[str, Any] = {}
        self._engines: Dict[str, Any] = {}
        self._usage_accounted: Dict[int, int] = {}
        self._degraded = False
        self._estimated_usd = 0.0
        self._report_logged = False
        self._progress = 0
        self._metadata_title: Optional[str] = None
        self._metadata_toc: Optional[List[str]] = None

        # Checkpoint (opcional): solo se activa si el llamador da una carpeta.
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self._checkpoint_path: Optional[Path] = None
        self._source_hash: Optional[str] = None
        self._config_signature: Optional[str] = None
        self._checkpoint_enabled = False
        self._checkpoint_save_failed = False
        self._checkpoint_written = False
        self._checkpoint_restored = False
        self._phase_done: Dict[str, bool] = {
            phase: False for phase in CHECKPOINT_PHASES
        }
        self._prior_checkpoint_report: Optional[Dict[str, Any]] = None

    # -- utilidades ---------------------------------------------------------
    @property
    def _secrets(self) -> List[str]:
        return [value for value in self.provider_credentials.values() if value]

    def _log(self, message: str) -> None:
        try:
            self.logger(message)
        except Exception:
            pass

    def _warn(self, message: str) -> None:
        self.warnings.append(message)
        self._log(f"Advertencia: {message}")

    def _merge_epub_warnings(self) -> None:
        """Incorpora avisos de la capa EPUB (p. ej. nodos con imágenes)."""
        if self.epub is None:
            return
        for message in list(getattr(self.epub, "warnings", []) or []):
            if message not in self.warnings:
                self.warnings.append(message)

    def _emit_progress(self, percent: int) -> None:
        percent = max(self._progress, min(100, int(percent)))
        self._progress = percent
        if self.progress_callback is not None:
            try:
                self.progress_callback(percent)
            except Exception:
                pass

    def _check_cancel(self) -> None:
        if self.stop_event is not None and getattr(self.stop_event, "is_set", lambda: False)():
            raise _Cancelled()

    def _setting(self, function: str):
        return self.config.setting(function)

    def _sleep_for_retry(self, attempt: int) -> None:
        if AI_RETRY_DELAY_SECONDS <= 0:
            return
        try:
            time.sleep(min(2.0, AI_RETRY_DELAY_SECONDS * attempt))
        except Exception:
            pass

    def _is_retryable_ai_error(self, exc: BaseException) -> bool:
        """Decide si un fallo de IA merece un reintento acotado.

        Se reintentan los errores transitorios del proveedor (timeout, 429,
        5xx, etc.), el HTTP 400 de Alibaba cuando el modelo aborta la
        generación del JSON, y los errores de contrato del motor (JSON
        incompleto, ids omitidos, tipos inválidos). No se reintentan errores de
        configuración, presupuesto ni cancelación.
        """
        if isinstance(exc, (BudgetExceededError, _Cancelled)):
            return False
        if isinstance(exc, AIProviderConfigError):
            return False
        if isinstance(exc, AIProviderError):
            if getattr(exc, "retryable", False):
                return True
            status = getattr(exc, "status_code", None)
            if status == 400:
                message = str(exc).lower()
                return any(
                    marker in message
                    for marker in (
                        "model output became abnormal",
                        "response_format",
                        "generation was aborted",
                        "please retry the request",
                    )
                )
            return False
        return isinstance(exc, (LightNovelAIError, LightNovelPipelineError))

    def _call_ai_with_retries(
        self,
        engine,
        function: str,
        call: Callable[[], Any],
        validate: Callable[[Any], Any],
    ) -> Tuple[Any, Any]:
        """Ejecuta una llamada IA con reintentos y contabiliza cada intento.

        ``call`` devuelve un ``AIFunctionResult``; ``validate`` lo transforma en
        los datos útiles o lanza si la respuesta no cumple el contrato. El uso
        de cada intento se contabiliza antes de validar, porque el motor ya lo
        registró aunque la respuesta sea inválida. Un fallo de presupuesto se
        propaga de inmediato y no se reintenta.
        """
        attempts = max(1, int(AI_MAX_ATTEMPTS))
        label = FUNCTION_LABELS.get(function, function)
        for attempt in range(1, attempts + 1):
            self._check_cancel()
            try:
                result = call()
                self._account_engine_usage(engine, function, result)
                data = validate(result)
                return data, result
            except BudgetExceededError:
                raise
            except _Cancelled:
                raise
            except Exception as exc:
                if engine is not None:
                    self._account_engine_usage(engine, function)
                if self.stop_event is not None and getattr(
                    self.stop_event, "is_set", lambda: False
                )():
                    raise _Cancelled()
                if attempt >= attempts or not self._is_retryable_ai_error(exc):
                    raise
                self._log(
                    f"{label}: fallo temporal en el intento {attempt}/{attempts} "
                    f"({_clean_error(exc, self._secrets)}); reintentando…"
                )
                self._sleep_for_retry(attempt)
        raise LightNovelPipelineError(
            f"{label}: no se pudo completar tras {attempts} intentos."
        )

    def _account_engine_usage(self, engine, function: str, result=None) -> None:
        """Contabiliza el uso real del motor, incluso si la respuesta no valida.

        ``LightNovelAI`` guarda cada ``UsageRecord`` en su historial antes de
        parsear/validar la respuesta. Si la validación falla, el orquestador no
        recibe ``AIFunctionResult``; por eso se lleva aquí el último índice
        contabilizado por motor y se agregan solo los registros nuevos.
        """
        history = None
        try:
            history = list(engine.usages)
        except Exception:
            history = None
        if history is not None:
            key = id(engine)
            start = self._usage_accounted.get(key, 0)
            if start > len(history):
                start = 0
            new_records = history[start:]
            if new_records:
                self._usage_accounted[key] = len(history)
                self.ledger.add_records(new_records, function)
                return
            if result is not None and getattr(result, "usages", None):
                # Motor con historial no acumulativo; usar el resultado.
                self.ledger.add(result, function)
            return
        if result is not None:
            self.ledger.add(result, function)

    def _engine_for(self, function: str):
        setting = self._setting(function)
        model_id = setting.model_id
        if not model_id:
            raise LightNovelPipelineError(
                f"La función {FUNCTION_LABELS.get(function, function)} requiere un modelo IA."
            )
        if model_id in self._engines:
            return self._engines[model_id]
        model = get_model(model_id)
        client = self._clients.get(model.provider)
        if client is None:
            raise LightNovelPipelineError(
                f"No hay cliente configurado para {PROVIDER_LABELS.get(model.provider, model.provider)}."
            )
        engine = self.ai_engine_factory(client, model_id, self.source_language)
        self._engines[model_id] = engine
        return engine

    # -- checkpoint ---------------------------------------------------------
    def _checkpoint_analysis_dict(self) -> Optional[Dict[str, Any]]:
        if not self._phase_done.get("analysis"):
            return None
        return {
            "characters": list(self.analysis.characters or []),
            "glossary": list(self.analysis.glossary or []),
            "summary": self.analysis.summary or "",
        }

    def _checkpoint_payload(self) -> Dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "updated_at": _now_iso(),
            "source_path": self.file_path,
            "source_hash": self._source_hash,
            "source_language": self.source_language,
            "config_signature": self._config_signature,
            "functions": {
                function: effective_function_setting(
                    function, self.config.functions
                ).to_dict()
                for function in FUNCTIONS
            },
            "phases": dict(self._phase_done),
            "analysis": self._checkpoint_analysis_dict(),
            "segments": [
                {
                    "id": segment.id,
                    "category": segment.category,
                    "translation": segment.translation,
                    "method": segment.method,
                    "error": segment.error,
                }
                for segment in self.segments
            ],
            "chapter_summaries": {
                str(index): summary
                for index, summary in sorted(self.chapter_summaries.items())
            },
            "findings": [finding.to_dict() for finding in self.findings],
            "warnings": list(self.warnings),
            "degraded": bool(self._degraded),
            "metadata": {
                "title": self._metadata_title,
                "toc": list(self._metadata_toc) if self._metadata_toc is not None else None,
            },
            "prior_report": self.ledger.report(self._estimated_usd).to_dict(),
        }

    def _prepare_checkpoint(self) -> None:
        if self.checkpoint_dir is None:
            return
        try:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self._source_hash = _file_sha256(self.file_path)
            self._config_signature = _checkpoint_config_signature(
                self.config, self.source_language
            )
            self._checkpoint_path = self.checkpoint_dir / (
                f"ln-{self._source_hash[:24]}-{self._config_signature[:16]}.json"
            )
            self._checkpoint_enabled = True
        except Exception as exc:
            self._checkpoint_enabled = False
            self._log(
                "No se pudo preparar el checkpoint de la traducción: "
                f"{_clean_error(exc, self._secrets)}"
            )

    def _save_checkpoint(self) -> None:
        if (
            not self._checkpoint_enabled
            or self._checkpoint_path is None
            or self._checkpoint_save_failed
        ):
            return
        tmp_path: Optional[Path] = None
        try:
            assert self.checkpoint_dir is not None
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            payload = self._checkpoint_payload()
            tmp_path = self.checkpoint_dir / (
                f".facilepub-cp-{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"
            )
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, self._checkpoint_path)
            tmp_path = None
            self._checkpoint_written = True
        except Exception as exc:
            self._checkpoint_save_failed = True
            self._warn(
                "No se pudo guardar el checkpoint de la traducción: "
                f"{_clean_error(exc, self._secrets)}"
            )
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _load_checkpoint(self) -> None:
        if (
            not self._checkpoint_enabled
            or self._checkpoint_path is None
            or not self._checkpoint_path.exists()
        ):
            return
        try:
            raw = self._checkpoint_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except Exception as exc:
            self._log(
                "Checkpoint ignorado: no se pudo leer "
                f"({_clean_error(exc, self._secrets)})."
            )
            return
        if not isinstance(data, dict):
            self._log("Checkpoint ignorado: formato inesperado.")
            return
        if (
            data.get("format") != CHECKPOINT_FORMAT
            or data.get("version") != CHECKPOINT_VERSION
        ):
            self._log("Checkpoint ignorado: versión incompatible.")
            return
        if (
            data.get("source_hash") != self._source_hash
            or data.get("config_signature") != self._config_signature
        ):
            self._log(
                "Checkpoint ignorado: no coincide con el EPUB o la configuración actual."
            )
            return
        try:
            self._restore_checkpoint(data)
        except Exception as exc:
            self._log(
                "Checkpoint ignorado: datos inválidos "
                f"({_clean_error(exc, self._secrets)})."
            )
            return
        self._checkpoint_restored = True
        completed = [
            phase for phase in CHECKPOINT_PHASES if self._phase_done.get(phase)
        ]
        translated = sum(
            1 for segment in self.segments if segment.translation is not None
        )
        self._log(
            "Checkpoint recuperado: "
            f"{translated} traducciones reutilizables; fases completadas: "
            f"{', '.join(completed) if completed else 'ninguna'}."
        )
        prior = self._prior_checkpoint_report or {}
        try:
            prior_total = float(prior.get("total_usd", 0.0) or 0.0)
        except (TypeError, ValueError):
            prior_total = 0.0
        if prior_total > 0:
            self._log(
                "Checkpoint: costo ya incurrido en ejecuciones anteriores "
                f"US${prior_total:.6f} (los segmentos reutilizados no se cobran otra vez)."
            )

    def _restore_checkpoint(self, data: Mapping[str, Any]) -> None:
        phases_raw = data.get("phases")
        if not isinstance(phases_raw, dict):
            raise ValueError("faltan las fases")
        phases = {
            phase: bool(phases_raw.get(phase, False))
            for phase in CHECKPOINT_PHASES
        }

        entries = data.get("segments")
        by_id = {segment.id: segment for segment in self.segments}
        if not isinstance(entries, list) or len(entries) != len(self.segments):
            raise ValueError("los segmentos no coinciden")
        restored_segments: Dict[int, Dict[str, Any]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("segmento inválido")
            segment_id = int(entry["id"])
            if segment_id in restored_segments or segment_id not in by_id:
                raise ValueError("ids de segmento inválidos")
            category = entry.get("category")
            translation = entry.get("translation")
            method = entry.get("method")
            error = entry.get("error")
            if translation is not None and not isinstance(translation, str):
                raise ValueError("traducción inválida")
            if method is not None and not isinstance(method, str):
                raise ValueError("método inválido")
            if error is not None and not isinstance(error, str):
                raise ValueError("error inválido")
            if category is not None and not isinstance(category, str):
                raise ValueError("categoría inválida")
            restored_segments[segment_id] = {
                "category": category,
                "translation": translation,
                "method": method,
                "error": error,
            }
        if set(restored_segments) != set(by_id):
            raise ValueError("faltan segmentos en el checkpoint")

        if phases["classification"]:
            for entry in restored_segments.values():
                if entry["category"] is None:
                    raise ValueError("falta una categoría")
        elif any(
            entry["translation"] is not None or entry["error"] is not None
            for entry in restored_segments.values()
        ):
            raise ValueError("hay traducciones sin clasificación")

        analysis: Optional[AnalysisResult] = None
        if phases["analysis"]:
            raw_analysis = data.get("analysis")
            if not isinstance(raw_analysis, dict):
                raise ValueError("falta el análisis")
            characters = raw_analysis.get("characters") or []
            glossary = raw_analysis.get("glossary") or []
            summary = raw_analysis.get("summary") or ""
            if (
                not isinstance(characters, list)
                or not isinstance(glossary, list)
                or not isinstance(summary, str)
            ):
                raise ValueError("análisis inválido")
            analysis = AnalysisResult(
                characters=characters, glossary=glossary, summary=summary
            )

        summaries: Dict[int, str] = {}
        if phases["context"]:
            raw_summaries = data.get("chapter_summaries") or {}
            if not isinstance(raw_summaries, dict):
                raise ValueError("resúmenes inválidos")
            for key, value in raw_summaries.items():
                try:
                    index = int(key)
                except (TypeError, ValueError):
                    raise ValueError("índice de capítulo inválido") from None
                if not isinstance(value, str):
                    raise ValueError("resumen inválido")
                summaries[index] = value

        raw_findings = data.get("findings") or []
        if not isinstance(raw_findings, list):
            raise ValueError("hallazgos inválidos")
        findings: List[ReviewFinding] = []
        for item in raw_findings:
            if not isinstance(item, dict):
                raise ValueError("hallazgo inválido")
            findings.append(
                ReviewFinding(
                    segment_id=int(item.get("segment_id", 0)),
                    function=str(item.get("function", "")),
                    severity=str(item.get("severity", "warning")),
                    code=str(item.get("code", "")),
                    message=str(item.get("message", "")),
                )
            )

        raw_warnings = data.get("warnings") or []
        if not isinstance(raw_warnings, list) or any(
            not isinstance(item, str) for item in raw_warnings
        ):
            raise ValueError("advertencias inválidas")

        metadata_title: Optional[str] = None
        metadata_toc: Optional[List[str]] = None
        if phases["metadata"]:
            raw_metadata = data.get("metadata")
            if not isinstance(raw_metadata, dict):
                raise ValueError("faltan los metadatos")
            metadata_title = raw_metadata.get("title")
            metadata_toc = raw_metadata.get("toc")
            if metadata_title is not None and not isinstance(metadata_title, str):
                raise ValueError("título de metadatos inválido")
            if metadata_toc is not None and (
                not isinstance(metadata_toc, list)
                or any(not isinstance(value, str) for value in metadata_toc)
            ):
                raise ValueError("índice de metadatos inválido")

        prior_report = data.get("prior_report")
        if not isinstance(prior_report, dict):
            prior_report = None
        degraded = bool(data.get("degraded", False))

        # Aplicación atómica en memoria tras validar todo.
        self._phase_done = phases
        if phases["analysis"] and analysis is not None:
            self.analysis = analysis
        if phases["classification"]:
            for segment_id, entry in restored_segments.items():
                segment = by_id[segment_id]
                if entry["category"] is not None:
                    segment.category = entry["category"]
                segment.translation = entry["translation"]
                segment.method = entry["method"]
                segment.error = entry["error"]
        self.chapter_summaries = summaries
        self.findings = findings
        self.warnings = list(raw_warnings)
        self._degraded = degraded
        if phases["metadata"]:
            self._metadata_title = metadata_title
            self._metadata_toc = metadata_toc
        self._prior_checkpoint_report = prior_report

    def _delete_checkpoint(self) -> None:
        if self._checkpoint_path is None:
            return
        try:
            if self._checkpoint_path.exists():
                self._checkpoint_path.unlink()
        except OSError as exc:
            self._log(
                "No se pudo eliminar el checkpoint de la traducción: "
                f"{_clean_error(exc, self._secrets)}"
            )

    def _apply_checkpoint_metadata(self) -> None:
        if self.epub is None:
            return
        toc_titles: Optional[Dict[int, str]] = None
        if self._metadata_toc is not None and len(self._metadata_toc) == len(
            self.epub.toc_entries
        ):
            toc_titles = {
                entry.index: self._metadata_toc[position]
                for position, entry in enumerate(self.epub.toc_entries)
            }
        apply_metadata(
            self.epub,
            title=self._metadata_title,
            toc_titles=toc_titles,
            language="es",
        )

    # -- fases --------------------------------------------------------------
    def _check_required_providers(self) -> None:
        required: Dict[str, str] = {}
        for function in FUNCTIONS:
            setting = self._setting(function)
            if setting.method in AI_METHODS[function]:
                if not setting.model_id:
                    raise LightNovelPipelineError(
                        f"La función {FUNCTION_LABELS.get(function, function)} no tiene modelo IA."
                    )
                try:
                    model = get_model(setting.model_id)
                except Exception as exc:
                    raise LightNovelPipelineError(
                        f"Modelo desconocido en {function}: {_clean_error(exc, self._secrets)}"
                    ) from None
                required[model.provider] = model.id
                if not self.provider_credentials.get(model.provider):
                    label = PROVIDER_LABELS.get(model.provider, model.provider)
                    raise LightNovelPipelineError(
                        f"Falta la API key de {label}, necesaria para el preset elegido. "
                        "Configúrala en Proveedores de IA o elige 100% Google."
                    )
                if model.provider == "alibaba" and not self.provider_base_urls.get("alibaba"):
                    raise LightNovelPipelineError(
                        "Falta la Base URL de Alibaba Cloud (Qwen) para este preset. "
                        "Configúrala en Proveedores de IA."
                    )
        for provider in required:
            key = self.provider_credentials[provider]
            base_url = self.provider_base_urls.get(provider)
            try:
                self._clients[provider] = create_ai_client(
                    provider,
                    key,
                    base_url=base_url,
                )
            except Exception as exc:
                label = PROVIDER_LABELS.get(provider, provider)
                raise LightNovelPipelineError(
                    f"No se pudo preparar el cliente de {label}: "
                    f"{_clean_error(exc, self._secrets)}"
                ) from None

    def _extract(self) -> None:
        self._log(f"Modo novela ligera: extrayendo texto de {self.file_path}")
        self.epub = extract_light_novel(self.file_path, logger=self._log)
        self.segments = list(self.epub.segments)
        if not self.segments:
            raise LightNovelPipelineError(
                "No se encontró texto traducible en el EPUB (¿es un libro solo de imágenes?)."
            )
        self._emit_progress(5)

    def _estimate(self) -> None:
        assert self.epub is not None
        stats = epub_book_stats(self.epub)
        try:
            estimate = estimate_cost(self.config, stats)
        except Exception as exc:
            raise LightNovelPipelineError(
                f"No se pudo estimar el costo: {_clean_error(exc, self._secrets)}"
            ) from None
        self._estimated_usd = float(estimate.total_usd)
        self._log(
            f"Costo estimado antes de traducir: US${self._estimated_usd:.6f} "
            f"({stats.characters} caracteres, {stats.segments} segmentos)."
        )
        if (
            self.max_budget_usd is not None
            and self._estimated_usd > self.max_budget_usd + 1e-9
        ):
            raise LightNovelPipelineError(
                "El costo estimado "
                f"(US${self._estimated_usd:.6f}) supera el presupuesto máximo "
                f"(US${self.max_budget_usd:.6f}). Ajusta el presupuesto o elige un preset "
                "más económico."
            )

    def _analyze(self) -> None:
        setting = self._setting("analysis")
        if setting.method != "ai":
            self._log("Análisis: sin IA (se continúa sin biblia automática).")
            self._emit_progress(15)
            return
        text = "\n".join(segment.source_text for segment in self.segments)
        title = self.epub.title if self.epub is not None else ""
        self._log("Análisis: generando biblia de personajes, glosario y resumen…")
        self._check_cancel()
        engine = None
        try:
            engine = self._engine_for("analysis")

            def validate_analysis(result):
                data = result.data
                if not isinstance(data, AnalysisResult):
                    raise LightNovelPipelineError(
                        "El análisis devolvió un formato inesperado."
                    )
                return data

            data, _result = self._call_ai_with_retries(
                engine,
                "analysis",
                lambda: engine.analyze(text, title=title, max_tokens=2048),
                validate_analysis,
            )
            self.analysis = data
            self._log(
                f"Análisis listo: {len(data.characters)} personajes, "
                f"{len(data.glossary)} términos de glosario."
            )
        except BudgetExceededError:
            raise
        except _Cancelled:
            raise
        except Exception as exc:
            if engine is not None:
                self._account_engine_usage(engine, "analysis")
            if setting.fallback == "none":
                self._degraded = True
            self._warn(
                "El análisis con IA falló; se continúa sin biblia de personajes "
                f"({_clean_error(exc, self._secrets)})."
            )
        self._emit_progress(15)

    def _classify(self) -> None:
        setting = self._setting("classification")
        rules = classify_segments_rules(self.segments)
        for segment in self.segments:
            segment.category = rules.get(segment.id, segment.category)

        if setting.method == "rules":
            self._log("Clasificación: solo reglas.")
            self._emit_progress(22)
            return

        if setting.method == "rules_ai":
            candidates = select_ambiguous_for_rules_ai(self.segments)
            label = "reglas + IA (dudosos)"
        else:
            candidates = [
                segment
                for segment in self.segments
                if segment.category != CATEGORY_NO_TRANSLATE
            ]
            label = "IA"

        if not candidates:
            self._log(f"Clasificación: {label}; no hubo segmentos que enviar a IA.")
        else:
            self._log(f"Clasificación: {label}, {len(candidates)} segmentos.")
            engine = self._engine_for("classification")
            batches = _iter_batches(
                candidates,
                max_segments=CLASSIFICATION_BATCH_SEGMENTS,
                max_chars=CLASSIFICATION_BATCH_CHARS,
            )
            failed_batches = 0
            for batch in batches:
                self._check_cancel()
                try:
                    def validate_classification(result, batch=batch):
                        data = result.data
                        if not isinstance(data, dict):
                            raise LightNovelPipelineError(
                                "La clasificación IA devolvió un formato inesperado."
                            )
                        new_categories: Dict[int, str] = {}
                        for segment in batch:
                            category = data.get(segment.id)
                            if not (
                                isinstance(category, str)
                                and category
                                in (
                                    "dialogue",
                                    "monologue",
                                    "narration",
                                    "sfx",
                                    "no_translate",
                                )
                            ):
                                continue
                            # La IA no puede saltarse texto traducible: los
                            # títulos/encabezados suelen llegar como
                            # "no_translate", pero deben traducirse. Solo los
                            # segmentos sin contenido transcribible (reglas)
                            # quedan fuera.
                            rule_category = rules.get(segment.id, "narration")
                            if (
                                category == "no_translate"
                                and rule_category != "no_translate"
                            ):
                                category = rule_category
                            new_categories[segment.id] = category
                        if len(new_categories) != len(batch):
                            raise LightNovelPipelineError(
                                "La clasificación IA no cubrió "
                                f"{len(batch) - len(new_categories)} segmento(s)."
                            )
                        return new_categories

                    new_categories, _result = self._call_ai_with_retries(
                        engine,
                        "classification",
                        lambda batch=batch: engine.classify(
                            batch, analysis=self.analysis, max_tokens=2048
                        ),
                        validate_classification,
                    )
                    for segment in batch:
                        segment.category = new_categories[segment.id]
                except BudgetExceededError:
                    raise
                except _Cancelled:
                    raise
                except Exception as exc:
                    if engine is not None:
                        self._account_engine_usage(engine, "classification")
                    if self.stop_event is not None and getattr(
                        self.stop_event, "is_set", lambda: False
                    )():
                        raise _Cancelled()
                    failed_batches += 1
                    if setting.fallback == "none":
                        self._degraded = True
                    self._warn(
                        "La clasificación IA falló en un lote; se conservaron las "
                        f"categorías por reglas ({_clean_error(exc, self._secrets)})."
                    )
                self._emit_progress(22)
            self._log(
                f"Clasificación terminada con {failed_batches} lote(s) sin IA."
                if failed_batches
                else "Clasificación terminada."
            )

        self._emit_progress(25)

    def _chapter_text(self, chapter_index: int) -> str:
        texts = [
            segment.source_text
            for segment in self.segments
            if segment.chapter_index == chapter_index
        ]
        return "\n".join(texts)

    def _summarize_context(self) -> None:
        setting = self._setting("context")
        if setting.method != "ai":
            self._emit_progress(30)
            return
        engine = None
        try:
            engine = self._engine_for("context")
        except Exception as exc:
            self._degraded = True
            self._warn(
                "No se pudo preparar el contexto entre capítulos: "
                f"{_clean_error(exc, self._secrets)}."
            )
            self._emit_progress(30)
            return
        if self.epub is None:
            return
        previous = ""
        self._log("Contexto: resumiendo capítulos para los prompts de traducción…")
        for chapter in self.epub.chapters:
            self._check_cancel()
            text = self._chapter_text(chapter.index)
            if not text.strip():
                continue
            try:
                summary, _result = self._call_ai_with_retries(
                    engine,
                    "context",
                    lambda chapter=chapter, text=text, previous=previous: (
                        engine.summarize_context(
                            text,
                            title=chapter.title,
                            previous_summary=previous,
                            max_tokens=1024,
                        )
                    ),
                    lambda result: str(result.data or "").strip(),
                )
                if summary:
                    self.chapter_summaries[chapter.index] = summary
                    previous = summary
            except BudgetExceededError:
                raise
            except _Cancelled:
                raise
            except Exception as exc:
                self._account_engine_usage(engine, "context")
                if self.stop_event is not None and getattr(
                    self.stop_event, "is_set", lambda: False
                )():
                    raise _Cancelled()
                if setting.fallback == "none":
                    self._degraded = True
                self._warn(
                    f"No se pudo resumir el capítulo {chapter.index + 1}; se continúa "
                    f"sin ese contexto ({_clean_error(exc, self._secrets)})."
                )
        self._emit_progress(30)

    def _translation_context(self, chapter_index: int) -> str:
        parts = []
        summaries = [
            (index, summary)
            for index, summary in sorted(self.chapter_summaries.items())
            if index < chapter_index
        ]
        if summaries:
            parts.append("Resúmenes de capítulos anteriores:")
            for index, summary in summaries[-MAX_CHAPTER_SUMMARIES_IN_CONTEXT:]:
                parts.append(f"Capítulo {index + 1}: {summary}")
        text = "\n".join(parts)
        if len(text) > MAX_CONTEXT_CHARS:
            text = text[:MAX_CONTEXT_CHARS] + "…"
        return text

    def _google_translate(
        self,
        segments: Sequence[Segment],
        *,
        function: str,
        method: str,
        purpose_label: str,
    ) -> Tuple[int, int]:
        """Traduce con Google y asigna resultados; devuelve (aplicados, fallidos)."""
        if not segments:
            return 0, 0
        texts = [segment.source_text for segment in segments]
        stats = TranslationStats(total=len(texts))
        try:
            translated = translate_text_to_spanish(
                texts,
                logger=self._log,
                status_callback=self.thread_status_callback,
                stop_event=self.stop_event,
                model="Google",
                source_language=self.source_language,
                max_workers=self.max_workers,
                stats=stats,
            )
        except _Cancelled:
            raise
        except Exception as exc:
            if self.stop_event is not None and getattr(
                self.stop_event, "is_set", lambda: False
            )():
                raise _Cancelled()
            for segment in segments:
                segment.translation = None
                segment.error = _clean_error(exc, self._secrets)
            return 0, len(segments)
        if self.stop_event is not None and (
            getattr(self.stop_event, "is_set", lambda: False)() or stats.cancelled
        ):
            raise _Cancelled()
        applied = 0
        failed = 0
        for segment, source, result in zip(segments, texts, translated):
            value = (result or "").strip()
            if value and value != source.strip():
                segment.translation = value
                segment.method = method
                segment.error = None
                applied += 1
            else:
                segment.translation = None
                segment.error = "Google no devolvió una traducción distinta del original."
                failed += 1
        if stats.error:
            self._log(f"Google reportó un error durante {purpose_label}: {stats.error}")
        return applied, failed

    def _translate_google_function(self, function: str, segments: Sequence[Segment]) -> int:
        applied, failed = self._google_translate(
            segments,
            function=function,
            method="google",
            purpose_label=FUNCTION_LABELS.get(function, function),
        )
        self._log(
            f"{FUNCTION_LABELS.get(function, function)}: Google {applied} segmentos"
            + (f", {failed} fallidos." if failed else ".")
        )
        return failed

    def _translate_ai_function(self, function: str, segments: Sequence[Segment]) -> int:
        if not segments:
            return 0
        setting = self._setting(function)
        engine = self._engine_for(function)
        label = FUNCTION_LABELS.get(function, function)
        failures = 0
        total = len(segments)
        processed = 0
        skipped_batches = 0
        for chapter_index, batch in _chapter_batches(
            segments,
            max_segments=TRANSLATION_BATCH_SEGMENTS,
            max_chars=TRANSLATION_BATCH_CHARS,
        ):
            self._check_cancel()
            if all(
                segment.translation is not None or segment.error is not None
                for segment in batch
            ):
                processed += len(batch)
                failures += sum(
                    1
                    for segment in batch
                    if segment.translation is None and segment.error is not None
                )
                skipped_batches += 1
                self._emit_progress(
                    30 + int(45 * (processed / max(1, total)))
                )
                continue
            context = self._translation_context(chapter_index)

            def call_translation(batch=batch, context=context):
                return engine.translate(
                    batch,
                    analysis=self.analysis,
                    context=context,
                    max_tokens=4096,
                )

            def validate_translation(result, batch=batch):
                data = result.data
                if not isinstance(data, dict):
                    raise LightNovelPipelineError(
                        "La traducción IA devolvió un formato inesperado."
                    )
                values: Dict[int, str] = {}
                missing = []
                for segment in batch:
                    value = data.get(segment.id)
                    if isinstance(value, str) and value.strip():
                        values[segment.id] = value.strip()
                    else:
                        missing.append(segment)
                if missing:
                    raise LightNovelPipelineError(
                        f"La respuesta IA no cubrió {len(missing)} segmento(s)."
                    )
                return values

            try:
                values, _result = self._call_ai_with_retries(
                    engine, function, call_translation, validate_translation
                )
                for segment in batch:
                    segment.translation = values[segment.id]
                    segment.method = "ai"
                    segment.error = None
            except BudgetExceededError:
                raise
            except _Cancelled:
                raise
            except Exception as exc:
                if self.stop_event is not None and getattr(
                    self.stop_event, "is_set", lambda: False
                )():
                    raise _Cancelled()
                message = _clean_error(exc, self._secrets)
                if setting.fallback == "google":
                    self._warn(
                        f"{label} con IA falló en un lote; se usa Google como respaldo "
                        f"({message})."
                    )
                    fallback_applied, fallback_failed = self._google_translate(
                        batch,
                        function=function,
                        method="google_fallback",
                        purpose_label=label,
                    )
                    failures += fallback_failed
                    processed += len(batch)
                    self._log(
                        f"{label}: respaldo Google {fallback_applied}/{len(batch)} segmentos."
                    )
                else:
                    for segment in batch:
                        segment.translation = None
                        segment.error = message
                    failures += len(batch)
                    processed += len(batch)
                    self._warn(
                        f"{label} con IA falló en un lote y no tiene respaldo "
                        f"({message})."
                    )
                self._emit_progress(
                    30 + int(45 * (processed / max(1, total)))
                )
                self._save_checkpoint()
                continue
            processed += len(batch)
            self._emit_progress(30 + int(45 * (processed / max(1, total))))
            self._save_checkpoint()
        if skipped_batches:
            self._log(
                f"Checkpoint: {label}: {skipped_batches} lote(s) ya completados "
                "se reutilizaron."
            )
        self._log(f"{label}: IA {processed - failures}/{total} segmentos.")
        return failures

    def _translate(self) -> None:
        total_segments = [
            segment
            for segment in self.segments
            if segment.category != CATEGORY_NO_TRANSLATE
        ]
        for segment in self.segments:
            if segment.category == CATEGORY_NO_TRANSLATE:
                segment.method = "skip"
                segment.translation = None
        total = len(total_segments)
        if total == 0:
            raise LightNovelPipelineError("No hay segmentos traducibles tras la clasificación.")

        for function in ("voice", "narration"):
            segments = [
                segment
                for segment in total_segments
                if categories_for_function(segment.category) == function
            ]
            if not segments:
                continue
            setting = self._setting(function)
            if setting.method == "google":
                self._translate_google_function(function, segments)
            elif setting.method == "ai":
                self._translate_ai_function(function, segments)
            else:
                raise LightNovelPipelineError(
                    f"Método no soportado para {function}: {setting.method}"
                )
            self._emit_progress(75)

    def _apply_review_corrections(self, data: Any, batch: Sequence[Segment]) -> int:
        if not isinstance(data, dict):
            raise LightNovelPipelineError("La revisión IA devolvió un formato inesperado.")
        corrected = 0
        by_id = {segment.id: segment for segment in batch}
        for raw_id, value in data.items():
            try:
                segment_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            segment = by_id.get(segment_id)
            if segment is not None and isinstance(value, str) and value.strip():
                segment.translation = value.strip()
                corrected += 1
        return corrected

    def _review_names(self) -> None:
        setting = self._setting("name_review")
        method = setting.method
        translated = [
            segment
            for segment in self.segments
            if segment.category != CATEGORY_NO_TRANSLATE
            and segment.translation is not None
        ]
        if method != "off":
            self.findings.extend(review_names_rules(self.segments, self.analysis))
        if method in ("rules_ai", "ai") and translated:
            if method == "rules_ai":
                candidates = select_segments_containing_terms(
                    translated, self.analysis
                )
            else:
                candidates = translated
            if candidates:
                self._log(
                    f"Revisión de nombres: IA sobre {len(candidates)} segmentos."
                )
                try:
                    engine = self._engine_for("name_review")
                except Exception as exc:
                    if setting.fallback == "none":
                        self._degraded = True
                    self._warn(
                        "No se pudo preparar la revisión de nombres con IA: "
                        f"{_clean_error(exc, self._secrets)}."
                    )
                    engine = None
                if engine is not None:
                    batches = _iter_batches(
                        candidates,
                        max_segments=REVIEW_BATCH_SEGMENTS,
                        max_chars=REVIEW_BATCH_CHARS,
                    )
                    corrected_total = 0
                    for batch in batches:
                        self._check_cancel()
                        try:
                            corrected, _result = self._call_ai_with_retries(
                                engine,
                                "name_review",
                                lambda batch=batch: engine.review_names(
                                    batch, analysis=self.analysis, max_tokens=4096
                                ),
                                lambda result, batch=batch: (
                                    self._apply_review_corrections(
                                        result.data, batch
                                    )
                                ),
                            )
                            corrected_total += corrected
                        except BudgetExceededError:
                            raise
                        except _Cancelled:
                            raise
                        except Exception as exc:
                            self._account_engine_usage(engine, "name_review")
                            if self.stop_event is not None and getattr(
                                self.stop_event, "is_set", lambda: False
                            )():
                                raise _Cancelled()
                            if setting.fallback == "none":
                                self._degraded = True
                            self._warn(
                                "La revisión de nombres con IA falló; se conservan las "
                                f"traducciones actuales ({_clean_error(exc, self._secrets)})."
                            )
                            break
                    self._log(
                        f"Revisión de nombres: {corrected_total} segmento(s) corregido(s)."
                    )
            else:
                self._log("Revisión de nombres: no hubo candidatos con términos del glosario.")
        elif method == "rules":
            self._log("Revisión de nombres: solo reglas/glosario.")
        if method != "off":
            # Refresca los hallazgos con el texto final (tras correcciones IA)
            # para no reportar avisos ya resueltos.
            self.findings = [
                finding
                for finding in self.findings
                if finding.function != "name_review"
            ] + review_names_rules(self.segments, self.analysis)
        self._emit_progress(80)

    def _run_qa(self) -> None:
        setting = self._setting("qa")
        after_rules = qa_rules(
            self.segments,
            source_language=self.source_language,
            analysis=self.analysis,
        )
        self.findings = [
            finding for finding in self.findings if finding.function != "qa"
        ] + after_rules
        method = setting.method
        if method in ("rules_ai_sample", "rules_ai_full"):
            translated = [
                segment
                for segment in self.segments
                if segment.category != CATEGORY_NO_TRANSLATE
                and segment.translation is not None
            ]
            candidates = (
                select_sample(translated)
                if method == "rules_ai_sample"
                else translated
            )
            if candidates:
                self._log(f"QA: IA sobre {len(candidates)} segmentos.")
                try:
                    engine = self._engine_for("qa")
                except Exception as exc:
                    if setting.fallback == "none":
                        self._degraded = True
                    self._warn(
                        "No se pudo preparar el QA con IA: "
                        f"{_clean_error(exc, self._secrets)}."
                    )
                    engine = None
                if engine is not None:
                    batches = _iter_batches(
                        candidates,
                        max_segments=REVIEW_BATCH_SEGMENTS,
                        max_chars=REVIEW_BATCH_CHARS,
                    )
                    corrected_total = 0
                    for batch in batches:
                        self._check_cancel()
                        try:
                            corrected, _result = self._call_ai_with_retries(
                                engine,
                                "qa",
                                lambda batch=batch: engine.review_qa(
                                    batch, analysis=self.analysis, max_tokens=4096
                                ),
                                lambda result, batch=batch: (
                                    self._apply_review_corrections(
                                        result.data, batch
                                    )
                                ),
                            )
                            corrected_total += corrected
                        except BudgetExceededError:
                            raise
                        except _Cancelled:
                            raise
                        except Exception as exc:
                            self._account_engine_usage(engine, "qa")
                            if self.stop_event is not None and getattr(
                                self.stop_event, "is_set", lambda: False
                            )():
                                raise _Cancelled()
                            if setting.fallback == "none":
                                self._degraded = True
                            self._warn(
                                "El QA con IA falló; se conservan las traducciones "
                                f"actuales ({_clean_error(exc, self._secrets)})."
                            )
                            break
                    self._log(f"QA: {corrected_total} segmento(s) corregido(s) por IA.")
                    after_rules = qa_rules(
                        self.segments,
                        source_language=self.source_language,
                        analysis=self.analysis,
                    )
                    self.findings = [
                        finding for finding in self.findings if finding.function != "qa"
                    ] + after_rules
        else:
            self._log("QA: solo reglas deterministas.")
        self._emit_progress(88)

    def _metadata_google(self, title: str, toc_titles: List[str]) -> Tuple[Optional[str], List[str]]:
        texts = ([title] if title else []) + toc_titles
        if not texts:
            return None, []
        translated = self._google_translate_plain(texts, "metadatos")
        if title:
            new_title = translated[0] if translated else title
            new_toc = translated[1:] if len(translated) > 1 else toc_titles
        else:
            new_title = None
            new_toc = translated if translated else toc_titles
        return new_title, new_toc

    def _google_translate_plain(self, texts: Sequence[str], purpose_label: str) -> List[str]:
        non_empty = [(index, text) for index, text in enumerate(texts) if (text or "").strip()]
        if not non_empty:
            return list(texts)
        try:
            results = translate_text_to_spanish(
                [text for _, text in non_empty],
                logger=self._log,
                status_callback=self.thread_status_callback,
                stop_event=self.stop_event,
                model="Google",
                source_language=self.source_language,
                stats=TranslationStats(total=len(non_empty)),
            )
        except _Cancelled:
            raise
        except Exception as exc:
            if self.stop_event is not None and getattr(
                self.stop_event, "is_set", lambda: False
            )():
                raise _Cancelled()
            self._warn(
                f"Google falló al traducir {purpose_label}: "
                f"{_clean_error(exc, self._secrets)}."
            )
            return list(texts)
        output = list(texts)
        for position, (original_index, original) in enumerate(non_empty):
            value = (results[position] or "").strip() if position < len(results) else ""
            output[original_index] = value or original
        return output

    def _translate_metadata(self) -> None:
        assert self.epub is not None
        setting = self._setting("metadata")
        method = setting.method
        title = self.epub.title or ""
        toc_titles = [entry.source_title for entry in self.epub.toc_entries]
        new_title: Optional[str] = None
        new_toc: Optional[List[str]] = None
        if method == "keep":
            self._log("Metadatos: se conservan título e índice.")
        elif method == "google":
            self._log("Metadatos: traduciendo título e índice con Google…")
            new_title, new_toc = self._metadata_google(title, toc_titles)
        elif method == "ai":
            if not title.strip() and not toc_titles:
                self._log("Metadatos: no hay título ni índice que traducir.")
                engine = None
            else:
                engine = self._engine_for("metadata")
                self._log("Metadatos: traduciendo título e índice con IA…")
            self._check_cancel()
            try:
                if engine is None:
                    self._metadata_title = None
                    self._metadata_toc = None
                    apply_metadata(self.epub, language="es")
                    self._emit_progress(93)
                    return

                def validate_metadata(result, toc_titles=toc_titles):
                    data = result.data
                    if not isinstance(data, dict):
                        raise LightNovelPipelineError(
                            "Los metadatos IA devolvieron un formato inesperado."
                        )
                    candidate_title = data.get("title")
                    candidate_toc = data.get("toc")
                    if candidate_title is not None and not isinstance(
                        candidate_title, str
                    ):
                        raise LightNovelPipelineError("Título IA inválido.")
                    if candidate_toc is not None and (
                        not isinstance(candidate_toc, list)
                        or len(candidate_toc) != len(toc_titles)
                    ):
                        raise LightNovelPipelineError(
                            "Índice IA inválido o incompleto."
                        )
                    return candidate_title, candidate_toc

                (candidate_title, candidate_toc), _result = (
                    self._call_ai_with_retries(
                        engine,
                        "metadata",
                        lambda: engine.translate_metadata(
                            title, toc_titles, max_tokens=2048
                        ),
                        validate_metadata,
                    )
                )
                if (
                    title
                    and isinstance(candidate_title, str)
                    and candidate_title.strip()
                ):
                    new_title = candidate_title.strip()
                if isinstance(candidate_toc, list):
                    new_toc = [
                        str(value).strip() if str(value or "").strip() else original
                        for value, original in zip(candidate_toc, toc_titles)
                    ]
                self._log("Metadatos: IA aplicada.")
            except BudgetExceededError:
                raise
            except _Cancelled:
                raise
            except Exception as exc:
                if engine is not None:
                    self._account_engine_usage(engine, "metadata")
                if self.stop_event is not None and getattr(
                    self.stop_event, "is_set", lambda: False
                )():
                    raise _Cancelled()
                message = _clean_error(exc, self._secrets)
                self._warn(f"Los metadatos con IA fallaron ({message}).")
                if setting.fallback == "google":
                    self._log("Metadatos: usando Google como respaldo…")
                    new_title, new_toc = self._metadata_google(title, toc_titles)
                else:
                    if setting.fallback == "none":
                        self._degraded = True
                    self._log("Metadatos: se conservan los originales.")
        else:
            raise LightNovelPipelineError(f"Método de metadatos no soportado: {method}")

        apply_metadata(
            self.epub,
            title=new_title,
            toc_titles=(
                {entry.index: new_toc[position] for position, entry in enumerate(self.epub.toc_entries)}
                if new_toc is not None
                else None
            ),
            language="es",
        )
        self._metadata_title = new_title
        self._metadata_toc = list(new_toc) if new_toc is not None else None
        self._emit_progress(93)

    # -- fases reanudables ---------------------------------------------------
    def _phase_analysis(self) -> None:
        if self._phase_done.get("analysis"):
            self._log("Checkpoint: análisis reutilizado.")
            self._emit_progress(15)
            return
        self._analyze()
        self._phase_done["analysis"] = True
        self._save_checkpoint()

    def _phase_classification(self) -> None:
        if self._phase_done.get("classification"):
            self._log("Checkpoint: clasificación reutilizada.")
            self._emit_progress(25)
            return
        self._classify()
        self._phase_done["classification"] = True
        self._save_checkpoint()

    def _phase_context(self) -> None:
        if self._phase_done.get("context"):
            self._log("Checkpoint: contexto reutilizado.")
            self._emit_progress(30)
            return
        self._summarize_context()
        self._phase_done["context"] = True
        self._save_checkpoint()

    def _phase_translation(self) -> None:
        if self._phase_done.get("translation"):
            self._log("Checkpoint: traducción reutilizada.")
            self._emit_progress(75)
            return
        self._translate()
        self._phase_done["translation"] = True
        self._save_checkpoint()

    def _phase_name_review(self) -> None:
        if self._phase_done.get("name_review"):
            self._log("Checkpoint: revisión de nombres reutilizada.")
            self._emit_progress(80)
            return
        self._review_names()
        self._phase_done["name_review"] = True
        self._save_checkpoint()

    def _phase_qa(self) -> None:
        if self._phase_done.get("qa"):
            self._log("Checkpoint: QA reutilizado.")
            self._emit_progress(88)
            return
        self._run_qa()
        self._phase_done["qa"] = True
        self._save_checkpoint()

    def _phase_metadata(self) -> None:
        if self._phase_done.get("metadata"):
            self._apply_checkpoint_metadata()
            self._log("Checkpoint: metadatos reutilizados.")
            self._emit_progress(93)
            return
        self._translate_metadata()
        self._phase_done["metadata"] = True
        self._save_checkpoint()

    def _apply_and_write(self) -> LightNovelOutcome:
        assert self.epub is not None
        self._check_cancel()
        translations = {
            segment.id: segment.translation
            for segment in self.segments
            if segment.category != CATEGORY_NO_TRANSLATE
            and segment.translation is not None
        }
        applied_ids = set(
            apply_translations(self.epub, translations)  # type: ignore[arg-type]
        )
        total_segments = [
            segment
            for segment in self.segments
            if segment.category != CATEGORY_NO_TRANSLATE
        ]
        failed_ids = {
            segment.id
            for segment in total_segments
            if segment.id not in applied_ids
        }
        total = len(total_segments)
        failed = len(failed_ids)
        self._log(
            f"Aplicadas {len(applied_ids)} traducciones de {total} segmentos "
            f"({failed} sin aplicar)."
        )
        if total == 0:
            raise LightNovelPipelineError("No hay texto traducible que guardar.")
        if failed and (failed >= total or failed / total >= 0.5):
            raise LightNovelPipelineError(
                f"Demasiados segmentos sin traducir ({failed}/{total}); no se guardó el EPUB."
            )
        self._check_cancel()
        self._log(f"Guardando EPUB traducido en {self.output_path}…")
        try:
            write_light_novel_epub(
                self.epub, self.output_path, logger=self._log
            )
        except Exception as exc:
            raise LightNovelPipelineError(
                f"No se pudo escribir el EPUB: {_clean_error(exc, self._secrets)}"
            ) from None
        self._merge_epub_warnings()
        self._emit_progress(100)
        status = STATUS_PARTIAL if (failed or self._degraded) else STATUS_DONE
        degraded_error = None
        if failed:
            self._warn(
                f"Se guardó el EPUB parcialmente: {failed}/{total} segmentos sin traducir."
            )
        if self._degraded:
            degraded_error = (
                "Se guardó el EPUB en modo degradado: fallaron funciones de IA "
                "sin respaldo; revisa las advertencias."
            )
            self._warn(degraded_error)
        return self._outcome(
            status,
            total=total,
            failed=failed,
            applied=len(applied_ids),
            output_path=self.output_path,
            error=degraded_error,
        )

    # -- ejecución ----------------------------------------------------------
    def _outcome(
        self,
        status: str,
        *,
        error: Optional[str] = None,
        total: int = 0,
        failed: int = 0,
        applied: int = 0,
        output_path: Optional[str] = None,
    ) -> LightNovelOutcome:
        self._merge_epub_warnings()
        return LightNovelOutcome(
            status=status,
            output_path=output_path,
            total=total,
            failed=failed,
            applied=applied,
            error=error,
            warnings=list(self.warnings),
            findings=[finding.to_dict() for finding in self.findings],
            report=self.ledger.report(self._estimated_usd),
        )

    def _log_report(self) -> None:
        if self._report_logged:
            return
        self._report_logged = True
        report = self.ledger.report(self._estimated_usd)
        if report.calls:
            self._log(
                f"Uso real de IA: {report.calls} llamadas, "
                f"{report.input_tokens} tokens de entrada, "
                f"{report.output_tokens} de salida; costo estimado "
                f"US${report.total_usd:.6f}."
            )
            for function in FUNCTIONS:
                cost = report.by_function_usd.get(function)
                if cost:
                    self._log(
                        f"  - {FUNCTION_LABELS.get(function, function)}: "
                        f"US${cost:.6f} ({report.by_function_calls.get(function, 0)} llamadas)"
                    )
        else:
            self._log("Uso real de IA: 0 llamadas (sin costo de IA).")
        if report.max_budget_usd is not None:
            self._log(
                f"Presupuesto máximo: US${report.max_budget_usd:.6f}; "
                f"gastado: US${report.total_usd:.6f}."
            )
        if self.warnings:
            self._log(f"Advertencias del proceso: {len(self.warnings)}.")
            for warning in self.warnings[:MAX_REPORTED_FINDINGS]:
                self._log(f"  - {warning[:300]}")
            if len(self.warnings) > MAX_REPORTED_FINDINGS:
                self._log(
                    f"  - … y {len(self.warnings) - MAX_REPORTED_FINDINGS} advertencia(s) más."
                )
        if self.findings:
            errors = sum(1 for item in self.findings if item.severity == "error")
            warnings = sum(1 for item in self.findings if item.severity == "warning")
            self._log(
                f"Hallazgos de revisión/QA: {errors} error(es), {warnings} aviso(s)."
            )
            for item in self.findings[:MAX_REPORTED_FINDINGS]:
                self._log(f"  - [{item.severity}] segmento {item.segment_id}: {item.message}")
            if len(self.findings) > MAX_REPORTED_FINDINGS:
                self._log(
                    f"  - … y {len(self.findings) - MAX_REPORTED_FINDINGS} hallazgo(s) más."
                )

    def run(self) -> LightNovelOutcome:
        try:
            self.config.validate()
            self._check_cancel()
            self._check_required_providers()
            if self.google_rate_delay is not None:
                set_google_rate_delay(self.google_rate_delay)
            self._extract()
            self._check_cancel()
            self._estimate()
            self._check_cancel()
            self._prepare_checkpoint()
            self._load_checkpoint()
            self._phase_analysis()
            self._phase_classification()
            self._phase_context()
            self._phase_translation()
            self._phase_name_review()
            self._phase_qa()
            self._phase_metadata()
            outcome = self._apply_and_write()
            self._delete_checkpoint()
        except _Cancelled:
            self._log("Traducción cancelada por el usuario; no se guarda el EPUB.")
            outcome = self._outcome(
                STATUS_CANCELLED, error="Cancelado por el usuario"
            )
        except BudgetExceededError as exc:
            outcome = self._outcome(
                STATUS_FAILED, error=_clean_error(exc, self._secrets)
            )
        except LightNovelPipelineError as exc:
            outcome = self._outcome(
                STATUS_FAILED, error=_clean_error(exc, self._secrets)
            )
        except Exception as exc:
            outcome = self._outcome(
                STATUS_FAILED,
                error=(
                    f"Error inesperado ({type(exc).__name__}): "
                    f"{_clean_error(exc, self._secrets)}"
                ),
            )
        finally:
            self._log_report()
        if (
            outcome.status in (STATUS_CANCELLED, STATUS_FAILED)
            and self._checkpoint_enabled
            and self._checkpoint_path is not None
            and self._checkpoint_path.exists()
        ):
            self._log(
                "Checkpoint conservado: al repetir esta novela con la misma "
                "configuración se reutilizará el progreso ya pagado."
            )
        return outcome


def run_light_novel_translation(
    file_path: str,
    output_path: str,
    config: LightNovelConfig,
    *,
    provider_credentials: Mapping[str, str],
    provider_base_urls: Optional[Mapping[str, str]] = None,
    max_budget_usd: Optional[float] = None,
    source_language: str = "Japanese",
    logger: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    thread_status_callback: Optional[Callable[[dict], None]] = None,
    stop_event: Optional[object] = None,
    ai_engine_factory: Optional[Callable[[Any, str, str], Any]] = None,
    google_rate_delay: Optional[float] = None,
    max_workers: Optional[int] = None,
    checkpoint_dir: Optional[str] = None,
) -> LightNovelOutcome:
    """Ejecuta el modo novela ligera sobre un EPUB.

    ``provider_credentials``/``provider_base_urls`` contienen secretos en
    memoria; los mensajes de log/error nunca los incluyen. El EPUB de salida
    solo se reemplaza al final, tras escribir un temporal y validarlo.
    Si ``checkpoint_dir`` no es ``None``, el progreso se guarda en esa carpeta
    y se reanuda automáticamente cuando el EPUB y la configuración coinciden.
    """
    runner = _Runner(
        file_path,
        output_path,
        config,
        provider_credentials=provider_credentials,
        provider_base_urls=provider_base_urls,
        max_budget_usd=max_budget_usd,
        source_language=source_language,
        logger=logger,
        progress_callback=progress_callback,
        thread_status_callback=thread_status_callback,
        stop_event=stop_event,
        ai_engine_factory=ai_engine_factory,
        google_rate_delay=google_rate_delay,
        max_workers=max_workers,
        checkpoint_dir=checkpoint_dir,
    )
    return runner.run()


__all__ = [
    "BudgetExceededError",
    "LightNovelOutcome",
    "LightNovelPipelineError",
    "LightNovelReport",
    "run_light_novel_translation",
]

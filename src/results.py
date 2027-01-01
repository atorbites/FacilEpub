"""Resultados estructurados de las traducciones (Ola 1).

Centraliza los estados posibles de una traducción para que la GUI y el CLI
puedan informar con honestidad: ``done``, ``partial``, ``cancelled`` o
``failed``. Un proceso solo puede presentarse como exitoso si el archivo de
salida se escribió y se validó.
"""
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STATUS_DONE = "done"
STATUS_PARTIAL = "partial"
STATUS_CANCELLED = "cancelled"
STATUS_FAILED = "failed"

# Si falla al menos esta fracción de los segmentos, no se guarda la salida.
FAILURE_ABORT_RATIO = 0.5

STATUS_LABELS = {
    STATUS_DONE: "Completado",
    STATUS_PARTIAL: "Parcial",
    STATUS_CANCELLED: "Cancelado",
    STATUS_FAILED: "Error",
}


@dataclass
class TranslationStats:
    """Estadísticas que el traductor rellena mientras trabaja."""

    total: int = 0
    failed: int = 0
    cancelled: bool = False
    error: Optional[str] = None
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def record_failure(self, count: int = 1) -> None:
        with self._lock:
            self.failed += count

    @property
    def failure_ratio(self) -> float:
        return (self.failed / self.total) if self.total else 0.0


def status_from_stats(stats: TranslationStats, cancelled: bool = False) -> str:
    """Clasifica una traducción a partir de sus estadísticas."""
    if cancelled or stats.cancelled:
        return STATUS_CANCELLED
    if stats.error:
        return STATUS_FAILED
    if stats.failed <= 0:
        return STATUS_DONE
    if (
        stats.total <= 0
        or stats.failed >= stats.total
        or stats.failure_ratio >= FAILURE_ABORT_RATIO
    ):
        return STATUS_FAILED
    return STATUS_PARTIAL


@dataclass
class TranslationOutcome:
    """Resultado de traducir un EPUB o de crear un EPUB desde textos."""

    status: str = STATUS_FAILED
    output_path: Optional[str] = None
    total: int = 0
    failed: int = 0
    error: Optional[str] = None


@dataclass
class FileResult:
    """Resultado de un archivo dentro de un lote de la GUI."""

    input_path: str
    status: str = STATUS_FAILED
    output_path: Optional[str] = None
    error: Optional[str] = None
    total: int = 0
    failed: int = 0
    copies: List[str] = field(default_factory=list)
    failures: List[Dict[str, Any]] = field(default_factory=list)
    checkpoint_path: Optional[str] = None


@dataclass
class BatchResult:
    """Resultado agregado de un lote de archivos."""

    status: str = STATUS_FAILED
    files: List[FileResult] = field(default_factory=list)
    cancelled: bool = False
    error: Optional[str] = None

    def count(self, status: str) -> int:
        return sum(1 for f in self.files if f.status == status)

    def combine_status(self) -> str:
        if self.count(STATUS_CANCELLED) > 0:
            return STATUS_CANCELLED
        if self.files and all(f.status == STATUS_DONE for f in self.files):
            return STATUS_DONE
        if any(f.status in (STATUS_DONE, STATUS_PARTIAL) for f in self.files):
            return STATUS_PARTIAL
        return STATUS_FAILED


def _details(items: List[FileResult], limit: int = 6) -> str:
    lines = []
    for f in items[:limit]:
        name = Path(f.input_path).name if f.input_path else "?"
        reason = (f.error or "").strip()
        lines.append(f"• {name}: {reason}" if reason else f"• {name}")
    if len(items) > limit:
        lines.append(f"• … y {len(items) - limit} archivo(s) más")
    return "\n".join(lines)


def summarize_batch(result: BatchResult) -> Tuple[str, str, str]:
    """Devuelve (nivel, título, mensaje) para mostrar al usuario.

    Nivel: ``success`` solo si todo salió bien, ``info`` para cancelaciones
    y ``warning`` para resultados parciales o fallidos.
    """
    done = [f for f in result.files if f.status == STATUS_DONE]
    partial = [f for f in result.files if f.status == STATUS_PARTIAL]
    cancelled = [f for f in result.files if f.status == STATUS_CANCELLED]
    failed = [f for f in result.files if f.status == STATUS_FAILED]

    if result.status == STATUS_CANCELLED:
        msg = "Traducción cancelada."
        saved = len(done) + len(partial)
        if saved:
            msg += f" Se guardaron {saved} archivo(s) antes de cancelar."
        msg += (
            " El archivo en curso no se guardó y las traducciones anteriores "
            "no se modificaron."
        )
        return ("info", "FacilEpub", msg)

    if result.status == STATUS_DONE:
        if done:
            msg = (
                "¡Listo! Traducción completada con éxito: "
                f"{len(done)} archivo(s) guardado(s) y verificado(s)."
            )
        else:
            msg = "¡Listo! Traducción completada con éxito."
        return ("success", "FacilEpub", msg)

    if result.status == STATUS_PARTIAL:
        title = "Traducción completada con advertencias"
        saved = len(done) + len(partial)
        problems = partial + failed + cancelled
        body = _details(problems)
        if result.error:
            body = f"{result.error}\n{body}".strip()
        msg = f"Se guardaron {saved} archivo(s), pero hubo problemas en otros:"
        if body:
            msg += f"\n{body}"
        return ("warning", title, msg)

    # failed
    title = "No se pudo completar la traducción"
    body = _details(failed + partial + cancelled)
    if result.error:
        body = f"{result.error}\n{body}".strip()
    if not body:
        body = "Error desconocido."
    return ("warning", title, f"No se guardó ningún archivo nuevo.\n{body}")

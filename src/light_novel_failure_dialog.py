"""Diálogo de control de fallos del modo novela ligera.

Muestra por qué fallaron los lotes de IA y permite al usuario reintentar solo
los segmentos que quedaron sin traducir, con la misma configuración, con otra
configuración o con Google. No contiene claves de API.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

ACTION_RETRY_SAME = "retry_same"
ACTION_RETRY_CONFIG = "retry_config"
ACTION_RETRY_GOOGLE = "retry_google"
ACTION_CLOSE = "close"


def _format_ids(ids: List[int], limit: int = 16) -> str:
    shown = ", ".join(str(item) for item in ids[:limit])
    if len(ids) > limit:
        shown += f" … (+{len(ids) - limit})"
    return shown


def format_failure_report(failures: List[Dict[str, Any]]) -> str:
    """Texto legible para el diálogo (y para logs de soporte)."""
    entries = [item for item in (failures or []) if isinstance(item, dict)]
    retryable = [item for item in entries if item.get("retryable")]
    lines: List[str] = []
    if retryable:
        total = sum(
            int(item.get("count") or len(item.get("segment_ids") or []))
            for item in retryable
        )
        lines.append(
            f"Hay {len(retryable)} lote(s) fallido(s) con {total} segmento(s) "
            "sin traducir. Puedes reintentarlos sin volver a pagar lo que ya "
            "está traducido."
        )
    else:
        lines.append(
            "No quedaron segmentos sin traducir por fallos de IA reintentables. "
            "Se muestran los avisos de funciones auxiliares."
        )
    lines.append("")
    for item in entries:
        kind = "Reintentable" if item.get("retryable") else "Informativo"
        label = item.get("function_label") or item.get("function") or "Función"
        ids = [int(value) for value in (item.get("segment_ids") or [])]
        count = int(item.get("count") or len(ids))
        reason = str(item.get("reason") or "sin detalle")
        error_label = item.get("error_label") or item.get("error_type") or "error"
        attempts = item.get("attempts")
        lines.append(f"[{kind}] {label} — {count} segmento(s)")
        lines.append(f"  Motivo: {reason}")
        attempt_text = f"; intentos: {attempts}" if attempts else ""
        lines.append(f"  Tipo: {error_label}{attempt_text}")
        if ids:
            lines.append(f"  Ids: {_format_ids(ids)}")
        lines.append("")
    lines.append(
        "Reintentar solo envía de nuevo los segmentos sin traducir. Las fases "
        "ya completadas (análisis, clasificación, contexto, revisión de nombres, "
        "QA y metadatos) se conservan. Cada llamada de IA consume tokens y "
        "cuenta para el presupuesto."
    )
    return "\n".join(lines)


class LightNovelFailureDialog(QDialog):
    """Diálogo modal de resultados fallidos con acciones de reintento."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        failures: Optional[List[Dict[str, Any]]] = None,
        *,
        title: str = "Control de fallos — novela ligera",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(780, 520)
        self.failures = list(failures or [])
        self.action = ACTION_CLOSE

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Estos son los fallos de la última ejecución. Revisa el motivo y "
            "elige cómo continuar."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlainText(format_failure_report(self.failures))
        self.detail.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(self.detail, 1)

        has_retryable = any(item.get("retryable") for item in self.failures)
        buttons = QHBoxLayout()
        self.retry_same_button = QPushButton("Reintentar con la misma configuración")
        self.retry_same_button.setToolTip(
            "Solo se reenvían los segmentos sin traducir con el mismo modelo."
        )
        self.retry_config_button = QPushButton("Reintentar con otra configuración…")
        self.retry_config_button.setToolTip(
            "Abre la configuración para cambiar modelo, proveedor o respaldo y "
            "reintentar solo lo fallido."
        )
        self.retry_google_button = QPushButton("Usar Google para los fallidos")
        self.retry_google_button.setToolTip(
            "Traduce los segmentos fallidos con Google (gratuito). El resto del "
            "libro conserva sus traducciones."
        )
        close_button = QPushButton("Dejar como está")
        close_button.setToolTip("Cierra el diálogo y conserva el EPUB parcial.")

        self.retry_same_button.clicked.connect(
            lambda: self._choose(ACTION_RETRY_SAME)
        )
        self.retry_config_button.clicked.connect(
            lambda: self._choose(ACTION_RETRY_CONFIG)
        )
        self.retry_google_button.clicked.connect(
            lambda: self._choose(ACTION_RETRY_GOOGLE)
        )
        close_button.clicked.connect(lambda: self._choose(ACTION_CLOSE))

        for button in (self.retry_same_button, self.retry_config_button):
            button.setEnabled(bool(has_retryable))
            buttons.addWidget(button)
        self.retry_google_button.setEnabled(bool(has_retryable))
        buttons.addWidget(self.retry_google_button)
        buttons.addStretch(1)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

    def _choose(self, action: str) -> None:
        self.action = action
        self.accept()


__all__ = [
    "ACTION_CLOSE",
    "ACTION_RETRY_CONFIG",
    "ACTION_RETRY_GOOGLE",
    "ACTION_RETRY_SAME",
    "LightNovelFailureDialog",
    "format_failure_report",
]

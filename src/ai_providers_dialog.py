"""Diálogo para configurar proveedores de IA por API.

Proveedores incluidos: DeepSeek, Gemini y Alibaba Cloud (Qwen). Las claves se
guardan en un SecretStore cifrado (DPAPI en Windows); este diálogo nunca
muestra la clave completa ni la escribe en logs.
"""
from __future__ import annotations

import copy
import csv
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .ai_catalog import PROVIDER_SPECS
from .ai_providers import create_ai_client

PROVIDER_ORDER = ("deepseek", "gemini", "alibaba")
FILE_DIALOG_OPTIONS = QFileDialog.Option.DontUseNativeDialog


def parse_plain_key_file(path: str) -> str:
    """Lee una clave de un archivo de texto (primera línea no vacía)."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for line in text.splitlines():
        value = line.strip().strip('"').strip("'")
        if value:
            return value
    return ""


def parse_alibaba_csv(path: str) -> Dict[str, str]:
    """Extrae apiKey y URL compatible de un CSV exportado por Alibaba.

    El archivo suele tener filas ``clave,valor``. Se ignoran las claves
    desconocidas; nunca se imprimen valores.
    """
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    result: Dict[str, str] = {}
    reader = csv.reader(raw.splitlines())
    for row in reader:
        if not row:
            continue
        key = row[0].strip()
        value = row[1].strip() if len(row) > 1 else ""
        if key == "apiKey":
            result["api_key"] = value
        elif key == "openAiCompatible":
            result["base_url"] = value
        elif key == "workspaceName":
            result["workspace_name"] = value
    return result


def _safe_error_text(exc: BaseException, secret: str = "", limit: int = 300) -> str:
    """Texto de error corto y sin la clave (para etiquetas, nunca logs)."""
    message = str(exc) or type(exc).__name__
    if secret:
        message = message.replace(secret, "***")
    if len(message) > limit:
        message = message[:limit] + "…"
    return message


class _ProviderCard:
    """Widgets de un proveedor dentro del diálogo."""

    def __init__(self, provider: str, spec: Any, dialog: "AIProvidersDialog"):
        self.provider = provider
        self.spec = spec
        self.dialog = dialog
        self.group = QGroupBox(spec.label)

        layout = QVBoxLayout(self.group)
        layout.setSpacing(6)

        self.key_status = QLabel("")
        self.key_status.setWordWrap(True)
        layout.addWidget(self.key_status)

        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("API key:"))
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setClearButtonEnabled(True)
        self.key_edit.setPlaceholderText("Pega una clave nueva (no se muestra después de guardar)")
        key_row.addWidget(self.key_edit, 1)

        self.import_btn = QPushButton("Importar archivo…")
        self.import_btn.setToolTip(
            "Importa la clave desde un archivo de texto"
            + (" o desde el CSV de Alibaba" if provider == "alibaba" else "")
        )
        self.import_btn.clicked.connect(lambda _=False, p=provider: dialog._import_provider(p))
        key_row.addWidget(self.import_btn)
        layout.addLayout(key_row)

        self.base_url_edit: Optional[QLineEdit] = None
        if spec.requires_base_url:
            url_row = QHBoxLayout()
            url_row.addWidget(QLabel("Base URL:"))
            self.base_url_edit = QLineEdit()
            self.base_url_edit.setPlaceholderText(
                "URL OpenAI-compatible del workspace; p.ej. https://ws-....ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
            )
            self.base_url_edit.setToolTip(
                "Copia 'openAiCompatible' del CSV de Alibaba o la URL de tu workspace."
            )
            url_row.addWidget(self.base_url_edit, 1)
            layout.addLayout(url_row)

        self.test_status = QLabel("")
        self.test_status.setWordWrap(True)
        layout.addWidget(self.test_status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.test_btn = QPushButton("Probar conexión")
        self.test_btn.clicked.connect(lambda _=False, p=provider: dialog._test_provider(p))
        self.save_btn = QPushButton("Guardar")
        self.save_btn.clicked.connect(lambda _=False, p=provider: dialog._save_provider(p))
        self.delete_btn = QPushButton("Eliminar clave")
        self.delete_btn.clicked.connect(lambda _=False, p=provider: dialog._delete_provider(p))
        buttons.addWidget(self.test_btn)
        buttons.addWidget(self.save_btn)
        buttons.addWidget(self.delete_btn)
        layout.addLayout(buttons)

    def set_busy(self, busy: bool) -> None:
        for widget in (self.import_btn, self.test_btn, self.save_btn, self.delete_btn):
            widget.setEnabled(not busy)


class AIProvidersDialog(QDialog):
    """Configura las API keys y URLs de los proveedores de IA."""

    test_finished = Signal(str, bool, str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        secret_store: Any = None,
        provider_settings: Optional[Dict[str, Any]] = None,
        settings_changed_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Proveedores de IA")
        self.setModal(True)
        self.resize(820, 650)

        self.secret_store = secret_store
        self._settings: Dict[str, Any] = copy.deepcopy(provider_settings or {})
        self._settings_changed_callback = settings_changed_callback
        self.cards: Dict[str, _ProviderCard] = {}

        root = QVBoxLayout(self)
        intro = QLabel(
            "Configura las API keys de DeepSeek, Gemini y Alibaba Cloud (Qwen). "
            "Las claves se guardan cifradas con la seguridad de Windows y nunca "
            "se muestran completas en la interfaz, en los logs ni en los informes."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        self.test_finished.connect(self._on_test_finished)

        for provider in PROVIDER_ORDER:
            spec = PROVIDER_SPECS[provider]
            card = _ProviderCard(provider, spec, self)
            self.cards[provider] = card
            if card.base_url_edit is not None:
                saved_url = self._settings.get(provider, {}).get("base_url", "")
                card.base_url_edit.setText(saved_url)
            root.addWidget(card.group)

        bottom = QHBoxLayout()
        note = QLabel(
            "Google Translate (gratuito) no necesita clave. "
            "Las claves guardadas sobreviven a reinicios de la aplicación."
        )
        note.setWordWrap(True)
        bottom.addWidget(note, 1)
        close_btn = QPushButton("Cerrar")
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)

        self._refresh_all_statuses()

    # ------------------------------------------------------------------ status
    def _masked(self, provider: str) -> Optional[str]:
        if self.secret_store is None:
            raise RuntimeError("No hay almacén seguro disponible.")
        return self.secret_store.masked(provider)

    def _refresh_key_status(self, provider: str, extra: str = "") -> None:
        card = self.cards[provider]
        try:
            masked = self._masked(provider)
        except Exception as e:
            card.key_status.setStyleSheet("color: #b42318;")
            card.key_status.setText(
                "No se pudo leer el almacén cifrado de claves: "
                + _safe_error_text(e)
            )
            return
        if masked:
            text = f"Clave guardada ({masked}). Escribe una nueva para reemplazarla."
            card.key_status.setStyleSheet("color: #1a7f37;")
        else:
            text = "Sin clave guardada."
            card.key_status.setStyleSheet("color: #666666;")
        if extra:
            text = f"{text} {extra}"
        card.key_status.setText(text)

    def _refresh_all_statuses(self) -> None:
        for provider in PROVIDER_ORDER:
            self._refresh_key_status(provider)

    def _set_test_status(self, provider: str, text: str, color: str) -> None:
        label = self.cards[provider].test_status
        label.setText(text)
        label.setStyleSheet(f"color: {color};")

    # ------------------------------------------------------------------- save
    def _save_provider(self, provider: str) -> None:
        card = self.cards[provider]
        key = card.key_edit.text().strip()
        base_url = card.base_url_edit.text().strip() if card.base_url_edit is not None else ""
        saved_something = False

        if key:
            if self.secret_store is None:
                self._set_test_status(provider, "No hay almacén de claves disponible.", "red")
                return
            try:
                self.secret_store.set(provider, key)
            except Exception as e:
                # No mostrar el texto de la clave en ningún caso.
                self._set_test_status(
                    provider,
                    "No se pudo guardar la clave: " + _safe_error_text(e, key),
                    "red",
                )
                return
            card.key_edit.clear()
            saved_something = True

        if card.base_url_edit is not None:
            if base_url:
                self._settings.setdefault(provider, {})["base_url"] = base_url
                saved_something = True
            else:
                # No borrar silenciosamente una URL guardada si el usuario no la
                # tocó; si la vació explícitamente, se elimina.
                if provider in self._settings and "base_url" in self._settings[provider]:
                    self._settings[provider].pop("base_url", None)
                    saved_something = True

        if saved_something and self._settings_changed_callback is not None:
            try:
                self._settings_changed_callback(copy.deepcopy(self._settings))
            except Exception as e:
                self._set_test_status(
                    provider,
                    "No se pudo guardar la configuración: " + _safe_error_text(e),
                    "red",
                )
                return

        if key:
            self._refresh_key_status(provider)
            saved_url = self._settings.get(provider, {}).get("base_url", "")
            if (
                provider == "alibaba"
                and card.base_url_edit is not None
                and not card.base_url_edit.text().strip()
                and not saved_url
            ):
                self._set_test_status(
                    provider,
                    "Clave guardada. Falta la URL base del workspace para poder usarla.",
                    "orange",
                )
            else:
                self._set_test_status(provider, "Clave guardada. Puedes probar la conexión.", "green")
        elif base_url and card.base_url_edit is not None:
            self._set_test_status(provider, "URL base guardada.", "green")
        else:
            self._set_test_status(
                provider,
                "No hay cambios: introduce una clave o una URL nueva.",
                "gray",
            )

    # ----------------------------------------------------------------- delete
    def _delete_provider(self, provider: str) -> None:
        answer = QMessageBox.question(
            self,
            "Eliminar clave",
            f"¿Eliminar la API key guardada de {PROVIDER_SPECS[provider].label}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.secret_store is None:
            self._set_test_status(provider, "No hay almacén seguro disponible.", "red")
            return
        try:
            self.secret_store.delete(provider)
        except Exception as e:
            self._set_test_status(
                provider,
                "No se pudo eliminar la clave: " + _safe_error_text(e),
                "red",
            )
            return
        self.cards[provider].key_edit.clear()
        self._refresh_key_status(provider)
        self._set_test_status(provider, "Clave eliminada.", "gray")

    # ---------------------------------------------------------------- import
    def _import_provider(self, provider: str) -> None:
        card = self.cards[provider]
        if provider == "alibaba":
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Importar CSV de Alibaba",
                "",
                "CSV (*.csv);;Todos los archivos (*)",
                options=FILE_DIALOG_OPTIONS,
            )
            if not path:
                return
            try:
                data = parse_alibaba_csv(path)
            except Exception as e:
                self._set_test_status(
                    provider, "No se pudo leer el CSV: " + _safe_error_text(e), "red"
                )
                return
            if not data.get("api_key"):
                self._set_test_status(provider, "El CSV no contiene una clave apiKey.", "red")
                return
            card.key_edit.setText(data["api_key"])
            if card.base_url_edit is not None and data.get("base_url"):
                card.base_url_edit.setText(data["base_url"])
            self._set_test_status(
                provider,
                "Datos del CSV cargados. Revisa la URL y pulsa Guardar.",
                "gray",
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                f"Importar clave de {PROVIDER_SPECS[provider].label}",
                "",
                "Texto (*.txt);;Todos los archivos (*)",
                options=FILE_DIALOG_OPTIONS,
            )
            if not path:
                return
            try:
                key = parse_plain_key_file(path)
            except Exception as e:
                self._set_test_status(
                    provider, "No se pudo leer el archivo: " + _safe_error_text(e), "red"
                )
                return
            if not key:
                self._set_test_status(provider, "El archivo no contiene una clave.", "red")
                return
            card.key_edit.setText(key)
            self._set_test_status(provider, "Clave cargada. Pulsa Guardar para cifrarla.", "gray")

    # ------------------------------------------------------------------- test
    def _provider_url(self, provider: str) -> Optional[str]:
        spec = PROVIDER_SPECS[provider]
        card = self.cards[provider]
        if card.base_url_edit is not None:
            url = card.base_url_edit.text().strip()
        else:
            url = self._settings.get(provider, {}).get("base_url", "").strip()
        if url:
            return url
        return spec.default_base_url or None

    def _test_provider(self, provider: str) -> None:
        card = self.cards[provider]
        key = card.key_edit.text().strip()
        if not key and self.secret_store is not None:
            try:
                key = self.secret_store.get(provider) or ""
            except Exception as e:
                self._set_test_status(
                    provider,
                    "No se pudo leer la clave guardada: " + _safe_error_text(e),
                    "red",
                )
                return
        if not key:
            self._set_test_status(provider, "Introduce o guarda una API key antes de probar.", "red")
            return
        base_url = self._provider_url(provider)
        if PROVIDER_SPECS[provider].requires_base_url and not base_url:
            self._set_test_status(provider, "Falta la URL base del workspace de Alibaba.", "red")
            return

        card.set_busy(True)
        self._set_test_status(provider, "Probando conexión…", "#555555")

        def worker():
            ok = False
            message = ""
            try:
                client = create_ai_client(provider, key, base_url=base_url, timeout=45)
                result = client.test_connection()
                ok = True
                if isinstance(result, dict):
                    count = (
                        result.get("model_count")
                        or result.get("models_count")
                        or result.get("count")
                    )
                    message = (
                        f"Conexión correcta ({count} modelos visibles)."
                        if count is not None
                        else "Conexión correcta."
                    )
                else:
                    message = "Conexión correcta."
            except Exception as e:
                # Redactar la clave por si un mensaje de error la incluyera.
                message = _safe_error_text(e, key, limit=400)
                if not message:
                    message = "No se pudo conectar."
            try:
                self.test_finished.emit(provider, ok, message)
            except RuntimeError:
                # El diálogo pudo cerrarse mientras se probaba la conexión.
                pass

        threading.Thread(target=worker, daemon=True, name=f"facil-epub-ai-test-{provider}").start()

    def _on_test_finished(self, provider: str, ok: bool, message: str) -> None:
        card = self.cards.get(provider)
        if card is None:
            return
        card.set_busy(False)
        color = "#1a7f37" if ok else "#b42318"
        self._set_test_status(provider, message, color)

    # --------------------------------------------------------------- cleanup
    def reject(self) -> None:
        # Si hay una prueba en curso, sus señales pueden llegar con el diálogo
        # aún vivo; cerrar es seguro porque no se modifica nada desde el hilo.
        super().reject()

    def accept(self) -> None:
        super().accept()

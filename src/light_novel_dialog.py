"""Diálogo de configuración del modo novela ligera (Hito 2).

El diálogo permite elegir uno de los presets aprobados (o pasar a
``Personalizado``), seleccionar el proveedor preferido de IA, ajustar método,
modelo y respaldo por función, y ver una estimación de costo previa con un
presupuesto máximo.

Decisiones de diseño
--------------------
* No consulta el almacén de claves, no hace llamadas de red, no escribe
  archivos y no persiste preferencias. ``configured_providers`` ya viene
  normalizado por la App (solo proveedores con clave y, en Alibaba, con Base
  URL). Aquí se filtra y ordena según ``DEFAULT_AI_PROVIDER_ORDER``.
* La tabla muestra las funciones de ``light_novel_core.FUNCTIONS`` (las 8
  funciones configurables; ``preparation`` es determinista y no forma parte de
  la configuración). Se construye desde el núcleo para no duplicar la matriz.
* Sin proveedores IA usables se ofrecen solo métodos locales: los métodos de
  ``AI_METHODS`` no se añaden a los combos, no se ofrecen modelos y los presets
  que requieren IA quedan deshabilitados con una explicación. ``100% Google``
  siempre está disponible.
* Al elegir un preset se resuelve con ``resolve_preset`` usando el proveedor
  preferido. Si se edita cualquier función, la configuración pasa a
  ``coverage='custom'`` (vía ``LightNovelConfig.with_function``) conservando el
  respaldo si sigue siendo válido. Si la validación falla, el cambio no se
  aplica y se muestra el error en línea, sin lanzar excepciones a la UI.
* El proveedor preferido por defecto es el primero usable en el orden del
  núcleo (Alibaba, DeepSeek, Gemini), para que la resolución coincida con
  ``resolve_preset`` cuando no hay preferencia guardada.
* ``max_budget_usd=None`` significa "no hay presupuesto guardado" y aplica el
  valor por defecto de 1.00 USD, tal como fija el contrato. El estado "Sin
  límite" se activa con la casilla y se devuelve como ``None`` en
  ``selection().max_budget_usd``. Como extensión práctica, si la App necesita
  reabrir el diálogo en modo sin límite puede pasar ``float('inf')``; el
  presupuesto finito se redondea a 2 decimales en el control.
* El guardado inválido o que usa proveedores no disponibles se sustituye por
  una configuración válida con un aviso visible: los presets conocidos se
  vuelven a resolver con los proveedores actuales si es posible; en el resto de
  casos se carga ``100% Google``.

La App obtiene el resultado con :meth:`LightNovelDialog.selection` y decide si
lo persiste. No se implementa la prueba de un capítulo (Hito 3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from .ai_catalog import MODEL_SPECS, PROVIDER_SPECS, ModelSpec
from .light_novel_core import (
    AI_METHODS,
    AI_MODEL_BY_TIER_AND_PROVIDER,
    ALLOWED_FALLBACKS,
    ALLOWED_METHODS,
    DEFAULT_AI_PROVIDER_ORDER,
    FALLBACK_LABELS,
    FUNCTION_LABELS,
    FUNCTIONS,
    METHOD_LABELS,
    PRESET_ORDER,
    PRESET_SPECS,
    QUALITY_TIERS,
    BookStats,
    CostEstimate,
    FunctionSetting,
    LightNovelConfig,
    available_presets,
    estimate_cost,
    resolve_preset,
)

__all__ = [
    "DEFAULT_MAX_BUDGET_USD",
    "LightNovelDialog",
    "LightNovelSelection",
]

#: Presupuesto por defecto cuando la App no pasa uno guardado.
DEFAULT_MAX_BUDGET_USD = 1.00
#: Identificador interno del modo Personalizado.
CUSTOM_PRESET_ID = "custom"
#: Tope del control de presupuesto; se amplía si el valor guardado es mayor.
_BUDGET_SPIN_MAX = 1_000_000.00
#: Columnas de la rejilla de presets.
_PRESET_GRID_COLUMNS = 4

_CUSTOM_DESCRIPTION = (
    "Personalizado: edita el método, el modelo y el respaldo de cada función. "
    "Cada cambio se valida y el preset original queda como referencia; pulsa un "
    "preset para restablecer la configuración."
)

_UNAVAILABLE_PRESET_HINT = (
    "No disponible: requiere un proveedor de IA configurado (DeepSeek, Alibaba "
    "Cloud (Qwen) o Gemini). Configura una API key en «Proveedores de IA» o "
    "elige 100% Google."
)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def _provider_id(value: Any) -> Optional[str]:
    """Normaliza un identificador de proveedor del catálogo o devuelve None."""
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    if candidate in PROVIDER_SPECS:
        return candidate
    return None


def _format_usd(amount: float) -> str:
    """Formatea un costo en USD con precisión suficiente para valores pequeños."""
    if 0 < amount < 0.01:
        return f"${amount:.6f} USD"
    return f"${amount:.4f} USD"


def _format_budget(amount: float) -> str:
    """Formatea un presupuesto (siempre con dos decimales)."""
    return f"${amount:.2f} USD"


def _short_reason(exc: BaseException, limit: int = 280) -> str:
    """Mensaje corto de una excepción para una etiqueta, sin trazas."""
    text = " ".join((str(exc) or type(exc).__name__).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _exceeds_budget(amount: float, budget: Optional[float]) -> bool:
    """Compara con una tolerancia mínima para evitar falsos positivos por coma flotante."""
    return budget is not None and amount > budget + 1e-9


def _over_budget_message(amount: float, budget: float) -> str:
    return (
        f"El costo estimado ({_format_usd(amount)}) supera el presupuesto máximo "
        f"({_format_budget(budget)}). Sube el presupuesto, marca «Sin límite» o "
        "elige un preset más económico."
    )


# ---------------------------------------------------------------------------
# Resultado de la selección
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LightNovelSelection:
    """Selección devuelta por :meth:`LightNovelDialog.selection`."""

    config: LightNovelConfig
    preferred_provider: Optional[str]
    max_budget_usd: Optional[float]
    estimate_usd: float
    custom: bool


# ---------------------------------------------------------------------------
# Diálogo
# ---------------------------------------------------------------------------


class LightNovelDialog(QDialog):
    """Configura presets, funciones, proveedor preferido y presupuesto.

    Parameters
    ----------
    parent:
        Widget padre opcional.
    configured_providers:
        Proveedores de IA usables, ya normalizados por la App. Se aceptan
        ``deepseek``, ``alibaba`` y ``gemini`` (sin distinguir mayúsculas);
        cualquier otro valor se ignora.
    book_stats:
        Datos del libro para la estimación.
    saved_config:
        Diccionario de ``LightNovelConfig.to_dict()``. Si no es válido o usa
        proveedores no disponibles se carga una configuración válida con aviso.
    preferred_provider:
        Proveedor preferido guardado. Si no está disponible se usa el primero
        usable y se avisa.
    max_budget_usd:
        Presupuesto máximo guardado. ``None`` aplica 1.00 USD (por defecto).
        ``float('inf')`` abre el diálogo en modo "Sin límite".
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        configured_providers: Sequence[str],
        book_stats: BookStats,
        saved_config: Optional[Mapping[str, Any]] = None,
        preferred_provider: Optional[str] = None,
        max_budget_usd: Optional[float] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Modo novela ligera")
        self.setModal(True)
        self.resize(1000, 820)
        self.setMinimumSize(780, 560)

        self.book_stats = book_stats
        self._providers: Tuple[str, ...] = self._normalize_providers(configured_providers)
        self._usable_models: Tuple[ModelSpec, ...] = tuple(
            spec
            for provider in self._providers
            for spec in MODEL_SPECS.values()
            if spec.provider == provider
        )
        self._usable_model_ids = frozenset(spec.id for spec in self._usable_models)
        self._available_preset_ids = frozenset(
            spec.id for spec in available_presets(self._providers)
        )

        self._config: Optional[LightNovelConfig] = None
        self._preferred_provider: Optional[str] = None
        self._estimate: Optional[CostEstimate] = None
        # Mientras se construye o se sincroniza la interfaz no se reacciona a
        # las señales de los combos. Se desactiva al final de __init__.
        self._updating = True

        self.preset_buttons: Dict[str, QPushButton] = {}
        self.function_labels: Dict[str, QLabel] = {}
        self.method_combos: Dict[str, QComboBox] = {}
        self.model_combos: Dict[str, QComboBox] = {}
        self.fallback_combos: Dict[str, QComboBox] = {}

        self._build_ui()
        self._load_initial_state(saved_config, preferred_provider, max_budget_usd)
        self._apply_config_to_ui()
        self._refresh_estimate()
        self._connect_signals()
        self._updating = False

    # ------------------------------------------------------------------ API
    def current_config(self) -> Optional[LightNovelConfig]:
        """Configuración actualmente seleccionada (o None si no hay)."""
        return self._config

    def current_estimate(self) -> Optional[CostEstimate]:
        """Última estimación calculada, o None si no se pudo validar."""
        return self._estimate

    def current_budget_usd(self) -> Optional[float]:
        """Presupuesto efectivo: None cuando está marcado «Sin límite»."""
        return self._current_budget()

    def selected_preset_id(self) -> str:
        """Preset seleccionado, o ``'custom'`` si la configuración es personalizada."""
        return self._config_preset_id()

    def selection(self) -> LightNovelSelection:
        """Devuelve la configuración y el presupuesto elegidos.

        Revalida la configuración, recalcula la estimación y comprueba el
        presupuesto. Lanza ``ValueError`` si no hay una configuración válida,
        si la estimación no se puede calcular o si el costo supera el
        presupuesto máximo.
        """
        config = self._config
        if config is None:
            raise ValueError(
                "No hay una configuración válida para el modo novela ligera."
            )
        try:
            config.validate()
        except ValueError as exc:
            raise ValueError(
                f"La configuración no es válida: {_short_reason(exc)}"
            ) from exc
        except Exception as exc:  # pragma: no cover - defensa ante datos raros
            raise ValueError(
                "La configuración no es válida; revisa las funciones seleccionadas."
            ) from exc

        try:
            estimate = estimate_cost(config, self.book_stats)
        except Exception as exc:
            raise ValueError(
                "No se pudo calcular la estimación de costo; revisa los datos del "
                "libro y la configuración."
            ) from exc

        budget = self._current_budget()
        if budget is not None and _exceeds_budget(estimate.total_usd, budget):
            raise ValueError(_over_budget_message(estimate.total_usd, budget))

        return LightNovelSelection(
            config=config,
            preferred_provider=self._current_preferred_provider(),
            max_budget_usd=budget,
            estimate_usd=estimate.total_usd,
            custom=self._config_preset_id() == CUSTOM_PRESET_ID,
        )

    def accept(self) -> None:
        """Acepta solo si la selección es válida y cabe en el presupuesto."""
        try:
            self.selection()
        except ValueError as exc:
            self._show_error(str(exc))
            self._refresh_budget_state()
            return
        self._clear_error()
        super().accept()

    # -------------------------------------------------------------- construcción
    @staticmethod
    def _normalize_providers(configured_providers: Sequence[str]) -> Tuple[str, ...]:
        if configured_providers is None:
            return ()
        if isinstance(configured_providers, str):
            values: Sequence[Any] = (configured_providers,)
        else:
            values = configured_providers
        usable = set()
        try:
            for value in values:
                provider = _provider_id(value)
                if provider is not None:
                    usable.add(provider)
        except TypeError:
            return ()
        # Mismo orden que usa el núcleo para resolver sin preferencia.
        return tuple(p for p in DEFAULT_AI_PROVIDER_ORDER if p in usable)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        intro = QLabel(
            "Elige un preset aprobado o personaliza las funciones de la novela "
            "ligera. El costo mostrado es una estimación previa; desde esta "
            "ventana no se ejecuta ninguna traducción ni llamada de red."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)

        self.notice_label = QLabel("")
        self.notice_label.setObjectName("noticeLabel")
        self.notice_label.setWordWrap(True)
        self.notice_label.setStyleSheet("color: #b54708;")
        self.notice_label.setVisible(False)
        content_layout.addWidget(self.notice_label)

        self._build_presets_group(content_layout)
        self._build_provider_group(content_layout)
        self._build_functions_group(content_layout)
        self._build_estimate_group(content_layout)
        content_layout.addStretch(1)

        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.accept_btn = self.button_box.button(QDialogButtonBox.StandardButton.Ok)
        self.cancel_btn = self.button_box.button(QDialogButtonBox.StandardButton.Cancel)
        self.accept_btn.setText("Aceptar")
        self.accept_btn.setObjectName("acceptButton")
        self.cancel_btn.setText("Cancelar")
        self.cancel_btn.setObjectName("cancelButton")

        # Resumen siempre visible junto a los botones: el desglose completo
        # queda en el área desplazable, pero el total y el presupuesto no.
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        self.footer_summary_label = QLabel("Total estimado: —")
        self.footer_summary_label.setObjectName("footerSummaryLabel")
        self.footer_summary_label.setWordWrap(True)
        self.footer_summary_label.setStyleSheet("font-weight: 600;")
        bottom.addWidget(self.footer_summary_label, 1)
        bottom.addWidget(self.button_box)
        root.addLayout(bottom)

    def _build_presets_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Presets aprobados")
        layout = QVBoxLayout(group)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)

        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)

        preset_ids: Tuple[str, ...] = tuple(PRESET_ORDER) + (CUSTOM_PRESET_ID,)
        for index, preset_id in enumerate(preset_ids):
            spec = PRESET_SPECS.get(preset_id)
            if spec is None:
                label = "Personalizado"
                tooltip = _CUSTOM_DESCRIPTION
                available = True
            else:
                label = spec.label
                available = preset_id in self._available_preset_ids
                tooltip = spec.description
                if not available:
                    tooltip = f"{tooltip}\n\n{_UNAVAILABLE_PRESET_HINT}"

            button = QPushButton(label)
            button.setCheckable(True)
            button.setObjectName(f"preset_{preset_id}")
            button.setMinimumHeight(34)
            button.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            button.setEnabled(available)
            button.setToolTip(tooltip)
            self.preset_buttons[preset_id] = button
            self.preset_group.addButton(button)
            grid.addWidget(
                button, index // _PRESET_GRID_COLUMNS, index % _PRESET_GRID_COLUMNS
            )

        layout.addLayout(grid)
        self.preset_description_label = QLabel("")
        self.preset_description_label.setObjectName("presetDescriptionLabel")
        self.preset_description_label.setWordWrap(True)
        self.preset_description_label.setStyleSheet("color: #555555;")
        layout.addWidget(self.preset_description_label)
        parent_layout.addWidget(group)

    def _build_provider_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Proveedor preferido de IA")
        layout = QHBoxLayout(group)
        layout.setSpacing(8)
        layout.addWidget(QLabel("Proveedor:"))

        self.provider_combo = QComboBox()
        self.provider_combo.setObjectName("providerCombo")
        self.provider_combo.setAccessibleName("Proveedor preferido de IA")
        self.provider_combo.setMinimumWidth(200)
        for provider in self._providers:
            self.provider_combo.addItem(PROVIDER_SPECS[provider].label, provider)
        if not self._providers:
            self.provider_combo.addItem("Sin proveedores IA configurados", None)
            self.provider_combo.setEnabled(False)
            self.provider_combo.setToolTip(
                "Configura una API key en «Proveedores de IA» para habilitar "
                "los presets y métodos con IA."
            )
        else:
            self.provider_combo.setToolTip(
                "Proveedor que se usa al resolver los presets con IA. Las "
                "funciones personalizadas conservan el modelo que elijas."
            )
        layout.addWidget(self.provider_combo)

        self.availability_label = QLabel(self._availability_text())
        self.availability_label.setObjectName("availabilityLabel")
        self.availability_label.setWordWrap(True)
        self.availability_label.setStyleSheet(
            "color: #1a7f37;" if self._providers else "color: #b54708;"
        )
        layout.addWidget(self.availability_label, 1)
        parent_layout.addWidget(group)

    def _build_functions_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Funciones")
        layout = QVBoxLayout(group)

        if self._providers:
            notice_text = (
                "La IA solo se ofrece en las funciones que la permiten. "
                "Cada llamada IA reintenta hasta 2 veces los fallos transitorios "
                "antes de aplicar el respaldo; las respuestas incompletas "
                "aprovechan las traducciones válidas y los reintentos pueden "
                "dividir el lote. Cada intento consume tokens y cuenta para el "
                "presupuesto. «Igual que narración» en metadatos usa el método, "
                "modelo y respaldo de narración; no admite valores propios."
            )
            notice_color = "#555555;"
        else:
            notice_text = (
                "Sin proveedores IA configurados: solo se ofrecen métodos "
                "locales (manual, reglas, Google, conservar o desactivar). "
                "Configura una API key en «Proveedores de IA» para habilitar la IA."
            )
            notice_color = "#b54708;"
        self.functions_notice_label = QLabel(notice_text)
        self.functions_notice_label.setObjectName("functionsNoticeLabel")
        self.functions_notice_label.setWordWrap(True)
        self.functions_notice_label.setStyleSheet(f"color: {notice_color}")
        layout.addWidget(self.functions_notice_label)

        self.table = QTableWidget(len(FUNCTIONS), 4)
        self.table.setObjectName("functionsTable")
        self.table.setHorizontalHeaderLabels(["Función", "Método", "Modelo", "Respaldo"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setHighlightSections(False)

        for row, function in enumerate(FUNCTIONS):
            function_label = QLabel(FUNCTION_LABELS[function])
            function_label.setContentsMargins(6, 0, 6, 0)
            function_label.setToolTip(self._function_tooltip(function))
            self.function_labels[function] = function_label
            self.table.setCellWidget(row, 0, function_label)

            function_name = FUNCTION_LABELS[function]
            method_combo = QComboBox()
            method_combo.setObjectName(f"method_{function}")
            method_combo.setAccessibleName(f"Método de {function_name}")
            method_combo.setToolTip("Métodos permitidos para esta función.")
            for method in self._allowed_methods(function):
                method_combo.addItem(METHOD_LABELS.get(method, method), method)
            self.method_combos[function] = method_combo
            self.table.setCellWidget(row, 1, method_combo)

            model_combo = QComboBox()
            model_combo.setObjectName(f"model_{function}")
            model_combo.setAccessibleName(f"Modelo de {function_name}")
            self.model_combos[function] = model_combo
            self.table.setCellWidget(row, 2, model_combo)

            fallback_combo = QComboBox()
            fallback_combo.setObjectName(f"fallback_{function}")
            fallback_combo.setAccessibleName(f"Respaldo de {function_name}")
            self.fallback_combos[function] = fallback_combo
            self.table.setCellWidget(row, 3, fallback_combo)

        self.table.resizeRowsToContents()
        rows_height = sum(
            self.table.rowHeight(row) for row in range(self.table.rowCount())
        )
        table_height = (
            header.height()
            + rows_height
            + 2 * self.table.frameWidth()
            + 2
        )
        # Altura justa para las 8 filas: evita un hueco vacío grande y deja
        # sitio al estimador dentro del área desplazable.
        self.table.setFixedHeight(max(220, table_height))
        layout.addWidget(self.table)

        self.error_label = QLabel("")
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b42318;")
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)
        parent_layout.addWidget(group)

    def _build_estimate_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Estimación y presupuesto")
        layout = QVBoxLayout(group)

        characters = getattr(self.book_stats, "characters", "?")
        segments = getattr(self.book_stats, "segments", "?")
        self.book_info_label = QLabel(
            "Datos del libro: "
            f"{self._format_count(characters)} caracteres, "
            f"{self._format_count(segments)} segmentos."
        )
        self.book_info_label.setObjectName("bookInfoLabel")
        self.book_info_label.setWordWrap(True)
        self.book_info_label.setStyleSheet("color: #555555;")
        layout.addWidget(self.book_info_label)

        self.estimate_total_label = QLabel("Total estimado: —")
        self.estimate_total_label.setObjectName("estimateTotalLabel")
        self.estimate_total_label.setStyleSheet("font-size: 15px; font-weight: 600;")
        layout.addWidget(self.estimate_total_label)

        self.estimate_breakdown_label = QLabel("—")
        self.estimate_breakdown_label.setObjectName("estimateBreakdownLabel")
        self.estimate_breakdown_label.setWordWrap(True)
        self.estimate_breakdown_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.estimate_breakdown_label)

        self.estimate_note_label = QLabel(
            "Estimación orientativa sin caché de proveedor, posibles reintentos, "
            "fallbacks ni tokens de razonamiento. DeepSeek aplica tarifa "
            "peak/off-peak y Gemini 3.8 Flash tiene una promoción temporal; se "
            "usa la tarifa vigente. El gasto real puede variar."
        )
        self.estimate_note_label.setObjectName("estimateNoteLabel")
        self.estimate_note_label.setWordWrap(True)
        self.estimate_note_label.setStyleSheet("color: #555555;")
        layout.addWidget(self.estimate_note_label)

        budget_row = QHBoxLayout()
        budget_row.setSpacing(8)
        budget_row.addWidget(QLabel("Presupuesto máximo:"))
        self.budget_spin = QDoubleSpinBox()
        self.budget_spin.setObjectName("budgetSpin")
        self.budget_spin.setAccessibleName("Presupuesto máximo en USD")
        self.budget_spin.setDecimals(2)
        self.budget_spin.setRange(0.0, _BUDGET_SPIN_MAX)
        self.budget_spin.setSingleStep(0.10)
        self.budget_spin.setValue(DEFAULT_MAX_BUDGET_USD)
        self.budget_spin.setPrefix("$ ")
        self.budget_spin.setSuffix(" USD")
        self.budget_spin.setToolTip(
            "Presupuesto máximo para la ejecución. Si la estimación lo supera, "
            "no se puede aceptar hasta subirlo o marcar «Sin límite»."
        )
        budget_row.addWidget(self.budget_spin)
        self.unlimited_checkbox = QCheckBox("Sin límite")
        self.unlimited_checkbox.setObjectName("unlimitedCheckBox")
        self.unlimited_checkbox.setToolTip(
            "No aplicar límite de presupuesto a la estimación."
        )
        budget_row.addWidget(self.unlimited_checkbox)
        budget_row.addStretch(1)
        layout.addLayout(budget_row)

        self.budget_warning_label = QLabel("")
        self.budget_warning_label.setObjectName("budgetWarningLabel")
        self.budget_warning_label.setWordWrap(True)
        self.budget_warning_label.setStyleSheet("color: #b42318;")
        self.budget_warning_label.setVisible(False)
        layout.addWidget(self.budget_warning_label)
        parent_layout.addWidget(group)

    # ------------------------------------------------------------- carga inicial
    def _load_initial_state(
        self,
        saved_config: Optional[Mapping[str, Any]],
        preferred_provider: Optional[str],
        max_budget_usd: Optional[float],
    ) -> None:
        notices: List[str] = []
        self._set_initial_budget(max_budget_usd, notices)
        self._preferred_provider = self._select_initial_provider(
            preferred_provider, notices
        )
        self._set_provider_combo(self._preferred_provider)
        config, config_notice = self._load_saved_config(saved_config)
        self._config = config
        if config_notice:
            notices.append(config_notice)
        if notices:
            self.notice_label.setText("\n".join(notices))
            self.notice_label.setVisible(True)
        else:
            self.notice_label.setText("")
            self.notice_label.setVisible(False)

    def _set_initial_budget(
        self, max_budget_usd: Optional[float], notices: List[str]
    ) -> None:
        value = DEFAULT_MAX_BUDGET_USD
        unlimited = False
        if max_budget_usd is not None:
            try:
                number: Optional[float] = float(max_budget_usd)
            except (TypeError, ValueError):
                number = None
            if number is None or math.isnan(number) or number < 0:
                notices.append(
                    "El presupuesto guardado no era válido; se usa 1.00 USD. "
                    "Puedes cambiarlo o marcar «Sin límite»."
                )
            elif math.isinf(number):
                if number > 0:
                    unlimited = True
                else:
                    notices.append(
                        "El presupuesto guardado no era válido; se usa 1.00 USD. "
                        "Puedes cambiarlo o marcar «Sin límite»."
                    )
            else:
                value = number

        self.budget_spin.setMaximum(max(_BUDGET_SPIN_MAX, math.ceil(value)))
        self.budget_spin.setValue(value)
        self.unlimited_checkbox.setChecked(unlimited)
        self.budget_spin.setEnabled(not unlimited)

    def _select_initial_provider(
        self, preferred_provider: Optional[str], notices: List[str]
    ) -> Optional[str]:
        raw_has_value = isinstance(preferred_provider, str) and bool(
            preferred_provider.strip()
        )
        candidate = _provider_id(preferred_provider)
        if not self._providers:
            if raw_has_value:
                if candidate is not None:
                    name = PROVIDER_SPECS[candidate].label
                else:
                    name = "el proveedor preferido guardado"
                notices.append(
                    f"{name} no está disponible porque no hay proveedores IA configurados."
                )
            return None
        if candidate is not None and candidate in self._providers:
            return candidate
        if raw_has_value:
            fallback_label = PROVIDER_SPECS[self._providers[0]].label
            if candidate is not None:
                notices.append(
                    "El proveedor preferido guardado "
                    f"({PROVIDER_SPECS[candidate].label}) no está disponible; "
                    f"se usará {fallback_label}."
                )
            else:
                notices.append(
                    "El proveedor preferido guardado no es válido; "
                    f"se usará {fallback_label}."
                )
        return self._providers[0]

    def _load_saved_config(
        self, saved_config: Optional[Mapping[str, Any]]
    ) -> Tuple[LightNovelConfig, Optional[str]]:
        if saved_config is None:
            return self._google_config(), None
        if not isinstance(saved_config, Mapping):
            return self._google_config(), (
                "No se pudo cargar la configuración guardada; se ha cargado el "
                "preset «100% Google»."
            )
        try:
            config = LightNovelConfig.from_dict(saved_config)
            used = self._config_ai_providers(config)
            unusable = sorted(used - set(self._providers))
            if not unusable:
                return self._display_config(config), None
        except Exception:
            return self._google_config(), (
                "No se pudo cargar la configuración guardada (datos inválidos o "
                "incompletos); se ha cargado el preset «100% Google»."
            )

        providers_text = (
            ", ".join(
                PROVIDER_SPECS[provider].label
                for provider in unusable
                if provider in PROVIDER_SPECS
            )
            or "desconocidos"
        )
        preset_id = self._matching_preset(config)
        if preset_id is not None and preset_id in self._available_preset_ids:
            try:
                remapped = resolve_preset(
                    preset_id,
                    self._providers,
                    preferred_provider=self._preferred_provider,
                )
            except Exception:
                remapped = None
            if remapped is not None:
                return remapped, (
                    "La configuración guardada usaba proveedores de IA no "
                    f"disponibles ({providers_text}); se ha resuelto de nuevo el "
                    f"preset «{PRESET_SPECS[preset_id].label}» con los "
                    "proveedores actuales."
                )
        return self._google_config(), (
            "La configuración guardada usaba proveedores de IA no disponibles "
            f"({providers_text}); se ha cargado el preset «100% Google». Revisa "
            "las funciones o elige otro preset."
        )

    def _google_config(self) -> LightNovelConfig:
        return resolve_preset(
            "google_100", self._providers, preferred_provider=self._preferred_provider
        )

    def _display_config(self, config: LightNovelConfig) -> LightNovelConfig:
        """Mantiene el guardado si coincide con un preset; si no, lo marca custom."""
        preset_id = self._matching_preset(config)
        if preset_id is not None and preset_id in self._available_preset_ids:
            return config
        custom = LightNovelConfig(
            preset_id=CUSTOM_PRESET_ID,
            coverage="custom",
            quality=config.quality,
            functions=dict(config.functions),
        )
        custom.validate()
        return custom

    def _config_ai_providers(self, config: LightNovelConfig) -> set:
        """Proveedores de los modelos efectivos (incluye metadata heredada)."""
        providers = set()
        for function in FUNCTIONS:
            setting = config.setting(function)
            if setting.method in AI_METHODS[function] and setting.model_id:
                spec = MODEL_SPECS.get(setting.model_id)
                if spec is not None:
                    providers.add(spec.provider)
        return providers

    def _matching_preset(self, config: LightNovelConfig) -> Optional[str]:
        spec = PRESET_SPECS.get(config.preset_id)
        if (
            spec is not None
            and config.coverage == spec.coverage
            and config.quality == spec.quality
        ):
            return spec.id
        return None

    # --------------------------------------------------------------- señales
    def _connect_signals(self) -> None:
        for preset_id, button in self.preset_buttons.items():
            button.clicked.connect(
                lambda _checked=False, pid=preset_id: self._select_preset(pid)
            )
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        for function in FUNCTIONS:
            self.method_combos[function].currentIndexChanged.connect(
                lambda _index, fn=function: self._on_method_changed(fn)
            )
            self.model_combos[function].currentIndexChanged.connect(
                lambda _index, fn=function: self._on_model_changed(fn)
            )
            self.fallback_combos[function].currentIndexChanged.connect(
                lambda _index, fn=function: self._on_fallback_changed(fn)
            )
        self.budget_spin.valueChanged.connect(
            lambda _value: self._refresh_budget_state()
        )
        self.unlimited_checkbox.toggled.connect(self._on_unlimited_toggled)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

    # ------------------------------------------------------------- interacción
    def _select_preset(self, preset_id: str) -> None:
        if self._updating:
            return
        if preset_id == CUSTOM_PRESET_ID:
            self._enter_custom_mode()
            return
        spec = PRESET_SPECS.get(preset_id)
        if spec is None:
            return
        if preset_id not in self._available_preset_ids:
            self._show_error(
                f"El preset «{spec.label}» no está disponible: requiere un "
                "proveedor de IA configurado."
            )
            self._sync_preset_buttons()
            return
        try:
            config = resolve_preset(
                preset_id,
                self._providers,
                preferred_provider=self._current_preferred_provider(),
            )
        except Exception:
            self._show_error(
                f"No se pudo resolver el preset «{spec.label}» con los "
                "proveedores actuales. Prueba con 100% Google o Personalizado."
            )
            self._sync_preset_buttons()
            return
        self._config = config
        self._clear_error()
        self._apply_config_to_ui()
        self._refresh_estimate()

    def _enter_custom_mode(self) -> None:
        if self._config is None:
            self._sync_preset_buttons()
            return
        if self._config_preset_id() == CUSTOM_PRESET_ID:
            self._sync_preset_buttons()
            return
        try:
            custom = LightNovelConfig(
                preset_id=CUSTOM_PRESET_ID,
                coverage="custom",
                quality=self._config.quality,
                functions=dict(self._config.functions),
            )
            custom.validate()
        except Exception as exc:
            self._show_error(
                f"No se pudo pasar a Personalizado: {_short_reason(exc)}"
            )
            self._sync_preset_buttons()
            return
        self._config = custom
        self._clear_error()
        self._apply_config_to_ui()
        self._refresh_estimate()

    def _on_provider_changed(self, *_args: Any) -> None:
        if self._updating:
            return
        provider = _provider_id(self.provider_combo.currentData())
        if provider is None or provider not in self._providers:
            self._set_provider_combo(self._preferred_provider)
            return
        if provider == self._preferred_provider:
            return
        previous = self._preferred_provider
        preset_id = self._config_preset_id()
        if preset_id != CUSTOM_PRESET_ID:
            if self._config is None:
                self._preferred_provider = provider
                self._set_provider_combo(provider)
                self._refresh_estimate()
                return
            try:
                new_config = resolve_preset(
                    preset_id, self._providers, preferred_provider=provider
                )
            except Exception:
                self._set_provider_combo(previous)
                self._show_error(
                    "No se pudo aplicar el proveedor preferido con el preset "
                    "actual; se mantiene el proveedor anterior."
                )
                return
            self._config = new_config
        self._preferred_provider = provider
        self._clear_error()
        self._apply_config_to_ui()
        self._refresh_estimate()

    def _on_method_changed(self, function: str) -> None:
        if self._updating:
            return
        method = self.method_combos[function].currentData()
        if not isinstance(method, str):
            self._apply_config_to_ui()
            return
        if method not in self._allowed_methods(function):
            self._show_error(
                f"El método «{METHOD_LABELS.get(method, method)}» no está "
                "disponible para esta función."
            )
            self._apply_config_to_ui()
            return
        current = self._config.functions.get(function) if self._config else None
        if method == "same_as_narration":
            setting = FunctionSetting(method="same_as_narration")
        elif method in AI_METHODS[function]:
            model_id: Optional[str] = None
            fallback = "none"
            if current is not None and current.method in AI_METHODS[function]:
                if current.model_id in self._usable_model_ids:
                    model_id = current.model_id
                if current.fallback in ALLOWED_FALLBACKS[function]:
                    fallback = current.fallback
            if model_id is None:
                model_id = self._default_model_id()
            setting = FunctionSetting(
                method=method, model_id=model_id, fallback=fallback
            )
        else:
            setting = FunctionSetting(method=method)
        self._commit_function_setting(function, setting)

    def _on_model_changed(self, function: str) -> None:
        if self._updating:
            return
        current = self._config.functions.get(function) if self._config else None
        if current is None or current.method not in AI_METHODS[function]:
            self._apply_config_to_ui()
            return
        model_id = self.model_combos[function].currentData()
        if not isinstance(model_id, str):
            self._show_error("Selecciona un modelo de IA para esta función.")
            self._apply_config_to_ui()
            return
        fallback = (
            current.fallback
            if current.fallback in ALLOWED_FALLBACKS[function]
            else "none"
        )
        self._commit_function_setting(
            function,
            FunctionSetting(
                method=current.method, model_id=model_id, fallback=fallback
            ),
        )

    def _on_fallback_changed(self, function: str) -> None:
        if self._updating:
            return
        current = self._config.functions.get(function) if self._config else None
        if current is None or current.method not in AI_METHODS[function]:
            self._apply_config_to_ui()
            return
        fallback = self.fallback_combos[function].currentData()
        if not isinstance(fallback, str) or fallback not in ALLOWED_FALLBACKS[function]:
            fallback = "none"
        self._commit_function_setting(
            function,
            FunctionSetting(
                method=current.method,
                model_id=current.model_id,
                fallback=fallback,
            ),
        )

    def _commit_function_setting(
        self, function: str, setting: FunctionSetting
    ) -> bool:
        """Valida y aplica un cambio de función; si falla, revierte la UI."""
        if self._updating:
            return False
        if self._config is None:
            self._show_error("No hay una configuración válida para editar.")
            return False
        try:
            new_config = self._config.with_function(function, setting)
        except Exception as exc:
            self._show_error(
                "No se pudo aplicar el cambio en "
                f"«{FUNCTION_LABELS.get(function, function)}»: {_short_reason(exc)}"
            )
            # La configuración no cambia; los combos vuelven a reflejarla.
            self._apply_config_to_ui()
            return False
        self._config = new_config
        self._clear_error()
        self._apply_config_to_ui()
        self._refresh_estimate()
        return True

    def _on_unlimited_toggled(self, checked: bool) -> None:
        if self._updating:
            return
        self.budget_spin.setEnabled(not checked)
        self._refresh_budget_state()

    # ------------------------------------------------------------ sincronización
    def _apply_config_to_ui(self) -> None:
        previous = self._updating
        self._updating = True
        try:
            config = self._config
            if config is None:
                self._sync_preset_buttons()
                return
            for function in FUNCTIONS:
                setting = config.functions[function]
                self._set_combo_data(self.method_combos[function], setting.method)
                self._refresh_function_widgets(function, setting)
                self._refresh_function_label(function, setting)
            self._sync_preset_buttons()
        finally:
            self._updating = previous

    def _refresh_function_widgets(
        self, function: str, setting: FunctionSetting
    ) -> None:
        self._populate_model_combo(
            self.model_combos[function], function, setting
        )
        self._populate_fallback_combo(
            self.fallback_combos[function], function, setting
        )
        model_tip, fallback_tip = self._function_widget_tooltips(function, setting)
        self.model_combos[function].setToolTip(model_tip)
        self.fallback_combos[function].setToolTip(fallback_tip)

    def _populate_model_combo(
        self, combo: QComboBox, function: str, setting: FunctionSetting
    ) -> None:
        blocked = combo.blockSignals(True)
        try:
            combo.clear()
            if setting.method not in AI_METHODS[function]:
                combo.addItem("—", None)
                combo.setEnabled(False)
                return
            for spec in self._usable_models:
                # La etiqueta del catálogo ya identifica al proveedor (DeepSeek,
                # Gemini, Qwen); se muestra tal cual para no alargar la celda.
                combo.addItem(spec.label, spec.id)
            if combo.count() == 0:
                combo.addItem("Sin modelos disponibles", None)
                combo.setEnabled(False)
                return
            combo.setEnabled(True)
            if setting.model_id and combo.findData(setting.model_id) < 0:
                spec = MODEL_SPECS.get(setting.model_id)
                label = spec.label if spec is not None else setting.model_id
                combo.addItem(f"{label} · no disponible", setting.model_id)
            self._select_combo_data(combo, setting.model_id)
        finally:
            combo.blockSignals(blocked)

    def _populate_fallback_combo(
        self, combo: QComboBox, function: str, setting: FunctionSetting
    ) -> None:
        blocked = combo.blockSignals(True)
        try:
            combo.clear()
            if setting.method not in AI_METHODS[function]:
                combo.addItem("—", None)
                combo.setEnabled(False)
                return
            allowed = ALLOWED_FALLBACKS[function]
            for fallback in allowed:
                combo.addItem(FALLBACK_LABELS.get(fallback, fallback), fallback)
            combo.setEnabled(len(allowed) > 1)
            desired = setting.fallback if setting.fallback in allowed else "none"
            self._select_combo_data(combo, desired)
        finally:
            combo.blockSignals(blocked)

    def _refresh_function_label(self, function: str, setting: FunctionSetting) -> None:
        label = self.function_labels[function]
        tooltip = self._function_tooltip(function)
        if (
            function == "metadata"
            and setting.method == "same_as_narration"
            and self._config is not None
        ):
            effective = self._config.setting("metadata")
            model_text = ""
            if effective.model_id and effective.model_id in MODEL_SPECS:
                model_text = f" con {MODEL_SPECS[effective.model_id].label}"
            tooltip += (
                f" Efectivo: {METHOD_LABELS.get(effective.method, effective.method)}"
                f"{model_text}, respaldo "
                f"{FALLBACK_LABELS.get(effective.fallback, effective.fallback)}."
            )
        label.setToolTip(tooltip)

    def _function_widget_tooltips(
        self, function: str, setting: FunctionSetting
    ) -> Tuple[str, str]:
        if setting.method in AI_METHODS[function]:
            model_tip = "Modelo de IA que usará esta función."
            if len(ALLOWED_FALLBACKS[function]) > 1:
                fallback_tip = (
                    "Qué hacer si la IA falla después de los reintentos "
                    "automáticos (hasta 2 reintentos; cada uno consume tokens). "
                    "Si eliges «Sin respaldo», no se usará otro método ni "
                    "proveedor; se registrará una advertencia, la ejecución "
                    "puede continuar degradada y los segmentos afectados pueden "
                    "quedar sin traducir."
                )
                allowed = ALLOWED_FALLBACKS[function]
                extras = []
                if "google" in allowed:
                    extras.append(
                        "«Usar Google» pasa los segmentos afectados a Google "
                        "(gratuito, sin IA)."
                    )
                if "rules" in allowed:
                    extras.append(
                        "«Usar reglas» aplica reglas deterministas locales "
                        "(clasificación, glosario o QA), sin costo de API."
                    )
                if "keep" in allowed:
                    extras.append(
                        "«Conservar original» mantiene el título/índice original."
                    )
                if extras:
                    fallback_tip += " " + " ".join(extras)
            else:
                fallback_tip = (
                    "Esta función no admite otro respaldo: si la IA falla se "
                    "registrará una advertencia y se continuará sin ese apoyo; "
                    "no se usará Google ni otro método. El resultado puede quedar "
                    "marcado como parcial/degradado."
                )
            return model_tip, fallback_tip
        if setting.method == "same_as_narration":
            text = (
                "Igual que narración: no admite modelo ni respaldo propios."
            )
            if self._config is not None:
                effective = self._config.setting("metadata")
                model_text = ""
                if effective.model_id and effective.model_id in MODEL_SPECS:
                    model_text = f" con {MODEL_SPECS[effective.model_id].label}"
                text += (
                    f" Se usará {METHOD_LABELS.get(effective.method, effective.method)}"
                    f"{model_text} y respaldo "
                    f"{FALLBACK_LABELS.get(effective.fallback, effective.fallback)}."
                )
            return text, text
        text = "No aplica: el método seleccionado no usa IA."
        return text, text

    def _sync_preset_buttons(self) -> None:
        selected = self._config_preset_id()
        for preset_id, button in self.preset_buttons.items():
            if preset_id == selected:
                button.setChecked(True)
        for preset_id, button in self.preset_buttons.items():
            if preset_id != selected:
                button.setChecked(False)
        if selected == CUSTOM_PRESET_ID:
            self.preset_description_label.setText(_CUSTOM_DESCRIPTION)
        else:
            spec = PRESET_SPECS.get(selected)
            self.preset_description_label.setText(spec.description if spec else "")

    def _set_provider_combo(self, provider: Optional[str]) -> None:
        index = -1
        if provider is not None:
            index = self.provider_combo.findData(provider)
        if index < 0:
            index = 0
        blocked = self.provider_combo.blockSignals(True)
        try:
            self.provider_combo.setCurrentIndex(index)
        finally:
            self.provider_combo.blockSignals(blocked)

    def _set_combo_data(self, combo: QComboBox, data: Any) -> None:
        blocked = combo.blockSignals(True)
        try:
            self._select_combo_data(combo, data)
        finally:
            combo.blockSignals(blocked)

    @staticmethod
    def _select_combo_data(combo: QComboBox, data: Any) -> None:
        index = combo.findData(data)
        if index < 0 and data is None:
            # Algunas versiones de Qt no encuentran el QVariant nulo con findData.
            for candidate in range(combo.count()):
                if combo.itemData(candidate) is None:
                    index = candidate
                    break
        if index >= 0:
            combo.setCurrentIndex(index)

    # ---------------------------------------------------------- estado y cálculo
    def _allowed_methods(self, function: str) -> Tuple[str, ...]:
        methods = ALLOWED_METHODS[function]
        if self._providers:
            return methods
        return tuple(method for method in methods if method not in AI_METHODS[function])

    def _current_preferred_provider(self) -> Optional[str]:
        if not self._providers:
            return None
        candidate = _provider_id(self.provider_combo.currentData())
        if candidate is not None and candidate in self._providers:
            return candidate
        if self._preferred_provider in self._providers:
            return self._preferred_provider
        return self._providers[0] if self._providers else None

    def _config_preset_id(self) -> str:
        if self._config is None:
            return CUSTOM_PRESET_ID
        preset_id = self._matching_preset(self._config)
        if preset_id is not None and preset_id in self._available_preset_ids:
            return preset_id
        return CUSTOM_PRESET_ID

    def _current_budget(self) -> Optional[float]:
        if self.unlimited_checkbox.isChecked():
            return None
        return float(self.budget_spin.value())

    def _default_model_id(self) -> Optional[str]:
        quality = self._config.quality if self._config is not None else None
        if quality not in QUALITY_TIERS:
            quality = "balanced"
        order: List[str] = []
        preferred = self._current_preferred_provider()
        if preferred is not None:
            order.append(preferred)
        order.extend(provider for provider in self._providers if provider not in order)
        for provider in order:
            mapping = AI_MODEL_BY_TIER_AND_PROVIDER.get(quality, {})
            model_id = mapping.get(provider)
            if model_id and model_id in self._usable_model_ids:
                return model_id
        return self._usable_models[0].id if self._usable_models else None

    def _availability_text(self) -> str:
        if not self._providers:
            return (
                "Sin proveedores IA configurados. Solo está disponible 100% "
                "Google; los métodos locales están en standby. Configura una API "
                "key en «Proveedores de IA» para habilitar la IA."
            )
        labels = ", ".join(PROVIDER_SPECS[provider].label for provider in self._providers)
        return (
            f"Proveedores IA disponibles: {labels}. El proveedor preferido se "
            "usa al resolver los presets con IA; no se muestran claves."
        )

    def _function_tooltip(self, function: str) -> str:
        allowed = ", ".join(
            METHOD_LABELS.get(method, method)
            for method in self._allowed_methods(function)
        )
        fallbacks = ", ".join(
            FALLBACK_LABELS.get(fallback, fallback)
            for fallback in ALLOWED_FALLBACKS[function]
        )
        return (
            f"Métodos permitidos: {allowed}. Respaldos permitidos si la IA falla: "
            f"{fallbacks}."
        )

    @staticmethod
    def _format_count(value: Any) -> str:
        try:
            number = int(value)
        except (TypeError, ValueError):
            return str(value)
        return f"{number:,}".replace(",", ".")

    def _refresh_estimate(self) -> None:
        config = self._config
        estimate: Optional[CostEstimate] = None
        if config is not None:
            try:
                config.validate()
                estimate = estimate_cost(config, self.book_stats)
            except Exception:
                estimate = None
        self._estimate = estimate

        if estimate is None:
            self.estimate_total_label.setText("Total estimado: —")
            self.estimate_breakdown_label.setText("—")
        else:
            self.estimate_total_label.setText(
                f"Total estimado: {_format_usd(estimate.total_usd)}"
            )
            lines = []
            for item in estimate.functions:
                label = FUNCTION_LABELS.get(item.function, item.function)
                lines.append(f"{label}: {_format_usd(item.cost_usd)}")
            self.estimate_breakdown_label.setText("\n".join(lines))
        self._refresh_budget_state()

    def _refresh_budget_state(self) -> None:
        estimate = self._estimate
        budget = self._current_budget()
        acceptable = estimate is not None and self._config is not None
        warning = ""
        if (
            estimate is not None
            and budget is not None
            and _exceeds_budget(estimate.total_usd, budget)
        ):
            warning = _over_budget_message(estimate.total_usd, budget)
            acceptable = False
        self.budget_warning_label.setText(warning)
        self.budget_warning_label.setVisible(bool(warning))

        if estimate is None:
            footer = "Total estimado: —"
            footer_over = False
        else:
            budget_text = (
                "Sin límite" if budget is None else _format_budget(budget)
            )
            footer = (
                f"Total estimado: {_format_usd(estimate.total_usd)} · "
                f"Presupuesto: {budget_text}"
            )
            footer_over = bool(warning)
            if footer_over:
                footer += " · superado (sube el presupuesto o marca «Sin límite»)"
        self.footer_summary_label.setText(footer)
        self.footer_summary_label.setStyleSheet(
            "color: #b42318; font-weight: 600;"
            if footer_over
            else "font-weight: 600;"
        )
        if self.accept_btn is not None:
            self.accept_btn.setEnabled(acceptable)

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def _clear_error(self) -> None:
        self.error_label.setText("")
        self.error_label.setVisible(False)

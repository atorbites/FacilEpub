"""Modelos compartidos del modo novela ligera (Hito 2).

Los usan el motor de funciones IA, la integración con EPUB y el orquestador.
No contienen lógica de red ni de interfaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .ai_providers import Usage

# Categorías de segmento aprobadas para la clasificación.
CATEGORY_DIALOGUE = "dialogue"
CATEGORY_MONOLOGUE = "monologue"
CATEGORY_NARRATION = "narration"
CATEGORY_SFX = "sfx"
CATEGORY_NO_TRANSLATE = "no_translate"

CATEGORY_CHOICES = (
    CATEGORY_DIALOGUE,
    CATEGORY_MONOLOGUE,
    CATEGORY_NARRATION,
    CATEGORY_SFX,
    CATEGORY_NO_TRANSLATE,
)

CATEGORY_LABELS = {
    CATEGORY_DIALOGUE: "Diálogo",
    CATEGORY_MONOLOGUE: "Monólogo",
    CATEGORY_NARRATION: "Narración",
    CATEGORY_SFX: "Onomatopeya",
    CATEGORY_NO_TRANSLATE: "No traducir",
}

VOICE_CATEGORIES = frozenset({CATEGORY_DIALOGUE, CATEGORY_MONOLOGUE})
NARRATION_CATEGORIES = frozenset({CATEGORY_NARRATION, CATEGORY_SFX})
SKIP_CATEGORIES = frozenset({CATEGORY_NO_TRANSLATE})


@dataclass
class Segment:
    """Unidad traducible extraída de un EPUB.

    ``id`` es estable dentro de un libro y lo asigna la capa de EPUB.
    ``category`` la rellenan las reglas o la IA antes de traducir.
    """

    id: int
    chapter_index: int
    source_text: str
    category: str = CATEGORY_NARRATION
    translation: Optional[str] = None
    method: Optional[str] = None
    error: Optional[str] = None


@dataclass
class UsageRecord:
    """Uso real de una llamada a un proveedor, para informes de costo."""

    provider: str
    model: str
    purpose: str
    usage: Usage
    latency_s: float = 0.0


@dataclass
class AnalysisResult:
    """Biblia de personajes, glosario y resumen devueltos por el análisis."""

    characters: List[Dict[str, Any]] = field(default_factory=list)
    glossary: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AIFunctionResult:
    """Resultado de una función IA: datos + uso real de todas sus llamadas.

    ``issues`` recoge, en las funciones que admiten respuesta parcial, los
    motivos por los que algunos ids quedaron fuera (id faltante, id no enviado,
    clave o valor inválido, traducción vacía). Nunca contiene secretos.
    """

    data: Any
    usages: List[UsageRecord] = field(default_factory=list)
    issues: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class LightNovelRunOptions:
    """Opciones de ejecución que no forman parte del preset en sí."""

    preferred_provider: Optional[str] = None
    max_budget_usd: Optional[float] = None


__all__ = [
    "AIFunctionResult",
    "AnalysisResult",
    "CATEGORY_CHOICES",
    "CATEGORY_DIALOGUE",
    "CATEGORY_LABELS",
    "CATEGORY_MONOLOGUE",
    "CATEGORY_NARRATION",
    "CATEGORY_NO_TRANSLATE",
    "CATEGORY_SFX",
    "LightNovelRunOptions",
    "NARRATION_CATEGORIES",
    "SKIP_CATEGORIES",
    "Segment",
    "UsageRecord",
    "VOICE_CATEGORIES",
]

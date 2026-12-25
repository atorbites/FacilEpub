"""Núcleo del modo novela ligera de FacilEpub.

Define las funciones aprobadas, la matriz de métodos, la rejilla de presets, la
resolución de proveedor/modelo y un estimador de costos previo a la ejecución.

No hace llamadas a APIs ni escribe archivos: es la capa de configuración y
planificación que consumirán el orquestador y la interfaz.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import ceil
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from .ai_catalog import MODEL_SPECS, calculate_cost_usd

# ---------------------------------------------------------------------------
# Funciones y métodos aprobados
# ---------------------------------------------------------------------------

# El orden se usa para mostrar la matriz en la interfaz.
FUNCTIONS: Tuple[str, ...] = (
    "analysis",
    "classification",
    "voice",
    "narration",
    "name_review",
    "qa",
    "metadata",
    "context",
)

FUNCTION_LABELS: Dict[str, str] = {
    "analysis": "Análisis y biblia de personajes",
    "classification": "Clasificación de segmentos",
    "voice": "Traducción de voz de personaje",
    "narration": "Traducción de narración",
    "name_review": "Revisión de nombres y términos",
    "qa": "QA final",
    "metadata": "Metadatos, títulos e índice",
    "context": "Contexto entre capítulos",
}

ALLOWED_METHODS: Dict[str, Tuple[str, ...]] = {
    "analysis": ("manual", "ai"),
    "classification": ("rules", "rules_ai", "ai"),
    "voice": ("google", "ai"),
    "narration": ("google", "ai"),
    "name_review": ("off", "rules", "rules_ai", "ai"),
    "qa": ("rules", "rules_ai_sample", "rules_ai_full"),
    "metadata": ("keep", "google", "ai", "same_as_narration"),
    "context": ("off", "ai"),
}

# Métodos que consumen un modelo de IA.
AI_METHODS: Dict[str, Tuple[str, ...]] = {
    "analysis": ("ai",),
    "classification": ("rules_ai", "ai"),
    "voice": ("ai",),
    "narration": ("ai",),
    "name_review": ("rules_ai", "ai"),
    "qa": ("rules_ai_sample", "rules_ai_full"),
    "metadata": ("ai",),
    "context": ("ai",),
}

METHOD_LABELS: Dict[str, str] = {
    "manual": "Manual / importar",
    "rules": "Solo reglas",
    "rules_ai": "Reglas + IA para dudosos",
    "ai": "IA",
    "google": "Google",
    "off": "Desactivada",
    "keep": "Conservar original",
    "same_as_narration": "Igual que narración",
    "rules_ai_sample": "Reglas + IA (muestra)",
    "rules_ai_full": "Reglas + IA (completo)",
}

# Si una función con IA falla, qué respaldo admite. El usuario puede cambiar
# el respaldo por función en un preset personalizado. "none" significa no usar
# otro método/proveedor; las funciones auxiliares pueden continuar degradadas y
# la salida puede quedar parcial.
ALLOWED_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "analysis": ("none",),
    "classification": ("none", "rules"),
    "voice": ("none", "google"),
    "narration": ("none", "google"),
    "name_review": ("none", "rules"),
    "qa": ("none", "rules"),
    "metadata": ("none", "google", "keep"),
    "context": ("none",),
}

FALLBACK_LABELS: Dict[str, str] = {
    "none": "Sin respaldo (continuar degradado)",
    "google": "Usar Google",
    "rules": "Usar reglas",
    "keep": "Conservar original",
}

QUALITY_TIERS: Tuple[str, ...] = ("economy", "balanced", "quality")
QUALITY_LABELS: Dict[str, str] = {
    "economy": "Económico",
    "balanced": "Equilibrado",
    "quality": "Calidad",
}

# Orden de preferencia por defecto cuando hay varias claves configuradas.
# Alibaba primero porque sus modelos Qwen actuales son los más baratos y los
# que se usarán en las pruebas del Hito 1/3; DeepSeek y Gemini quedan como
# alternativas y el usuario podrá cambiar la preferencia en la interfaz.
DEFAULT_AI_PROVIDER_ORDER: Tuple[str, ...] = ("alibaba", "deepseek", "gemini")

# Modelo a usar por nivel de calidad y proveedor. Los IDs deben existir en
# ai_catalog.MODEL_SPECS.
AI_MODEL_BY_TIER_AND_PROVIDER: Dict[str, Dict[str, str]] = {
    "economy": {
        "alibaba": "qwen3.7-flash-2026-07-15",
        "deepseek": "deepseek-flash",
        "gemini": "gemini-2.5-flash-lite",
    },
    "balanced": {
        "alibaba": "qwen4-35b-a3b",
        "deepseek": "deepseek-flash",
        "gemini": "gemini-3.1-flash-lite",
    },
    "quality": {
        "alibaba": "qwen3.8-flash",
        "deepseek": "deepseek-v4-pro",
        "gemini": "gemini-3.8-flash",
    },
}

QUALITY_DESCRIPTIONS: Dict[str, str] = {
    "economy": (
        "Modelos IA más baratos. QA con muestra y revisión de nombres con "
        "reglas + IA cuando el preset lo permita."
    ),
    "balanced": (
        "Equilibrio entre costo y calidad. Modelos Qwen4/DeepSeek Flash/Gemini "
        "Flash-Lite según disponibilidad."
    ),
    "quality": (
        "Modelos IA de mayor calidad (Qwen3.8 Flash, DeepSeek V4 Pro o "
        "Gemini 3.8 Flash) y QA más completa."
    ),
}


class PresetUnavailableError(RuntimeError):
    """El preset requiere un proveedor de IA que no está configurado."""


# ---------------------------------------------------------------------------
# Configuración de funciones y presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FunctionSetting:
    """Método elegido para una función y su respaldo si la IA falla."""

    method: str
    model_id: Optional[str] = None
    fallback: str = "none"

    def to_dict(self) -> Dict[str, Optional[str]]:
        return {"method": self.method, "model_id": self.model_id, "fallback": self.fallback}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FunctionSetting":
        return cls(
            method=str(data.get("method", "")),
            model_id=data.get("model_id") or None,
            fallback=str(data.get("fallback", "none")),
        )


def _validate_function_setting(
    function: str, setting: FunctionSetting, functions: Mapping[str, FunctionSetting]
) -> None:
    if function not in ALLOWED_METHODS:
        raise ValueError(f"Función desconocida: {function!r}")
    if setting.method not in ALLOWED_METHODS[function]:
        raise ValueError(
            f"Método {setting.method!r} no permitido para {function!r}; "
            f"permitidos: {ALLOWED_METHODS[function]}"
        )
    if setting.method == "same_as_narration":
        if function != "metadata":
            raise ValueError("same_as_narration solo es válido para metadata")
        if setting.model_id is not None:
            raise ValueError("same_as_narration no debe llevar model_id")
        if setting.fallback != "none":
            raise ValueError("same_as_narration no admite fallback propio; usa el de narración")
        narration = functions.get("narration")
        if narration is None:
            raise ValueError("metadata con same_as_narration requiere la función narration")
        # El método efectivo se valida al resolver effective_function_setting.
        return

    if setting.method in AI_METHODS[function]:
        if not setting.model_id:
            raise ValueError(f"El método IA de {function!r} requiere model_id")
        if setting.model_id not in MODEL_SPECS:
            raise ValueError(f"Modelo desconocido: {setting.model_id!r}")
        if setting.fallback not in ALLOWED_FALLBACKS[function]:
            raise ValueError(
                f"Fallback {setting.fallback!r} no permitido para {function!r}; "
                f"permitidos: {ALLOWED_FALLBACKS[function]}"
            )
    else:
        if setting.model_id is not None:
            raise ValueError(f"El método {setting.method!r} no debe llevar model_id")
        if setting.fallback != "none":
            raise ValueError(f"El método {setting.method!r} no admite respaldo")


def effective_function_setting(
    function: str, functions: Mapping[str, FunctionSetting]
) -> FunctionSetting:
    """Devuelve la configuración efectiva (resuelve metadata=same_as_narration)."""
    setting = functions[function]
    if function == "metadata" and setting.method == "same_as_narration":
        narration = functions["narration"]
        if narration.method == "google":
            return FunctionSetting(method="google", fallback="none")
        # Narración con IA: metadata usa el mismo modelo y hereda su fallback.
        return FunctionSetting(
            method="ai",
            model_id=narration.model_id,
            fallback=narration.fallback,
        )
    return setting


@dataclass(frozen=True)
class LightNovelConfig:
    """Configuración de una ejecución del modo novela ligera."""

    preset_id: str
    coverage: str  # google | hybrid | ai | custom
    quality: Optional[str]  # economy | balanced | quality | None
    functions: Mapping[str, FunctionSetting]

    def validate(self) -> None:
        if not self.preset_id:
            raise ValueError("La configuración requiere preset_id")
        if self.coverage not in ("google", "hybrid", "ai", "custom"):
            raise ValueError(f"Cobertura desconocida: {self.coverage!r}")
        if self.coverage == "google" and self.quality is not None:
            raise ValueError("La cobertura 100% Google no debe tener nivel de calidad IA")
        if self.coverage in ("hybrid", "ai") and self.quality not in QUALITY_TIERS:
            raise ValueError(
                f"La cobertura {self.coverage!r} requiere quality en {QUALITY_TIERS}"
            )
        if self.quality is not None and self.quality not in QUALITY_TIERS:
            raise ValueError(f"Nivel de calidad desconocido: {self.quality!r}")
        for function in FUNCTIONS:
            if function not in self.functions:
                raise ValueError(f"Falta la función {function!r} en la configuración")
            _validate_function_setting(function, self.functions[function], self.functions)
        # Valida el método efectivo de metadata si apunta a narración.
        effective_metadata = effective_function_setting("metadata", self.functions)
        if self.functions["metadata"].method == "same_as_narration":
            _validate_function_setting("metadata", effective_metadata, self.functions)
        # No permitir funciones desconocidas extra.
        extra = set(self.functions) - set(FUNCTIONS)
        if extra:
            raise ValueError(f"Funciones desconocidas en la configuración: {sorted(extra)}")
        # Invariantes de cobertura: una configuración etiquetada como 100%
        # Google o 100% IA no puede mezclar métodos que contradigan su nombre.
        for function in FUNCTIONS:
            setting = effective_function_setting(function, self.functions)
            uses_ai = setting.method in AI_METHODS[function]
            if self.coverage == "google":
                if uses_ai or setting.model_id:
                    raise ValueError(
                        f"La cobertura 100% Google no admite IA en {function!r} "
                        f"(método actual: {setting.method!r})"
                    )
                if setting.fallback != "none":
                    raise ValueError(
                        f"La cobertura 100% Google no admite fallback en {function!r}"
                    )
            elif self.coverage == "ai":
                if not uses_ai:
                    raise ValueError(
                        f"La cobertura 100% IA requiere un método con IA en {function!r} "
                        f"(método actual: {setting.method!r}); usa cobertura 'custom' "
                        "para mezclar métodos."
                    )
                if setting.fallback != "none":
                    raise ValueError(
                        f"La cobertura 100% IA no admite fallback en {function!r}"
                    )
        # La matriz híbrida aprobada usa IA para análisis/voz y Google para
        # narración. Cualquier mezcla distinta debe etiquetarse como 'custom'.
        if self.coverage == "hybrid":
            if self.functions["analysis"].method != "ai":
                raise ValueError("Un preset híbrido requiere análisis con IA")
            if self.functions["voice"].method != "ai":
                raise ValueError("Un preset híbrido requiere voz de personaje con IA")
            if self.functions["narration"].method != "google":
                raise ValueError("Un preset híbrido requiere narración con Google")

    def setting(self, function: str) -> FunctionSetting:
        """Configuración efectiva de una función (resuelve metadata)."""
        return effective_function_setting(function, self.functions)

    def with_function(self, function: str, setting: FunctionSetting) -> "LightNovelConfig":
        """Devuelve una copia personalizada con una función cambiada."""
        if function not in self.functions:
            raise ValueError(f"Función desconocida: {function!r}")
        new_functions = dict(self.functions)
        new_functions[function] = setting
        # Al personalizar una sola función, el preset resultante ya no es el
        # preset original. Se conserva el nivel de calidad como referencia de
        # los modelos; la cobertura pasa a "custom".
        new_config = LightNovelConfig(
            preset_id="custom",
            coverage="custom",
            quality=self.quality,
            functions=new_functions,
        )
        new_config.validate()
        return new_config

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "coverage": self.coverage,
            "quality": self.quality,
            "functions": {
                function: self.functions[function].to_dict() for function in FUNCTIONS
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LightNovelConfig":
        functions = {
            function: FunctionSetting.from_dict(data["functions"][function])
            for function in FUNCTIONS
        }
        config = cls(
            preset_id=str(data.get("preset_id", "custom")),
            coverage=str(data.get("coverage", "custom")),
            quality=data.get("quality") or None,
            functions=functions,
        )
        config.validate()
        return config


@dataclass(frozen=True)
class PresetSpec:
    id: str
    label: str
    coverage: str
    quality: Optional[str]
    description: str
    requires_ai: bool


PRESET_SPECS: Dict[str, PresetSpec] = {
    "google_100": PresetSpec(
        id="google_100",
        label="100% Google",
        coverage="google",
        quality=None,
        description=(
            "Todo el texto se traduce con Google; análisis manual/omitido y "
            "clasificación, revisión y QA por reglas. No usa claves de IA ni "
            "tiene contexto de personajes automático."
        ),
        requires_ai=False,
    ),
    "hybrid_economy": PresetSpec(
        id="hybrid_economy",
        label="Híbrido económico",
        coverage="hybrid",
        quality="economy",
        description=(
            "IA barata para biblia y voz de personaje; Google traduce narración; "
            "clasificación, revisión y QA por reglas."
        ),
        requires_ai=True,
    ),
    "hybrid_balanced": PresetSpec(
        id="hybrid_balanced",
        label="Híbrido equilibrado",
        coverage="hybrid",
        quality="balanced",
        description=(
            "IA para biblia, voz de personaje, revisión y QA; Google traduce "
            "narración. Clasificación con reglas + IA para dudosos."
        ),
        requires_ai=True,
    ),
    "hybrid_quality": PresetSpec(
        id="hybrid_quality",
        label="Híbrido calidad",
        coverage="hybrid",
        quality="quality",
        description=(
            "Como el híbrido equilibrado, con modelos IA de calidad, "
            "clasificación y revisión con IA, QA completo y metadatos IA; "
            "Google sigue encargándose de la narración."
        ),
        requires_ai=True,
    ),
    "ai_economy": PresetSpec(
        id="ai_economy",
        label="100% IA económico",
        coverage="ai",
        quality="economy",
        description=(
            "Todas las funciones usan IA (sin Google) con los modelos más "
            "baratos; QA con muestra y fallback estricto."
        ),
        requires_ai=True,
    ),
    "ai_balanced": PresetSpec(
        id="ai_balanced",
        label="100% IA equilibrado",
        coverage="ai",
        quality="balanced",
        description=(
            "Todas las funciones usan IA (sin Google) con modelos equilibrados; "
            "fallback estricto."
        ),
        requires_ai=True,
    ),
    "ai_quality": PresetSpec(
        id="ai_quality",
        label="100% IA calidad",
        coverage="ai",
        quality="quality",
        description=(
            "Todas las funciones usan IA (sin Google) con modelos de mayor "
            "calidad y QA completo; fallback estricto."
        ),
        requires_ai=True,
    ),
}

PRESET_ORDER: Tuple[str, ...] = (
    "google_100",
    "hybrid_economy",
    "hybrid_balanced",
    "hybrid_quality",
    "ai_economy",
    "ai_balanced",
    "ai_quality",
)


def _available_ai_provider(
    configured_providers: Iterable[str],
    quality: str,
    preferred_provider: Optional[str] = None,
) -> Optional[str]:
    configured = {
        str(provider).strip().lower() for provider in configured_providers if provider
    }
    order = list(DEFAULT_AI_PROVIDER_ORDER)
    if preferred_provider:
        preferred = str(preferred_provider).strip().lower()
        if preferred in DEFAULT_AI_PROVIDER_ORDER:
            order = [preferred] + [p for p in order if p != preferred]
    for provider in order:
        if provider in configured and provider in AI_MODEL_BY_TIER_AND_PROVIDER[quality]:
            return provider
    return None


def _ai_setting(model_id: str, fallback: str = "none") -> FunctionSetting:
    return FunctionSetting(method="ai", model_id=model_id, fallback=fallback)


def _build_google_functions() -> Dict[str, FunctionSetting]:
    return {
        "analysis": FunctionSetting(method="manual"),
        "classification": FunctionSetting(method="rules"),
        "voice": FunctionSetting(method="google"),
        "narration": FunctionSetting(method="google"),
        "name_review": FunctionSetting(method="rules"),
        "qa": FunctionSetting(method="rules"),
        "metadata": FunctionSetting(method="google"),
        "context": FunctionSetting(method="off"),
    }


def _build_hybrid_functions(quality: str, model_id: str) -> Dict[str, FunctionSetting]:
    if quality == "economy":
        return {
            "analysis": _ai_setting(model_id),
            "classification": FunctionSetting(method="rules"),
            "voice": _ai_setting(model_id, fallback="google"),
            "narration": FunctionSetting(method="google"),
            "name_review": FunctionSetting(method="rules"),
            "qa": FunctionSetting(method="rules"),
            "metadata": FunctionSetting(method="google"),
            "context": FunctionSetting(method="off"),
        }
    if quality == "balanced":
        return {
            "analysis": _ai_setting(model_id),
            "classification": FunctionSetting(method="rules_ai", model_id=model_id, fallback="rules"),
            "voice": _ai_setting(model_id, fallback="google"),
            "narration": FunctionSetting(method="google"),
            "name_review": FunctionSetting(method="rules_ai", model_id=model_id, fallback="rules"),
            "qa": FunctionSetting(method="rules_ai_sample", model_id=model_id, fallback="rules"),
            "metadata": FunctionSetting(method="google"),
            "context": _ai_setting(model_id),
        }
    # quality
    return {
        "analysis": _ai_setting(model_id),
        "classification": FunctionSetting(method="ai", model_id=model_id, fallback="rules"),
        "voice": _ai_setting(model_id, fallback="google"),
        "narration": FunctionSetting(method="google"),
        "name_review": FunctionSetting(method="ai", model_id=model_id, fallback="rules"),
        "qa": FunctionSetting(method="rules_ai_full", model_id=model_id, fallback="rules"),
        "metadata": FunctionSetting(method="ai", model_id=model_id, fallback="google"),
        "context": _ai_setting(model_id),
    }


def _build_ai_functions(quality: str, model_id: str) -> Dict[str, FunctionSetting]:
    qa_method = "rules_ai_full" if quality == "quality" else "rules_ai_sample"
    return {
        "analysis": _ai_setting(model_id),
        "classification": FunctionSetting(method="ai", model_id=model_id, fallback="none"),
        "voice": _ai_setting(model_id),
        "narration": _ai_setting(model_id),
        "name_review": FunctionSetting(method="ai", model_id=model_id, fallback="none"),
        "qa": FunctionSetting(method=qa_method, model_id=model_id, fallback="none"),
        "metadata": _ai_setting(model_id),
        "context": _ai_setting(model_id),
    }


def resolve_preset(
    preset_id: str,
    configured_providers: Iterable[str],
    preferred_provider: Optional[str] = None,
) -> LightNovelConfig:
    """Materializa un preset con los proveedores de IA configurados.

    Para los presets híbridos/IA se elige un proveedor disponible (preferido o
    el orden por defecto) y su modelo para el nivel de calidad del preset.
    """
    spec = PRESET_SPECS.get(preset_id)
    if spec is None:
        raise ValueError(f"Preset desconocido: {preset_id!r}")
    if not spec.requires_ai:
        functions = _build_google_functions()
        config = LightNovelConfig(
            preset_id=spec.id,
            coverage=spec.coverage,
            quality=None,
            functions=functions,
        )
        config.validate()
        return config

    assert spec.quality is not None
    provider = _available_ai_provider(configured_providers, spec.quality, preferred_provider)
    if provider is None:
        raise PresetUnavailableError(
            "El preset requiere un proveedor de IA configurado (DeepSeek, Gemini o Alibaba). "
            "Configura una API key en Proveedores de IA o elige 100% Google."
        )
    model_id = AI_MODEL_BY_TIER_AND_PROVIDER[spec.quality][provider]
    if spec.coverage == "hybrid":
        functions = _build_hybrid_functions(spec.quality, model_id)
    else:
        functions = _build_ai_functions(spec.quality, model_id)
    config = LightNovelConfig(
        preset_id=spec.id,
        coverage=spec.coverage,
        quality=spec.quality,
        functions=functions,
    )
    config.validate()
    return config


def available_presets(configured_providers: Iterable[str]) -> Tuple[PresetSpec, ...]:
    """Presets que pueden usarse con los proveedores configurados."""
    providers = {
        str(provider).strip().lower() for provider in configured_providers if provider
    }
    result = []
    for preset_id in PRESET_ORDER:
        spec = PRESET_SPECS[preset_id]
        if not spec.requires_ai or any(
            p in ("alibaba", "deepseek", "gemini") for p in providers
        ):
            result.append(spec)
    return tuple(result)


# ---------------------------------------------------------------------------
# Estimador de costos
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BookStats:
    """Datos del libro usados para estimar tokens y costo.

    Si no se conocen los caracteres de voz de personaje, se reparten al 50 %
    (supuesto conservador hasta que la clasificación real esté disponible).
    ``segments`` se puede omitir y se estima con un promedio de 31 caracteres
    por segmento (el valor aproximado de la novela de prueba).
    """

    characters: int
    segments: int = 0
    voice_characters: Optional[int] = None
    voice_segments: Optional[int] = None


# Tokens aproximados por carácter japonés (hipótesis inicial; se calibrará con
# usage real de las APIs). El español suele ocupar más caracteres pero menos
# tokens por carácter; ambos factores se compensan en ~0.8 tokens/carácter.
INPUT_TOKENS_PER_CHAR = 0.8
OUTPUT_TOKENS_PER_CHAR = 0.8

# Traducción por bloques (los tamaños se irán ajustando con el piloto).
TRANSLATION_CHUNK_CHARS = 4000
TRANSLATION_PROMPT_OVERHEAD_TOKENS = 1200
TRANSLATION_OUTPUT_OVERHEAD_TOKENS = 80

# Estimaciones para funciones auxiliares. Son deliberadamente conservadoras;
# se calibrarán contra el usage real en el Hito 3.
ANALYSIS_PROMPT_OVERHEAD_TOKENS = 500
ANALYSIS_OUTPUT_TOKENS = 4000
CLASSIFICATION_PROMPT_OVERHEAD_TOKENS = 600
CLASSIFICATION_OUTPUT_TOKENS_PER_SEGMENT = 12
CLASSIFICATION_AI_SHARES = {"rules": 0.0, "rules_ai": 0.3, "ai": 1.0}
NAME_REVIEW_AI_SHARES = {"off": 0.0, "rules": 0.0, "rules_ai": 0.2, "ai": 1.0}
NAME_REVIEW_INPUT_FACTOR = 1.2
NAME_REVIEW_OUTPUT_FRACTION = 0.15
NAME_REVIEW_PROMPT_OVERHEAD_TOKENS = 500
QA_AI_SHARES = {"rules": 0.0, "rules_ai_sample": 0.2, "rules_ai_full": 1.0}
QA_INPUT_FACTOR = 2.0
QA_OUTPUT_FRACTION = 0.10
QA_PROMPT_OVERHEAD_TOKENS = 300
METADATA_AI_INPUT_TOKENS = 2000
METADATA_AI_OUTPUT_TOKENS = 800
CONTEXT_CHAPTER_SEGMENTS = 150
CONTEXT_AI_INPUT_FRACTION = 0.15
CONTEXT_AI_OUTPUT_TOKENS_PER_CHAPTER = 300
DEFAULT_AVERAGE_SEGMENT_CHARS = 31
DEFAULT_VOICE_SHARE = 0.5

ESTIMATOR_ASSUMPTIONS: Tuple[str, ...] = (
    "Tokens ≈ 0,8 × caracteres japoneses de entrada y ≈ 0,8 × caracteres de salida.",
    "Traducción por bloques de ~4000 caracteres con 1200 tokens de instrucciones/contexto por bloque.",
    "El análisis usa ~0,8 × caracteres de entrada y 4000 tokens de salida estimados.",
    "Clasificación/IA: 30 % del texto con reglas+IA o 100 % con IA, ~12 tokens de salida por segmento.",
    "Revisión de nombres: 20 % (reglas+IA) o 100 % (IA) del texto traducido.",
    "QA: 20 % (muestra) o 100 % (completo) del texto traducido; las reglas no tienen costo.",
    "No incluye caché de proveedor, posibles reintentos, fallbacks ni tokens de "
    "razonamiento; es una estimación previa que se calibrará con el gasto real.",
)


@dataclass(frozen=True)
class _ResolvedBookStats:
    characters: int
    segments: int
    voice_characters: int
    voice_segments: int
    narration_characters: int
    narration_segments: int


def _resolve_book_stats(stats: BookStats) -> _ResolvedBookStats:
    characters = max(0, int(stats.characters))
    if characters == 0:
        # Sin texto no hay nada que traducir, aunque se haya indicado un
        # número de segmentos; evita cobrar costes fijos en un libro vacío.
        segments = 0
        voice_characters = 0
        voice_segments = 0
    else:
        if stats.segments and stats.segments > 0:
            segments = int(stats.segments)
        else:
            segments = max(1, ceil(characters / DEFAULT_AVERAGE_SEGMENT_CHARS))
        voice_characters = (
            int(stats.voice_characters)
            if stats.voice_characters is not None
            else int(round(characters * DEFAULT_VOICE_SHARE))
        )
        voice_segments = (
            int(stats.voice_segments)
            if stats.voice_segments is not None
            else int(round(segments * DEFAULT_VOICE_SHARE))
        )
    if not (0 <= voice_characters <= characters):
        raise ValueError("voice_characters debe estar entre 0 y characters")
    if not (0 <= voice_segments <= segments):
        raise ValueError("voice_segments debe estar entre 0 y segments")
    return _ResolvedBookStats(
        characters=characters,
        segments=segments,
        voice_characters=voice_characters,
        voice_segments=voice_segments,
        narration_characters=characters - voice_characters,
        narration_segments=segments - voice_segments,
    )


@dataclass(frozen=True)
class FunctionCostEstimate:
    function: str
    method: str
    model_id: Optional[str]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    note: str = ""


@dataclass(frozen=True)
class CostEstimate:
    functions: Tuple[FunctionCostEstimate, ...]
    total_input_tokens: int
    total_output_tokens: int
    total_usd: float
    assumptions: Tuple[str, ...]

    @property
    def by_function(self) -> Dict[str, FunctionCostEstimate]:
        return {item.function: item for item in self.functions}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "functions": [
                {
                    "function": item.function,
                    "method": item.method,
                    "model_id": item.model_id,
                    "input_tokens": item.input_tokens,
                    "output_tokens": item.output_tokens,
                    "cost_usd": round(item.cost_usd, 6),
                    "note": item.note,
                }
                for item in self.functions
            ],
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_usd": round(self.total_usd, 6),
            "assumptions": list(self.assumptions),
        }


def _translation_tokens(characters: int) -> Tuple[int, int]:
    if characters <= 0:
        return 0, 0
    chunks = max(1, ceil(characters / TRANSLATION_CHUNK_CHARS))
    input_tokens = ceil(characters * INPUT_TOKENS_PER_CHAR) + chunks * TRANSLATION_PROMPT_OVERHEAD_TOKENS
    output_tokens = ceil(characters * OUTPUT_TOKENS_PER_CHAR) + chunks * TRANSLATION_OUTPUT_OVERHEAD_TOKENS
    return input_tokens, output_tokens


def _ai_cost(
    model_id: Optional[str],
    input_tokens: int,
    output_tokens: int,
    when: Optional[datetime],
) -> float:
    if input_tokens == 0 and output_tokens == 0:
        return 0.0
    if not model_id:
        raise ValueError("Se requiere model_id para estimar una función con IA")
    return float(
        calculate_cost_usd(
            model_id,
            input_tokens,
            output_tokens,
            cached_input_tokens=0,
            when=when,
        )
    )


def estimate_cost(
    config: LightNovelConfig,
    stats: BookStats,
    *,
    when: Optional[datetime] = None,
) -> CostEstimate:
    """Estima tokens y costo por función para una configuración resuelta.

    ``config`` debe tener model_id en todas las funciones que usan IA. Los
    métodos sin IA (reglas, Google, manual, conservar) tienen costo cero.
    """
    config.validate()
    book = _resolve_book_stats(stats)
    if book.characters == 0 and book.segments == 0:
        empty_items = tuple(
            FunctionCostEstimate(
                function=function,
                method=config.setting(function).method,
                model_id=config.setting(function).model_id,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                note="Libro vacío",
            )
            for function in FUNCTIONS
        )
        return CostEstimate(
            functions=empty_items,
            total_input_tokens=0,
            total_output_tokens=0,
            total_usd=0.0,
            assumptions=ESTIMATOR_ASSUMPTIONS,
        )
    content_tokens = ceil(book.characters * INPUT_TOKENS_PER_CHAR)
    translated_content_tokens = ceil(book.characters * OUTPUT_TOKENS_PER_CHAR)
    items = []

    for function in FUNCTIONS:
        setting = config.setting(function)
        method = setting.method
        model_id = setting.model_id
        input_tokens = 0
        output_tokens = 0
        cost_usd = 0.0
        note = ""

        if method in ("google", "keep", "manual", "off", "rules"):
            note = "Sin costo de IA" if method == "google" else "Sin costo (reglas/determinista)"
        elif method == "ai" or method in AI_METHODS[function]:
            if function == "analysis":
                input_tokens = content_tokens + ANALYSIS_PROMPT_OVERHEAD_TOKENS
                output_tokens = ANALYSIS_OUTPUT_TOKENS
                note = "Biblia de personajes/glosario; una pasada estimada"
            elif function == "classification":
                share = CLASSIFICATION_AI_SHARES.get(method, 0.0)
                if share > 0:
                    input_tokens = ceil(content_tokens * share) + CLASSIFICATION_PROMPT_OVERHEAD_TOKENS
                    output_tokens = ceil(book.segments * share * CLASSIFICATION_OUTPUT_TOKENS_PER_SEGMENT)
                note = f"Fracción estimada con IA: {share:.0%}"
            elif function in ("voice", "narration"):
                chars = book.voice_characters if function == "voice" else book.narration_characters
                input_tokens, output_tokens = _translation_tokens(chars)
                note = "Incluye 1200 tokens de contexto por bloque de 4000 caracteres"
            elif function == "name_review":
                share = NAME_REVIEW_AI_SHARES.get(method, 0.0)
                if share > 0:
                    input_tokens = ceil(translated_content_tokens * NAME_REVIEW_INPUT_FACTOR * share) + NAME_REVIEW_PROMPT_OVERHEAD_TOKENS
                    output_tokens = ceil(translated_content_tokens * NAME_REVIEW_OUTPUT_FRACTION * share) + 100
                note = f"Fracción revisada con IA: {share:.0%}"
            elif function == "qa":
                share = QA_AI_SHARES.get(method, 0.0)
                if share > 0:
                    input_tokens = ceil(translated_content_tokens * QA_INPUT_FACTOR * share) + QA_PROMPT_OVERHEAD_TOKENS
                    output_tokens = ceil(translated_content_tokens * QA_OUTPUT_FRACTION * share) + 200
                note = f"Fracción revisada con IA: {share:.0%}"
            elif function == "metadata":
                input_tokens = METADATA_AI_INPUT_TOKENS
                output_tokens = METADATA_AI_OUTPUT_TOKENS
                note = "Título, índice y metadatos; costo fijo estimado"
            elif function == "context":
                chapters = max(1, ceil(book.segments / CONTEXT_CHAPTER_SEGMENTS)) if book.segments else 0
                input_tokens = ceil(content_tokens * CONTEXT_AI_INPUT_FRACTION) + 500 if chapters else 0
                output_tokens = chapters * CONTEXT_AI_OUTPUT_TOKENS_PER_CHAPTER
                note = f"{chapters} resúmenes de capítulo estimados"
            cost_usd = _ai_cost(model_id, input_tokens, output_tokens, when)
        else:
            raise ValueError(f"Método no soportado por el estimador: {method!r}")

        items.append(
            FunctionCostEstimate(
                function=function,
                method=method,
                model_id=model_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
                note=note,
            )
        )

    total_input = sum(item.input_tokens for item in items)
    total_output = sum(item.output_tokens for item in items)
    total_usd = sum(item.cost_usd for item in items)
    return CostEstimate(
        functions=tuple(items),
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_usd=total_usd,
        assumptions=ESTIMATOR_ASSUMPTIONS,
    )


def estimate_preset_cost(
    preset_id: str,
    stats: BookStats,
    configured_providers: Iterable[str],
    *,
    preferred_provider: Optional[str] = None,
    when: Optional[datetime] = None,
) -> CostEstimate:
    """Atajo: resuelve un preset y devuelve su estimación de costo."""
    config = resolve_preset(
        preset_id,
        configured_providers,
        preferred_provider=preferred_provider,
    )
    return estimate_cost(config, stats, when=when)

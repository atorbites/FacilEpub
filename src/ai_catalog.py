"""Catálogo de proveedores y modelos de IA por API (Hito 1 de FacilEpub).

Módulo puro: no realiza peticiones de red, no lee claves ni variables de
entorno y no escribe archivos. Contiene metadatos de proveedores, precios de
lista y utilidades para estimar costes.

Convenciones de precios
-----------------------
* Todos los precios están en USD por 1 000 000 (1M) de tokens.
* ``input_tokens`` incluye los tokens de entrada servidos desde caché;
  ``cached_input_tokens`` es el subconjunto de ``input_tokens`` que se sirvió
  desde la caché. Los tokens no cacheados se cobran a ``input_price`` y los
  cacheados a ``cache_read_price``. Si un modelo no publica precio de lectura
  de caché (``cache_read_price is None``), los tokens cacheados se cobran a
  ``input_price`` (sin descuento).
* DeepSeek: ``input_price``, ``output_price`` y ``cache_read_price`` de
  ``ModelSpec`` son los precios *peak*. En horario off-peak se aplica un 50 %
  de descuento (``DEEPSEEK_OFF_PEAK_MULTIPLIER``). El horario peak es de lunes
  a viernes, de 01:00 a 04:00 y de 06:00 a 10:00 UTC (inicio inclusivo, fin
  exclusivo). Sábados y domingos son siempre off-peak.
* Gemini 3.8 Flash: ``ModelSpec`` guarda el precio estándar (el que se aplica
  desde 2027-01-01). Del 1 al 31 de diciembre de 2026, ambos inclusive y
  evaluados en fecha UTC, se aplica la promoción 0.75/3.75/0.075
  (``GEMINI_38_FLASH_PROMO_PRICES``). El resto de modelos Gemini no tiene
  promoción.
* Alibaba Cloud (Qwen): precios Singapore International. El precio de
  ``qwen3.7-flash-2026-07-15`` es el tramo base para entradas de hasta 32K
  tokens; es un snapshot con fecha fija y las entradas mayores cuestan más
  (esas tarifas superiores no se modelan en este catálogo).
* ``when`` acepta un ``datetime`` con zona horaria o un ``datetime`` naive,
  que se interpreta como UTC. Si es ``None`` se usa el instante actual en UTC.
  Para ``calculate_cost_usd`` y ``get_effective_price``, las fechas de la
  promoción de Gemini se evalúan en UTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import math
from typing import Literal, Optional

Tier = Literal["economy", "balanced", "quality"]

#: Tokens por millón, base de todos los precios del catálogo.
USD_PER_MILLION_TOKENS = 1_000_000

#: Descuento de DeepSeek en horario off-peak (50 %).
DEEPSEEK_OFF_PEAK_MULTIPLIER = 0.5

#: Franjas horarias peak de DeepSeek en UTC: [inicio, fin) por cada tramo.
DEEPSEEK_PEAK_HOURS_UTC: tuple[tuple[int, int], ...] = ((1, 4), (6, 10))

GEMINI_38_FLASH_ID = "gemini-3.8-flash"
#: Promoción de Gemini 3.8 Flash: del 1 al 31 de diciembre de 2026 inclusive (UTC).
GEMINI_38_FLASH_PROMO_START = date(2026, 12, 1)
GEMINI_38_FLASH_PROMO_END = date(2026, 12, 31)
#: (input, output, cache read) en USD/1M tokens durante la promoción.
GEMINI_38_FLASH_PROMO_PRICES: tuple[float, float, float] = (0.75, 3.75, 0.075)


@dataclass(frozen=True)
class ProviderSpec:
    """Metadatos de un proveedor de IA por API."""

    id: str
    label: str
    key_label: str
    default_base_url: str
    requires_base_url: bool
    docs_url: str


@dataclass(frozen=True)
class ModelSpec:
    """Metadatos y precio de lista de un modelo.

    Los precios son USD por 1M de tokens. Para DeepSeek son los precios peak
    (el off-peak se calcula aplicando ``DEEPSEEK_OFF_PEAK_MULTIPLIER``). Para
    Gemini 3.8 Flash son los precios estándar (la promoción de diciembre de
    2026 se aplica en ``calculate_cost_usd`` / ``get_effective_price``).
    """

    id: str
    provider: str
    label: str
    tier: Tier
    input_price: float
    output_price: float
    cache_read_price: Optional[float]
    description: str


class CatalogLookupError(ValueError, KeyError):
    """Identificador de proveedor o modelo inexistente en el catálogo.

    Hereda de ``ValueError`` y de ``KeyError`` para que el llamador pueda
    capturarlo con cualquiera de las dos excepciones habituales al consultar
    un catálogo basado en diccionarios. ``str(exc)`` devuelve el mensaje sin
    las comillas que añade ``KeyError``.
    """

    def __str__(self) -> str:
        return self.args[0] if self.args else ""


@dataclass(frozen=True)
class EffectivePrice:
    """Precio efectivo (USD/1M tokens) de un modelo en un instante dado.

    ``period`` identifica el tramo aplicado:

    * ``"peak"`` / ``"off-peak"``: DeepSeek.
    * ``"promo"`` / ``"standard"``: Gemini 3.8 Flash.
    * ``"base"``: resto de modelos (precio de lista sin modificadores).
    """

    input_price: float
    output_price: float
    cache_read_price: Optional[float]
    period: str


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "deepseek": ProviderSpec(
        id="deepseek",
        label="DeepSeek",
        key_label="API key de DeepSeek",
        default_base_url="https://api.deepseek.com",
        requires_base_url=False,
        docs_url="https://api-docs.deepseek.com/quick_start/pricing",
    ),
    "gemini": ProviderSpec(
        id="gemini",
        label="Gemini",
        key_label="API key de Gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        requires_base_url=False,
        docs_url="https://ai.google.dev/gemini-api/docs/pricing",
    ),
    "alibaba": ProviderSpec(
        id="alibaba",
        label="Alibaba Cloud (Qwen)",
        key_label="API key de Alibaba Cloud Model Studio",
        default_base_url="",
        requires_base_url=True,
        docs_url="https://www.alibabacloud.com/help/en/model-studio/model-pricing",
    ),
}


MODEL_SPECS: dict[str, ModelSpec] = {
    "deepseek-flash": ModelSpec(
        id="deepseek-flash",
        provider="deepseek",
        label="DeepSeek Flash",
        tier="economy",
        input_price=0.30,
        output_price=1.20,
        cache_read_price=0.006,
        description=(
            "Económico y rápido para traducción por lotes. Precios peak; "
            "DeepSeek aplica un 50 % de descuento en horario off-peak."
        ),
    ),
    "deepseek-v4-pro": ModelSpec(
        id="deepseek-v4-pro",
        provider="deepseek",
        label="DeepSeek V4 Pro",
        tier="quality",
        input_price=1.32,
        output_price=3.96,
        cache_read_price=0.044,
        description=(
            "Gama alta de DeepSeek para traducción de calidad. Precios peak; "
            "50 % de descuento en horario off-peak."
        ),
    ),
    "gemini-2.5-flash-lite": ModelSpec(
        id="gemini-2.5-flash-lite",
        provider="gemini",
        label="Gemini 2.5 Flash-Lite",
        tier="economy",
        input_price=0.10,
        output_price=0.40,
        cache_read_price=0.01,
        description="Opción económica de Gemini para tareas simples y clasificación.",
    ),
    "gemini-3.1-flash-lite": ModelSpec(
        id="gemini-3.1-flash-lite",
        provider="gemini",
        label="Gemini 3.1 Flash-Lite",
        tier="balanced",
        input_price=0.25,
        output_price=1.50,
        cache_read_price=0.025,
        description="Equilibrado y económico; buena relación calidad/precio para traducción.",
    ),
    "gemini-3.5-flash-lite": ModelSpec(
        id="gemini-3.5-flash-lite",
        provider="gemini",
        label="Gemini 3.5 Flash-Lite",
        tier="balanced",
        input_price=0.30,
        output_price=2.50,
        cache_read_price=0.03,
        description="Equilibrado; más calidad que 3.1 Flash-Lite con coste moderado.",
    ),
    "gemini-3.8-flash": ModelSpec(
        id="gemini-3.8-flash",
        provider="gemini",
        label="Gemini 3.8 Flash",
        tier="quality",
        input_price=1.50,
        output_price=7.50,
        cache_read_price=0.15,
        description=(
            "Gama alta de Gemini Flash. Precio estándar 1.50/7.50 USD/1M desde "
            "2027-01-01; promoción 0.75/3.75 del 1 al 31 de diciembre de 2026 "
            "(ambos inclusive). Caché: 0.075 en promoción y 0.15 estándar."
        ),
    ),
    "qwen4-35b-a3b": ModelSpec(
        id="qwen4-35b-a3b",
        provider="alibaba",
        label="Qwen4 35B A3B",
        tier="balanced",
        input_price=0.06,
        output_price=0.36,
        cache_read_price=None,
        description=(
            "MoE de 35B con 3B activos; precios Singapore International "
            "(workspace ap-southeast-1). Sin precio de lectura de caché en el catálogo."
        ),
    ),
    "qwen3.8-flash": ModelSpec(
        id="qwen3.8-flash",
        provider="alibaba",
        label="Qwen3.8 Flash",
        tier="balanced",
        input_price=0.15,
        output_price=0.47,
        cache_read_price=0.016,
        description="Qwen rápido y equilibrado; precios Singapore International (workspace ap-southeast-1).",
    ),
    "qwen3.7-flash-2026-07-15": ModelSpec(
        id="qwen3.7-flash-2026-07-15",
        provider="alibaba",
        label="Qwen3.7 Flash (2026-07-15)",
        tier="economy",
        input_price=0.03,
        output_price=0.13,
        cache_read_price=0.006,
        description=(
            "Snapshot fechado (2026-07-15); precios Singapore International. "
            "El precio mostrado es el tramo base para entradas de hasta 32K tokens; "
            "con más de 32K tokens de entrada la facturación es superior "
            "(no modelada en este catálogo)."
        ),
    ),
}


def _normalize_provider(provider: object) -> str:
    if not isinstance(provider, str):
        raise ValueError("El proveedor debe ser una cadena de texto.")
    normalized = provider.strip().lower()
    if normalized not in PROVIDER_SPECS:
        valid = ", ".join(PROVIDER_SPECS)
        raise CatalogLookupError(
            f"Proveedor desconocido: {provider!r}. Válidos: {valid}."
        )
    return normalized


def _normalize_model_id(model_id: object) -> str:
    if not isinstance(model_id, str):
        raise ValueError("El modelo debe ser una cadena de texto.")
    normalized = model_id.strip().lower()
    if normalized not in MODEL_SPECS:
        valid = ", ".join(MODEL_SPECS)
        raise CatalogLookupError(
            f"Modelo desconocido: {model_id!r}. Válidos: {valid}."
        )
    return normalized


def get_provider(provider: str) -> ProviderSpec:
    """Devuelve el ``ProviderSpec`` de un proveedor del catálogo.

    Acepta mayúsculas y espacios alrededor del identificador. Lanza
    ``ValueError`` si el proveedor no existe o no es una cadena.
    """
    return PROVIDER_SPECS[_normalize_provider(provider)]


def get_model(model_id: str) -> ModelSpec:
    """Devuelve el ``ModelSpec`` de un modelo del catálogo.

    Acepta mayúsculas y espacios alrededor del identificador. Lanza
    ``ValueError`` si el modelo no existe o no es una cadena.
    """
    return MODEL_SPECS[_normalize_model_id(model_id)]


def models_for_provider(provider: str) -> list[ModelSpec]:
    """Devuelve los modelos de un proveedor en el orden del catálogo.

    La lista es nueva en cada llamada (modificarla no altera ``MODEL_SPECS``).
    Lanza ``ValueError`` si el proveedor no existe.
    """
    provider_id = _normalize_provider(provider)
    return [spec for spec in MODEL_SPECS.values() if spec.provider == provider_id]


def _coerce_utc(when: Optional[datetime]) -> datetime:
    if when is None:
        return datetime.now(timezone.utc)
    if not isinstance(when, datetime):
        raise TypeError("'when' debe ser un datetime (con o sin zona horaria) o None.")
    if when.tzinfo is None or when.utcoffset() is None:
        # Un datetime naive se interpreta como UTC.
        return when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def _is_deepseek_peak_utc(moment: datetime) -> bool:
    # ``moment`` ya está en UTC.
    if moment.weekday() >= 5:  # sábado o domingo
        return False
    hour = moment.hour
    return any(start <= hour < end for start, end in DEEPSEEK_PEAK_HOURS_UTC)


def is_deepseek_peak(when: Optional[datetime] = None) -> bool:
    """Indica si un instante cae en la franja peak de DeepSeek.

    Peak: lunes a viernes, 01:00-04:00 y 06:00-10:00 UTC (inicio inclusivo,
    fin exclusivo). Un ``datetime`` naive se interpreta como UTC; uno con zona
    horaria se convierte a UTC. Si ``when`` es ``None`` se usa el instante
    actual. Lanza ``TypeError`` si ``when`` no es un ``datetime`` ni ``None``.
    """
    return _is_deepseek_peak_utc(_coerce_utc(when))


def _effective_price_for(spec: ModelSpec, moment: datetime) -> EffectivePrice:
    # ``moment`` ya está en UTC.
    if spec.provider == "deepseek":
        if _is_deepseek_peak_utc(moment):
            return EffectivePrice(
                input_price=spec.input_price,
                output_price=spec.output_price,
                cache_read_price=spec.cache_read_price,
                period="peak",
            )
        cache_price = (
            None
            if spec.cache_read_price is None
            else round(spec.cache_read_price * DEEPSEEK_OFF_PEAK_MULTIPLIER, 12)
        )
        return EffectivePrice(
            input_price=round(spec.input_price * DEEPSEEK_OFF_PEAK_MULTIPLIER, 12),
            output_price=round(spec.output_price * DEEPSEEK_OFF_PEAK_MULTIPLIER, 12),
            cache_read_price=cache_price,
            period="off-peak",
        )

    if (
        spec.id == GEMINI_38_FLASH_ID
        and GEMINI_38_FLASH_PROMO_START <= moment.date() <= GEMINI_38_FLASH_PROMO_END
    ):
        return EffectivePrice(
            input_price=GEMINI_38_FLASH_PROMO_PRICES[0],
            output_price=GEMINI_38_FLASH_PROMO_PRICES[1],
            cache_read_price=GEMINI_38_FLASH_PROMO_PRICES[2],
            period="promo",
        )

    period = "standard" if spec.id == GEMINI_38_FLASH_ID else "base"
    return EffectivePrice(
        input_price=spec.input_price,
        output_price=spec.output_price,
        cache_read_price=spec.cache_read_price,
        period=period,
    )


def get_effective_price(model_id: str, when: Optional[datetime] = None) -> EffectivePrice:
    """Devuelve el precio efectivo de un modelo para un instante dado.

    Aplica el horario peak/off-peak de DeepSeek y la promoción por fechas de
    Gemini 3.8 Flash. Es útil para mostrar en la UI el precio vigente, ya que
    ``ModelSpec`` guarda el precio de lista base (peak o estándar según el
    proveedor). Lanza ``ValueError`` si el modelo no existe y ``TypeError`` si
    ``when`` no es un ``datetime`` ni ``None``.
    """
    spec = get_model(model_id)
    return _effective_price_for(spec, _coerce_utc(when))


def _require_token_count(name: str, value: object) -> int:
    # Acepta enteros y floats integrales (la UI puede calcular tokens con
    # operaciones en coma flotante); rechaza negativos y valores no enteros.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"'{name}' debe ser un número entero de tokens.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"'{name}' debe ser un número entero de tokens.")
        value = int(value)
    if value < 0:
        raise ValueError(f"'{name}' no puede ser negativo.")
    return value


def calculate_cost_usd(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    *,
    cached_input_tokens: int = 0,
    when: Optional[datetime] = None,
) -> float:
    """Calcula el coste en USD de una llamada a un modelo del catálogo.

    Parameters
    ----------
    model_id:
        Identificador del catálogo (``get_model``).
    input_tokens:
        Tokens de entrada totales, **incluidos** los servidos desde caché.
    output_tokens:
        Tokens de salida.
    cached_input_tokens:
        Subconjunto de ``input_tokens`` servido desde caché. Debe cumplir
        ``0 <= cached_input_tokens <= input_tokens``.
    when:
        Instante para aplicar tarifas dependientes del tiempo (DeepSeek
        peak/off-peak y promoción de Gemini 3.8). ``datetime`` naive = UTC; si
        es ``None`` se usa el instante actual en UTC. Los modelos sin tarifas
        variables ignoran la fecha, aunque el tipo se valida igualmente.

    Aplica el descuento off-peak de DeepSeek, la promoción de Gemini 3.8 por
    fecha y el precio de lectura de caché cuando existe. Si un modelo no tiene
    ``cache_read_price``, los tokens cacheados se cobran a ``input_price``.
    Para ``qwen3.7-flash-2026-07-15`` se usa siempre el tramo base (<= 32K);
    las entradas mayores no están modeladas.

    Returns
    -------
    float
        Coste en USD redondeado a 12 decimales.

    Raises
    ------
    ValueError
        Modelo desconocido, tokens negativos o ``cached_input_tokens`` mayor
        que ``input_tokens``.
    TypeError
        Tokens no numéricos o ``when`` que no sea ``datetime``/``None``.
    """
    spec = get_model(model_id)
    input_count = _require_token_count("input_tokens", input_tokens)
    output_count = _require_token_count("output_tokens", output_tokens)
    cached_count = _require_token_count("cached_input_tokens", cached_input_tokens)
    if cached_count > input_count:
        raise ValueError("'cached_input_tokens' no puede superar a 'input_tokens'.")

    moment = _coerce_utc(when)
    price = _effective_price_for(spec, moment)
    cache_price = (
        price.input_price if price.cache_read_price is None else price.cache_read_price
    )
    non_cached_input = input_count - cached_count
    total = (
        non_cached_input * price.input_price
        + cached_count * cache_price
        + output_count * price.output_price
    ) / USD_PER_MILLION_TOKENS
    return round(total, 12)


__all__ = [
    "CatalogLookupError",
    "DEEPSEEK_OFF_PEAK_MULTIPLIER",
    "DEEPSEEK_PEAK_HOURS_UTC",
    "EffectivePrice",
    "GEMINI_38_FLASH_ID",
    "GEMINI_38_FLASH_PROMO_END",
    "GEMINI_38_FLASH_PROMO_PRICES",
    "GEMINI_38_FLASH_PROMO_START",
    "MODEL_SPECS",
    "ModelSpec",
    "PROVIDER_SPECS",
    "ProviderSpec",
    "Tier",
    "USD_PER_MILLION_TOKENS",
    "calculate_cost_usd",
    "get_effective_price",
    "get_model",
    "get_provider",
    "is_deepseek_peak",
    "models_for_provider",
]

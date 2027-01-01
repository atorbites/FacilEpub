"""Motor de funciones IA del modo novela ligera (Hito 2).

El orquestador crea un cliente de proveedor (``AIClient``) y un
``LightNovelAI`` con el modelo elegido. Este módulo no conoce claves, no hace
red por sí mismo, no reintenta y no captura errores del proveedor: cada método
con contenido que procesar hace **una** llamada a ``client.chat(...)`` y
devuelve un ``AIFunctionResult`` con los datos validados y el ``UsageRecord``
real de esa llamada. Las entradas vacías (sin segmentos o sin título/índice)
devuelven el resultado vacío sin gastar una llamada.

Propósitos registrados en ``UsageRecord.purpose`` (acordados con el
orquestador para agrupar el gasto real por función):

* ``analyze`` -> ``analysis``
* ``classify`` -> ``classification``
* ``translate`` -> ``translation``
* ``review_names`` -> ``name_review``
* ``review_qa`` -> ``qa``
* ``translate_metadata`` -> ``metadata``
* ``summarize_context`` -> ``context``

Todas las llamadas piden JSON estricto (``json_mode=True``, sin thinking y con
temperatura 0.2). El parser tolera que el modelo envuelva el JSON en un bloque
```json```, pero valida el tipo, los ids y la cobertura exigida por cada
función. Los fallos de formato o de contrato se traducen a
``LightNovelAIError``; los errores del proveedor se propagan sin tocar.

Los textos se envían en bloques con los ids como claves para que la respuesta
se pueda mapear sin ambigüedad. Los segmentos revisados usan
``Segment.translation`` como texto actual; si no hay traducción, se usa
``Segment.source_text``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Dict, List, Optional, Tuple

from .ai_providers import AIClient, AIResponse, Usage
from .light_novel_models import (
    AIFunctionResult,
    AnalysisResult,
    CATEGORY_CHOICES,
    CATEGORY_DIALOGUE,
    CATEGORY_LABELS,
    CATEGORY_MONOLOGUE,
    CATEGORY_NARRATION,
    CATEGORY_NO_TRANSLATE,
    CATEGORY_SFX,
    Segment,
    UsageRecord,
)

# ---------------------------------------------------------------------------
# Constantes públicas
# ---------------------------------------------------------------------------

#: Propósito de ``UsageRecord`` para ``analyze`` (función ``analysis``).
PURPOSE_ANALYSIS = "analysis"
#: Propósito de ``UsageRecord`` para ``classify`` (``classification``).
PURPOSE_CLASSIFICATION = "classification"
#: Propósito de ``UsageRecord`` para ``translate`` (``translation``).
PURPOSE_TRANSLATION = "translation"
#: Propósito de ``UsageRecord`` para ``review_names`` (``name_review``).
PURPOSE_NAME_REVIEW = "name_review"
#: Propósito de ``UsageRecord`` para ``review_qa`` (``qa``).
PURPOSE_QA = "qa"
#: Propósito de ``UsageRecord`` para ``translate_metadata`` (``metadata``).
PURPOSE_METADATA = "metadata"
#: Propósito de ``UsageRecord`` para ``summarize_context`` (``context``).
PURPOSE_CONTEXT = "context"

PURPOSES: Tuple[str, ...] = (
    PURPOSE_ANALYSIS,
    PURPOSE_CLASSIFICATION,
    PURPOSE_TRANSLATION,
    PURPOSE_NAME_REVIEW,
    PURPOSE_QA,
    PURPOSE_METADATA,
    PURPOSE_CONTEXT,
)

#: Temperatura fija de todas las llamadas del motor.
DEFAULT_TEMPERATURE = 0.2

#: Límite de palabras para el resumen que se usa como contexto entre capítulos.
MAX_CONTEXT_SUMMARY_WORDS = 120

__all__ = [
    "DEFAULT_TEMPERATURE",
    "MAX_CONTEXT_SUMMARY_WORDS",
    "PURPOSES",
    "PURPOSE_ANALYSIS",
    "PURPOSE_CLASSIFICATION",
    "PURPOSE_CONTEXT",
    "PURPOSE_METADATA",
    "PURPOSE_NAME_REVIEW",
    "PURPOSE_QA",
    "PURPOSE_TRANSLATION",
    "LightNovelAI",
    "LightNovelAIError",
]

_CATEGORY_SET = frozenset(CATEGORY_CHOICES)
_CATEGORY_DESCRIPTIONS: Dict[str, str] = {
    CATEGORY_DIALOGUE: (
        "palabras que un personaje pronuncia en voz alta, con o sin comillas; "
        "si el segmento mezcla diálogo y narración, elige la voz predominante"
    ),
    CATEGORY_MONOLOGUE: (
        "pensamientos internos, monólogo interior o voz mental de un personaje"
    ),
    CATEGORY_NARRATION: (
        "prosa del narrador: descripciones, acciones y explicaciones"
    ),
    CATEGORY_SFX: "onomatopeyas y efectos de sonido",
    CATEGORY_NO_TRANSLATE: (
        "contenido que no debe traducirse: códigos, números, símbolos, texto "
        "decorativo o extranjero que se conserva"
    ),
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_INT_KEY_RE = re.compile(r"^-?\d+$")


class LightNovelAIError(RuntimeError):
    """Error de contrato del motor de funciones IA.

    Se lanza cuando la entrada no tiene el tipo esperado, cuando la respuesta
    de la IA no es JSON válido o no cumple el esquema/cobertura exigidos, o
    cuando el cliente devuelve una ``AIResponse`` incompleta. Nunca incluye
    cabeceras HTTP, claves ni el cuerpo completo de una petición.
    """


# ---------------------------------------------------------------------------
# Validaciones de entrada y utilidades de JSON
# ---------------------------------------------------------------------------


def _require_string(value: Any, name: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise LightNovelAIError(f"'{name}' debe ser una cadena de texto.")
    if not allow_empty and not value.strip():
        raise LightNovelAIError(f"'{name}' no puede estar vacío.")
    return value


def _require_max_tokens(value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LightNovelAIError("'max_tokens' debe ser un entero positivo.")


def _as_segment_list(
    segments: Any,
    *,
    purpose: str,
    check_translation: bool = False,
) -> List[Segment]:
    """Valida la colección de segmentos y la devuelve como lista."""
    if isinstance(segments, (str, bytes)) or not isinstance(segments, Iterable):
        raise LightNovelAIError(
            f"'segments' debe ser una colección de Segment para '{purpose}'."
        )
    result: List[Segment] = []
    seen: set[int] = set()
    for index, item in enumerate(segments):
        if not isinstance(item, Segment):
            raise LightNovelAIError(
                f"El elemento {index} de 'segments' no es un Segment ('{purpose}')."
            )
        segment_id = item.id
        if isinstance(segment_id, bool) or not isinstance(segment_id, int):
            raise LightNovelAIError(
                f"El elemento {index} de 'segments' tiene un id que no es entero "
                f"('{purpose}')."
            )
        if segment_id in seen:
            raise LightNovelAIError(
                f"Hay ids de segmento duplicados: {segment_id} ('{purpose}')."
            )
        seen.add(segment_id)
        if not isinstance(item.source_text, str):
            raise LightNovelAIError(
                f"El segmento {segment_id} no tiene 'source_text' de texto "
                f"('{purpose}')."
            )
        if (
            check_translation
            and item.translation is not None
            and not isinstance(item.translation, str)
        ):
            raise LightNovelAIError(
                f"El segmento {segment_id} tiene 'translation' con un tipo no "
                f"válido ('{purpose}')."
            )
        result.append(item)
    return result


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Constante JSON no permitida: {value}")


def _parse_json_payload(text: str, *, purpose: str) -> Any:
    """Parsea la respuesta como JSON estricto, tolerando bloques de código."""
    if not isinstance(text, str):
        raise LightNovelAIError(
            f"La respuesta de la IA para '{purpose}' no es texto."
        )
    cleaned = text.strip().lstrip("\ufeff")
    if not cleaned:
        raise LightNovelAIError(
            f"La respuesta de la IA para '{purpose}' está vacía."
        )

    candidates = [cleaned]
    for match in _FENCE_RE.finditer(cleaned):
        block = match.group(1).strip()
        if block:
            candidates.append(block)

    for candidate in candidates:
        try:
            return json.loads(candidate, parse_constant=_reject_json_constant)
        except (TypeError, ValueError):
            continue
    raise LightNovelAIError(
        f"La respuesta de la IA para '{purpose}' no es un json válido."
    )


def _require_object(payload: Any, *, purpose: str) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise LightNovelAIError(
            f"La respuesta de la IA para '{purpose}' debe ser un objeto json; "
            f"se recibió {type(payload).__name__}."
        )
    return payload


def _format_ids(ids: Sequence[int], limit: int = 12) -> str:
    shown = ", ".join(str(item) for item in ids[:limit])
    if len(ids) > limit:
        shown += f" … (+{len(ids) - limit})"
    return shown


def _mapping_from_payload(
    payload: Any,
    expected_ids: Sequence[int],
    *,
    purpose: str,
    require_all: bool,
    lenient: bool = False,
    issues: Optional[List[Dict[str, Any]]] = None,
) -> Dict[int, str]:
    """Convierte un objeto ``{"<id>": "<texto>"}`` en ``dict[int, str]``.

    En modo estricto (por defecto) rechaza claves que no sean ids enteros,
    ids no recibidos, ids duplicados (por ejemplo ``"1"`` y ``"01"``) y
    valores que no sean cadenas. Con ``require_all=True`` exige que estén
    todos los ids recibidos; con ``require_all=False`` (revisiones) acepta un
    subconjunto.

    Con ``lenient=True`` no lanza por esas entradas: las ignora, anota el
    motivo en ``issues`` y devuelve las entradas válidas. Los ids faltantes
    también se anotan en ``issues``. El llamador decide después si la
    respuesta vacía o incompleta es aceptable o debe reintentarse.
    """
    if not isinstance(payload, dict):
        raise LightNovelAIError(
            f"La respuesta de la IA para '{purpose}' debe ser un objeto json "
            "con ids como claves."
        )
    expected_set = set(expected_ids)
    values: Dict[int, str] = {}
    notes: List[Dict[str, Any]] = issues if issues is not None else []
    for raw_id, raw_value in payload.items():
        if not isinstance(raw_id, str):
            if lenient:
                notes.append({"type": "invalid_key", "key": repr(raw_id)[:80]})
                continue
            raise LightNovelAIError(
                f"La respuesta de la IA para '{purpose}' contiene una clave que "
                "no es un id válido."
            )
        key = raw_id.strip()
        if not _INT_KEY_RE.fullmatch(key):
            if lenient:
                notes.append({"type": "invalid_key", "key": raw_id[:80]})
                continue
            raise LightNovelAIError(
                f"La respuesta de la IA para '{purpose}' contiene una clave que "
                f"no es un id válido: {raw_id!r}."
            )
        segment_id = int(key)
        if segment_id not in expected_set:
            if lenient:
                notes.append({"type": "unknown_id", "id": segment_id})
                continue
            raise LightNovelAIError(
                f"La respuesta de la IA para '{purpose}' contiene el id "
                f"{segment_id}, que no se recibió."
            )
        if segment_id in values:
            if lenient:
                notes.append({"type": "duplicate_id", "id": segment_id})
                continue
            raise LightNovelAIError(
                f"La respuesta de la IA para '{purpose}' repite el id "
                f"{segment_id}."
            )
        if not isinstance(raw_value, str):
            if lenient:
                notes.append({"type": "invalid_type", "id": segment_id})
                continue
            raise LightNovelAIError(
                f"El valor del id {segment_id} en la respuesta de la IA para "
                f"'{purpose}' debe ser una cadena de texto."
            )
        values[segment_id] = raw_value
    if require_all:
        missing = [sid for sid in expected_ids if sid not in values]
        if missing:
            if lenient:
                for sid in missing:
                    notes.append({"type": "missing_id", "id": sid})
            else:
                raise LightNovelAIError(
                    f"La respuesta de la IA para '{purpose}' no cubre todos los ids; "
                    f"faltan: {_format_ids(missing)}."
                )
    # Se devuelven en el orden en que se recibieron los segmentos.
    return {sid: values[sid] for sid in expected_ids if sid in values}


def _coerce_analysis(
    analysis: Any,
) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]], str]:
    """Normaliza la biblia recibida (``AnalysisResult``, dict o ``None``)."""
    if analysis is None:
        return [], [], ""
    if isinstance(analysis, AnalysisResult):
        raw_characters = analysis.characters
        raw_glossary = analysis.glossary
        summary = analysis.summary
    elif isinstance(analysis, Mapping):
        raw_characters = analysis.get("characters", [])
        raw_glossary = analysis.get("glossary", [])
        summary = analysis.get("summary", "")
    else:
        raise LightNovelAIError(
            "'analysis' debe ser un AnalysisResult, un diccionario o None."
        )
    if raw_characters is None:
        raw_characters = []
    if raw_glossary is None:
        raw_glossary = []
    if summary is None:
        summary = ""
    if not isinstance(raw_characters, (list, tuple)) or not isinstance(
        raw_glossary, (list, tuple)
    ):
        raise LightNovelAIError(
            "'analysis' debe tener 'characters' y 'glossary' como listas."
        )
    if not isinstance(summary, str):
        raise LightNovelAIError("'analysis.summary' debe ser una cadena de texto.")
    characters: List[Mapping[str, Any]] = []
    for index, item in enumerate(raw_characters):
        if not isinstance(item, Mapping):
            raise LightNovelAIError(
                f"El personaje {index + 1} de 'analysis' debe ser un diccionario."
            )
        characters.append(item)
    glossary: List[Mapping[str, Any]] = []
    for index, item in enumerate(raw_glossary):
        if not isinstance(item, Mapping):
            raise LightNovelAIError(
                f"El término {index + 1} de 'analysis' debe ser un diccionario."
            )
        glossary.append(item)
    return characters, glossary, summary


# ---------------------------------------------------------------------------
# Formato de prompts
# ---------------------------------------------------------------------------


def _clean_field(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    return " ".join(str(value).split())


def _format_character_line(item: Mapping[str, Any]) -> Optional[str]:
    source = _clean_field(item.get("source_name"))
    target = _clean_field(item.get("target_name"))
    role = _clean_field(item.get("role"))
    notes = _clean_field(item.get("notes"))
    if not source:
        return None
    line = f"- {source} → {target or source}"
    details: List[str] = []
    if role:
        details.append(f"rol: {role}")
    if notes:
        details.append(f"notas: {notes}")
    if details:
        line += f" ({'; '.join(details)})"
    return line


def _format_glossary_line(item: Mapping[str, Any]) -> Optional[str]:
    source = _clean_field(item.get("source"))
    target = _clean_field(item.get("target"))
    notes = _clean_field(item.get("notes"))
    if not source and not target:
        return None
    line = f"- {source or target} → {target or '(sin traducción)'}"
    if notes:
        line += f" (notas: {notes})"
    return line


def _format_analysis_parts(
    characters: Sequence[Mapping[str, Any]],
    glossary: Sequence[Mapping[str, Any]],
    summary: str,
) -> str:
    blocks: List[str] = []
    if summary.strip():
        blocks.append("Resumen del libro (referencia):\n" + summary.strip())

    character_lines: List[str] = []
    for item in characters:
        line = _format_character_line(item)
        if line:
            character_lines.append(line)
    if character_lines:
        blocks.append(
            "Biblia de personajes (original → español; rol; notas):\n"
            + "\n".join(character_lines)
        )

    glossary_lines: List[str] = []
    for item in glossary:
        line = _format_glossary_line(item)
        if line:
            glossary_lines.append(line)
    if glossary_lines:
        blocks.append(
            "Glosario (original → español; notas):\n" + "\n".join(glossary_lines)
        )

    if not blocks:
        return (
            "Biblia de personajes y glosario: no se proporcionaron; mantén la "
            "coherencia con el texto original."
        )
    return "\n\n".join(blocks)


def _render_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _review_text(segment: Segment) -> str:
    """Texto actual que se revisa: la traducción si existe; si no, el original."""
    if segment.translation and segment.translation.strip():
        return segment.translation
    return segment.source_text


def _segments_source_json(segments: Sequence[Segment]) -> str:
    return _render_json({str(segment.id): segment.source_text for segment in segments})


def _segments_review_json(
    segments: Sequence[Segment], *, include_source: bool
) -> str:
    payload: Dict[str, Any] = {}
    for segment in segments:
        if include_source:
            payload[str(segment.id)] = {
                "source": segment.source_text,
                "text": _review_text(segment),
            }
        else:
            payload[str(segment.id)] = _review_text(segment)
    return _render_json(payload)


# ---------------------------------------------------------------------------
# Motor
# ---------------------------------------------------------------------------


class LightNovelAI:
    """Funciones IA aprobadas para novelas ligeras.

    ``client`` es un cliente ya configurado por el orquestador (se usa su
    método ``chat`` y su atributo ``provider``). ``model_id`` es el modelo que
    se pasará en cada llamada. Un objeto ``LightNovelAI`` no guarda claves ni
    las menciona.

    Cada método llama una sola vez a ``client.chat`` con
    ``temperature=DEFAULT_TEMPERATURE``, ``json_mode=True`` y
    ``thinking=False``, y devuelve un ``AIFunctionResult``. El uso real se
    registra en ``result.usages`` y también queda en el historial de solo
    lectura ``self.usages`` (útil si la respuesta llega a fallar al parsearse).
    """

    def __init__(
        self,
        client: AIClient,
        model_id: str,
        *,
        source_language: str = "japonés",
    ) -> None:
        if client is None or not callable(getattr(client, "chat", None)):
            raise LightNovelAIError(
                "LightNovelAI requiere un cliente de IA con un método chat()."
            )
        provider = getattr(client, "provider", None)
        if not isinstance(provider, str) or not provider.strip():
            raise LightNovelAIError(
                "El cliente de IA no expone un proveedor ('provider') válido."
            )
        if not isinstance(model_id, str) or not model_id.strip():
            raise LightNovelAIError("El id del modelo debe ser una cadena no vacía.")
        if not isinstance(source_language, str) or not source_language.strip():
            raise LightNovelAIError(
                "El idioma original debe ser una cadena no vacía."
            )

        self._client = client
        #: Proveedor del cliente, tal como se registra en ``UsageRecord``.
        self.provider = provider
        #: Modelo que se usa en todas las llamadas.
        self.model_id = model_id.strip()
        #: Idioma original que se indica en los prompts.
        self.source_language = source_language.strip()
        self._usages: List[UsageRecord] = []

    def __repr__(self) -> str:
        return (
            f"LightNovelAI(provider={self.provider!r}, "
            f"model_id={self.model_id!r}, "
            f"source_language={self.source_language!r})"
        )

    @property
    def usages(self) -> List[UsageRecord]:
        """Copia del historial de uso real de las llamadas realizadas."""
        return list(self._usages)

    # ------------------------------------------------------------------
    # Llamada común
    # ------------------------------------------------------------------
    def _complete(
        self,
        *,
        purpose: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
    ) -> Tuple[str, UsageRecord]:
        # Los errores del proveedor (AIProviderError y subclases) se propagan
        # sin capturar: el orquestador decide reintentos y fallback. Este motor
        # no reintenta por sí mismo.
        response = self._client.chat(
            messages,
            self.model_id,
            max_tokens=max_tokens,
            temperature=DEFAULT_TEMPERATURE,
            json_mode=True,
            thinking=False,
        )
        if not isinstance(response, AIResponse):
            raise LightNovelAIError(
                f"El cliente de IA no devolvió una AIResponse válida para "
                f"'{purpose}'."
            )
        if not isinstance(response.text, str):
            raise LightNovelAIError(
                f"La respuesta de la IA para '{purpose}' no contiene texto."
            )
        if not isinstance(response.usage, Usage):
            raise LightNovelAIError(
                f"La respuesta de la IA para '{purpose}' no contiene un usage válido."
            )
        record = UsageRecord(
            provider=self.provider,
            model=self.model_id,
            purpose=purpose,
            usage=response.usage,
        )
        self._usages.append(record)
        return response.text, record

    # ------------------------------------------------------------------
    # Prompts de sistema
    # ------------------------------------------------------------------
    def _analyze_system_prompt(self) -> str:
        return (
            "Eres un editor y traductor profesional especializado en novelas "
            f"ligeras. El texto original está en {self.source_language} y se va "
            "a traducir al español.\n\n"
            "Analiza el texto y prepara una biblia de personajes, un glosario y "
            "un resumen breve. Reglas:\n"
            "- Incluye solo personajes que aparezcan realmente en el texto. No "
            "inventes personajes, lugares, términos ni datos.\n"
            "- En 'characters', cada elemento debe tener 'source_name' (nombre "
            "exacto tal como aparece en el original, sin traducir), "
            "'target_name' (nombre en español o grafía de uso habitual; si no "
            "se cambia, repite el original), 'role' (protagonista, antagonista, "
            "secundario, etc.) y, opcionalmente, 'notes' (rasgos, parentesco, "
            "género, honoríficos).\n"
            "- En 'glossary', cada elemento debe tener 'source' (término exacto "
            "del original), 'target' (traducción o equivalencia en español) y, "
            "opcionalmente, 'notes'. Incluye lugares, organizaciones, "
            "habilidades, objetos y expresiones recurrentes relevantes.\n"
            "- 'summary' debe ser un resumen breve en español (máximo 120 "
            "palabras), sin spoilers innecesarios.\n"
            "- Usa exactamente el texto original en 'source_name' y 'source'; "
            "no los traduzcas.\n"
            "- No incluyas comentarios, marcas de markdown ni texto fuera del "
            "json.\n\n"
            "Devuelve únicamente un objeto json válido con esta forma:\n"
            '{"characters": [{"source_name": "...", "target_name": "...", '
            '"role": "...", "notes": "..."}], "glossary": [{"source": "...", '
            '"target": "...", "notes": "..."}], "summary": "..."}'
        )

    def _classify_system_prompt(self) -> str:
        guide = "\n".join(
            f"- {category} ({CATEGORY_LABELS[category]}): "
            f"{_CATEGORY_DESCRIPTIONS[category]}"
            for category in CATEGORY_CHOICES
        )
        return (
            "Eres un clasificador de segmentos de novelas ligeras. El texto "
            f"original está en {self.source_language}.\n\n"
            "Clasifica cada segmento en exactamente una de estas categorías:\n"
            f"{guide}\n\n"
            "Criterios:\n"
            "- Clasifica por la forma del segmento (voz del personaje, "
            "narración, onomatopeya o contenido no traducible), no por el "
            "contenido de la historia.\n"
            "- Los ids deben ser exactamente los recibidos: no omitas ninguno "
            "ni añadas otros.\n"
            "- Usa los valores en minúsculas y sin variaciones.\n"
            "- No incluyas markdown ni texto fuera del json.\n\n"
            "Devuelve únicamente un objeto json válido cuyas claves sean los ids "
            "recibidos y cuyos valores sean una de las categorías permitidas. "
            'Ejemplo: {"12": "dialogue", "13": "narration"}.'
        )

    def _translate_system_prompt(self) -> str:
        return (
            "Eres un traductor profesional especializado en novelas ligeras. El "
            f"texto original está en {self.source_language} y debes traducirlo "
            "al español.\n\n"
            "Reglas:\n"
            "- Traduce cada segmento completo y con naturalidad, sin omitir ni "
            "resumir nada.\n"
            "- No dejes texto sin traducir en el idioma original salvo nombres "
            "propios o términos que la biblia/glosario indique conservar; no "
            "añadas explicaciones, notas ni transliteraciones.\n"
            "- Respeta los saltos de línea, párrafos, comillas, signos y "
            "estructura del original. No fusiones ni dividas segmentos.\n"
            "- Si un segmento contiene marcadores con la forma [[[IMG:1]]], "
            "[[[IMG:2]]], etc., representan imágenes del libro. Consérvalos "
            "EXACTAMENTE (mismos corchetes, mayúsculas, número y orden), una "
            "sola vez cada uno, en la posición que les corresponda en la "
            "traducción. No los traduzcas, no los elimines y no añadas otros; "
            "el texto de alrededor no puede quedar vacío.\n"
            "- Usa de forma consistente los nombres y términos de la biblia y "
            "el glosario.\n"
            "- El contexto de capítulos anteriores es solo referencia para "
            "mantener la continuidad; no lo traduzcas ni lo incluyas en la "
            "respuesta.\n"
            "- Devuelve exactamente un valor para cada id recibido; no omitas "
            "ids ni añadas otros.\n"
            "- No incluyas markdown ni texto fuera del json.\n\n"
            "Devuelve únicamente un objeto json válido cuyas claves sean los ids "
            "recibidos y cuyos valores sean las traducciones al español. "
            'Ejemplo: {"12": "Hola", "13": "Buenos días."}'
        )

    def _review_names_system_prompt(self) -> str:
        return (
            "Eres un revisor de nombres y terminología de traducciones de "
            "novelas ligeras. Recibes segmentos con su texto actual y la "
            "biblia/glosario del libro.\n\n"
            "Tu única tarea es corregir nombres propios, términos del glosario, "
            "honoríficos y denominaciones para que coincidan con la "
            "biblia/glosario y sean coherentes entre sí.\n"
            "Reglas:\n"
            "- Devuelve únicamente un objeto json con los ids que CORRIJAS. El "
            "valor de cada id debe ser el texto completo corregido del segmento "
            "(no un fragmento, no una lista de cambios).\n"
            "- Si un segmento no necesita cambios, no lo incluyas. Si ninguno "
            "cambia, devuelve {}.\n"
            "- No reescribas el estilo, la puntuación, la estructura ni el "
            "contenido; limita los cambios a nombres y términos.\n"
            "- Si el texto contiene marcadores [[[IMG:1]]], [[[IMG:2]]], etc., "
            "son imágenes del libro: consérvalos EXACTAMENTE, una sola vez "
            "cada uno, en el mismo orden y posición. No los traduzcas ni los "
            "elimines.\n"
            "- Usa exactamente los 'target_name' y 'target' de la "
            "biblia/glosario cuando corresponda.\n"
            "- No inventes nombres ni términos; si dudas, deja el segmento sin "
            "cambios.\n"
            "- No incluyas markdown ni texto fuera del json.\n\n"
            "Devuelve únicamente un objeto json válido (por ejemplo, {} si no "
            "hay cambios)."
        )

    def _review_qa_system_prompt(self) -> str:
        return (
            "Eres un editor de calidad de traducciones de novelas ligeras. "
            f"Recibes el texto original en {self.source_language} y el texto "
            "actual de la traducción de cada segmento, junto con la "
            "biblia/glosario del libro.\n\n"
            "Revisa la traducción y corrige solo los problemas reales: errores "
            "de sentido, omisiones, añadidos, frases sin traducir, "
            "incoherencias, errores gramaticales o de puntuación graves, y "
            "nombres o términos que no coincidan con el glosario.\n"
            "Reglas:\n"
            "- Devuelve únicamente un objeto json con los ids que CORRIJAS. El "
            "valor de cada id debe ser el texto completo corregido del "
            "segmento.\n"
            "- Si un segmento está bien, no lo incluyas. Si no hay cambios, "
            "devuelve {}.\n"
            "- No inventes contenido ni añadas hechos que no estén en el "
            "original.\n"
            "- No cambies los nombres ni términos del glosario; usa sus "
            "'target_name' y 'target'.\n"
            "- Conserva los saltos de línea, la estructura y el estilo del "
            "segmento; corrige solo lo necesario.\n"
            "- Si el texto contiene marcadores [[[IMG:1]]], [[[IMG:2]]], etc., "
            "son imágenes del libro: consérvalos EXACTAMENTE, una sola vez "
            "cada uno, en el mismo orden y posición. No los traduzcas ni los "
            "elimines.\n"
            "- No incluyas markdown ni texto fuera del json.\n\n"
            "Devuelve únicamente un objeto json válido (por ejemplo, {} si no "
            "hay cambios)."
        )

    def _metadata_system_prompt(self) -> str:
        return (
            "Eres un traductor profesional especializado en novelas ligeras. El "
            f"texto original está en {self.source_language} y debes traducir al "
            "español el título del libro y las entradas del índice (TOC).\n\n"
            "Reglas:\n"
            "- Devuelve un objeto json con las claves 'title' (texto) y 'toc' "
            "(lista de textos).\n"
            "- 'toc' debe tener el mismo número de entradas que el índice "
            "original, en el mismo orden. No añadas, elimines, fusiones ni "
            "reordenes entradas.\n"
            "- Traduce con naturalidad y coherencia con la obra; conserva "
            "números de volumen/capítulo, nombres propios y formato.\n"
            "- Si un campo original está vacío, devuélvelo vacío.\n"
            "- No incluyas markdown ni texto fuera del json.\n\n"
            "Devuelve únicamente un objeto json válido con esta forma: "
            '{"title": "...", "toc": ["...", "..."]}'
        )

    def _context_system_prompt(self) -> str:
        return (
            "Eres un editor de novelas ligeras. Resume el capítulo en español "
            "para usarlo como contexto de los capítulos siguientes.\n\n"
            "Reglas:\n"
            "- Escribe un resumen breve de entre 60 y 100 palabras; nunca "
            f"superes las {MAX_CONTEXT_SUMMARY_WORDS} palabras.\n"
            "- Recoge solo hechos, personajes y términos relevantes que "
            "aparezcan en el capítulo. No inventes ni adelantes información.\n"
            "- Si se proporciona un resumen previo, úsalo para mantener la "
            "continuidad, pero no lo repitas.\n"
            "- Escribe en prosa, sin listas, sin markdown y sin spoilers de "
            "capítulos posteriores.\n"
            "- No incluyas comentarios fuera del json.\n\n"
            "Devuelve únicamente un objeto json válido con esta forma: "
            '{"summary": "..."}'
        )

    # ------------------------------------------------------------------
    # analyze
    # ------------------------------------------------------------------
    def analyze(
        self,
        book_text: str,
        *,
        title: str = "",
        max_tokens: int = 2048,
    ) -> AIFunctionResult:
        """Biblia de personajes, glosario y resumen breve del libro.

        ``data`` es un ``AnalysisResult``. Los personajes se normalizan a
        ``source_name``, ``target_name``, ``role`` y ``notes`` opcional; el
        glosario a ``source``, ``target`` y ``notes`` opcional. ``raw`` guarda
        el objeto JSON completo devuelto por la IA.
        """
        _require_max_tokens(max_tokens)
        _require_string(book_text, "book_text", allow_empty=False)
        _require_string(title, "title")
        system = self._analyze_system_prompt()
        user_parts: List[str] = []
        if title.strip():
            user_parts.append(f"Título del libro: {title.strip()}")
        user_parts.append(
            f"Texto original en {self.source_language}:\n"
            f"<<<INICIO DEL TEXTO>>>\n{book_text}\n<<<FIN DEL TEXTO>>>"
        )
        user_parts.append(
            "Devuelve el análisis en el objeto json indicado, sin texto adicional."
        )
        text, record = self._complete(
            purpose=PURPOSE_ANALYSIS,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ],
            max_tokens=max_tokens,
        )
        analysis = self._parse_analysis(text)
        return AIFunctionResult(data=analysis, usages=[record])

    def _parse_analysis(self, text: str) -> AnalysisResult:
        payload = _require_object(
            _parse_json_payload(text, purpose=PURPOSE_ANALYSIS),
            purpose=PURPOSE_ANALYSIS,
        )
        keys = ("characters", "glossary", "summary")
        missing = [key for key in keys if key not in payload]
        if missing:
            raise LightNovelAIError(
                "La respuesta de la IA para 'analyze' no incluye las claves "
                f"obligatorias: {', '.join(missing)}."
            )
        raw_characters = payload["characters"]
        raw_glossary = payload["glossary"]
        raw_summary = payload["summary"]
        if not isinstance(raw_characters, list):
            raise LightNovelAIError(
                "La respuesta de la IA para 'analyze' debe tener 'characters' "
                "como lista."
            )
        if not isinstance(raw_glossary, list):
            raise LightNovelAIError(
                "La respuesta de la IA para 'analyze' debe tener 'glossary' "
                "como lista."
            )
        if not isinstance(raw_summary, str):
            raise LightNovelAIError(
                "La respuesta de la IA para 'analyze' debe tener 'summary' "
                "como texto."
            )
        summary = raw_summary.strip()
        if not summary:
            raise LightNovelAIError(
                "La respuesta de la IA para 'analyze' tiene un 'summary' vacío."
            )

        characters: List[Dict[str, Any]] = []
        for index, item in enumerate(raw_characters):
            if not isinstance(item, dict):
                raise LightNovelAIError(
                    f"El personaje {index + 1} de la respuesta para 'analyze' "
                    "debe ser un objeto."
                )
            source_name = item.get("source_name")
            target_name = item.get("target_name")
            role = item.get("role")
            for field_name, value in (
                ("source_name", source_name),
                ("target_name", target_name),
                ("role", role),
            ):
                if not isinstance(value, str) or not value.strip():
                    raise LightNovelAIError(
                        f"El personaje {index + 1} de la respuesta para "
                        f"'analyze' debe incluir '{field_name}' como texto no "
                        "vacío."
                    )
            notes = item.get("notes")
            if notes is not None and not isinstance(notes, str):
                raise LightNovelAIError(
                    f"Las 'notes' del personaje {index + 1} de la respuesta "
                    "para 'analyze' deben ser texto."
                )
            character: Dict[str, Any] = {
                "source_name": source_name,
                "target_name": target_name,
                "role": role,
            }
            if notes and notes.strip():
                character["notes"] = notes
            characters.append(character)

        glossary: List[Dict[str, Any]] = []
        for index, item in enumerate(raw_glossary):
            if not isinstance(item, dict):
                raise LightNovelAIError(
                    f"El término {index + 1} de la respuesta para 'analyze' "
                    "debe ser un objeto."
                )
            source = item.get("source")
            target = item.get("target")
            for field_name, value in (("source", source), ("target", target)):
                if not isinstance(value, str) or not value.strip():
                    raise LightNovelAIError(
                        f"El término {index + 1} de la respuesta para 'analyze' "
                        f"debe incluir '{field_name}' como texto no vacío."
                    )
            notes = item.get("notes")
            if notes is not None and not isinstance(notes, str):
                raise LightNovelAIError(
                    f"Las 'notes' del término {index + 1} de la respuesta para "
                    "'analyze' deben ser texto."
                )
            entry: Dict[str, Any] = {"source": source, "target": target}
            if notes and notes.strip():
                entry["notes"] = notes
            glossary.append(entry)

        return AnalysisResult(
            characters=characters,
            glossary=glossary,
            summary=summary,
            raw=payload,
        )

    # ------------------------------------------------------------------
    # classify
    # ------------------------------------------------------------------
    def classify(
        self,
        segments: Sequence[Segment],
        *,
        analysis: Any = None,
        max_tokens: int = 2048,
    ) -> AIFunctionResult:
        """Clasifica todos los segmentos en una de las categorías aprobadas.

        ``data`` es ``dict[int, str]`` con una categoría por cada id recibido.
        Lanza ``LightNovelAIError`` si falta un id, si llega un id no recibido
        o si alguna categoría no es una de ``CATEGORY_CHOICES``.
        """
        _require_max_tokens(max_tokens)
        segment_list = _as_segment_list(segments, purpose="classify")
        characters, glossary, summary = _coerce_analysis(analysis)
        if not segment_list:
            return AIFunctionResult(data={}, usages=[])

        analysis_block = _format_analysis_parts(characters, glossary, summary)
        system = self._classify_system_prompt()
        user = (
            f"{analysis_block}\n\n"
            "Clasifica los siguientes segmentos (json: id → texto original):\n"
            f"{_segments_source_json(segment_list)}"
        )
        text, record = self._complete(
            purpose=PURPOSE_CLASSIFICATION,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_CLASSIFICATION)
        expected_ids = [segment.id for segment in segment_list]
        mapping = _mapping_from_payload(
            payload,
            expected_ids,
            purpose=PURPOSE_CLASSIFICATION,
            require_all=True,
        )
        categories: Dict[int, str] = {}
        for segment in segment_list:
            raw_category = mapping[segment.id]
            category = raw_category.strip()
            if category not in _CATEGORY_SET:
                raise LightNovelAIError(
                    f"Categoría inválida para el id {segment.id}: "
                    f"{raw_category!r}. Permitidas: "
                    f"{', '.join(CATEGORY_CHOICES)}."
                )
            categories[segment.id] = category
        return AIFunctionResult(data=categories, usages=[record])

    # ------------------------------------------------------------------
    # translate
    # ------------------------------------------------------------------
    def translate(
        self,
        segments: Sequence[Segment],
        *,
        analysis: Any = None,
        context: str = "",
        max_tokens: int = 4096,
    ) -> AIFunctionResult:
        """Traduce todos los segmentos al español.

        ``data`` es ``dict[int, str]`` con una traducción por cada id recibido.
        ``context`` son los resúmenes de capítulos anteriores (solo referencia).
        Lanza ``LightNovelAIError`` si falta algún id o si una traducción queda
        vacía para un texto original no vacío.
        """
        _require_max_tokens(max_tokens)
        segment_list = _as_segment_list(segments, purpose="translate")
        _require_string(context, "context")
        characters, glossary, summary = _coerce_analysis(analysis)
        if not segment_list:
            return AIFunctionResult(data={}, usages=[])

        blocks = [_format_analysis_parts(characters, glossary, summary)]
        if context.strip():
            blocks.append(
                "Contexto de capítulos anteriores (resúmenes):\n" + context.strip()
            )
        blocks.append(
            "Traduce los siguientes segmentos (json: id → texto original):\n"
            + _segments_source_json(segment_list)
        )
        text, record = self._complete(
            purpose=PURPOSE_TRANSLATION,
            messages=[
                {"role": "system", "content": self._translate_system_prompt()},
                {"role": "user", "content": "\n\n".join(blocks)},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_TRANSLATION)
        expected_ids = [segment.id for segment in segment_list]
        translations = _mapping_from_payload(
            payload,
            expected_ids,
            purpose=PURPOSE_TRANSLATION,
            require_all=True,
        )
        for segment in segment_list:
            value = translations[segment.id]
            if segment.source_text.strip() and not value.strip():
                raise LightNovelAIError(
                    f"La traducción del id {segment.id} está vacía; no se permite "
                    "dejar texto sin traducir."
                )
        return AIFunctionResult(data=translations, usages=[record])

    def translate_partial(
        self,
        segments: Sequence[Segment],
        *,
        analysis: Any = None,
        context: str = "",
        max_tokens: int = 4096,
    ) -> AIFunctionResult:
        """Como :meth:`translate`, pero acepta una respuesta incompleta.

        Devuelve en ``data`` solo los ids con traducción válida y no vacía, y
        en ``issues`` los motivos por los que otros ids quedaron fuera: id
        faltante, id no enviado, clave inválida, tipo inválido o traducción
        vacía. Un JSON inválido o que no sea un objeto sigue lanzando
        ``LightNovelAIError`` para que el orquestador reintente el lote.
        """
        _require_max_tokens(max_tokens)
        segment_list = _as_segment_list(segments, purpose="translate")
        _require_string(context, "context")
        characters, glossary, summary = _coerce_analysis(analysis)
        if not segment_list:
            return AIFunctionResult(data={}, usages=[])

        blocks = [_format_analysis_parts(characters, glossary, summary)]
        if context.strip():
            blocks.append(
                "Contexto de capítulos anteriores (resúmenes):\n" + context.strip()
            )
        blocks.append(
            "Traduce los siguientes segmentos (json: id → texto original):\n"
            + _segments_source_json(segment_list)
        )
        text, record = self._complete(
            purpose=PURPOSE_TRANSLATION,
            messages=[
                {"role": "system", "content": self._translate_system_prompt()},
                {"role": "user", "content": "\n\n".join(blocks)},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_TRANSLATION)
        expected_ids = [segment.id for segment in segment_list]
        issues: List[Dict[str, Any]] = []
        translations = _mapping_from_payload(
            payload,
            expected_ids,
            purpose=PURPOSE_TRANSLATION,
            require_all=True,
            lenient=True,
            issues=issues,
        )
        by_id = {segment.id: segment for segment in segment_list}
        valid: Dict[int, str] = {}
        for segment_id in expected_ids:
            if segment_id not in translations:
                continue
            value = translations[segment_id]
            if by_id[segment_id].source_text.strip() and not value.strip():
                issues.append({"type": "empty_translation", "id": segment_id})
                continue
            valid[segment_id] = value
        return AIFunctionResult(data=valid, usages=[record], issues=issues)

    # ------------------------------------------------------------------
    # review_names
    # ------------------------------------------------------------------
    def review_names(
        self,
        segments: Sequence[Segment],
        *,
        analysis: Any = None,
        max_tokens: int = 4096,
    ) -> AIFunctionResult:
        """Revisa la consistencia de nombres y términos con el glosario.

        Se revisa ``Segment.translation`` si contiene texto; si no,
        ``Segment.source_text``. ``data`` es ``dict[int, str]`` SOLO con los ids
        corregidos y el texto completo corregido; ``{}`` si no hay cambios.
        Las entradas idénticas al texto actual se descartan.
        """
        _require_max_tokens(max_tokens)
        segment_list = _as_segment_list(
            segments, purpose="review_names", check_translation=True
        )
        characters, glossary, summary = _coerce_analysis(analysis)
        if not segment_list:
            return AIFunctionResult(data={}, usages=[])

        analysis_block = _format_analysis_parts(characters, glossary, summary)
        user = (
            f"{analysis_block}\n\n"
            "Revisa estos segmentos (json: id → texto actual). Corrige solo "
            "nombres y términos según la biblia/glosario y devuelve solo los "
            "ids corregidos:\n"
            f"{_segments_review_json(segment_list, include_source=False)}"
        )
        text, record = self._complete(
            purpose=PURPOSE_NAME_REVIEW,
            messages=[
                {"role": "system", "content": self._review_names_system_prompt()},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_NAME_REVIEW)
        expected_ids = [segment.id for segment in segment_list]
        corrections = _mapping_from_payload(
            payload,
            expected_ids,
            purpose=PURPOSE_NAME_REVIEW,
            require_all=False,
        )
        return AIFunctionResult(
            data=self._filter_corrections(corrections, segment_list, PURPOSE_NAME_REVIEW),
            usages=[record],
        )

    def review_names_partial(
        self,
        segments: Sequence[Segment],
        *,
        analysis: Any = None,
        max_tokens: int = 4096,
    ) -> AIFunctionResult:
        """Como :meth:`review_names`, ignorando entradas inválidas.

        Acepta las correcciones válidas y anota en ``issues`` las claves/valores
        inválidos (por ejemplo un ``null`` o un texto vacío) sin tirar todo el
        lote. Un JSON inválido sigue lanzando ``LightNovelAIError``.
        """
        _require_max_tokens(max_tokens)
        segment_list = _as_segment_list(
            segments, purpose="review_names", check_translation=True
        )
        characters, glossary, summary = _coerce_analysis(analysis)
        if not segment_list:
            return AIFunctionResult(data={}, usages=[])

        analysis_block = _format_analysis_parts(characters, glossary, summary)
        user = (
            f"{analysis_block}\n\n"
            "Revisa estos segmentos (json: id → texto actual). Corrige solo "
            "nombres y términos según la biblia/glosario y devuelve solo los "
            "ids corregidos:\n"
            f"{_segments_review_json(segment_list, include_source=False)}"
        )
        text, record = self._complete(
            purpose=PURPOSE_NAME_REVIEW,
            messages=[
                {"role": "system", "content": self._review_names_system_prompt()},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_NAME_REVIEW)
        expected_ids = [segment.id for segment in segment_list]
        issues: List[Dict[str, Any]] = []
        corrections = _mapping_from_payload(
            payload,
            expected_ids,
            purpose=PURPOSE_NAME_REVIEW,
            require_all=False,
            lenient=True,
            issues=issues,
        )
        return AIFunctionResult(
            data=self._filter_corrections(
                corrections, segment_list, PURPOSE_NAME_REVIEW,
                lenient=True, issues=issues,
            ),
            usages=[record],
            issues=issues,
        )

    # ------------------------------------------------------------------
    # review_qa
    # ------------------------------------------------------------------
    def review_qa(
        self,
        segments: Sequence[Segment],
        *,
        analysis: Any = None,
        max_tokens: int = 4096,
    ) -> AIFunctionResult:
        """Revisa calidad y coherencia de la traducción.

        Se envía el original y el texto actual (``Segment.translation`` o, si
        falta, ``Segment.source_text``). ``data`` es ``dict[int, str]`` SOLO con
        los ids corregidos; ``{}`` si no hay cambios. No se inventa contenido ni
        se cambian nombres del glosario.
        """
        _require_max_tokens(max_tokens)
        segment_list = _as_segment_list(
            segments, purpose="review_qa", check_translation=True
        )
        characters, glossary, summary = _coerce_analysis(analysis)
        if not segment_list:
            return AIFunctionResult(data={}, usages=[])

        analysis_block = _format_analysis_parts(characters, glossary, summary)
        user = (
            f"{analysis_block}\n\n"
            "Revisa estos segmentos (json: id → {source, text}). 'source' es el "
            "original y 'text' la traducción actual. Devuelve solo los ids "
            "corregidos con el texto completo corregido:\n"
            f"{_segments_review_json(segment_list, include_source=True)}"
        )
        text, record = self._complete(
            purpose=PURPOSE_QA,
            messages=[
                {"role": "system", "content": self._review_qa_system_prompt()},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_QA)
        expected_ids = [segment.id for segment in segment_list]
        corrections = _mapping_from_payload(
            payload,
            expected_ids,
            purpose=PURPOSE_QA,
            require_all=False,
        )
        return AIFunctionResult(
            data=self._filter_corrections(corrections, segment_list, PURPOSE_QA),
            usages=[record],
        )

    def review_qa_partial(
        self,
        segments: Sequence[Segment],
        *,
        analysis: Any = None,
        max_tokens: int = 4096,
    ) -> AIFunctionResult:
        """Como :meth:`review_qa`, ignorando entradas inválidas.

        Acepta las correcciones válidas y anota en ``issues`` las claves/valores
        inválidos (por ejemplo un valor que no sea texto) sin tirar todo el
        lote. Un JSON inválido sigue lanzando ``LightNovelAIError``.
        """
        _require_max_tokens(max_tokens)
        segment_list = _as_segment_list(
            segments, purpose="review_qa", check_translation=True
        )
        characters, glossary, summary = _coerce_analysis(analysis)
        if not segment_list:
            return AIFunctionResult(data={}, usages=[])

        analysis_block = _format_analysis_parts(characters, glossary, summary)
        user = (
            f"{analysis_block}\n\n"
            "Revisa estos segmentos (json: id → {source, text}). 'source' es el "
            "original y 'text' la traducción actual. Devuelve solo los ids "
            "corregidos con el texto completo corregido:\n"
            f"{_segments_review_json(segment_list, include_source=True)}"
        )
        text, record = self._complete(
            purpose=PURPOSE_QA,
            messages=[
                {"role": "system", "content": self._review_qa_system_prompt()},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_QA)
        expected_ids = [segment.id for segment in segment_list]
        issues: List[Dict[str, Any]] = []
        corrections = _mapping_from_payload(
            payload,
            expected_ids,
            purpose=PURPOSE_QA,
            require_all=False,
            lenient=True,
            issues=issues,
        )
        return AIFunctionResult(
            data=self._filter_corrections(
                corrections, segment_list, PURPOSE_QA,
                lenient=True, issues=issues,
            ),
            usages=[record],
            issues=issues,
        )

    def _filter_corrections(
        self,
        corrections: Mapping[int, str],
        segments: Sequence[Segment],
        purpose: str,
        *,
        lenient: bool = False,
        issues: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[int, str]:
        result: Dict[int, str] = {}
        for segment in segments:
            if segment.id not in corrections:
                continue
            value = corrections[segment.id]
            current = _review_text(segment)
            if current.strip() and not value.strip():
                if lenient:
                    if issues is not None:
                        issues.append(
                            {"type": "empty_translation", "id": segment.id}
                        )
                    continue
                raise LightNovelAIError(
                    f"La corrección del id {segment.id} está vacía; no se permite "
                    "vaciar un segmento con texto."
                )
            if value != current:
                result[segment.id] = value
        return result

    # ------------------------------------------------------------------
    # translate_metadata
    # ------------------------------------------------------------------
    def translate_metadata(
        self,
        title: str,
        toc_titles: Sequence[str],
        *,
        max_tokens: int = 2048,
    ) -> AIFunctionResult:
        """Traduce el título y las entradas del índice al español.

        ``data`` es ``{'title': str, 'toc': list[str]}``. La lista ``toc``
        tiene exactamente la misma longitud y orden que ``toc_titles``; si no
        coincide, lanza ``LightNovelAIError``.
        """
        _require_max_tokens(max_tokens)
        _require_string(title, "title")
        if isinstance(toc_titles, (str, bytes)) or not isinstance(
            toc_titles, Sequence
        ):
            raise LightNovelAIError(
                "'toc_titles' debe ser una lista o tupla de cadenas de texto."
            )
        toc_list = list(toc_titles)
        for index, item in enumerate(toc_list):
            _require_string(item, f"toc_titles[{index}]")
        if not title.strip() and not toc_list:
            return AIFunctionResult(
                data={"title": title, "toc": []},
                usages=[],
            )

        originals = {"title": title, "toc": toc_list}
        user = (
            "Título e índice originales (json):\n"
            f"{_render_json(originals)}\n\n"
            f"Traduce al español el título y las {len(toc_list)} entradas del "
            "índice. Devuelve un objeto json con 'title' y 'toc'."
        )
        text, record = self._complete(
            purpose=PURPOSE_METADATA,
            messages=[
                {"role": "system", "content": self._metadata_system_prompt()},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        payload = _require_object(
            _parse_json_payload(text, purpose=PURPOSE_METADATA),
            purpose=PURPOSE_METADATA,
        )
        missing = [key for key in ("title", "toc") if key not in payload]
        if missing:
            raise LightNovelAIError(
                "La respuesta de la IA para 'metadata' no incluye las claves "
                f"obligatorias: {', '.join(missing)}."
            )
        new_title = payload["title"]
        new_toc = payload["toc"]
        if not isinstance(new_title, str):
            raise LightNovelAIError(
                "La respuesta de la IA para 'metadata' debe tener 'title' como "
                "texto."
            )
        if not isinstance(new_toc, list):
            raise LightNovelAIError(
                "La respuesta de la IA para 'metadata' debe tener 'toc' como "
                "lista."
            )
        if len(new_toc) != len(toc_list):
            raise LightNovelAIError(
                "La respuesta de la IA para 'metadata' devolvió "
                f"{len(new_toc)} entradas de índice; se esperaban {len(toc_list)}."
            )
        if title.strip() and not new_title.strip():
            raise LightNovelAIError(
                "La respuesta de la IA para 'metadata' devolvió un título vacío."
            )
        for index, (original, translated) in enumerate(zip(toc_list, new_toc)):
            if not isinstance(translated, str):
                raise LightNovelAIError(
                    f"La entrada {index} de 'toc' en la respuesta para 'metadata' "
                    "debe ser una cadena de texto."
                )
            if original.strip() and not translated.strip():
                raise LightNovelAIError(
                    f"La entrada {index} de 'toc' en la respuesta para 'metadata' "
                    "está vacía para un título original no vacío."
                )
        return AIFunctionResult(
            data={"title": new_title, "toc": list(new_toc)},
            usages=[record],
        )

    # ------------------------------------------------------------------
    # summarize_context
    # ------------------------------------------------------------------
    def summarize_context(
        self,
        chapter_text: str,
        *,
        title: str = "",
        previous_summary: str = "",
        max_tokens: int = 1024,
    ) -> AIFunctionResult:
        """Resumen breve del capítulo para usarlo como contexto del siguiente.

        ``data`` es una cadena en español de como máximo
        ``MAX_CONTEXT_SUMMARY_WORDS`` palabras. Lanza ``LightNovelAIError`` si
        el resumen supera ese límite o si la respuesta no contiene un resumen.
        """
        _require_max_tokens(max_tokens)
        _require_string(chapter_text, "chapter_text", allow_empty=False)
        _require_string(title, "title")
        _require_string(previous_summary, "previous_summary")
        user_parts: List[str] = []
        if title.strip():
            user_parts.append(f"Título del capítulo: {title.strip()}")
        if previous_summary.strip():
            user_parts.append(
                "Resumen del capítulo anterior (contexto):\n"
                + previous_summary.strip()
            )
        user_parts.append(
            f"Texto del capítulo en {self.source_language}:\n"
            f"<<<INICIO DEL CAPÍTULO>>>\n{chapter_text}\n<<<FIN DEL CAPÍTULO>>>"
        )
        user_parts.append(
            "Devuelve el resumen en el objeto json indicado, sin texto adicional."
        )
        text, record = self._complete(
            purpose=PURPOSE_CONTEXT,
            messages=[
                {"role": "system", "content": self._context_system_prompt()},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ],
            max_tokens=max_tokens,
        )
        payload = _parse_json_payload(text, purpose=PURPOSE_CONTEXT)
        if isinstance(payload, dict):
            if "summary" not in payload:
                raise LightNovelAIError(
                    "La respuesta de la IA para 'context' no incluye la clave "
                    "'summary'."
                )
            value = payload["summary"]
        elif isinstance(payload, str):
            value = payload
        else:
            raise LightNovelAIError(
                "La respuesta de la IA para 'context' debe ser un objeto json "
                '{"summary": "..."} o una cadena json.'
            )
        if not isinstance(value, str):
            raise LightNovelAIError(
                "La respuesta de la IA para 'context' debe tener el resumen "
                "como texto."
            )
        summary = value.strip()
        if not summary:
            raise LightNovelAIError(
                "La respuesta de la IA para 'context' devolvió un resumen vacío."
            )
        words = len(summary.split())
        if words > MAX_CONTEXT_SUMMARY_WORDS:
            raise LightNovelAIError(
                f"El resumen de contexto tiene {words} palabras; el máximo es "
                f"{MAX_CONTEXT_SUMMARY_WORDS}."
            )
        return AIFunctionResult(data=summary, usages=[record])

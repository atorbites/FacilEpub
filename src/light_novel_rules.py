"""Funciones deterministas del modo novela ligera (Hito 2).

Clasificación por reglas, revisión de nombres por reglas/glosario y QA
determinista. No hacen red y no gastan tokens. Las funciones IA que las
complementan viven en ``light_novel_ai.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import ceil
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .light_novel_models import (
    AnalysisResult,
    CATEGORY_DIALOGUE,
    CATEGORY_MONOLOGUE,
    CATEGORY_NARRATION,
    CATEGORY_NO_TRANSLATE,
    CATEGORY_SFX,
    NARRATION_CATEGORIES,
    Segment,
    VOICE_CATEGORIES,
)

# Signos de apertura/cierre usados en novelas japonesas (y algunas occidentales).
_DIALOGUE_PAIRS = (
    ("「", "」"),
    ("『", "』"),
    ("“", "”"),
    ('"', '"'),
    ("«", "»"),
)
_MONOLOGUE_PAIRS = (
    ("（", "）"),
    ("(", ")"),
)
_JAPANESE_CHAR_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)
_ALNUM_OR_KANA_RE = re.compile(
    r"[A-Za-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_SENTENCE_PUNCT_RE = re.compile(r"[。、！？!?]")
_SFX_REPEAT_RE = re.compile(r"([\u3040-\u30ff]{1,4})\1")
_DIALOGUE_CUES_RE = re.compile(r"[「」『』！？!?…]")
_FIRST_PERSON_RE = re.compile(r"(俺|僕|私|わたし|あたし|わたくし|自分|俺様)")

# Porcentajes de muestra para métodos híbridos (reglas + IA). Deben ser
# coherentes con el estimador de light_novel_core.
RULES_AI_CLASSIFY_SHARE = 0.3
RULES_AI_NAME_SHARE = 0.2
QA_SAMPLE_SHARE = 0.2


@dataclass(frozen=True)
class ReviewFinding:
    """Hallazgo de una revisión determinista (sin texto de la clave)."""

    segment_id: int
    function: str
    severity: str  # info | warning | error
    code: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "function": self.function,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }


# ---------------------------------------------------------------------------
# Clasificación
# ---------------------------------------------------------------------------


def _wrapped_by(text: str, pairs: Iterable[tuple[str, str]]) -> bool:
    for opening, closing in pairs:
        if len(text) >= len(opening) + len(closing) and text.startswith(opening) and text.endswith(closing):
            return True
    return False


def _has_translatable_content(text: str) -> bool:
    return bool(_ALNUM_OR_KANA_RE.search(text))


def classify_segment_rule(text: str) -> str:
    """Clasifica un segmento solo con reglas deterministas."""
    stripped = (text or "").strip()
    if not stripped or not _has_translatable_content(stripped):
        return CATEGORY_NO_TRANSLATE
    if _wrapped_by(stripped, _DIALOGUE_PAIRS):
        return CATEGORY_DIALOGUE
    if _wrapped_by(stripped, _MONOLOGUE_PAIRS):
        return CATEGORY_MONOLOGUE
    # Onomatopeya corta: kana repetida o alargamiento, sin puntuación de frase.
    if (
        len(stripped) <= 12
        and _KANA_RE.search(stripped)
        and not _SENTENCE_PUNCT_RE.search(stripped)
        and (
            _SFX_REPEAT_RE.search(stripped)
            or "ー" in stripped
            or stripped in {"ドン", "バン", "ガタ", "ピタ", "ザワ", "ゴゴゴ"}
        )
    ):
        return CATEGORY_SFX
    return CATEGORY_NARRATION


def classify_segments_rules(
    segments: Sequence[Segment],
) -> Dict[int, str]:
    """Clasifica todos los segmentos por reglas, sin modificar ``segments``."""
    return {segment.id: classify_segment_rule(segment.source_text) for segment in segments}


def select_ambiguous_for_rules_ai(
    segments: Sequence[Segment],
    *,
    share: float = RULES_AI_CLASSIFY_SHARE,
) -> List[Segment]:
    """Elige los segmentos dudosos para la fase IA de ``rules_ai``.

    Los segmentos claramente entrecomillados, entre paréntesis o sin texto
    traducible no necesitan IA. Del resto se priorizan los cortos (posible
    diálogo sin comillas), los que tienen signos de diálogo y los que usan
    primera persona. Se limita la cantidad a ``share`` del total para que el
    costo real se aproxime al estimado.
    """
    if not segments:
        return []
    categories = classify_segments_rules(segments)
    candidates = []
    for segment in segments:
        category = categories[segment.id]
        if category != CATEGORY_NARRATION:
            continue
        text = segment.source_text.strip()
        score = 0
        if len(text) <= 25:
            score += 3
        elif len(text) <= 50:
            score += 2
        if _DIALOGUE_CUES_RE.search(text):
            score += 2
        if _FIRST_PERSON_RE.search(text):
            score += 2
        if score > 0:
            candidates.append((score, -len(text), segment.id, segment))
    if not candidates:
        return []
    candidates.sort(reverse=True, key=lambda item: (item[0], item[1], -item[2]))
    limit = max(1, int(ceil(len(segments) * max(0.0, min(share, 1.0)))))
    return [item[3] for item in candidates[:limit]]


# ---------------------------------------------------------------------------
# Glosario / revisión de nombres por reglas
# ---------------------------------------------------------------------------


def glossary_terms(analysis: Optional[AnalysisResult]) -> List[tuple[str, str]]:
    """Devuelve pares (original, traducción) del glosario y personajes."""
    if analysis is None:
        return []
    terms: List[tuple[str, str]] = []
    seen = set()
    for character in analysis.characters:
        if not isinstance(character, Mapping):
            continue
        source = str(character.get("source_name", "") or "").strip()
        target = str(character.get("target_name", "") or "").strip()
        if source and target and (source, target) not in seen:
            seen.add((source, target))
            terms.append((source, target))
    for entry in analysis.glossary:
        if not isinstance(entry, Mapping):
            continue
        source = str(entry.get("source", "") or "").strip()
        target = str(entry.get("target", "") or "").strip()
        if source and target and (source, target) not in seen:
            seen.add((source, target))
            terms.append((source, target))
    return terms


def review_names_rules(
    segments: Sequence[Segment],
    analysis: Optional[AnalysisResult] = None,
) -> List[ReviewFinding]:
    """Revisión determinista de nombres/términos.

    Marca segmentos donde aparece un término original del glosario y no se
    detecta su equivalente traducido. Son avisos para QA, no correcciones
    automáticas: un pronombre puede ser correcto y una sustitución ciega
    empeoraría el texto. La IA de ``rules_ai``/``ai`` puede corregir después.
    """
    terms = glossary_terms(analysis)
    if not terms:
        return []
    findings: List[ReviewFinding] = []
    for segment in segments:
        if segment.category == CATEGORY_NO_TRANSLATE:
            continue
        translation = (segment.translation or "").strip()
        if not translation:
            continue
        source = segment.source_text
        for original, translated in terms:
            if len(original) < 2:
                continue
            if original in source and translated not in translation:
                findings.append(
                    ReviewFinding(
                        segment_id=segment.id,
                        function="name_review",
                        severity="warning",
                        code="glossary_target_missing",
                        message=(
                            f"El término {original!r} aparece en el original, pero "
                            f"no se encontró {translated!r} en la traducción."
                        ),
                    )
                )
                break
    return findings


def select_segments_containing_terms(
    segments: Sequence[Segment],
    analysis: Optional[AnalysisResult],
    *,
    share: float = RULES_AI_NAME_SHARE,
) -> List[Segment]:
    """Segmentos candidatos para revisión de nombres con IA en ``rules_ai``.

    Contienen algún término del glosario (en original o traducción), limitados
    a la fracción ``share`` del total para respetar el presupuesto estimado.
    """
    terms = glossary_terms(analysis)
    if not terms or not segments:
        return []
    source_terms = {original for original, _ in terms}
    target_terms = {translated for _, translated in terms}
    candidates = []
    for segment in segments:
        if segment.category == CATEGORY_NO_TRANSLATE:
            continue
        text = segment.source_text + "\n" + (segment.translation or "")
        if any(term in text for term in source_terms) or any(
            term in (segment.translation or "") for term in target_terms
        ):
            candidates.append(segment)
    limit = max(1, int(ceil(len(segments) * max(0.0, min(share, 1.0)))))
    return candidates[:limit]


# ---------------------------------------------------------------------------
# QA determinista
# ---------------------------------------------------------------------------


def _japanese_ratio(text: str) -> float:
    if not text:
        return 0.0
    jp = len(_JAPANESE_CHAR_RE.findall(text))
    return jp / max(1, len(text))


def qa_rules(
    segments: Sequence[Segment],
    *,
    source_language: str = "Japanese",
    analysis: Optional[AnalysisResult] = None,
) -> List[ReviewFinding]:
    """Comprobaciones deterministas de QA sobre las traducciones actuales."""
    findings: List[ReviewFinding] = []
    language_label = (source_language or "").strip().lower()
    source_is_japanese = any(
        marker in language_label for marker in ("japan", "japon", "日本語")
    ) or language_label in {"ja", "ja-jp", "ja_jp"}
    for segment in segments:
        if segment.category == CATEGORY_NO_TRANSLATE:
            continue
        translation = (segment.translation or "").strip()
        if not translation:
            findings.append(
                ReviewFinding(
                    segment_id=segment.id,
                    function="qa",
                    severity="error",
                    code="missing_translation",
                    message="El segmento no tiene traducción.",
                )
            )
            continue
        if translation == segment.source_text.strip() and len(segment.source_text.strip()) > 1:
            findings.append(
                ReviewFinding(
                    segment_id=segment.id,
                    function="qa",
                    severity="warning",
                    code="unchanged_text",
                    message="La traducción es igual al texto original.",
                )
            )
        if source_is_japanese:
            ratio = _japanese_ratio(translation)
            if ratio >= 0.35 and len(translation) >= 12:
                findings.append(
                    ReviewFinding(
                        segment_id=segment.id,
                        function="qa",
                        severity="warning",
                        code="residual_japanese",
                        message=(
                            f"Queda una proporción alta de caracteres japoneses ({ratio:.0%}) "
                            "en la traducción."
                        ),
                    )
                )
        if len(segment.source_text.strip()) >= 24 and len(translation) <= 2:
            findings.append(
                ReviewFinding(
                    segment_id=segment.id,
                    function="qa",
                    severity="warning",
                    code="too_short",
                    message="La traducción parece demasiado corta para el original.",
                )
            )
        if len(segment.source_text.strip()) >= 10 and len(translation) > len(segment.source_text.strip()) * 12 + 400:
            findings.append(
                ReviewFinding(
                    segment_id=segment.id,
                    function="qa",
                    severity="warning",
                    code="too_long",
                    message="La traducción es anormalmente más larga que el original.",
                )
            )
    return findings


def select_sample(segments: Sequence[Segment], share: float = QA_SAMPLE_SHARE) -> List[Segment]:
    """Muestra determinista y uniforme de segmentos (para QA/name_review)."""
    if not segments:
        return []
    share = max(0.0, min(share, 1.0))
    count = max(1, int(ceil(len(segments) * share)))
    if count >= len(segments):
        return list(segments)
    if count == 1:
        return [segments[0]]
    # Índices distribuidos uniformemente, incluyendo primero y último.
    step = (len(segments) - 1) / (count - 1)
    indices = []
    for i in range(count):
        idx = int(round(i * step))
        if idx not in indices:
            indices.append(idx)
    return [segments[i] for i in indices]


def categories_for_function(category: str) -> Optional[str]:
    """Mapea categoría de segmento a función de traducción (voice/narration)."""
    if category in VOICE_CATEGORIES:
        return "voice"
    if category in NARRATION_CATEGORIES:
        return "narration"
    return None


__all__ = [
    "QA_SAMPLE_SHARE",
    "RULES_AI_CLASSIFY_SHARE",
    "RULES_AI_NAME_SHARE",
    "ReviewFinding",
    "categories_for_function",
    "classify_segment_rule",
    "classify_segments_rules",
    "glossary_terms",
    "qa_rules",
    "review_names_rules",
    "select_ambiguous_for_rules_ai",
    "select_sample",
    "select_segments_containing_terms",
]

"""Pruebas del motor de funciones IA de novela ligera (sin red ni claves).

Un cliente falso devuelve ``AIResponse`` con ``Usage`` reales y registra los
argumentos de cada llamada. Se comprueban el parseo JSON, la cobertura de ids,
la validación de categorías, los ``UsageRecord`` y los prompts.
"""

import json
import unittest

from src.ai_providers import AIProviderError, AIResponse, Usage
from src.light_novel_ai import (
    DEFAULT_TEMPERATURE,
    MAX_CONTEXT_SUMMARY_WORDS,
    PURPOSES,
    PURPOSE_ANALYSIS,
    PURPOSE_CLASSIFICATION,
    PURPOSE_CONTEXT,
    PURPOSE_METADATA,
    PURPOSE_NAME_REVIEW,
    PURPOSE_QA,
    PURPOSE_TRANSLATION,
    LightNovelAI,
    LightNovelAIError,
)
from src.light_novel_models import (
    AIFunctionResult,
    AnalysisResult,
    CATEGORY_CHOICES,
    Segment,
    UsageRecord,
)

PROVIDER = "deepseek"
MODEL = "deepseek-flash"
USAGE = Usage(
    input_tokens=123,
    output_tokens=45,
    cached_input_tokens=6,
    reasoning_tokens=0,
)


class FakeClient:
    """Cliente falso: sin red, sin claves y con respuestas guionizadas."""

    def __init__(self, responses=(), provider=PROVIDER):
        self.provider = provider
        self._responses = list(responses)
        self.calls = []

    def chat(
        self,
        messages,
        model,
        *,
        max_tokens=1024,
        temperature=0.2,
        json_mode=False,
        thinking=False,
    ):
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "json_mode": json_mode,
                "thinking": thinking,
            }
        )
        if not self._responses:
            raise AssertionError("Llamada inesperada al cliente falso")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def make_response(text, *, provider=PROVIDER, model=MODEL, usage=None):
    return AIResponse(
        provider=provider,
        model=model,
        text=text,
        usage=USAGE if usage is None else usage,
        latency_s=0.25,
    )


def make_engine(
    text, *, provider=PROVIDER, model=MODEL, source_language="japonés"
):
    client = FakeClient(
        [make_response(text, provider=provider, model=model)],
        provider=provider,
    )
    return (
        LightNovelAI(client, model, source_language=source_language),
        client,
    )


def engine_with_payload(payload, *, provider=PROVIDER, model=MODEL):
    return make_engine(
        json.dumps(payload, ensure_ascii=False), provider=provider, model=model
    )


def seg(sid, text, *, translation=None, category="narration"):
    return Segment(
        id=sid,
        chapter_index=0,
        source_text=text,
        category=category,
        translation=translation,
    )


def full_prompt(client, index=-1):
    messages = client.calls[index]["messages"]
    return "\n\n".join(message["content"] for message in messages)


def system_prompt(client, index=-1):
    return client.calls[index]["messages"][0]["content"]


def user_prompt(client, index=-1):
    return client.calls[index]["messages"][1]["content"]


def sample_analysis():
    return AnalysisResult(
        characters=[
            {
                "source_name": "アリス",
                "target_name": "Alice",
                "role": "protagonista",
                "notes": "Valiente",
            },
            {
                "source_name": "ボブ",
                "target_name": "Bob",
                "role": "secundario",
            },
        ],
        glossary=[
            {
                "source": "魔法学院",
                "target": "Academia de Magia",
                "notes": "Lugar",
            },
            {"source": "魔力", "target": "maná"},
        ],
        summary="Alice estudia magia en la academia.",
    )


ANALYZE_PAYLOAD = {
    "characters": [
        {
            "source_name": "アリス",
            "target_name": "Alice",
            "role": "protagonista",
            "notes": "Valiente",
            "extra": "se descarta",
        },
        {
            "source_name": "ボブ",
            "target_name": "Bob",
            "role": "secundario",
            "notes": "",
        },
    ],
    "glossary": [
        {
            "source": "魔法学院",
            "target": "Academia de Magia",
            "notes": "Lugar",
            "extra": 1,
        },
        {"source": "魔力", "target": "maná"},
    ],
    "summary": "  Alice y Bob estudian magia en la academia.  ",
    "extra": {"ignorar": True},
}


class ConstructorTests(unittest.TestCase):
    def test_light_novel_ai_error_is_runtime_error(self):
        self.assertTrue(issubclass(LightNovelAIError, RuntimeError))

    def test_constructor_rejects_invalid_arguments(self):
        client = FakeClient()
        with self.assertRaises(LightNovelAIError):
            LightNovelAI(None, MODEL)
        with self.assertRaises(LightNovelAIError):
            LightNovelAI(object(), MODEL)
        with self.assertRaises(LightNovelAIError):
            LightNovelAI(FakeClient(provider=""), MODEL)
        for model in ("", "   ", None, 5):
            with self.subTest(model=model), self.assertRaises(LightNovelAIError):
                LightNovelAI(client, model)
        with self.assertRaises(LightNovelAIError):
            LightNovelAI(client, MODEL, source_language="")
        with self.assertRaises(LightNovelAIError):
            LightNovelAI(client, MODEL, source_language=5)

    def test_constructor_validates_and_normalizes_strings(self):
        engine = LightNovelAI(
            FakeClient(), f" {MODEL} ", source_language=" japonés "
        )
        self.assertEqual(engine.provider, PROVIDER)
        self.assertEqual(engine.model_id, MODEL)
        self.assertEqual(engine.source_language, "japonés")
        self.assertEqual(engine.usages, [])
        self.assertIn(MODEL, repr(engine))

    def test_engine_never_reads_api_key(self):
        class NoKeyClient(FakeClient):
            @property
            def _api_key(self):
                raise AssertionError("El motor no debe leer la API key")

        client = NoKeyClient([make_response('{"0": "narration"}')])
        engine = LightNovelAI(client, MODEL)
        result = engine.classify([seg(0, "texto")])
        self.assertEqual(result.data, {0: "narration"})


class JsonParsingTests(unittest.TestCase):
    def test_fenced_json_is_tolerated(self):
        engine, client = make_engine('```json\n{"0": "dialogue"}\n```')
        result = engine.classify([seg(0, "「Hola」")])
        self.assertEqual(result.data, {0: "dialogue"})
        self.assertEqual(len(client.calls), 1)

    def test_fenced_json_with_surrounding_text_is_tolerated(self):
        engine, client = make_engine(
            'Aquí está el resultado:\n```json\n{"0": "sfx"}\n```\nFin.'
        )
        result = engine.classify([seg(0, "ドキドキ")])
        self.assertEqual(result.data, {0: "sfx"})

    def test_plain_fence_without_language_is_tolerated(self):
        engine, client = make_engine('```\n{"0": "narration"}\n```')
        result = engine.classify([seg(0, "静かな夜。")])
        self.assertEqual(result.data, {0: "narration"})

    def test_invalid_json_raises_and_records_usage(self):
        engine, client = make_engine("esto no es json")
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(0, "texto")])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(engine.usages), 1)
        self.assertEqual(engine.usages[0].purpose, PURPOSE_CLASSIFICATION)

    def test_non_object_json_raises(self):
        engine, client = make_engine('["dialogue"]')
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(0, "texto")])
        self.assertEqual(len(client.calls), 1)

    def test_prose_around_unfenced_json_is_rejected(self):
        engine, client = make_engine('Claro: {"0": "dialogue"}')
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(0, "texto")])

    def test_empty_response_raises(self):
        engine, client = make_engine("   ")
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(0, "texto")])
        self.assertEqual(len(engine.usages), 1)

    def test_non_finite_json_constants_are_rejected(self):
        engine, client = make_engine('{"0": NaN}')
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(0, "texto")])


class AnalyzeTests(unittest.TestCase):
    def test_analyze_returns_analysis_result_and_usage(self):
        engine, client = make_engine(
            json.dumps(ANALYZE_PAYLOAD, ensure_ascii=False)
        )
        result = engine.analyze("アリスは魔法学院で学ぶ。", title="魔法学院物語")

        self.assertIsInstance(result, AIFunctionResult)
        data = result.data
        self.assertIsInstance(data, AnalysisResult)
        # Los campos conocidos se normalizan; los extras quedan solo en raw.
        self.assertEqual(
            data.characters[0],
            {
                "source_name": "アリス",
                "target_name": "Alice",
                "role": "protagonista",
                "notes": "Valiente",
            },
        )
        self.assertEqual(
            data.characters[1],
            {"source_name": "ボブ", "target_name": "Bob", "role": "secundario"},
        )
        self.assertEqual(
            data.glossary[0],
            {
                "source": "魔法学院",
                "target": "Academia de Magia",
                "notes": "Lugar",
            },
        )
        self.assertEqual(data.glossary[1], {"source": "魔力", "target": "maná"})
        self.assertEqual(
            data.summary, "Alice y Bob estudian magia en la academia."
        )
        self.assertEqual(data.raw, ANALYZE_PAYLOAD)

        self.assertEqual(len(result.usages), 1)
        record = result.usages[0]
        self.assertIsInstance(record, UsageRecord)
        self.assertEqual(record.provider, PROVIDER)
        self.assertEqual(record.model, MODEL)
        self.assertEqual(record.purpose, PURPOSE_ANALYSIS)
        self.assertIs(record.usage, USAGE)

        call = client.calls[0]
        self.assertEqual(call["model"], MODEL)
        self.assertEqual(call["max_tokens"], 2048)
        self.assertEqual(call["temperature"], DEFAULT_TEMPERATURE)
        self.assertEqual(call["temperature"], 0.2)
        self.assertIs(call["json_mode"], True)
        self.assertIs(call["thinking"], False)
        self.assertEqual(
            [message["role"] for message in call["messages"]],
            ["system", "user"],
        )

        prompt = full_prompt(client)
        for expected in (
            "魔法学院物語",
            "アリスは魔法学院で学ぶ。",
            "japonés",
            "json",
            "No inventes",
            "source_name",
            "glossary",
            "summary",
            "120",
        ):
            self.assertIn(expected, prompt)

    def test_analyze_custom_provider_model_language_and_max_tokens(self):
        engine, client = make_engine(
            json.dumps(ANALYZE_PAYLOAD, ensure_ascii=False),
            provider="alibaba",
            model="qwen4-35b-a3b",
            source_language="inglés",
        )
        result = engine.analyze("Alice studies magic.", max_tokens=321)
        self.assertEqual(result.usages[0].provider, "alibaba")
        self.assertEqual(result.usages[0].model, "qwen4-35b-a3b")
        self.assertEqual(result.usages[0].purpose, PURPOSE_ANALYSIS)
        self.assertEqual(client.calls[0]["max_tokens"], 321)
        self.assertEqual(client.calls[0]["model"], "qwen4-35b-a3b")
        self.assertIn("inglés", full_prompt(client))
        self.assertNotIn("Título del libro:", user_prompt(client))

    def test_analyze_accepts_fenced_json(self):
        engine, client = make_engine(
            "```json\n"
            + json.dumps(ANALYZE_PAYLOAD, ensure_ascii=False)
            + "\n```"
        )
        result = engine.analyze("アリスは魔法学院で学ぶ。")
        self.assertEqual(result.data.raw, ANALYZE_PAYLOAD)

    def test_analyze_accepts_empty_character_and_glossary_lists(self):
        payload = {"characters": [], "glossary": [], "summary": "Resumen breve."}
        engine, client = engine_with_payload(payload)
        result = engine.analyze("Texto.")
        self.assertEqual(result.data.characters, [])
        self.assertEqual(result.data.glossary, [])
        self.assertEqual(result.data.summary, "Resumen breve.")

    def test_analyze_requires_all_keys(self):
        base = {"characters": [], "glossary": [], "summary": "Resumen."}
        for key in ("characters", "glossary", "summary"):
            with self.subTest(missing=key):
                payload = {name: value for name, value in base.items() if name != key}
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError) as ctx:
                    engine.analyze("Texto.")
                self.assertIn(key, str(ctx.exception))
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(len(engine.usages), 1)

    def test_analyze_validates_top_level_types(self):
        cases = {
            "characters_no_lista": {
                "characters": {},
                "glossary": [],
                "summary": "Resumen.",
            },
            "glossary_no_lista": {
                "characters": [],
                "glossary": "términos",
                "summary": "Resumen.",
            },
            "summary_no_texto": {
                "characters": [],
                "glossary": [],
                "summary": 7,
            },
            "summary_vacio": {
                "characters": [],
                "glossary": [],
                "summary": "   ",
            },
            "respuesta_lista": [],
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.analyze("Texto.")
                self.assertEqual(len(engine.usages), 1)

    def test_analyze_validates_character_and_glossary_entries(self):
        valid_character = {
            "source_name": "S",
            "target_name": "T",
            "role": "secundario",
        }
        valid_glossary = {"source": "s", "target": "t"}
        cases = {
            "personaje_no_objeto": {
                "characters": ["no-dict"],
                "glossary": [valid_glossary],
                "summary": "Resumen.",
            },
            "personaje_sin_source_name": {
                "characters": [{"target_name": "T", "role": "r"}],
                "glossary": [valid_glossary],
                "summary": "Resumen.",
            },
            "personaje_source_vacio": {
                "characters": [
                    {"source_name": " ", "target_name": "T", "role": "r"}
                ],
                "glossary": [valid_glossary],
                "summary": "Resumen.",
            },
            "personaje_sin_target_name": {
                "characters": [{"source_name": "S", "role": "r"}],
                "glossary": [valid_glossary],
                "summary": "Resumen.",
            },
            "personaje_sin_role": {
                "characters": [{"source_name": "S", "target_name": "T"}],
                "glossary": [valid_glossary],
                "summary": "Resumen.",
            },
            "personaje_notes_no_texto": {
                "characters": [dict(valid_character, notes=5)],
                "glossary": [valid_glossary],
                "summary": "Resumen.",
            },
            "termino_no_objeto": {
                "characters": [valid_character],
                "glossary": [5],
                "summary": "Resumen.",
            },
            "termino_sin_target": {
                "characters": [valid_character],
                "glossary": [{"source": "s"}],
                "summary": "Resumen.",
            },
            "termino_target_vacio": {
                "characters": [valid_character],
                "glossary": [{"source": "s", "target": " "}],
                "summary": "Resumen.",
            },
            "termino_notes_no_texto": {
                "characters": [valid_character],
                "glossary": [{"source": "s", "target": "t", "notes": []}],
                "summary": "Resumen.",
            },
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.analyze("Texto.")
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(len(engine.usages), 1)

    def test_analyze_rejects_empty_text_without_call(self):
        engine, client = engine_with_payload(ANALYZE_PAYLOAD)
        with self.assertRaises(LightNovelAIError):
            engine.analyze("   ")
        self.assertEqual(client.calls, [])
        self.assertEqual(engine.usages, [])

    def test_analyze_validates_inputs_without_call(self):
        cases = (
            ("book_text_none", lambda engine: engine.analyze(None)),
            ("book_text_numero", lambda engine: engine.analyze(5)),
            ("title_no_texto", lambda engine: engine.analyze("Texto.", title=5)),
            ("max_tokens_cero", lambda engine: engine.analyze("Texto.", max_tokens=0)),
            (
                "max_tokens_bool",
                lambda engine: engine.analyze("Texto.", max_tokens=True),
            ),
        )
        for label, call in cases:
            with self.subTest(case=label):
                engine, client = engine_with_payload(ANALYZE_PAYLOAD)
                with self.assertRaises(LightNovelAIError):
                    call(engine)
                self.assertEqual(client.calls, [])
                self.assertEqual(engine.usages, [])

    def test_analyze_records_usage_when_parse_fails(self):
        engine, client = make_engine("no es json")
        with self.assertRaises(LightNovelAIError):
            engine.analyze("Texto.")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(engine.usages), 1)
        self.assertEqual(engine.usages[0].purpose, PURPOSE_ANALYSIS)
        self.assertIs(engine.usages[0].usage, USAGE)


class ClassifyTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            seg(3, "「こんにちは」", category="dialogue"),
            seg(7, "彼は歩いた。"),
            seg(9, "ドキドキ"),
        ]
        self.analysis = sample_analysis()

    def test_classify_returns_all_ids_with_categories_and_prompt(self):
        payload = {"7": "narration", "3": "dialogue", "9": "sfx"}
        engine, client = engine_with_payload(payload)
        result = engine.classify(self.segments, analysis=self.analysis)

        self.assertEqual(result.data, {3: "dialogue", 7: "narration", 9: "sfx"})
        self.assertEqual(list(result.data), [3, 7, 9])
        self.assertTrue(
            all(isinstance(key, int) for key in result.data),
            "Las claves deben ser int",
        )
        record = result.usages[0]
        self.assertEqual(record.provider, PROVIDER)
        self.assertEqual(record.model, MODEL)
        self.assertEqual(record.purpose, PURPOSE_CLASSIFICATION)
        self.assertIs(record.usage, USAGE)

        call = client.calls[0]
        self.assertEqual(call["max_tokens"], 2048)
        self.assertEqual(call["temperature"], 0.2)
        self.assertIs(call["json_mode"], True)
        self.assertIs(call["thinking"], False)

        system = system_prompt(client)
        for category in CATEGORY_CHOICES:
            self.assertIn(category, system)
        self.assertIn("no_translate", system)
        user = user_prompt(client)
        for expected in (
            "「こんにちは」",
            "彼は歩いた。",
            "ドキドキ",
            "アリス",
            "Alice",
            "魔法学院",
            "Academia de Magia",
            "Glosario",
        ):
            self.assertIn(expected, user)
        self.assertIn('"3"', user)

    def test_classify_missing_ids_raise(self):
        engine, client = engine_with_payload({"3": "dialogue"})
        with self.assertRaises(LightNovelAIError) as ctx:
            engine.classify(self.segments)
        message = str(ctx.exception)
        self.assertIn("7", message)
        self.assertIn("9", message)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(engine.usages), 1)

    def test_classify_invalid_category_raises(self):
        engine, client = engine_with_payload(
            {"3": "dialogue", "7": "dialog", "9": "sfx"}
        )
        with self.assertRaises(LightNovelAIError) as ctx:
            engine.classify(self.segments)
        self.assertIn("dialog", str(ctx.exception))
        self.assertIn("7", str(ctx.exception))
        self.assertEqual(len(engine.usages), 1)

    def test_classify_category_with_whitespace_is_canonical(self):
        engine, client = engine_with_payload({"3": " dialogue "})
        result = engine.classify([self.segments[0]])
        self.assertEqual(result.data, {3: "dialogue"})

    def test_classify_rejects_invalid_keys_extra_ids_and_types(self):
        cases = {
            "id_no_recibido": {"3": "dialogue", "99": "narration"},
            "clave_no_entera": {"3": "dialogue", "abc": "narration"},
            "id_duplicado_normalizado": {"3": "dialogue", "03": "narration"},
            "valor_no_texto": {"3": 5},
            "valor_vacio": {"3": ""},
            "respuesta_lista": ["dialogue"],
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.classify([seg(3, "texto")])
                self.assertEqual(len(client.calls), 1)

    def test_classify_duplicate_segment_ids_raise_before_call(self):
        engine, client = engine_with_payload({"1": "narration"})
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(1, "a"), seg(1, "b")])
        self.assertEqual(client.calls, [])
        self.assertEqual(engine.usages, [])

    def test_classify_invalid_segments_raise_before_call(self):
        for value in ("texto", [object()], 5, None):
            with self.subTest(segments=value):
                engine, client = engine_with_payload({"0": "narration"})
                with self.assertRaises(LightNovelAIError):
                    engine.classify(value)
                self.assertEqual(client.calls, [])

    def test_classify_invalid_analysis_raises_before_call(self):
        engine, client = engine_with_payload({"3": "dialogue"})
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(3, "texto")], analysis=object())
        self.assertEqual(client.calls, [])
        with self.assertRaises(LightNovelAIError):
            engine.classify(
                [seg(3, "texto")],
                analysis={"characters": "no-lista", "glossary": [], "summary": ""},
            )
        self.assertEqual(client.calls, [])

    def test_classify_accepts_analysis_dict(self):
        analysis = {
            "characters": [
                {"source_name": "アリス", "target_name": "Alice", "role": "protagonista"}
            ],
            "glossary": [{"source": "魔法学院", "target": "Academia de Magia"}],
            "summary": "Alice estudia magia.",
        }
        engine, client = engine_with_payload({"3": "dialogue"})
        result = engine.classify([seg(3, "「Hola」")], analysis=analysis)
        self.assertEqual(result.data, {3: "dialogue"})
        prompt = full_prompt(client)
        for expected in ("アリス", "Alice", "魔法学院", "Academia de Magia"):
            self.assertIn(expected, prompt)

    def test_classify_empty_segments_returns_empty_without_call(self):
        engine, client = engine_with_payload({"0": "narration"})
        result = engine.classify([], analysis=self.analysis)
        self.assertEqual(result, AIFunctionResult(data={}, usages=[]))
        self.assertEqual(client.calls, [])
        self.assertEqual(engine.usages, [])


class TranslateTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            seg(10, "彼は言った。\n「行く。」"),
            seg(11, "静かな夜。"),
        ]
        self.analysis = sample_analysis()
        self.payload = {"11": "Una noche tranquila.", "10": "Él dijo:\n«Voy.»"}

    def test_translate_covers_all_ids_preserves_newlines_and_usage(self):
        engine, client = engine_with_payload(self.payload)
        context = "En el capítulo anterior, Alice llegó a la academia."
        result = engine.translate(
            self.segments, analysis=self.analysis, context=context
        )

        self.assertEqual(
            result.data,
            {10: "Él dijo:\n«Voy.»", 11: "Una noche tranquila."},
        )
        self.assertEqual(list(result.data), [10, 11])
        self.assertIn("\n", result.data[10])
        record = result.usages[0]
        self.assertEqual(record.purpose, PURPOSE_TRANSLATION)
        self.assertEqual(record.provider, PROVIDER)
        self.assertEqual(record.model, MODEL)
        self.assertIs(record.usage, USAGE)

        call = client.calls[0]
        self.assertEqual(call["max_tokens"], 4096)
        self.assertEqual(call["temperature"], 0.2)
        self.assertIs(call["json_mode"], True)
        self.assertIs(call["thinking"], False)

        prompt = full_prompt(client)
        for expected in (
            context,
            "アリス",
            "Alice",
            "魔法学院",
            "Academia de Magia",
            "彼は言った。",
            "「行く。」",
            "静かな夜。",
            "español",
            "saltos de línea",
            "No dejes texto sin traducir",
            "json",
        ):
            self.assertIn(expected, prompt)

    def test_translate_context_is_optional(self):
        engine, client = engine_with_payload(self.payload)
        result = engine.translate(self.segments)
        self.assertEqual(result.data, {10: "Él dijo:\n«Voy.»", 11: "Una noche tranquila."})
        self.assertNotIn("Contexto de capítulos anteriores", full_prompt(client))

    def test_translate_accepts_fenced_json(self):
        engine, client = make_engine(
            "```json\n" + json.dumps(self.payload, ensure_ascii=False) + "\n```"
        )
        result = engine.translate(self.segments)
        self.assertEqual(result.data[10], "Él dijo:\n«Voy.»")

    def test_translate_missing_id_raises(self):
        engine, client = engine_with_payload({"10": "Él dijo:\n«Voy.»"})
        with self.assertRaises(LightNovelAIError) as ctx:
            engine.translate(self.segments)
        self.assertIn("11", str(ctx.exception))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(engine.usages), 1)

    def test_translate_partial_accepts_valid_ids_and_reports_issues(self):
        payload = {"10": "Él dijo:\n«Voy.»", "99": "sobra", "once": "clave rara"}
        engine, client = engine_with_payload(payload)
        result = engine.translate_partial(self.segments)
        self.assertEqual(result.data, {10: "Él dijo:\n«Voy.»"})
        self.assertEqual(len(result.usages), 1)
        self.assertEqual(result.usages[0].purpose, PURPOSE_TRANSLATION)
        types = [issue.get("type") for issue in result.issues]
        self.assertIn("unknown_id", types)
        self.assertIn("invalid_key", types)
        self.assertIn("missing_id", types)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(engine.usages), 1)

    def test_translate_partial_drops_empty_translation_and_invalid_type(self):
        payload = {"10": "   ", "11": 7}
        engine, client = engine_with_payload(payload)
        result = engine.translate_partial(self.segments)
        self.assertEqual(result.data, {})
        types = [issue.get("type") for issue in result.issues]
        self.assertIn("empty_translation", types)
        self.assertIn("invalid_type", types)
        self.assertEqual(len(engine.usages), 1)

    def test_translate_partial_invalid_json_still_raises(self):
        engine, client = make_engine("esto no es json")
        with self.assertRaises(LightNovelAIError):
            engine.translate_partial(self.segments)
        self.assertEqual(len(engine.usages), 1)

    def test_translate_rejects_extra_id_and_non_string_value(self):
        cases = {
            "id_extra": {"10": "a", "11": "b", "99": "c"},
            "valor_no_texto": {"10": "a", "11": 5},
            "clave_invalida": {"10": "a", "once": "b"},
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.translate(self.segments)
                self.assertEqual(len(engine.usages), 1)

    def test_translate_empty_value_for_nonempty_source_raises(self):
        engine, client = engine_with_payload({"10": "   ", "11": "b"})
        with self.assertRaises(LightNovelAIError) as ctx:
            engine.translate(self.segments)
        self.assertIn("10", str(ctx.exception))
        self.assertEqual(len(engine.usages), 1)

    def test_translate_allows_empty_value_for_empty_source(self):
        engine, client = engine_with_payload({"1": ""})
        result = engine.translate([seg(1, "   ")])
        self.assertEqual(result.data, {1: ""})

    def test_translate_validates_context_and_segments(self):
        engine, client = engine_with_payload(self.payload)
        with self.assertRaises(LightNovelAIError):
            engine.translate(self.segments, context=5)
        with self.assertRaises(LightNovelAIError):
            engine.translate("no-segmentos")
        self.assertEqual(client.calls, [])
        with self.assertRaises(LightNovelAIError):
            engine.translate(self.segments, analysis=object())
        self.assertEqual(client.calls, [])

    def test_translate_empty_segments_returns_empty_without_call(self):
        engine, client = engine_with_payload(self.payload)
        result = engine.translate([], context="algo")
        self.assertEqual(result.data, {})
        self.assertEqual(result.usages, [])
        self.assertEqual(client.calls, [])
        self.assertEqual(engine.usages, [])


class ReviewNamesTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            seg(1, "アリスは言った。", translation="Alicia dijo.", category="dialogue"),
            seg(2, "アリスは笑った。", translation="Alice sonrió."),
            seg(3, "ボブは去った。", translation="Bob se fue."),
        ]
        self.analysis = sample_analysis()

    def test_review_names_returns_only_changed_ids(self):
        payload = {"1": "Alice dijo.", "2": "Alice sonrió."}
        engine, client = engine_with_payload(payload)
        result = engine.review_names(self.segments, analysis=self.analysis)

        # El id 2 es idéntico al texto actual y se descarta; el 3 no se incluyó.
        self.assertEqual(result.data, {1: "Alice dijo."})
        record = result.usages[0]
        self.assertEqual(record.purpose, PURPOSE_NAME_REVIEW)
        self.assertEqual(record.provider, PROVIDER)
        self.assertEqual(record.model, MODEL)
        self.assertIs(record.usage, USAGE)
        self.assertEqual(client.calls[0]["max_tokens"], 4096)
        self.assertEqual(client.calls[0]["temperature"], 0.2)
        self.assertIs(client.calls[0]["json_mode"], True)
        self.assertIs(client.calls[0]["thinking"], False)

        system = system_prompt(client)
        for expected in ("CORRIJAS", "No reescribas el estilo", "json", "glosario"):
            self.assertIn(expected, system)
        user = user_prompt(client)
        for expected in (
            "Alicia dijo.",
            "Alice sonrió.",
            "Bob se fue.",
            "アリス",
            "Alice",
            "魔法学院",
            "Academia de Magia",
        ):
            self.assertIn(expected, user)

    def test_review_names_empty_dict_is_valid(self):
        engine, client = engine_with_payload({})
        result = engine.review_names(self.segments)
        self.assertEqual(result.data, {})
        self.assertEqual(len(result.usages), 1)
        self.assertEqual(result.usages[0].purpose, PURPOSE_NAME_REVIEW)
        self.assertEqual(len(client.calls), 1)

    def test_review_names_rejects_unknown_id_before_filtering(self):
        engine, client = engine_with_payload({"99": "texto"})
        with self.assertRaises(LightNovelAIError):
            engine.review_names(self.segments)
        self.assertEqual(len(engine.usages), 1)

    def test_review_names_rejects_non_string_and_empty_corrections(self):
        for payload in ({"1": 5}, {"1": "   "}, {"1": None}):
            with self.subTest(payload=payload):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.review_names(self.segments)
                self.assertEqual(len(engine.usages), 1)

    def test_review_names_uses_source_when_translation_is_missing(self):
        engine, client = engine_with_payload({"5": "Alice"})
        result = engine.review_names([seg(5, "アリス", translation=None)])
        self.assertEqual(result.data, {5: "Alice"})
        self.assertIn("アリス", user_prompt(client))

    def test_review_names_uses_source_when_translation_is_blank(self):
        engine, client = engine_with_payload({"5": "Alice"})
        result = engine.review_names([seg(5, "アリス", translation="   ")])
        self.assertEqual(result.data, {5: "Alice"})
        self.assertIn("アリス", user_prompt(client))

    def test_review_names_validates_inputs_without_call(self):
        engine, client = engine_with_payload({})
        with self.assertRaises(LightNovelAIError):
            engine.review_names([seg(5, "アリス", translation=123)])
        self.assertEqual(client.calls, [])
        with self.assertRaises(LightNovelAIError):
            engine.review_names(self.segments, analysis=object())
        self.assertEqual(client.calls, [])

    def test_review_names_empty_segments_returns_empty_without_call(self):
        engine, client = engine_with_payload({})
        result = engine.review_names([], analysis=self.analysis)
        self.assertEqual(result.data, {})
        self.assertEqual(result.usages, [])
        self.assertEqual(client.calls, [])
        self.assertEqual(engine.usages, [])


class ReviewQATests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            seg(1, "アリスは言った。", translation="Alicia dijo.", category="dialogue"),
            seg(2, "アリスは笑った。", translation="Alice sonrió."),
        ]
        self.analysis = sample_analysis()

    def test_review_qa_returns_only_changed_ids_and_includes_source(self):
        payload = {"1": "Alice dijo.", "2": "Alice sonrió."}
        engine, client = engine_with_payload(payload)
        result = engine.review_qa(self.segments, analysis=self.analysis)

        self.assertEqual(result.data, {1: "Alice dijo."})
        record = result.usages[0]
        self.assertEqual(record.purpose, PURPOSE_QA)
        self.assertEqual(record.provider, PROVIDER)
        self.assertEqual(record.model, MODEL)
        self.assertIs(record.usage, USAGE)
        self.assertEqual(client.calls[0]["max_tokens"], 4096)
        self.assertEqual(client.calls[0]["temperature"], 0.2)
        self.assertIs(client.calls[0]["json_mode"], True)
        self.assertIs(client.calls[0]["thinking"], False)

        system = system_prompt(client)
        for expected in (
            "No inventes contenido",
            "No cambies los nombres",
            "CORRIJAS",
            "json",
        ):
            self.assertIn(expected, system)
        user = user_prompt(client)
        for expected in (
            "アリスは言った。",
            "Alicia dijo.",
            "アリスは笑った。",
            "Alice sonrió.",
            '"source"',
            '"text"',
            "アリス",
            "Alice",
            "魔法学院",
            "Academia de Magia",
        ):
            self.assertIn(expected, user)

    def test_review_qa_empty_dict_is_valid(self):
        engine, client = engine_with_payload({})
        result = engine.review_qa(self.segments)
        self.assertEqual(result.data, {})
        self.assertEqual(len(result.usages), 1)
        self.assertEqual(result.usages[0].purpose, PURPOSE_QA)

    def test_review_qa_rejects_unknown_id(self):
        engine, client = engine_with_payload({"99": "texto"})
        with self.assertRaises(LightNovelAIError):
            engine.review_qa(self.segments)
        self.assertEqual(len(engine.usages), 1)

    def test_review_qa_rejects_empty_or_non_string_corrections(self):
        for payload in ({"1": "   "}, {"1": 5}):
            with self.subTest(payload=payload):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.review_qa(self.segments)
                self.assertEqual(len(engine.usages), 1)

    def test_review_qa_partial_ignores_invalid_values_and_keeps_valid_ones(self):
        payload = {"1": "Alice dijo.", "2": None, "99": "sobra", "otro": 5}
        engine, client = engine_with_payload(payload)
        result = engine.review_qa_partial(self.segments, analysis=self.analysis)
        self.assertEqual(result.data, {1: "Alice dijo."})
        types = [issue.get("type") for issue in result.issues]
        self.assertIn("invalid_type", types)
        self.assertIn("unknown_id", types)
        self.assertIn("invalid_key", types)
        self.assertEqual(len(result.usages), 1)
        self.assertEqual(len(engine.usages), 1)

    def test_review_qa_partial_ignores_empty_correction(self):
        engine, client = engine_with_payload({"1": "   ", "2": "Alice sonrió."})
        result = engine.review_qa_partial(self.segments)
        self.assertEqual(result.data, {})
        self.assertTrue(any(issue.get("type") == "empty_translation" for issue in result.issues))

    def test_review_qa_empty_segments_returns_empty_without_call(self):
        engine, client = engine_with_payload({})
        result = engine.review_qa([], analysis=self.analysis)
        self.assertEqual(result.data, {})
        self.assertEqual(result.usages, [])
        self.assertEqual(client.calls, [])
        self.assertEqual(engine.usages, [])


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.title = "転生したら魔法学院の落ちこぼれだった"
        self.toc = ["第一章 始まり", "第二章 出会い"]
        self.payload = {
            "title": "Al reencarnarme, era el peor alumno de la Academia de Magia",
            "toc": ["Capítulo 1: El comienzo", "Capítulo 2: El encuentro"],
        }

    def test_translate_metadata_returns_title_and_matching_toc(self):
        engine, client = engine_with_payload(self.payload)
        result = engine.translate_metadata(self.title, self.toc)

        self.assertEqual(result.data, self.payload)
        self.assertEqual(result.data["title"], self.payload["title"])
        self.assertEqual(len(result.data["toc"]), len(self.toc))
        record = result.usages[0]
        self.assertEqual(record.purpose, PURPOSE_METADATA)
        self.assertEqual(record.provider, PROVIDER)
        self.assertEqual(record.model, MODEL)
        self.assertIs(record.usage, USAGE)
        self.assertEqual(client.calls[0]["max_tokens"], 2048)
        self.assertEqual(client.calls[0]["temperature"], 0.2)
        self.assertIs(client.calls[0]["json_mode"], True)
        self.assertIs(client.calls[0]["thinking"], False)

        system = system_prompt(client)
        for expected in ("mismo número de entradas", "json", "title", "toc"):
            self.assertIn(expected, system)
        user = user_prompt(client)
        for expected in (
            self.title,
            "第一章 始まり",
            "第二章 出会い",
            "2 entradas",
        ):
            self.assertIn(expected, user)

    def test_translate_metadata_accepts_fenced_json(self):
        engine, client = make_engine(
            "```json\n" + json.dumps(self.payload, ensure_ascii=False) + "\n```"
        )
        result = engine.translate_metadata(self.title, self.toc)
        self.assertEqual(result.data, self.payload)

    def test_translate_metadata_rejects_toc_length_mismatch(self):
        cases = {
            "faltan_entradas": {
                "title": "Título",
                "toc": ["Capítulo 1: El comienzo"],
            },
            "sobran_entradas": {
                "title": "Título",
                "toc": ["Capítulo 1", "Capítulo 2", "Capítulo 3"],
            },
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError) as ctx:
                    engine.translate_metadata(self.title, self.toc)
                message = str(ctx.exception)
                self.assertIn("se esperaban 2", message)
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(len(engine.usages), 1)

    def test_translate_metadata_validates_response_fields(self):
        cases = {
            "sin_title": {"toc": ["a", "b"]},
            "sin_toc": {"title": "Título"},
            "title_no_texto": {"title": 5, "toc": ["a", "b"]},
            "toc_no_lista": {"title": "Título", "toc": "a, b"},
            "toc_item_no_texto": {"title": "Título", "toc": ["a", 5]},
            "title_vacio": {"title": "   ", "toc": ["a", "b"]},
            "toc_item_vacio": {"title": "Título", "toc": ["a", " "]},
            "respuesta_lista": [],
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.translate_metadata(self.title, self.toc)
                self.assertEqual(len(engine.usages), 1)

    def test_translate_metadata_validates_inputs_without_call(self):
        cases = (
            ("title_no_texto", lambda engine: engine.translate_metadata(5, [])),
            ("toc_string", lambda engine: engine.translate_metadata("T", "abc")),
            ("toc_none", lambda engine: engine.translate_metadata("T", None)),
            ("toc_con_no_texto", lambda engine: engine.translate_metadata("T", ["a", 5])),
            ("max_tokens_cero", lambda engine: engine.translate_metadata("T", [], max_tokens=0)),
        )
        for label, call in cases:
            with self.subTest(case=label):
                engine, client = engine_with_payload(self.payload)
                with self.assertRaises(LightNovelAIError):
                    call(engine)
                self.assertEqual(client.calls, [])
                self.assertEqual(engine.usages, [])

    def test_translate_metadata_empty_title_and_toc_do_not_call(self):
        engine, client = engine_with_payload(self.payload)
        result = engine.translate_metadata("", [])
        self.assertEqual(result.data, {"title": "", "toc": []})
        self.assertEqual(result.usages, [])
        self.assertEqual(client.calls, [])

    def test_translate_metadata_empty_title_keeps_it_empty(self):
        engine, client = engine_with_payload(
            {"title": "", "toc": ["Capítulo 1: El comienzo", "Capítulo 2: El encuentro"]}
        )
        result = engine.translate_metadata("", self.toc)
        self.assertEqual(result.data["title"], "")
        self.assertEqual(len(result.data["toc"]), 2)
        self.assertEqual(len(client.calls), 1)

    def test_translate_metadata_without_toc_calls_and_returns_empty_list(self):
        engine, client = engine_with_payload({"title": "Título traducido", "toc": []})
        result = engine.translate_metadata("Título original", [])
        self.assertEqual(result.data, {"title": "Título traducido", "toc": []})
        self.assertEqual(len(client.calls), 1)
        self.assertIn("0 entradas", user_prompt(client))


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.summary = "Alice llega a la academia y conoce a Bob."
        self.payload = {"summary": self.summary}

    def test_summarize_context_returns_summary_and_usage(self):
        engine, client = engine_with_payload(self.payload)
        result = engine.summarize_context(
            "アリスは魔法学院に着いた。",
            title="第一章",
            previous_summary="Alice venía de un pueblo lejano.",
        )

        self.assertIsInstance(result.data, str)
        self.assertEqual(result.data, self.summary)
        record = result.usages[0]
        self.assertEqual(record.purpose, PURPOSE_CONTEXT)
        self.assertEqual(record.provider, PROVIDER)
        self.assertEqual(record.model, MODEL)
        self.assertIs(record.usage, USAGE)
        self.assertEqual(client.calls[0]["max_tokens"], 1024)
        self.assertEqual(client.calls[0]["temperature"], 0.2)
        self.assertIs(client.calls[0]["json_mode"], True)
        self.assertIs(client.calls[0]["thinking"], False)

        system = system_prompt(client)
        for expected in ("60 y 100 palabras", "120", "json", "resumen"):
            self.assertIn(expected, system)
        user = user_prompt(client)
        for expected in (
            "第一章",
            "Alice venía de un pueblo lejano.",
            "アリスは魔法学院に着いた。",
            "japonés",
        ):
            self.assertIn(expected, user)

    def test_summarize_context_accepts_bare_json_string(self):
        engine, client = make_engine(json.dumps("Resumen breve.", ensure_ascii=False))
        result = engine.summarize_context("Texto del capítulo.")
        self.assertEqual(result.data, "Resumen breve.")
        self.assertEqual(len(result.usages), 1)

    def test_summarize_context_rejects_more_than_max_words(self):
        long_summary = " ".join(f"palabra{i}" for i in range(MAX_CONTEXT_SUMMARY_WORDS + 1))
        engine, client = engine_with_payload({"summary": long_summary})
        with self.assertRaises(LightNovelAIError) as ctx:
            engine.summarize_context("Texto.")
        message = str(ctx.exception)
        self.assertIn(str(MAX_CONTEXT_SUMMARY_WORDS + 1), message)
        self.assertIn(str(MAX_CONTEXT_SUMMARY_WORDS), message)
        self.assertEqual(len(engine.usages), 1)

    def test_summarize_context_accepts_exactly_max_words(self):
        summary = " ".join(f"palabra{i}" for i in range(MAX_CONTEXT_SUMMARY_WORDS))
        engine, client = engine_with_payload({"summary": summary})
        result = engine.summarize_context("Texto.")
        self.assertEqual(result.data, summary)
        self.assertEqual(len(result.data.split()), MAX_CONTEXT_SUMMARY_WORDS)

    def test_summarize_context_rejects_invalid_summary_shapes(self):
        cases = {
            "summary_no_texto": {"summary": 5},
            "summary_vacio": {"summary": "   "},
            "sin_summary": {},
            "lista": ["resumen"],
            "entero": 5,
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                engine, client = engine_with_payload(payload)
                with self.assertRaises(LightNovelAIError):
                    engine.summarize_context("Texto.")
                self.assertEqual(len(engine.usages), 1)

    def test_summarize_context_rejects_empty_chapter_without_call(self):
        engine, client = engine_with_payload(self.payload)
        with self.assertRaises(LightNovelAIError):
            engine.summarize_context("   ")
        self.assertEqual(client.calls, [])
        self.assertEqual(engine.usages, [])

    def test_summarize_context_validates_inputs_without_call(self):
        cases = (
            ("chapter_none", lambda engine: engine.summarize_context(None)),
            ("title_no_texto", lambda engine: engine.summarize_context("Texto.", title=5)),
            (
                "previous_summary_no_texto",
                lambda engine: engine.summarize_context("Texto.", previous_summary=5),
            ),
            (
                "max_tokens_invalido",
                lambda engine: engine.summarize_context("Texto.", max_tokens=True),
            ),
        )
        for label, call in cases:
            with self.subTest(case=label):
                engine, client = engine_with_payload(self.payload)
                with self.assertRaises(LightNovelAIError):
                    call(engine)
                self.assertEqual(client.calls, [])
                self.assertEqual(engine.usages, [])

    def test_summarize_context_optional_fields_are_omitted(self):
        engine, client = engine_with_payload(self.payload)
        result = engine.summarize_context("Texto del capítulo.")
        self.assertEqual(result.data, self.summary)
        user = user_prompt(client)
        self.assertNotIn("Título del capítulo:", user)
        self.assertNotIn("Resumen del capítulo anterior", user)

    def test_summarize_context_records_usage_when_parse_fails(self):
        engine, client = make_engine("no es json")
        with self.assertRaises(LightNovelAIError):
            engine.summarize_context("Texto.")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(engine.usages), 1)
        self.assertEqual(engine.usages[0].purpose, PURPOSE_CONTEXT)


class UsageAndErrorTests(unittest.TestCase):
    def test_purposes_are_the_agreed_function_names(self):
        self.assertEqual(
            PURPOSES,
            (
                "analysis",
                "classification",
                "translation",
                "name_review",
                "qa",
                "metadata",
                "context",
            ),
        )

    def test_every_method_records_usage_with_function_purpose(self):
        analyze_payload = {
            "characters": [],
            "glossary": [],
            "summary": "Resumen del libro.",
        }
        responses = [
            make_response(json.dumps(analyze_payload, ensure_ascii=False)),
            make_response('{"1": "narration"}'),
            make_response('{"1": "Texto traducido."}'),
            make_response("{}"),
            make_response("{}"),
            make_response('{"title": "Título", "toc": ["Índice"]}'),
            make_response('{"summary": "Resumen del capítulo."}'),
        ]
        client = FakeClient(responses, provider="alibaba")
        engine = LightNovelAI(client, "qwen4-35b-a3b")

        results = [
            engine.analyze("Texto del libro."),
            engine.classify([seg(1, "a")]),
            engine.translate([seg(1, "a")]),
            engine.review_names([seg(1, "a", translation="b")]),
            engine.review_qa([seg(1, "a", translation="b")]),
            engine.translate_metadata("Título", ["Índice"]),
            engine.summarize_context("Capítulo."),
        ]
        expected_purposes = [
            PURPOSE_ANALYSIS,
            PURPOSE_CLASSIFICATION,
            PURPOSE_TRANSLATION,
            PURPOSE_NAME_REVIEW,
            PURPOSE_QA,
            PURPOSE_METADATA,
            PURPOSE_CONTEXT,
        ]
        self.assertEqual([result.usages[0].purpose for result in results], expected_purposes)
        for result, purpose in zip(results, expected_purposes):
            self.assertEqual(len(result.usages), 1)
            record = result.usages[0]
            self.assertIsInstance(record, UsageRecord)
            self.assertEqual(record.provider, "alibaba")
            self.assertEqual(record.model, "qwen4-35b-a3b")
            self.assertEqual(record.purpose, purpose)
            self.assertIs(record.usage, USAGE)

        self.assertEqual(len(engine.usages), 7)
        self.assertEqual(
            [record.purpose for record in engine.usages], expected_purposes
        )
        self.assertEqual(len(client.calls), 7)
        expected_max_tokens = [2048, 2048, 4096, 4096, 4096, 2048, 1024]
        for call, max_tokens in zip(client.calls, expected_max_tokens):
            self.assertEqual(call["model"], "qwen4-35b-a3b")
            self.assertEqual(call["max_tokens"], max_tokens)
            self.assertEqual(call["temperature"], 0.2)
            self.assertIs(call["json_mode"], True)
            self.assertIs(call["thinking"], False)
            self.assertEqual(
                [message["role"] for message in call["messages"]],
                ["system", "user"],
            )

    def test_provider_errors_propagate_without_retry(self):
        error = AIProviderError("Fallo simulado del proveedor", status_code=503, retryable=True)
        calls = (
            ("analyze", lambda engine: engine.analyze("Texto.")),
            ("classify", lambda engine: engine.classify([seg(1, "a")])),
            (
                "translate",
                lambda engine: engine.translate([seg(1, "a")]),
            ),
            (
                "translate_metadata",
                lambda engine: engine.translate_metadata("Título", ["Índice"]),
            ),
            (
                "summarize_context",
                lambda engine: engine.summarize_context("Texto."),
            ),
        )
        for label, call in calls:
            with self.subTest(method=label):
                client = FakeClient([error])
                engine = LightNovelAI(client, MODEL)
                with self.assertRaises(AIProviderError):
                    call(engine)
                # No se reintenta y no se inventa usage.
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(engine.usages, [])

    def test_invalid_client_response_type_is_rejected(self):
        client = FakeClient(["no es una AIResponse"])
        engine = LightNovelAI(client, MODEL)
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(1, "a")])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(engine.usages, [])

    def test_invalid_response_usage_is_rejected(self):
        bad = AIResponse(
            provider=PROVIDER,
            model=MODEL,
            text='{"1": "narration"}',
            usage=None,
            latency_s=0.1,
        )
        client = FakeClient([bad])
        engine = LightNovelAI(client, MODEL)
        with self.assertRaises(LightNovelAIError):
            engine.classify([seg(1, "a")])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(engine.usages, [])

    def test_usage_history_is_a_copy(self):
        engine, client = engine_with_payload({"1": "narration"})
        engine.classify([seg(1, "a")])
        history = engine.usages
        self.assertEqual(len(history), 1)
        history.clear()
        self.assertEqual(len(engine.usages), 1)

    def test_max_tokens_validation_happens_before_calling_provider(self):
        for value in (0, -1, True, "10", None):
            with self.subTest(max_tokens=value):
                engine, client = engine_with_payload({"1": "narration"})
                with self.assertRaises(LightNovelAIError):
                    engine.classify([seg(1, "a")], max_tokens=value)
                self.assertEqual(client.calls, [])
                self.assertEqual(engine.usages, [])

    def test_custom_max_tokens_is_forwarded(self):
        engine, client = engine_with_payload({"1": "narration"})
        engine.classify([seg(1, "a")], max_tokens=77)
        self.assertEqual(client.calls[0]["max_tokens"], 77)

    def test_error_message_does_not_include_provider_headers_or_keys(self):
        # Los mensajes propios solo describen el contrato de datos.
        engine, client = engine_with_payload({"1": "dialog"})
        with self.assertRaises(LightNovelAIError) as ctx:
            engine.classify([seg(1, "a")])
        message = str(ctx.exception)
        self.assertNotIn("Authorization", message)
        self.assertNotIn("x-goog-api-key", message)
        self.assertNotIn("Bearer", message)
        self.assertNotIn("api_key", message.lower())


class MarkerPromptTests(unittest.TestCase):
    def test_translation_prompt_requires_exact_image_markers(self):
        engine, client = engine_with_payload({"1": "Hola [[[IMG:1]]]"})
        engine.translate([seg(1, "Hola [[[IMG:1]]]")])
        prompt = client.calls[-1]["messages"][0]["content"]
        self.assertIn("[[[IMG:1]]]", prompt)
        self.assertIn("marcadores", prompt.lower())
        self.assertIn("exactamente", prompt.lower())

    def test_review_and_qa_prompts_require_exact_image_markers(self):
        for method_name in ("review_names", "review_qa"):
            with self.subTest(method=method_name):
                engine, client = engine_with_payload({"1": "Hola [[[IMG:1]]]"})
                method = getattr(engine, method_name)
                method(
                    [
                        seg(
                            1,
                            "Hola [[[IMG:1]]]",
                            translation="Hola [[[IMG:1]]]",
                        )
                    ]
                )
                prompt = client.calls[-1]["messages"][0]["content"]
                self.assertIn("[[[IMG:1]]]", prompt)
                self.assertIn("marcadores", prompt.lower())
                self.assertIn("exactamente", prompt.lower())


if __name__ == "__main__":
    unittest.main()

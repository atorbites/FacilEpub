"""Pruebas de integración del orquestador de novela ligera (Hito 2).

Se usa un EPUB pequeño y se simulan Google y los motores IA; no hay red ni
claves reales. La suite cubre 100% Google, 100% IA, fallback, presupuesto,
cancelación y ausencia de proveedor.
"""

import base64
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from ebooklib import epub

from src import light_novel_pipeline as pipeline
from src.ai_providers import AIProviderError, AIResponse, Usage
from src.epub_handler import validate_epub_file
from src.light_novel_ai import LightNovelAI, LightNovelAIError
from src.light_novel_core import FunctionSetting, resolve_preset
from src.light_novel_models import (
    AIFunctionResult,
    AnalysisResult,
    UsageRecord,
)
from src.results import STATUS_CANCELLED, STATUS_DONE, STATUS_FAILED, STATUS_PARTIAL


def _make_epub(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("facilepub-ln-pipeline-test")
    book.set_title("第一章")
    book.set_language("ja")
    book.add_author("Autora de Prueba")
    book.add_metadata("DC", "publisher", "Editorial Prueba")

    chapter1 = epub.EpubHtml(title="第一章", file_name="chap_01.xhtml", lang="ja")
    chapter1.content = (
        "<html><head><title>Cap 1</title></head><body>"
        "<h1>第一章</h1>"
        "<p>「こんにちは」</p>"
        "<p>彼は歩いた。</p>"
        "</body></html>"
    )
    chapter2 = epub.EpubHtml(title="第二章", file_name="chap_02.xhtml", lang="ja")
    chapter2.content = (
        "<html><head><title>Cap 2</title></head><body>"
        "<h1>第二章</h1>"
        "<p>彼女は笑った。</p>"
        "</body></html>"
    )
    for item in (chapter1, chapter2):
        book.add_item(item)
    book.toc = (
        epub.Link("chap_01.xhtml", "第一章", "c1"),
        epub.Link("chap_02.xhtml", "第二章", "c2"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter1, chapter2]
    epub.write_epub(str(path), book, {"version": "3.0"})


def _make_epub_with_inline_image(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("facilepub-ln-pipeline-image-test")
    book.set_title("Libro con imagen")
    book.set_language("ja")
    book.add_author("Autora de Prueba")
    image = epub.EpubImage()
    image.id = "gaiji"
    image.file_name = "images/gaiji.png"
    image.media_type = "image/png"
    image.content = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
    )
    book.add_item(image)
    chapter = epub.EpubHtml(title="Capítulo", file_name="chap_01.xhtml", lang="ja")
    chapter.content = (
        "<html><body>"
        "<p>「こんにちは」</p>"
        "<p>Uno.</p><p>Dos.</p><p>Tres.</p>"
        '<p>Texto con <img src="images/gaiji.png" alt="gaiji"/> imagen.</p>'
        "</body></html>"
    )
    book.add_item(chapter)
    book.toc = (epub.Link("chap_01.xhtml", "Capítulo", "c1"),)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book, {"version": "3.0"})


def _make_epub_with_nested_tags(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("facilepub-ln-pipeline-nested-test")
    book.set_title("Anidado")
    book.set_language("ja")
    chapter = epub.EpubHtml(title="Capítulo", file_name="chap_01.xhtml", lang="ja")
    chapter.content = (
        "<html><body>"
        "<h1>Capítulo</h1>"
        "<p>Primero.</p>"
        "<blockquote><p>Cita interior.</p></blockquote>"
        "<ul><li><p>Elemento con párrafo.</p></li></ul>"
        "</body></html>"
    )
    book.add_item(chapter)
    book.toc = (epub.Link("chap_01.xhtml", "Capítulo", "c1"),)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book, {"version": "3.0"})


def _make_epub_with_protected_ancestor(path: Path) -> None:
    """Imagen hermana de un <p> interior: el hijo debe traducirse, la imagen no perderse."""
    book = epub.EpubBook()
    book.set_identifier("facilepub-ln-pipeline-protected-ancestor")
    book.set_title("Protegido")
    book.set_language("ja")
    image = epub.EpubImage()
    image.id = "gaiji"
    image.file_name = "images/gaiji.png"
    image.media_type = "image/png"
    image.content = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
    )
    book.add_item(image)
    chapter = epub.EpubHtml(title="Capítulo", file_name="chap_01.xhtml", lang="ja")
    chapter.content = (
        "<html><body>"
        "<h1>Capítulo</h1>"
        "<p>Primero.</p>"
        '<blockquote><p>Cita con imagen.</p><img src="images/gaiji.png" alt="gaiji"/></blockquote>'
        '<ul><li><p>Elemento con imagen.</p><img src="images/gaiji.png" alt="gaiji"/></li></ul>'
        "</body></html>"
    )
    book.add_item(chapter)
    book.toc = (epub.Link("chap_01.xhtml", "Capítulo", "c1"),)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book, {"version": "3.0"})


def fake_google_factory(calls=None):
    """Devuelve una función compatible con translate_text_to_spanish."""

    def fake_google(texts, *args, **kwargs):
        if calls is not None:
            calls.append(list(texts))
        stats = kwargs.get("stats")
        if stats is not None:
            stats.total = len(texts)
            stats.failed = 0
            stats.cancelled = False
        return [f"Traducción {i + 1}" for i in range(len(texts))]

    return fake_google


def marker_preserving_google_factory(calls=None):
    """Doble de Google que conserva los marcadores de imagen al traducir."""

    def fake_google(texts, *args, **kwargs):
        if calls is not None:
            calls.append(list(texts))
        stats = kwargs.get("stats")
        if stats is not None:
            stats.total = len(texts)
            stats.failed = 0
            stats.cancelled = False
        return [f"Traducción {text}" for text in texts]

    return fake_google


class FakeEngine:
    """Motor IA falso con uso real simbólico (tokens válidos del catálogo)."""

    def __init__(self, model_id: str, *, fail_translate=False, usage=None):
        self.model_id = model_id
        self.fail_translate = fail_translate
        self.usage = usage or Usage(input_tokens=100, output_tokens=50)
        self.calls = []

    def _result(self, data, purpose):
        self.calls.append(purpose)
        return AIFunctionResult(
            data,
            [
                UsageRecord(
                    provider="deepseek",
                    model=self.model_id,
                    purpose=purpose,
                    usage=self.usage,
                )
            ],
        )

    def analyze(self, book_text, *, title="", max_tokens=2048):
        return self._result(
            AnalysisResult(
                characters=[{"source_name": "アリス", "target_name": "Alice"}],
                glossary=[{"source": "魔導書", "target": "grimorio"}],
                summary="Resumen.",
            ),
            "analysis",
        )

    def classify(self, segments, *, analysis=None, max_tokens=2048):
        return self._result({seg.id: "dialogue" for seg in segments}, "classification")

    def translate(self, segments, *, analysis=None, context="", max_tokens=4096):
        if self.fail_translate:
            raise RuntimeError("fallo simulado de traducción IA")
        return self._result(
            {seg.id: "Hola mundo." for seg in segments}, "translation"
        )

    def review_names(self, segments, *, analysis=None, max_tokens=4096):
        return self._result(
            {segments[0].id: "Nombre corregido."} if segments else {},
            "name_review",
        )

    def review_qa(self, segments, *, analysis=None, max_tokens=4096):
        return self._result(
            {segments[0].id: "QA corregido."} if segments else {},
            "qa",
        )

    def translate_metadata(self, title, toc_titles, *, max_tokens=2048):
        return self._result(
            {
                "title": "Título traducido",
                "toc": [f"Índice {i + 1}" for i in range(len(toc_titles))],
            },
            "metadata",
        )

    def summarize_context(
        self, chapter_text, *, title="", previous_summary="", max_tokens=1024
    ):
        return self._result("Resumen del capítulo.", "context")


class InvalidJsonClient:
    """Cliente falso: responde 200 con JSON inválido y consumo real."""

    provider = "deepseek"

    def __init__(self, usage):
        self.usage = usage
        self.calls = 0

    def chat(self, messages, model, **kwargs):
        self.calls += 1
        return AIResponse(
            provider="deepseek",
            model=model,
            text="esto no es json válido",
            usage=self.usage,
            latency_s=0.0,
        )


class RealAnalysisFailEngine(FakeEngine):
    """Usa LightNovelAI real para analyze (falla al parsear) y FakeEngine al resto."""

    def __init__(self, model_id):
        super().__init__(model_id)
        self.real_ai = LightNovelAI(
            InvalidJsonClient(Usage(input_tokens=1_000_000, output_tokens=1_000_000)),
            model_id,
            source_language="Japanese",
        )

    @property
    def usages(self):
        return self.real_ai.usages

    def analyze(self, *args, **kwargs):
        return self.real_ai.analyze(*args, **kwargs)


class CumulativeFailClassifyEngine(FakeEngine):
    """Historial acumulativo: éxito y fallo de clasificación tras consumir tokens."""

    def __init__(self, model_id, **kwargs):
        super().__init__(model_id, **kwargs)
        self._all_usages = []

    @property
    def usages(self):
        return list(self._all_usages)

    def _result(self, data, purpose):
        result = super()._result(data, purpose)
        self._all_usages.extend(result.usages)
        return result

    def classify(self, segments, *, analysis=None, max_tokens=2048):
        self._all_usages.append(
            UsageRecord(
                provider="deepseek",
                model=self.model_id,
                purpose="classification",
                usage=Usage(input_tokens=100, output_tokens=50),
            )
        )
        raise RuntimeError("fallo simulado de clasificación")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="facilepub-ln-pipe-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.input_path = self.tmp_path / "libro.epub"
        _make_epub(self.input_path)
        self.output_path = self.tmp_path / "libro_es.epub"

    def _run(self, config, *, fake_google=None, engine=None, budget=1.0,
             credentials=None, stop_event=None, checkpoint_dir=None,
             engine_factory=None, retry_failed_only=False,
             resume_checkpoint_path=None):
        logger = []
        google_calls = []
        engine_holder = {}
        target_engine = engine or FakeEngine

        def factory(client, model_id, source_language):
            if engine_factory is not None:
                instance = engine_factory(model_id)
            else:
                instance = target_engine(model_id)
            engine_holder["engine"] = instance
            return instance

        google = fake_google or fake_google_factory(google_calls)
        creds = (
            credentials
            if credentials is not None
            else {"deepseek": "sk-prueba-NO-REAL-1234"}
        )
        with mock.patch.object(
            pipeline, "translate_text_to_spanish", side_effect=google
        ):
            outcome = pipeline.run_light_novel_translation(
                str(self.input_path),
                str(self.output_path),
                config,
                provider_credentials=creds,
                max_budget_usd=budget,
                source_language="Japanese",
                logger=logger.append,
                ai_engine_factory=factory,
                stop_event=stop_event,
                checkpoint_dir=checkpoint_dir,
                retry_failed_only=retry_failed_only,
                resume_checkpoint_path=resume_checkpoint_path,
            )
        return outcome, logger, google_calls, engine_holder

    def test_google_100_traduce_todo_sin_ia(self):
        config = resolve_preset("google_100", [])
        outcome, logs, google_calls, engine_holder = self._run(config)
        self.assertEqual(outcome.status, STATUS_DONE)
        self.assertEqual(outcome.failed, 0)
        self.assertTrue(self.output_path.is_file())
        validate_epub_file(str(self.output_path))
        self.assertTrue(google_calls)
        self.assertEqual(engine_holder, {})
        self.assertGreater(len(google_calls), 1)  # cuerpo y metadatos
        self.assertTrue(any("Uso real de IA: 0 llamadas" in line for line in logs))
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(self.output_path))
        self.assertEqual(output_book.title, "Traducción 1")
        self.assertEqual(
            [entry.source_title for entry in output_book.toc_entries],
            ["Traducción 2", "Traducción 3"],
        )
        self.assertEqual(output_book.language, "es")
        self.assertTrue(all(segment.source_text.startswith("Traducción") for segment in output_book.segments))

    def test_ai_balanced_does_not_call_google_and_applies_reviews(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("100% IA no debe llamar a Google")

        outcome, logs, google_calls, engine_holder = self._run(
            config, fake_google=must_not_call_google
        )
        self.assertEqual(outcome.status, STATUS_DONE)
        self.assertTrue(self.output_path.is_file())
        self.assertEqual(google_calls, [])
        self.assertGreater(outcome.report.calls, 0)
        self.assertGreater(outcome.report.total_usd, 0.0)
        self.assertIn("analysis", outcome.report.by_function_usd)
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(self.output_path))
        self.assertEqual(output_book.title, "Título traducido")
        self.assertEqual(output_book.segments[0].source_text, "QA corregido.")
        # El QA final reemplaza la corrección previa de nombres.
        self.assertTrue(any("Uso real de IA" in line for line in logs))

    def test_hybrid_economy_falls_back_to_google_for_voice(self):
        config = resolve_preset(
            "hybrid_economy", ["deepseek"], preferred_provider="deepseek"
        )

        engine_calls = []
        google_calls = []

        class FailingVoiceEngine(FakeEngine):
            def translate(self, segments, **kwargs):
                engine_calls.append("translate")
                really = FakeEngine(self.model_id, fail_translate=True)
                return really.translate(segments, **kwargs)

        outcome, logs, _unused, _ = self._run(
            config,
            fake_google=fake_google_factory(google_calls),
            engine=FailingVoiceEngine,
        )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertTrue(self.output_path.is_file())
        self.assertTrue(any("respaldo" in line.lower() for line in logs))
        self.assertTrue(google_calls)

    def test_image_node_without_marker_is_rejected_and_preserved(self):
        image_input = self.tmp_path / "con_imagen.epub"
        image_output = self.tmp_path / "con_imagen_es.epub"
        _make_epub_with_inline_image(image_input)
        config = resolve_preset("google_100", [])
        with mock.patch.object(
            pipeline, "translate_text_to_spanish", side_effect=fake_google_factory()
        ):
            outcome = pipeline.run_light_novel_translation(
                str(image_input),
                str(image_output),
                config,
                provider_credentials={},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
            )
        self.assertEqual(outcome.status, STATUS_PARTIAL)
        self.assertEqual(outcome.failed, 1)
        self.assertTrue(image_output.is_file())
        self.assertTrue(
            any(
                "marcador" in warning.lower() and "imagen" in warning.lower()
                for warning in outcome.warnings
            ),
            outcome.warnings,
        )
        with zipfile.ZipFile(image_output) as zf:
            self.assertTrue(
                any(name.endswith("images/gaiji.png") for name in zf.namelist())
            )

    def test_google_translation_with_markers_restores_image(self):
        image_input = self.tmp_path / "con_imagen_marcadores.epub"
        image_output = self.tmp_path / "con_imagen_marcadores_es.epub"
        _make_epub_with_inline_image(image_input)
        config = resolve_preset("google_100", [])

        with mock.patch.object(
            pipeline,
            "translate_text_to_spanish",
            side_effect=marker_preserving_google_factory(),
        ):
            outcome = pipeline.run_light_novel_translation(
                str(image_input),
                str(image_output),
                config,
                provider_credentials={},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
            )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(outcome.failed, 0)
        self.assertEqual(outcome.applied, outcome.total)
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(image_output))
        image_segments = [
            segment
            for segment in output_book.segments
            if "[[[IMG:" in segment.source_text
        ]
        self.assertEqual(len(image_segments), 1)
        self.assertIn("Traducción", image_segments[0].source_text)
        with zipfile.ZipFile(image_output) as zf:
            name = next(
                name for name in zf.namelist() if name.endswith("chap_01.xhtml")
            )
            content = zf.read(name).decode("utf-8")
        self.assertIn("<img", content)
        self.assertNotIn("[[[IMG:", content)

    def test_ai_marker_mismatch_is_retried_and_then_restores_image(self):
        image_input = self.tmp_path / "con_imagen_reintento.epub"
        image_output = self.tmp_path / "con_imagen_reintento_es.epub"
        _make_epub_with_inline_image(image_input)
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class MarkerRetryEngine(FakeEngine):
            def __init__(self, model_id):
                super().__init__(model_id)
                self.translate_calls = []

            def translate(self, segments, *, analysis=None, context="", max_tokens=4096):
                self.translate_calls.append([segment.id for segment in segments])
                data = {}
                for segment in segments:
                    if "[[[IMG:" in segment.source_text:
                        if len(self.translate_calls) == 1:
                            data[segment.id] = "Traducción sin marcador."
                        else:
                            data[segment.id] = "Imagen: " + segment.source_text
                    else:
                        data[segment.id] = "Traducción " + segment.source_text
                return self._result(data, "translation")

        holder = {}

        def factory(client, model_id, source_language):
            engine = MarkerRetryEngine(model_id)
            holder["engine"] = engine
            return engine

        with mock.patch.object(
            pipeline, "translate_text_to_spanish", side_effect=fake_google_factory()
        ):
            outcome = pipeline.run_light_novel_translation(
                str(image_input),
                str(image_output),
                config,
                provider_credentials={"deepseek": "sk-prueba-NO-REAL-1234"},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
                ai_engine_factory=factory,
            )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(outcome.failed, 0)
        self.assertEqual(len(holder["engine"].translate_calls), 2)
        self.assertEqual(len(holder["engine"].translate_calls[0]), 5)
        self.assertEqual(len(holder["engine"].translate_calls[1]), 1)
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(image_output))
        marker_segments = [
            segment
            for segment in output_book.segments
            if "[[[IMG:" in segment.source_text
        ]
        self.assertEqual(len(marker_segments), 1)
        self.assertIn("Imagen:", marker_segments[0].source_text)
        with zipfile.ZipFile(image_output) as zf:
            name = next(
                name for name in zf.namelist() if name.endswith("chap_01.xhtml")
            )
            content = zf.read(name).decode("utf-8")
        self.assertIn("<img", content)
        self.assertNotIn("[[[IMG:", content)

    def test_review_and_qa_that_drop_markers_are_ignored(self):
        image_input = self.tmp_path / "con_imagen_revision.epub"
        image_output = self.tmp_path / "con_imagen_revision_es.epub"
        _make_epub_with_inline_image(image_input)
        config = resolve_preset(
            "ai_quality", ["deepseek"], preferred_provider="deepseek"
        )

        class MarkerReviewEngine(FakeEngine):
            def __init__(self, model_id):
                super().__init__(model_id)
                self.translate_calls = 0

            def translate(self, segments, *, analysis=None, context="", max_tokens=4096):
                self.translate_calls += 1
                data = {}
                for segment in segments:
                    if "[[[IMG:" in segment.source_text:
                        data[segment.id] = "Traducción " + segment.source_text
                    else:
                        data[segment.id] = "Traducción " + segment.source_text
                return self._result(data, "translation")

            def _image_segment(self, segments):
                return next(
                    (
                        segment
                        for segment in segments
                        if "[[[IMG:" in segment.source_text
                    ),
                    None,
                )

            def review_names(self, segments, *, analysis=None, max_tokens=4096):
                image = self._image_segment(segments)
                return self._result(
                    {image.id: "Nombre corregido sin marcador."} if image else {},
                    "name_review",
                )

            def review_qa(self, segments, *, analysis=None, max_tokens=4096):
                image = self._image_segment(segments)
                return self._result(
                    {image.id: "QA corregido sin marcador."} if image else {},
                    "qa",
                )

        holder = {}

        def factory(client, model_id, source_language):
            engine = MarkerReviewEngine(model_id)
            holder["engine"] = engine
            return engine

        with mock.patch.object(
            pipeline, "translate_text_to_spanish", side_effect=fake_google_factory()
        ):
            outcome = pipeline.run_light_novel_translation(
                str(image_input),
                str(image_output),
                config,
                provider_credentials={"deepseek": "sk-prueba-NO-REAL-1234"},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
                ai_engine_factory=factory,
            )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(outcome.failed, 0)
        warnings = "\n".join(outcome.warnings)
        self.assertIn("Se ignoró una corrección de revisión de nombres", warnings)
        self.assertIn("Se ignoró una corrección de QA", warnings)
        self.assertIn("marcadores de imagen", warnings)
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(image_output))
        marker_segments = [
            segment
            for segment in output_book.segments
            if "[[[IMG:" in segment.source_text
        ]
        self.assertEqual(len(marker_segments), 1)
        self.assertIn("Traducción ", marker_segments[0].source_text)
        self.assertNotIn("sin marcador", marker_segments[0].source_text)

    def test_ai_no_translate_cannot_skip_translatable_segments(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class NoTranslateEngine(FakeEngine):
            def classify(self, segments, *, analysis=None, max_tokens=2048):
                return self._result(
                    {seg.id: "no_translate" for seg in segments}, "classification"
                )

        outcome, logs, google_calls, _ = self._run(
            config, engine=NoTranslateEngine
        )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        # Los 5 segmentos del EPUB (incluidos los dos encabezados) se traducen;
        # la IA no puede saltarse texto traducible con 'no_translate'.
        self.assertEqual(outcome.total, 5)
        self.assertEqual(outcome.failed, 0)
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(self.output_path))
        self.assertTrue(all(seg.source_text.startswith("QA") or seg.source_text.startswith("Hola") or seg.source_text.startswith("Nombre") for seg in output_book.segments))

    def test_ai_failure_without_fallback_does_not_use_google(self):
        config = resolve_preset(
            "ai_economy", ["deepseek"], preferred_provider="deepseek"
        )

        class FailingTranslateEngine(FakeEngine):
            def translate(self, segments, **kwargs):
                raise RuntimeError("fallo simulado de traducción IA")

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("El fallback es none; no debe llamar a Google")

        outcome, logs, google_calls, _ = self._run(
            config, fake_google=must_not_call_google, engine=FailingTranslateEngine
        )
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertFalse(self.output_path.exists())
        self.assertEqual(google_calls, [])
        self.assertTrue(outcome.error)

    def test_missing_provider_key_fails_before_extracting(self):
        config = resolve_preset(
            "hybrid_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        outcome, logs, google_calls, engine_holder = self._run(
            config, credentials={}, budget=1.0
        )
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertIn("API key", outcome.error)
        self.assertFalse(self.output_path.exists())
        self.assertEqual(google_calls, [])

    def test_initial_estimate_over_budget_blocks_execution(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        outcome, logs, google_calls, engine_holder = self._run(config, budget=0.0)
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertIn("presupuesto", outcome.error)
        self.assertFalse(self.output_path.exists())
        self.assertEqual(google_calls, [])
        self.assertGreater(outcome.report.estimated_usd, 0.0)

    def test_actual_cost_over_budget_aborts(self):
        config = resolve_preset(
            "hybrid_economy", ["deepseek"], preferred_provider="deepseek"
        )

        class ExpensiveEngine(FakeEngine):
            def __init__(self, model_id, **kwargs):
                super().__init__(
                    model_id,
                    usage=Usage(input_tokens=2_000_000, output_tokens=500_000),
                )

        # Estimado pequeño, pero el uso real del primer análisis supera el tope.
        outcome, logs, google_calls, _ = self._run(
            config, engine=ExpensiveEngine, budget=0.05
        )
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertIn("costo real", outcome.error)
        self.assertFalse(self.output_path.exists())
        self.assertGreater(outcome.report.total_usd, 0.05)

    def test_fallback_none_auxiliary_failures_mark_partial_degraded(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("100% IA no debe llamar a Google")

        for function in (
            "analyze",
            "classify",
            "summarize_context",
            "review_names",
            "review_qa",
            "translate_metadata",
        ):
            with self.subTest(function=function):
                if self.output_path.exists():
                    self.output_path.unlink()
                with mock.patch.object(
                    FakeEngine, function, side_effect=RuntimeError("fallo simulado")
                ):
                    outcome, _logs, _unused, _ = self._run(
                        config, fake_google=must_not_call_google
                    )
                self.assertEqual(outcome.status, STATUS_PARTIAL, function)
                self.assertTrue(self.output_path.is_file(), function)
                self.assertIn("degradado", outcome.error or "", function)
                self.assertTrue(outcome.warnings, function)

    def test_classification_fallback_rules_does_not_degrade(self):
        config = resolve_preset(
            "hybrid_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        with mock.patch.object(
            FakeEngine, "classify", side_effect=RuntimeError("fallo simulado")
        ):
            outcome, logs, _unused, _ = self._run(config)
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertTrue(self.output_path.is_file())
        self.assertFalse(outcome.error)
        self.assertTrue(
            any("categorías por reglas" in warning for warning in outcome.warnings)
        )

    def test_translation_failure_without_fallback_keeps_partial_policy(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class FailFirstTranslateEngine(FakeEngine):
            def __init__(self, model_id, **kwargs):
                super().__init__(model_id, **kwargs)
                self.translate_calls = 0

            def translate(self, segments, **kwargs):
                self.translate_calls += 1
                if self.translate_calls == 1:
                    raise RuntimeError("fallo simulado de traducción IA")
                return super().translate(segments, **kwargs)

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("fallback none no debe llamar a Google")

        with mock.patch.object(pipeline, "TRANSLATION_BATCH_CHARS", 8):
            outcome, logs, _unused, _ = self._run(
                config,
                engine=FailFirstTranslateEngine,
                fake_google=must_not_call_google,
            )
        self.assertEqual(outcome.status, STATUS_PARTIAL, outcome.error)
        self.assertGreaterEqual(outcome.failed, 1)
        self.assertTrue(self.output_path.is_file())
        self.assertTrue(
            any("no tiene respaldo" in warning for warning in outcome.warnings)
        )

    def test_usage_accounting_success_and_failure_exact(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("100% IA no debe llamar a Google")

        outcome, _logs, _unused, holders = self._run(
            config,
            engine=CumulativeFailClassifyEngine,
            fake_google=must_not_call_google,
        )
        engine = holders["engine"]
        self.assertEqual(outcome.status, STATUS_PARTIAL, outcome.error)
        self.assertTrue(self.output_path.is_file())
        self.assertEqual(outcome.report.calls, len(engine._all_usages))
        self.assertEqual(outcome.report.input_tokens, len(engine._all_usages) * 100)
        self.assertEqual(outcome.report.output_tokens, len(engine._all_usages) * 50)
        self.assertIn("classification", outcome.report.by_function_usd)

    def test_protected_ancestor_markers_are_translated_and_images_preserved(self):
        protected_input = self.tmp_path / "protegido.epub"
        protected_output = self.tmp_path / "protegido_es.epub"
        _make_epub_with_protected_ancestor(protected_input)
        config = resolve_preset("google_100", [])
        with mock.patch.object(
            pipeline,
            "translate_text_to_spanish",
            side_effect=marker_preserving_google_factory(),
        ):
            outcome = pipeline.run_light_novel_translation(
                str(protected_input),
                str(protected_output),
                config,
                provider_credentials={},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
            )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertTrue(protected_output.is_file())
        # blockquote y li contienen imágenes que se conservan con marcadores.
        self.assertEqual(outcome.failed, 0)
        self.assertEqual(outcome.total, 4)
        with zipfile.ZipFile(protected_output) as zf:
            self.assertTrue(
                any(name.endswith("images/gaiji.png") for name in zf.namelist())
            )
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(protected_output))
        texts = [segment.source_text for segment in output_book.segments]
        # El blockquote y el li se tradujeron conservando sus imágenes.
        self.assertTrue(any("Traducción" in text for text in texts))
        image_segments = [
            text for text in texts if "[[[IMG:" in text
        ]
        self.assertEqual(len(image_segments), 2)

    def test_failed_ai_parse_usage_is_accounted(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("100% IA no debe llamar a Google")

        outcome, _logs, _unused, _ = self._run(
            config,
            engine=RealAnalysisFailEngine,
            budget=10.0,
            fake_google=must_not_call_google,
        )
        self.assertEqual(outcome.status, STATUS_PARTIAL, outcome.error)
        self.assertTrue(self.output_path.is_file())
        self.assertGreaterEqual(outcome.report.input_tokens, 1_000_000)
        self.assertGreaterEqual(outcome.report.by_function_calls.get("analysis", 0), 1)
        self.assertIn("analysis", outcome.report.by_function_usd)
        self.assertTrue(
            any("análisis" in warning.lower() for warning in outcome.warnings)
        )

    def test_failed_ai_parse_usage_can_exceed_budget(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("100% IA no debe llamar a Google")

        outcome, _logs, _unused, _ = self._run(
            config,
            engine=RealAnalysisFailEngine,
            budget=0.05,
            fake_google=must_not_call_google,
        )
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertIn("costo real", outcome.error or "")
        self.assertFalse(self.output_path.exists())
        self.assertGreaterEqual(outcome.report.input_tokens, 1_000_000)

    def test_name_review_findings_are_refreshed_after_ai_correction(self):
        class NameFixingEngine(FakeEngine):
            def analyze(self, book_text, *, title="", max_tokens=2048):
                return self._result(
                    AnalysisResult(
                        glossary=[{"source": "第一章", "target": "Capítulo uno"}]
                    ),
                    "analysis",
                )

            def review_names(self, segments, *, analysis=None, max_tokens=4096):
                return self._result(
                    {segments[0].id: "Capítulo uno"} if segments else {},
                    "name_review",
                )

            def review_qa(self, segments, *, analysis=None, max_tokens=4096):
                return self._result({}, "qa")

        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        outcome, _logs, _unused, _ = self._run(config, engine=NameFixingEngine)
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertFalse(
            [
                finding
                for finding in outcome.findings
                if finding.get("function") == "name_review"
            ]
        )
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(self.output_path))
        self.assertEqual(output_book.segments[0].source_text, "Capítulo uno")

    def test_nested_translatable_tags_are_not_duplicated_or_failed(self):
        nested_input = self.tmp_path / "anidado.epub"
        nested_output = self.tmp_path / "anidado_es.epub"
        _make_epub_with_nested_tags(nested_input)
        from src.light_novel_epub import extract_light_novel

        prepared = extract_light_novel(str(nested_input))
        sources = [segment.source_text for segment in prepared.segments]
        self.assertEqual(len(sources), len(set(sources)))
        self.assertIn("Cita interior.", sources)
        self.assertIn("Elemento con párrafo.", sources)
        config = resolve_preset("google_100", [])
        with mock.patch.object(
            pipeline, "translate_text_to_spanish", side_effect=fake_google_factory()
        ):
            outcome = pipeline.run_light_novel_translation(
                str(nested_input),
                str(nested_output),
                config,
                provider_credentials={},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
            )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(outcome.failed, 0)
        self.assertTrue(nested_output.is_file())

    def test_credentials_are_redacted_in_pipeline_messages(self):
        config = resolve_preset(
            "ai_economy", ["deepseek"], preferred_provider="deepseek"
        )
        secret = "sk-prueba-secreta-9876"

        class SecretFailEngine(FakeEngine):
            def translate(self, segments, **kwargs):
                raise RuntimeError(f"fallo simulado con {secret}")

        def must_not_call_google(*args, **kwargs):
            raise AssertionError("100% IA no debe llamar a Google")

        outcome, logs, _unused, _ = self._run(
            config,
            engine=SecretFailEngine,
            credentials={"deepseek": secret},
            fake_google=must_not_call_google,
        )
        combined = "\n".join([outcome.error or ""] + outcome.warnings + logs)
        self.assertNotIn(secret, combined)
        self.assertIn("***", combined)
        self.assertFalse(self.output_path.exists())

    def test_metadata_ai_fallback_google_translates_title_and_toc(self):
        config = resolve_preset(
            "hybrid_quality", ["deepseek"], preferred_provider="deepseek"
        )
        with mock.patch.object(
            FakeEngine,
            "translate_metadata",
            side_effect=RuntimeError("fallo simulado de metadatos"),
        ):
            outcome, logs, _unused, _ = self._run(config)
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertTrue(self.output_path.is_file())
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(self.output_path))
        self.assertEqual(output_book.title, "Traducción 1")
        self.assertTrue(any("Google como respaldo" in line for line in logs))

    def test_metadata_ai_fallback_keep_preserves_original(self):
        base = resolve_preset(
            "hybrid_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        config = base.with_function(
            "metadata",
            FunctionSetting(method="ai", model_id="deepseek-flash", fallback="keep"),
        )
        with mock.patch.object(
            FakeEngine,
            "translate_metadata",
            side_effect=RuntimeError("fallo simulado de metadatos"),
        ):
            outcome, logs, _unused, _ = self._run(config)
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertTrue(self.output_path.is_file())
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(self.output_path))
        self.assertEqual(output_book.title, "第一章")
        self.assertEqual(output_book.language, "es")

    def test_retry_recovers_transient_json_400_and_accounts_failed_attempt(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class Flaky400Engine(FakeEngine):
            def __init__(self, model_id):
                super().__init__(model_id)
                self._all_usages = []
                self.translate_calls = 0

            @property
            def usages(self):
                return list(self._all_usages)

            def translate(self, segments, *, analysis=None, context="", max_tokens=4096):
                self.translate_calls += 1
                self._all_usages.append(
                    UsageRecord(
                        provider="deepseek",
                        model=self.model_id,
                        purpose="translation",
                        usage=self.usage,
                    )
                )
                if self.translate_calls == 1:
                    raise AIProviderError(
                        "Error de la API de Alibaba Cloud (Qwen) (HTTP 400 Bad Request): "
                        "Model output became abnormal while generating a JSON response "
                        "for response_format. Please retry the request.",
                        status_code=400,
                        retryable=False,
                    )
                return AIFunctionResult(
                    {segment.id: "Hola mundo." for segment in segments}, []
                )

        with mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            outcome, logs, _google, engines = self._run(
                config, engine=Flaky400Engine
            )
        engine = engines["engine"]
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        # Dos lotes (dos capítulos): el primero falla una vez y se reintenta;
        # el segundo completa. El intento fallido también consume tokens.
        self.assertEqual(engine.translate_calls, 3)
        self.assertEqual(outcome.report.by_function_calls.get("voice"), 3)
        self.assertTrue(any("reintentando" in line for line in logs))
        self.assertFalse(
            any("no tiene respaldo" in warning for warning in outcome.warnings)
        )

    def test_retry_recovers_contract_error_missing_id(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class MissingIdOnceEngine(FakeEngine):
            translate_calls = 0

            def translate(self, segments, *, analysis=None, context="", max_tokens=4096):
                type(self).translate_calls += 1
                if type(self).translate_calls == 1:
                    raise LightNovelAIError(
                        "La respuesta de la IA para 'translation' contiene el id 999, "
                        "que no se recibió."
                    )
                return super().translate(
                    segments,
                    analysis=analysis,
                    context=context,
                    max_tokens=max_tokens,
                )

        with mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            outcome, logs, _google, _engines = self._run(
                config, engine=MissingIdOnceEngine
            )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(MissingIdOnceEngine.translate_calls, 3)
        self.assertTrue(any("reintentando" in line for line in logs))

    def test_retry_exhaustion_uses_three_attempts_then_warns(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class Always400Engine(FakeEngine):
            translate_calls = 0

            def translate(self, segments, *, analysis=None, context="", max_tokens=4096):
                type(self).translate_calls += 1
                raise AIProviderError(
                    "HTTP 400 Bad Request: Model output became abnormal while "
                    "generating a JSON response for response_format.",
                    status_code=400,
                    retryable=False,
                )

        with mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            outcome, logs, _google, _engines = self._run(
                config, engine=Always400Engine
            )
        self.assertEqual(Always400Engine.translate_calls, 6)
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertTrue(any("no tiene respaldo" in warning for warning in outcome.warnings))
        self.assertTrue(any("intento 2/3" in line for line in logs))
        self.assertFalse(self.output_path.exists())

    def test_non_retryable_provider_error_is_not_retried(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class Always401Engine(FakeEngine):
            translate_calls = 0

            def translate(self, segments, *, analysis=None, context="", max_tokens=4096):
                type(self).translate_calls += 1
                raise AIProviderError(
                    "HTTP 401 Unauthorized", status_code=401, retryable=False
                )

        with mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            outcome, logs, _google, _engines = self._run(
                config, engine=Always401Engine
            )
        # Dos lotes, un solo intento por lote: el 401 no es transitorio.
        self.assertEqual(Always401Engine.translate_calls, 2)
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertFalse(any("reintentando" in line for line in logs))

    def test_checkpoint_not_reused_when_config_changes(self):
        config_a = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        config_b = resolve_preset(
            "ai_quality", ["deepseek"], preferred_provider="deepseek"
        )
        checkpoint_dir = self.tmp_path / "checkpoints"

        with mock.patch.object(
            pipeline,
            "write_light_novel_epub",
            side_effect=IOError("disco lleno"),
        ):
            first, _logs, _google, _engines = self._run(
                config_a, checkpoint_dir=str(checkpoint_dir)
            )
        self.assertEqual(first.status, STATUS_FAILED)
        old_checkpoints = list(checkpoint_dir.glob("*.json"))
        self.assertEqual(len(old_checkpoints), 1)

        second, second_logs, _google, engines = self._run(
            config_b, checkpoint_dir=str(checkpoint_dir)
        )
        self.assertEqual(second.status, STATUS_DONE, second.error)
        self.assertTrue(self.output_path.is_file())
        self.assertNotIn("Checkpoint recuperado", "\n".join(second_logs))
        self.assertNotEqual(engines, {})
        # El checkpoint de la configuración anterior no se mezcla ni se borra.
        self.assertTrue(old_checkpoints[0].exists())
        self.assertEqual(len(list(checkpoint_dir.glob("*.json"))), 1)

    def test_checkpoint_translation_without_markers_is_discarded_and_retried(self):
        image_input = self.tmp_path / "cp_imagen.epub"
        image_output = self.tmp_path / "cp_imagen_es.epub"
        _make_epub_with_inline_image(image_input)
        config = resolve_preset("google_100", [])
        checkpoint_dir = self.tmp_path / "checkpoints_hito4"

        with mock.patch.object(
            pipeline, "write_light_novel_epub", side_effect=IOError("disco lleno")
        ), mock.patch.object(
            pipeline,
            "translate_text_to_spanish",
            side_effect=marker_preserving_google_factory(),
        ):
            first = pipeline.run_light_novel_translation(
                str(image_input),
                str(image_output),
                config,
                provider_credentials={},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
                checkpoint_dir=str(checkpoint_dir),
            )
        self.assertEqual(first.status, STATUS_FAILED)
        checkpoints = list(checkpoint_dir.glob("*.json"))
        self.assertEqual(len(checkpoints), 1)
        checkpoint = checkpoints[0]
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        image_entries = [
            entry
            for entry in payload["segments"]
            if "[[[IMG:" in (entry.get("translation") or "")
        ]
        self.assertEqual(len(image_entries), 1)
        # Simula un checkpoint del Hito 2: la traducción de gaiji no tiene el
        # marcador de la imagen.
        image_entries[0]["translation"] = "Traducción antigua sin marcador."
        checkpoint.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

        logs = []
        with mock.patch.object(
            pipeline,
            "translate_text_to_spanish",
            side_effect=marker_preserving_google_factory(),
        ):
            second = pipeline.run_light_novel_translation(
                str(image_input),
                str(image_output),
                config,
                provider_credentials={},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=logs.append,
                retry_failed_only=True,
                resume_checkpoint_path=str(checkpoint),
            )
        self.assertEqual(second.status, STATUS_DONE, second.error)
        self.assertEqual(second.failed, 0)
        self.assertTrue(image_output.is_file())
        joined = "\n".join(logs)
        self.assertIn("no conservaban los marcadores de imagen", joined)
        self.assertIn("Reintento de fallidos", joined)
        self.assertEqual(list(checkpoint_dir.glob("*.json")), [])
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(image_output))
        marker_segments = [
            segment
            for segment in output_book.segments
            if "[[[IMG:" in segment.source_text
        ]
        self.assertEqual(len(marker_segments), 1)
        self.assertIn("Traducción", marker_segments[0].source_text)
        self.assertNotIn("sin marcador", marker_segments[0].source_text)

    def test_checkpoint_resumes_after_write_failure_without_new_ai_calls(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        checkpoint_dir = self.tmp_path / "checkpoints"

        with mock.patch.object(
            pipeline,
            "write_light_novel_epub",
            side_effect=IOError("disco lleno"),
        ):
            first, first_logs, _google, _engines = self._run(
                config, checkpoint_dir=str(checkpoint_dir)
            )
        self.assertEqual(first.status, STATUS_FAILED)
        self.assertIn("disco lleno", first.error or "")
        self.assertFalse(self.output_path.exists())
        self.assertTrue(
            any("Checkpoint conservado" in line for line in first_logs)
        )
        checkpoints = list(checkpoint_dir.glob("*.json"))
        self.assertEqual(len(checkpoints), 1)
        raw = checkpoints[0].read_text(encoding="utf-8")
        self.assertNotIn("sk-prueba-NO-REAL-1234", raw)
        self.assertNotIn("api_key", raw)

        second, second_logs, _google, engines = self._run(
            config, checkpoint_dir=str(checkpoint_dir)
        )
        self.assertEqual(second.status, STATUS_DONE, second.error)
        self.assertTrue(self.output_path.is_file())
        self.assertEqual(second.report.calls, 0)
        self.assertEqual(engines, {})
        joined = "\n".join(second_logs)
        self.assertIn("Checkpoint recuperado", joined)
        self.assertIn("Checkpoint: traducción reutilizada", joined)
        self.assertEqual(list(checkpoint_dir.glob("*.json")), [])
        from src.light_novel_epub import extract_light_novel

        output_book = extract_light_novel(str(self.output_path))
        self.assertEqual(output_book.title, "Título traducido")

    def test_checkpoint_resumes_partial_translation_batches(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        checkpoint_dir = self.tmp_path / "checkpoints"
        stop = threading.Event()

        class StopAfterFirstEngine(FakeEngine):
            def __init__(self, model_id, event):
                super().__init__(model_id)
                self.event = event

            def translate(self, segments, **kwargs):
                result = super().translate(segments, **kwargs)
                self.event.set()
                return result

        with mock.patch.object(pipeline, "TRANSLATION_BATCH_SEGMENTS", 1), \
             mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            first, first_logs, _google, _engines = self._run(
                config,
                stop_event=stop,
                checkpoint_dir=str(checkpoint_dir),
                engine_factory=lambda model_id: StopAfterFirstEngine(model_id, stop),
            )
            self.assertEqual(first.status, STATUS_CANCELLED)
            self.assertFalse(self.output_path.exists())
            self.assertEqual(len(list(checkpoint_dir.glob("*.json"))), 1)

            second, second_logs, _google, _engines = self._run(
                config, checkpoint_dir=str(checkpoint_dir)
            )
        self.assertEqual(second.status, STATUS_DONE, second.error)
        self.assertTrue(self.output_path.is_file())
        self.assertEqual(second.report.by_function_calls.get("voice"), 4)
        self.assertTrue(
            any(
                "ya traducidos o marcados se reutilizaron" in line
                for line in second_logs
            )
        )
        self.assertEqual(list(checkpoint_dir.glob("*.json")), [])

    def test_partial_response_is_applied_and_only_missing_ids_are_retried(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class PartialOnceEngine(FakeEngine):
            def __init__(self, model_id):
                super().__init__(model_id)
                self._all_usages = []
                self.partial_calls = []

            @property
            def usages(self):
                return list(self._all_usages)

            def translate_partial(
                self, segments, *, analysis=None, context="", max_tokens=4096
            ):
                self.partial_calls.append([seg.id for seg in segments])
                self._all_usages.append(
                    UsageRecord(
                        provider="deepseek",
                        model=self.model_id,
                        purpose="translation",
                        usage=self.usage,
                    )
                )
                if len(self.partial_calls) == 1:
                    first = segments[0]
                    return AIFunctionResult(
                        {first.id: "Hola."},
                        [],
                        [{"type": "missing_id", "id": segments[-1].id}],
                    )
                return AIFunctionResult(
                    {seg.id: "Hola." for seg in segments}, [], []
                )

        with mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            outcome, logs, _google, engines = self._run(
                config, engine=PartialOnceEngine
            )
        engine = engines["engine"]
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        # Cap. 1 (3 segmentos): 1 aplicado y 2 reintentados; cap. 2 (2) completo.
        self.assertEqual(len(engine.partial_calls), 3)
        self.assertEqual(len(engine.partial_calls[0]), 3)
        self.assertEqual(len(engine.partial_calls[2]), 2)
        self.assertEqual(outcome.report.by_function_calls.get("voice"), 3)
        self.assertTrue(any("lote parcial" in line for line in logs))

    def test_failed_batches_are_split_for_next_attempt(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        class SplitUntilSingleEngine(FakeEngine):
            def __init__(self, model_id):
                super().__init__(model_id)
                self._all_usages = []
                self.batch_sizes = []

            @property
            def usages(self):
                return list(self._all_usages)

            def translate(self, segments, **kwargs):
                self.batch_sizes.append(len(segments))
                self._all_usages.append(
                    UsageRecord(
                        provider="deepseek",
                        model=self.model_id,
                        purpose="translation",
                        usage=self.usage,
                    )
                )
                if len(segments) > 1:
                    raise LightNovelAIError(
                        "La respuesta de la IA para 'translation' no cubre todos "
                        "los ids; faltan: 1."
                    )
                return AIFunctionResult({segments[0].id: "Hola."}, [])

        with mock.patch.object(pipeline, "TRANSLATION_SPLIT_MIN_SEGMENTS", 1), \
             mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            outcome, logs, _google, engines = self._run(
                config, engine=SplitUntilSingleEngine
            )
        engine = engines["engine"]
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        # Primer intento: lotes originales por capítulo (3 y 2). Después ya
        # solo se envían lotes divididos y más pequeños (<= 2).
        self.assertEqual(engine.batch_sizes[:2], [3, 2])
        self.assertTrue(all(size <= 2 for size in engine.batch_sizes[2:]))
        self.assertNotIn(3, engine.batch_sizes[1:])
        self.assertTrue(any("reintentando" in line for line in logs))

    def test_retry_failed_only_retries_only_failed_segments_from_checkpoint(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        checkpoint_dir = self.tmp_path / "checkpoints"

        class FailsChapterTwoEngine(FakeEngine):
            def translate(self, segments, **kwargs):
                if segments and segments[0].chapter_index == 1:
                    raise LightNovelAIError(
                        "La respuesta de la IA para 'translation' contiene el id "
                        "999, que no se recibió."
                    )
                return super().translate(segments, **kwargs)

        class RecordsIdsEngine(FakeEngine):
            def __init__(self, model_id):
                super().__init__(model_id)
                self.sent = []

            def translate(self, segments, **kwargs):
                self.sent.append([seg.id for seg in segments])
                return super().translate(segments, **kwargs)

        with mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            first, first_logs, _google, _engines = self._run(
                config,
                checkpoint_dir=str(checkpoint_dir),
                engine=FailsChapterTwoEngine,
            )
        self.assertEqual(first.status, STATUS_PARTIAL, first.error)
        self.assertEqual(first.failed, 2)
        self.assertTrue(self.output_path.is_file())
        cps = list(checkpoint_dir.glob("*.json"))
        self.assertEqual(len(cps), 1)
        self.assertTrue(any("Checkpoint conservado" in line for line in first_logs))
        self.assertEqual(len(first.failures), 1)
        failure = first.failures[0]
        self.assertEqual(failure["function"], "voice")
        self.assertTrue(failure["retryable"])
        self.assertEqual(failure["attempts"], 3)
        self.assertIn("999", failure["reason"])
        self.assertEqual(failure["error_type"], "unknown_ids")
        self.assertEqual(len(failure["segment_ids"]), 2)

        # Reanudar sin reintento explícito no vuelve a gastar en los fallidos.
        second, second_logs, _google, second_engines = self._run(
            config, checkpoint_dir=str(checkpoint_dir)
        )
        self.assertEqual(second.status, STATUS_PARTIAL, second.error)
        self.assertEqual(second_engines, {})
        self.assertEqual(second.report.calls, 0)
        self.assertEqual(second.failed, 2)
        self.assertTrue(any("Checkpoint recuperado" in line for line in second_logs))
        self.assertTrue(cps[0].exists())

        # Reintento explícito: solo los 2 segmentos fallidos del capítulo 2.
        third, third_logs, _google, third_engines = self._run(
            config,
            checkpoint_dir=str(checkpoint_dir),
            retry_failed_only=True,
            resume_checkpoint_path=str(cps[0]),
            engine=RecordsIdsEngine,
        )
        self.assertEqual(third.status, STATUS_DONE, third.error)
        self.assertTrue(self.output_path.is_file())
        self.assertEqual(third_engines["engine"].sent, [[3, 4]])
        self.assertEqual(third.report.by_function_calls.get("voice"), 1)
        self.assertEqual(third.failures, [])
        self.assertTrue(any("Reintento de fallidos" in line for line in third_logs))
        self.assertEqual(list(checkpoint_dir.glob("*.json")), [])

    def test_retry_failed_with_google_config_reuses_other_phases(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        checkpoint_dir = self.tmp_path / "checkpoints"

        class FailsChapterTwoEngine(FakeEngine):
            def translate(self, segments, **kwargs):
                if segments and segments[0].chapter_index == 1:
                    raise LightNovelAIError(
                        "La respuesta de la IA para 'translation' contiene el id "
                        "999, que no se recibió."
                    )
                return super().translate(segments, **kwargs)

        with mock.patch.object(pipeline, "AI_RETRY_DELAY_SECONDS", 0):
            first, _logs, _google, _engines = self._run(
                config,
                checkpoint_dir=str(checkpoint_dir),
                engine=FailsChapterTwoEngine,
            )
        self.assertEqual(first.status, STATUS_PARTIAL, first.error)
        checkpoint = next(checkpoint_dir.glob("*.json"))

        google_config = config.with_function(
            "voice",
            FunctionSetting(method="google", model_id=None, fallback="none"),
        )
        google_calls = []

        def fake_google(texts, *args, **kwargs):
            google_calls.append(list(texts))
            stats = kwargs.get("stats")
            if stats is not None:
                stats.total = len(texts)
                stats.failed = 0
                stats.cancelled = False
            return [f"Google {i + 1}" for i in range(len(texts))]

        def must_not_create_engine(*args, **kwargs):
            raise AssertionError("El reintento con Google no debe llamar a la IA")

        outcome, logs, _unused, engines = self._run(
            google_config,
            checkpoint_dir=str(checkpoint_dir),
            retry_failed_only=True,
            resume_checkpoint_path=str(checkpoint),
            engine_factory=must_not_create_engine,
            fake_google=fake_google,
        )
        self.assertEqual(outcome.status, STATUS_DONE, outcome.error)
        self.assertEqual(len(google_calls), 1)
        self.assertEqual(len(google_calls[0]), 2)
        self.assertEqual(outcome.report.calls, 0)
        self.assertEqual(outcome.failed, 0)
        self.assertEqual(engines, {})
        self.assertEqual(list(checkpoint_dir.glob("*.json")), [])

    def test_retry_failed_only_without_checkpoint_fails_before_spending(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )

        def must_not_create_engine(*args, **kwargs):
            raise AssertionError("No debe crear motor sin checkpoint")

        outcome, logs, google_calls, engines = self._run(
            config,
            checkpoint_dir=str(self.tmp_path / "vacio"),
            retry_failed_only=True,
            resume_checkpoint_path=str(self.tmp_path / "no-existe.json"),
            engine_factory=must_not_create_engine,
        )
        self.assertEqual(outcome.status, STATUS_FAILED)
        self.assertIn("checkpoint", (outcome.error or "").lower())
        self.assertEqual(outcome.report.calls, 0)
        self.assertEqual(engines, {})
        self.assertFalse(self.output_path.exists())

    def test_cancel_during_translation_preserves_existing_output(self):
        config = resolve_preset("google_100", [])
        self.output_path.write_bytes(b"EPUB-ANTERIOR")
        stop = threading.Event()

        def google_and_cancel(texts, *args, **kwargs):
            stop_event = kwargs.get("stop_event")
            if stop_event is not None:
                stop_event.set()
            return [f"Traducción {i + 1}" for i in range(len(texts))]

        with mock.patch.object(
            pipeline, "translate_text_to_spanish", side_effect=google_and_cancel
        ):
            outcome = pipeline.run_light_novel_translation(
                str(self.input_path),
                str(self.output_path),
                config,
                provider_credentials={},
                max_budget_usd=1.0,
                source_language="Japanese",
                logger=lambda message: None,
                stop_event=stop,
            )
        self.assertEqual(outcome.status, STATUS_CANCELLED)
        self.assertEqual(self.output_path.read_bytes(), b"EPUB-ANTERIOR")

    def test_cancel_before_start_does_not_touch_output(self):
        config = resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        stop = threading.Event()
        stop.set()
        outcome, logs, google_calls, engine_holder = self._run(
            config, stop_event=stop
        )
        self.assertEqual(outcome.status, STATUS_CANCELLED)
        self.assertFalse(self.output_path.exists())
        self.assertEqual(engine_holder, {})


if __name__ == "__main__":
    unittest.main()

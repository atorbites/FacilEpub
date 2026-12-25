"""Pruebas del núcleo del modo novela ligera: presets y estimador."""
import unittest

from src import light_novel_core as core


BOOK = core.BookStats(characters=117_141, segments=3_755)


class PresetTests(unittest.TestCase):
    def test_google_preset_uses_no_ai_and_costs_zero(self):
        config = core.resolve_preset("google_100", configured_providers=[])
        self.assertEqual(config.preset_id, "google_100")
        self.assertFalse(any(s.model_id for s in config.functions.values()))
        for function, setting in config.functions.items():
            self.assertEqual(setting.fallback, "none")
            self.assertNotIn(setting.method, core.AI_METHODS[function])
        estimate = core.estimate_cost(config, BOOK)
        self.assertEqual(estimate.total_usd, 0.0)

    def test_ai_preset_requires_provider(self):
        with self.assertRaises(core.PresetUnavailableError):
            core.resolve_preset("ai_balanced", configured_providers=[])

    def test_ai_presets_never_use_google(self):
        for preset in ("ai_economy", "ai_balanced", "ai_quality"):
            for provider in ("alibaba", "deepseek", "gemini"):
                config = core.resolve_preset(
                    preset, configured_providers=[provider]
                )
                for function, setting in config.functions.items():
                    self.assertNotEqual(setting.method, "google", (preset, function))
                    self.assertNotEqual(setting.fallback, "google", (preset, function))
                    if function in ("analysis", "classification", "voice", "narration",
                                    "name_review", "qa", "metadata", "context"):
                        self.assertIn(setting.model_id, core.MODEL_SPECS, (preset, function))

    def test_provider_resolution_order_and_preference(self):
        # Por defecto Alibaba primero.
        both = core.resolve_preset("ai_balanced", ["deepseek", "alibaba"])
        self.assertEqual(both.setting("voice").model_id, "qwen4-35b-a3b")
        # Preferencia explícita DeepSeek.
        deep = core.resolve_preset(
            "ai_balanced", ["deepseek", "alibaba"], preferred_provider="deepseek"
        )
        self.assertEqual(deep.setting("voice").model_id, "deepseek-flash")
        # Si el proveedor preferido no está configurado, se usa el disponible.
        only_ds = core.resolve_preset(
            "ai_balanced", ["deepseek"], preferred_provider="gemini"
        )
        self.assertEqual(only_ds.setting("voice").model_id, "deepseek-flash")

    def test_quality_model_mapping_per_provider(self):
        expected = {
            "deepseek": {
                "ai_economy": "deepseek-flash",
                "ai_balanced": "deepseek-flash",
                "ai_quality": "deepseek-v4-pro",
            },
            "alibaba": {
                "ai_economy": "qwen3.7-flash-2026-07-15",
                "ai_balanced": "qwen4-35b-a3b",
                "ai_quality": "qwen3.8-flash",
            },
            "gemini": {
                "ai_economy": "gemini-2.5-flash-lite",
                "ai_balanced": "gemini-3.1-flash-lite",
                "ai_quality": "gemini-3.8-flash",
            },
        }
        for provider, by_preset in expected.items():
            for preset, model_id in by_preset.items():
                config = core.resolve_preset(preset, configured_providers=[provider])
                self.assertEqual(config.setting("narration").model_id, model_id)
                self.assertEqual(config.setting("analysis").model_id, model_id)

    def test_hybrid_presets_use_google_for_narration_and_ai_for_voice(self):
        for preset, expected in (
            ("hybrid_economy", {"classification": "rules", "qa": "rules", "context": "off"}),
            (
                "hybrid_balanced",
                {"classification": "rules_ai", "qa": "rules_ai_sample", "context": "ai"},
            ),
            (
                "hybrid_quality",
                {"classification": "ai", "qa": "rules_ai_full", "context": "ai"},
            ),
        ):
            config = core.resolve_preset(
                preset, configured_providers=["deepseek"], preferred_provider="deepseek"
            )
            self.assertEqual(config.setting("voice").method, "ai")
            self.assertEqual(config.setting("voice").fallback, "google")
            self.assertEqual(config.setting("narration").method, "google")
            self.assertEqual(config.setting("analysis").method, "ai")
            for function, method in expected.items():
                self.assertEqual(config.setting(function).method, method, (preset, function))
        # La calidad alta también mueve metadatos a IA con respaldo Google.
        quality = core.resolve_preset(
            "hybrid_quality", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        self.assertEqual(quality.setting("metadata").method, "ai")
        self.assertEqual(quality.setting("metadata").fallback, "google")
        self.assertEqual(quality.setting("name_review").model_id, "deepseek-v4-pro")

    def test_hybrid_missing_provider_raises(self):
        with self.assertRaises(core.PresetUnavailableError):
            core.resolve_preset("hybrid_balanced", configured_providers=[])

    def test_available_presets_depend_on_providers(self):
        ids_without = [spec.id for spec in core.available_presets([])]
        self.assertEqual(ids_without, ["google_100"])
        ids_with = [spec.id for spec in core.available_presets(["deepseek"])]
        self.assertEqual(ids_with, list(core.PRESET_ORDER))
        # No debe depender de mayúsculas/espacios del identificador.
        ids_normalized = [spec.id for spec in core.available_presets([" DeepSeek "])]
        self.assertEqual(ids_normalized, list(core.PRESET_ORDER))


class CustomizationTests(unittest.TestCase):
    def setUp(self):
        self.base = core.resolve_preset(
            "hybrid_balanced", configured_providers=["deepseek"], preferred_provider="deepseek"
        )

    def test_custom_override_marks_config_as_custom(self):
        new = self.base.with_function(
            "voice", core.FunctionSetting(method="google")
        )
        self.assertEqual(new.preset_id, "custom")
        self.assertEqual(new.coverage, "custom")
        self.assertEqual(new.setting("voice").method, "google")
        self.assertEqual(self.base.setting("voice").method, "ai")
        new.validate()

    def test_fallback_is_configurable_but_validated(self):
        # Permitido: IA con respaldo Google en voz.
        new = self.base.with_function(
            "voice",
            core.FunctionSetting(
                method="ai", model_id="deepseek-flash", fallback="google"
            ),
        )
        self.assertEqual(new.setting("voice").fallback, "google")
        # No permitido: respaldo Google en análisis (no está en su lista).
        with self.assertRaises(ValueError):
            self.base.with_function(
                "analysis",
                core.FunctionSetting(
                    method="ai", model_id="deepseek-flash", fallback="google"
                ),
            )
        # No permitido: respaldo en método determinista.
        with self.assertRaises(ValueError):
            self.base.with_function(
                "classification",
                core.FunctionSetting(method="rules", fallback="rules"),
            )
        # No permitido: IA sin modelo.
        with self.assertRaises(ValueError):
            self.base.with_function(
                "voice", core.FunctionSetting(method="ai", fallback="google")
            )

    def test_invalid_model_and_method_are_rejected(self):
        with self.assertRaises(ValueError):
            self.base.with_function(
                "voice", core.FunctionSetting(method="ai", model_id="no-existe")
            )
        with self.assertRaises(ValueError):
            self.base.with_function(
                "voice", core.FunctionSetting(method="manual")
            )

    def test_same_as_narration_effective_method(self):
        new = self.base.with_function(
            "metadata", core.FunctionSetting(method="same_as_narration")
        )
        self.assertEqual(new.setting("metadata").method, "google")
        new.validate()
        # Si narración es IA, metadata hereda el modelo de narración.
        new2 = new.with_function(
            "narration",
            core.FunctionSetting(
                method="ai", model_id="deepseek-flash", fallback="none"
            ),
        )
        self.assertEqual(new2.setting("metadata").method, "ai")
        self.assertEqual(new2.setting("metadata").model_id, "deepseek-flash")
        # No se admite fallback propio con same_as_narration.
        with self.assertRaises(ValueError):
            new2.with_function(
                "metadata",
                core.FunctionSetting(method="same_as_narration", fallback="google"),
            )
        # Con IA y fallback Google en narración, metadata hereda ese fallback.
        new3 = new2.with_function(
            "narration",
            core.FunctionSetting(
                method="ai", model_id="deepseek-flash", fallback="google"
            ),
        )
        self.assertEqual(new3.setting("metadata").fallback, "google")

    def test_coverage_invariants(self):
        ai_base = core.resolve_preset(
            "ai_balanced", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        google_base = core.resolve_preset("google_100", configured_providers=[])
        hybrid_base = core.resolve_preset(
            "hybrid_balanced", configured_providers=["deepseek"], preferred_provider="deepseek"
        )

        def build(base, coverage, quality, mutate):
            functions = dict(base.functions)
            mutate(functions)
            return core.LightNovelConfig(
                preset_id="custom", coverage=coverage, quality=quality, functions=functions
            )

        # 100% IA con voz en Google: inválido.
        with self.assertRaises(ValueError):
            build(ai_base, "ai", "balanced", lambda f: f.__setitem__("voice", core.FunctionSetting(method="google"))).validate()
        # 100% Google con voz en IA: inválido.
        with self.assertRaises(ValueError):
            build(google_base, "google", None, lambda f: f.__setitem__(
                "voice", core.FunctionSetting(method="ai", model_id="deepseek-flash")
            )).validate()
        # 100% IA con fallback Google: inválido (debe ser estricto).
        with self.assertRaises(ValueError):
            build(ai_base, "ai", "balanced", lambda f: f.__setitem__(
                "voice", core.FunctionSetting(method="ai", model_id="deepseek-flash", fallback="google")
            )).validate()
        # Híbrido que cambia la narración a IA: inválido si se etiqueta híbrido.
        with self.assertRaises(ValueError):
            build(hybrid_base, "hybrid", "balanced", lambda f: f.__setitem__(
                "narration", core.FunctionSetting(method="ai", model_id="deepseek-flash")
            )).validate()
        # La misma mezcla con cobertura custom sí es válida.
        custom = build(hybrid_base, "custom", "balanced", lambda f: f.__setitem__(
            "narration", core.FunctionSetting(method="ai", model_id="deepseek-flash")
        ))
        custom.validate()
        # Google con una función IA también se rechaza.
        with self.assertRaises(ValueError):
            build(google_base, "google", None, lambda f: f.__setitem__(
                "metadata", core.FunctionSetting(method="ai", model_id="deepseek-flash")
            )).validate()
        # IA con métodos no IA (p. ej. reglas) se rechaza.
        with self.assertRaises(ValueError):
            build(ai_base, "ai", "balanced", lambda f: f.__setitem__(
                "classification", core.FunctionSetting(method="rules")
            )).validate()

    def test_config_roundtrip(self):
        data = self.base.to_dict()
        restored = core.LightNovelConfig.from_dict(data)
        self.assertEqual(restored, self.base)
        self.assertEqual(restored.to_dict(), data)


class EstimatorTests(unittest.TestCase):
    def test_ai_estimate_is_positive_and_breakdown_sums(self):
        config = core.resolve_preset(
            "ai_balanced", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        estimate = core.estimate_cost(config, BOOK)
        self.assertGreater(estimate.total_usd, 0.0)
        self.assertEqual(
            round(estimate.total_usd, 9),
            round(sum(item.cost_usd for item in estimate.functions), 9),
        )
        self.assertEqual(
            estimate.total_input_tokens,
            sum(item.input_tokens for item in estimate.functions),
        )
        self.assertEqual(
            estimate.total_output_tokens,
            sum(item.output_tokens for item in estimate.functions),
        )
        # La novela de prueba debería quedar en un orden de magnitud de centavos
        # a dólares bajos con DeepSeek Flash; el test evita valores absurdos.
        self.assertLess(estimate.total_usd, 2.0)
        for function in ("voice", "narration", "analysis", "classification",
                         "name_review", "qa", "metadata", "context"):
            item = estimate.by_function[function]
            self.assertGreater(item.input_tokens, 0, function)
            self.assertGreater(item.output_tokens, 0, function)

    def test_google_and_rules_are_free(self):
        config = core.resolve_preset("google_100", configured_providers=[])
        estimate = core.estimate_cost(config, BOOK)
        self.assertEqual(estimate.total_usd, 0.0)
        for item in estimate.functions:
            self.assertEqual(item.cost_usd, 0.0)
            self.assertEqual(item.input_tokens, 0)
            self.assertEqual(item.output_tokens, 0)
        hybrid = core.resolve_preset(
            "hybrid_economy", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        estimate2 = core.estimate_cost(hybrid, BOOK)
        for function in ("classification", "name_review", "qa", "narration", "metadata", "context"):
            self.assertEqual(estimate2.by_function[function].cost_usd, 0.0, function)

    def test_quality_tier_increases_estimated_deepseek_cost(self):
        cheap = core.resolve_preset(
            "ai_economy", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        quality = core.resolve_preset(
            "ai_quality", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        cheap_cost = core.estimate_cost(cheap, BOOK).total_usd
        quality_cost = core.estimate_cost(quality, BOOK).total_usd
        self.assertGreater(cheap_cost, 0.0)
        self.assertGreater(quality_cost, cheap_cost)
        # El preset de calidad usa QA completo y un modelo más caro.
        self.assertGreater(
            core.estimate_cost(quality, BOOK).by_function["qa"].cost_usd,
            core.estimate_cost(cheap, BOOK).by_function["qa"].cost_usd,
        )

    def test_voice_and_narration_follow_configured_characters(self):
        stats = core.BookStats(
            characters=100_000,
            segments=3_000,
            voice_characters=40_000,
            voice_segments=1_200,
        )
        hybrid = core.resolve_preset(
            "hybrid_balanced", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        estimate = core.estimate_cost(hybrid, stats)
        voice = estimate.by_function["voice"]
        narration = estimate.by_function["narration"]
        self.assertGreater(voice.cost_usd, 0.0)
        self.assertEqual(narration.cost_usd, 0.0)
        # Menos caracteres de voz que en el reparto 50/50 debe bajar el costo.
        default_est = core.estimate_cost(hybrid, core.BookStats(characters=100_000, segments=3_000))
        self.assertLess(voice.cost_usd, default_est.by_function["voice"].cost_usd)

    def test_book_stats_defaults_and_validation(self):
        stats = core.BookStats(characters=1_000)
        resolved = core._resolve_book_stats(stats)
        self.assertGreater(resolved.segments, 0)
        self.assertEqual(resolved.voice_characters, 500)
        self.assertEqual(resolved.narration_characters, 500)
        with self.assertRaises(ValueError):
            core._resolve_book_stats(
                core.BookStats(characters=100, voice_characters=101)
            )
        with self.assertRaises(ValueError):
            core._resolve_book_stats(
                core.BookStats(characters=100, segments=10, voice_segments=11)
            )

    def test_empty_book_has_zero_cost(self):
        config = core.resolve_preset(
            "ai_balanced", configured_providers=["deepseek"], preferred_provider="deepseek"
        )
        estimate = core.estimate_cost(config, core.BookStats(characters=0))
        self.assertEqual(estimate.total_input_tokens, 0)
        self.assertEqual(estimate.total_output_tokens, 0)
        self.assertEqual(estimate.total_usd, 0.0)
        # Aunque se informen segmentos, sin caracteres no hay nada que traducir.
        estimate2 = core.estimate_cost(
            config, core.BookStats(characters=0, segments=10)
        )
        self.assertEqual(estimate2.total_input_tokens, 0)
        self.assertEqual(estimate2.total_output_tokens, 0)
        self.assertEqual(estimate2.total_usd, 0.0)

    def test_estimate_preset_cost_helper(self):
        estimate = core.estimate_preset_cost(
            "ai_economy",
            BOOK,
            configured_providers=["deepseek"],
            preferred_provider="deepseek",
        )
        self.assertGreater(estimate.total_usd, 0.0)
        self.assertEqual(len(estimate.functions), len(core.FUNCTIONS))
        self.assertEqual(estimate.to_dict()["total_usd"], round(estimate.total_usd, 6))


if __name__ == "__main__":
    unittest.main()

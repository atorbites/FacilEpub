"""Pruebas del catálogo de proveedores, modelos y precios (sin red)."""

import unittest
from dataclasses import FrozenInstanceError
from datetime import date, datetime, timedelta, timezone

from src.ai_catalog import (
    DEEPSEEK_OFF_PEAK_MULTIPLIER,
    DEEPSEEK_PEAK_HOURS_UTC,
    GEMINI_38_FLASH_PROMO_END,
    GEMINI_38_FLASH_PROMO_PRICES,
    GEMINI_38_FLASH_PROMO_START,
    MODEL_SPECS,
    PROVIDER_SPECS,
    CatalogLookupError,
    EffectivePrice,
    ModelSpec,
    ProviderSpec,
    calculate_cost_usd,
    get_effective_price,
    get_model,
    get_provider,
    is_deepseek_peak,
    models_for_provider,
)

UTC = timezone.utc


def utc_dt(year, month, day, hour=0, minute=0, second=0):
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


class ProviderCatalogTests(unittest.TestCase):
    def test_provider_specs_keys(self):
        self.assertEqual(set(PROVIDER_SPECS), {"deepseek", "gemini", "alibaba"})
        for provider_id, spec in PROVIDER_SPECS.items():
            with self.subTest(provider=provider_id):
                self.assertIsInstance(spec, ProviderSpec)
                self.assertEqual(spec.id, provider_id)
                self.assertTrue(spec.label.strip())
                self.assertIn("API key", spec.key_label)
                self.assertTrue(spec.docs_url.startswith("https://"))

    def test_deepseek_provider_spec(self):
        spec = PROVIDER_SPECS["deepseek"]
        self.assertEqual(spec.label, "DeepSeek")
        self.assertEqual(spec.default_base_url, "https://api.deepseek.com")
        self.assertFalse(spec.requires_base_url)
        self.assertIn("DeepSeek", spec.key_label)

    def test_gemini_provider_spec(self):
        spec = PROVIDER_SPECS["gemini"]
        self.assertEqual(spec.label, "Gemini")
        self.assertEqual(
            spec.default_base_url,
            "https://generativelanguage.googleapis.com/v1beta",
        )
        self.assertFalse(spec.requires_base_url)
        self.assertIn("Gemini", spec.key_label)

    def test_alibaba_provider_spec(self):
        spec = PROVIDER_SPECS["alibaba"]
        self.assertEqual(spec.label, "Alibaba Cloud (Qwen)")
        self.assertEqual(spec.default_base_url, "")
        self.assertTrue(spec.requires_base_url)
        self.assertIn("Alibaba", spec.key_label)

    def test_get_provider_returns_catalog_object(self):
        self.assertIs(get_provider("deepseek"), PROVIDER_SPECS["deepseek"])
        self.assertIs(get_provider("gemini"), PROVIDER_SPECS["gemini"])
        self.assertIs(get_provider("alibaba"), PROVIDER_SPECS["alibaba"])

    def test_get_provider_normalizes_case_and_whitespace(self):
        self.assertIs(get_provider(" DeepSeek "), PROVIDER_SPECS["deepseek"])
        self.assertIs(get_provider("GEMINI"), PROVIDER_SPECS["gemini"])
        self.assertIs(get_provider("Alibaba"), PROVIDER_SPECS["alibaba"])

    def test_get_provider_unknown_raises(self):
        with self.assertRaises(ValueError) as ctx:
            get_provider("openai")
        message = str(ctx.exception)
        self.assertIn("openai", message)
        self.assertIn("deepseek", message)
        self.assertIn("gemini", message)
        self.assertIn("alibaba", message)

    def test_unknown_lookup_is_both_value_error_and_key_error(self):
        for lookup in (
            lambda: get_provider("openai"),
            lambda: get_model("gpt-4o"),
            lambda: models_for_provider("openai"),
        ):
            with self.subTest(lookup=lookup):
                with self.assertRaises(CatalogLookupError) as ctx:
                    lookup()
                self.assertIsInstance(ctx.exception, ValueError)
                self.assertIsInstance(ctx.exception, KeyError)
                self.assertTrue(str(ctx.exception))

    def test_get_provider_non_string_raises(self):
        for value in (None, 123, ["deepseek"]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    get_provider(value)

    def test_provider_spec_is_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            PROVIDER_SPECS["deepseek"].label = "Otro"  # type: ignore[misc]


class ModelCatalogTests(unittest.TestCase):
    EXPECTED_IDS = [
        "deepseek-flash",
        "deepseek-v4-pro",
        "gemini-2.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "qwen4-35b-a3b",
        "qwen3.8-flash",
        "qwen3.7-flash-2026-07-15",
    ]

    def test_model_specs_exact_ids(self):
        self.assertEqual(list(MODEL_SPECS), self.EXPECTED_IDS)
        for model_id, spec in MODEL_SPECS.items():
            with self.subTest(model=model_id):
                self.assertIsInstance(spec, ModelSpec)
                self.assertEqual(spec.id, model_id)
                self.assertIn(spec.provider, PROVIDER_SPECS)
                self.assertTrue(spec.label.strip())
                self.assertTrue(spec.description.strip())
                self.assertIn(spec.tier, {"economy", "balanced", "quality"})

    def test_model_prices(self):
        # (provider, tier, input, output, cache) en USD/1M tokens.
        expected = {
            "deepseek-flash": ("deepseek", "economy", 0.30, 1.20, 0.006),
            "deepseek-v4-pro": ("deepseek", "quality", 1.32, 3.96, 0.044),
            "gemini-2.5-flash-lite": ("gemini", "economy", 0.10, 0.40, 0.01),
            "gemini-3.1-flash-lite": ("gemini", "balanced", 0.25, 1.50, 0.025),
            "gemini-3.5-flash-lite": ("gemini", "balanced", 0.30, 2.50, 0.03),
            "gemini-3.8-flash": ("gemini", "quality", 1.50, 7.50, 0.15),
            "qwen4-35b-a3b": ("alibaba", "balanced", 0.06, 0.36, None),
            "qwen3.8-flash": ("alibaba", "balanced", 0.15, 0.47, 0.016),
            "qwen3.7-flash-2026-07-15": ("alibaba", "economy", 0.03, 0.13, 0.006),
        }
        self.assertEqual(set(expected), set(MODEL_SPECS))
        for model_id, (provider, tier, input_price, output_price, cache_price) in expected.items():
            with self.subTest(model=model_id):
                spec = MODEL_SPECS[model_id]
                self.assertEqual(spec.provider, provider)
                self.assertEqual(spec.tier, tier)
                self.assertAlmostEqual(spec.input_price, input_price)
                self.assertAlmostEqual(spec.output_price, output_price)
                if cache_price is None:
                    self.assertIsNone(spec.cache_read_price)
                else:
                    self.assertAlmostEqual(spec.cache_read_price, cache_price)

    def test_gemini_38_model_spec_stores_standard_price_and_promo_is_separate(self):
        spec = MODEL_SPECS["gemini-3.8-flash"]
        self.assertAlmostEqual(spec.input_price, 1.50)
        self.assertAlmostEqual(spec.output_price, 7.50)
        self.assertAlmostEqual(spec.cache_read_price, 0.15)
        self.assertEqual(GEMINI_38_FLASH_PROMO_START, date(2026, 12, 1))
        self.assertEqual(GEMINI_38_FLASH_PROMO_END, date(2026, 12, 31))
        self.assertEqual(GEMINI_38_FLASH_PROMO_PRICES, (0.75, 3.75, 0.075))
        self.assertIn("2027-01-01", spec.description)
        self.assertIn("2026", spec.description)
        promo = get_effective_price(
            "gemini-3.8-flash", when=utc_dt(2026, 12, 25)
        )
        self.assertEqual(promo.period, "promo")
        self.assertAlmostEqual(promo.input_price, 0.75)
        self.assertAlmostEqual(promo.output_price, 3.75)
        self.assertAlmostEqual(promo.cache_read_price, 0.075)

    def test_qwen37_description_documents_snapshot_and_tier(self):
        description = MODEL_SPECS["qwen3.7-flash-2026-07-15"].description.lower()
        self.assertIn("snapshot", description)
        self.assertIn("32k", description)
        self.assertIn("singapore", description)

    def test_get_model_returns_catalog_object(self):
        for model_id in self.EXPECTED_IDS:
            with self.subTest(model=model_id):
                self.assertIs(get_model(model_id), MODEL_SPECS[model_id])

    def test_get_model_normalizes_case_and_whitespace(self):
        self.assertIs(
            get_model(" DeepSeek-Flash "), MODEL_SPECS["deepseek-flash"]
        )
        self.assertIs(get_model("QWEN3.7-FLASH-2026-07-15"), MODEL_SPECS["qwen3.7-flash-2026-07-15"])

    def test_get_model_unknown_raises(self):
        with self.assertRaises(ValueError) as ctx:
            get_model("gpt-4o")
        message = str(ctx.exception)
        self.assertIn("gpt-4o", message)
        self.assertIn("deepseek-flash", message)

    def test_get_model_non_string_raises(self):
        for value in (None, 42, ["deepseek-flash"]):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    get_model(value)

    def test_models_for_provider(self):
        expected = {
            "deepseek": ["deepseek-flash", "deepseek-v4-pro"],
            "gemini": [
                "gemini-2.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.8-flash",
            ],
            "alibaba": [
                "qwen4-35b-a3b",
                "qwen3.8-flash",
                "qwen3.7-flash-2026-07-15",
            ],
        }
        for provider, expected_ids in expected.items():
            with self.subTest(provider=provider):
                models = models_for_provider(provider)
                self.assertEqual([spec.id for spec in models], expected_ids)
                self.assertTrue(all(spec.provider == provider for spec in models))

    def test_models_for_provider_returns_fresh_list(self):
        models = models_for_provider("deepseek")
        models.append(MODEL_SPECS["gemini-3.8-flash"])
        self.assertEqual(
            [spec.id for spec in models_for_provider("deepseek")],
            ["deepseek-flash", "deepseek-v4-pro"],
        )

    def test_models_for_provider_unknown_raises(self):
        with self.assertRaises(ValueError):
            models_for_provider("local")

    def test_model_spec_is_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            MODEL_SPECS["deepseek-flash"].input_price = 0.0  # type: ignore[misc]


class DeepSeekPeakTests(unittest.TestCase):
    def test_peak_constant_and_multiplier(self):
        self.assertEqual(DEEPSEEK_PEAK_HOURS_UTC, ((1, 4), (6, 10)))
        self.assertEqual(DEEPSEEK_OFF_PEAK_MULTIPLIER, 0.5)

    def test_weekday_hours(self):
        # 2026-12-21 es lunes.
        for hour in range(24):
            expected = (1 <= hour < 4) or (6 <= hour < 10)
            with self.subTest(hour=hour):
                self.assertIs(is_deepseek_peak(utc_dt(2026, 12, 21, hour)), expected)

    def test_minute_boundaries(self):
        cases = [
            (utc_dt(2026, 12, 21, 0, 59, 59), False),
            (utc_dt(2026, 12, 21, 1, 0, 0), True),
            (utc_dt(2026, 12, 21, 3, 59, 59), True),
            (utc_dt(2026, 12, 21, 4, 0, 0), False),
            (utc_dt(2026, 12, 21, 5, 59, 59), False),
            (utc_dt(2026, 12, 21, 6, 0, 0), True),
            (utc_dt(2026, 12, 21, 9, 59, 59), True),
            (utc_dt(2026, 12, 21, 10, 0, 0), False),
        ]
        for moment, expected in cases:
            with self.subTest(moment=moment):
                self.assertIs(is_deepseek_peak(moment), expected)

    def test_weekends_are_always_off_peak(self):
        # 2026-12-26 sábado, 2026-12-27 domingo.
        for day in (26, 27):
            for hour in (1, 2, 7, 9):
                with self.subTest(day=day, hour=hour):
                    self.assertFalse(
                        is_deepseek_peak(utc_dt(2026, 12, day, hour))
                    )
        # Viernes y lunes en horario peak sí son peak.
        self.assertTrue(is_deepseek_peak(utc_dt(2026, 12, 25, 2)))
        self.assertTrue(is_deepseek_peak(utc_dt(2026, 12, 21, 2)))

    def test_naive_datetime_is_treated_as_utc(self):
        self.assertTrue(is_deepseek_peak(datetime(2026, 12, 21, 2, 0)))
        self.assertFalse(is_deepseek_peak(datetime(2026, 12, 21, 5, 0)))
        self.assertFalse(is_deepseek_peak(datetime(2026, 12, 26, 2, 0)))

    def test_aware_datetime_is_converted_to_utc(self):
        # 03:00+02:00 del miércoles = 01:00 UTC del miércoles (peak).
        self.assertTrue(
            is_deepseek_peak(
                datetime(2026, 12, 23, 3, 0, tzinfo=timezone(timedelta(hours=2)))
            )
        )
        # 02:00+02:00 del miércoles = 00:00 UTC (off-peak).
        self.assertFalse(
            is_deepseek_peak(
                datetime(2026, 12, 23, 2, 0, tzinfo=timezone(timedelta(hours=2)))
            )
        )
        # 23:00-03:00 del miércoles = 02:00 UTC del jueves (peak).
        self.assertTrue(
            is_deepseek_peak(
                datetime(2026, 12, 23, 23, 0, tzinfo=timezone(timedelta(hours=-3)))
            )
        )
        # 21:00-03:00 del miércoles = 00:00 UTC del jueves (off-peak).
        self.assertFalse(
            is_deepseek_peak(
                datetime(2026, 12, 23, 21, 0, tzinfo=timezone(timedelta(hours=-3)))
            )
        )
        # 03:00-03:00 del jueves = 06:00 UTC del jueves (peak).
        self.assertTrue(
            is_deepseek_peak(
                datetime(2026, 12, 24, 3, 0, tzinfo=timezone(timedelta(hours=-3)))
            )
        )

    def test_none_uses_current_time(self):
        self.assertIsInstance(is_deepseek_peak(), bool)

    def test_invalid_when_raises_type_error(self):
        for value in ("2026-12-21T02:00:00Z", date(2026, 12, 21), 1_700_000_000):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    is_deepseek_peak(value)


class DeepSeekPricingTests(unittest.TestCase):
    MONDAY_PEAK = utc_dt(2026, 12, 21, 2)
    MONDAY_OFF_PEAK = utc_dt(2026, 12, 21, 5)

    def test_peak_cost(self):
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash", 1_000_000, 1_000_000, when=self.MONDAY_PEAK
            ),
            1.50,
        )

    def test_off_peak_cost(self):
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash", 1_000_000, 1_000_000, when=self.MONDAY_OFF_PEAK
            ),
            0.75,
        )

    def test_peak_and_off_peak_hour_boundaries(self):
        for hour, expected in ((3, 1.50), (4, 0.75), (6, 1.50), (10, 0.75)):
            with self.subTest(hour=hour):
                self.assertAlmostEqual(
                    calculate_cost_usd(
                        "deepseek-flash",
                        1_000_000,
                        1_000_000,
                        when=utc_dt(2026, 12, 21, hour),
                    ),
                    expected,
                )

    def test_cache_hit_and_miss_peak(self):
        cost = calculate_cost_usd(
            "deepseek-flash",
            1_000_000,
            500_000,
            cached_input_tokens=600_000,
            when=self.MONDAY_PEAK,
        )
        # 0.4M miss * 0.30 + 0.6M hit * 0.006 + 0.5M out * 1.20
        self.assertAlmostEqual(cost, 0.7236)

    def test_cache_hit_and_miss_off_peak(self):
        cost = calculate_cost_usd(
            "deepseek-flash",
            1_000_000,
            500_000,
            cached_input_tokens=600_000,
            when=self.MONDAY_OFF_PEAK,
        )
        # 0.4M miss * 0.15 + 0.6M hit * 0.003 + 0.5M out * 0.60
        self.assertAlmostEqual(cost, 0.3618)

    def test_all_cached_input(self):
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash",
                1_000_000,
                0,
                cached_input_tokens=1_000_000,
                when=self.MONDAY_PEAK,
            ),
            0.006,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash",
                1_000_000,
                0,
                cached_input_tokens=1_000_000,
                when=self.MONDAY_OFF_PEAK,
            ),
            0.003,
        )

    def test_deepseek_v4_pro_prices(self):
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-v4-pro", 1_000_000, 1_000_000, when=self.MONDAY_PEAK
            ),
            5.28,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-v4-pro", 1_000_000, 1_000_000, when=self.MONDAY_OFF_PEAK
            ),
            2.64,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-v4-pro",
                1_000_000,
                0,
                cached_input_tokens=1_000_000,
                when=self.MONDAY_PEAK,
            ),
            0.044,
        )

    def test_aware_and_naive_when_affect_cost(self):
        # 03:00+02:00 = 01:00 UTC del miércoles (peak).
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash",
                1_000_000,
                1_000_000,
                when=datetime(
                    2026, 12, 23, 3, 0, tzinfo=timezone(timedelta(hours=2))
                ),
            ),
            1.50,
        )
        # 02:00+02:00 = 00:00 UTC del miércoles (off-peak).
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash",
                1_000_000,
                1_000_000,
                when=datetime(
                    2026, 12, 23, 2, 0, tzinfo=timezone(timedelta(hours=2))
                ),
            ),
            0.75,
        )
        # Naive = UTC.
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash", 1_000_000, 1_000_000, when=datetime(2026, 12, 21, 2)
            ),
            1.50,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash", 1_000_000, 1_000_000, when=datetime(2026, 12, 21, 5)
            ),
            0.75,
        )

    def test_effective_price_deepseek(self):
        peak = get_effective_price("deepseek-flash", when=self.MONDAY_PEAK)
        self.assertIsInstance(peak, EffectivePrice)
        self.assertEqual(peak.period, "peak")
        self.assertAlmostEqual(peak.input_price, 0.30)
        self.assertAlmostEqual(peak.output_price, 1.20)
        self.assertAlmostEqual(peak.cache_read_price, 0.006)

        off = get_effective_price("deepseek-flash", when=self.MONDAY_OFF_PEAK)
        self.assertEqual(off.period, "off-peak")
        self.assertAlmostEqual(off.input_price, 0.15)
        self.assertAlmostEqual(off.output_price, 0.60)
        self.assertAlmostEqual(off.cache_read_price, 0.003)

    def test_zero_tokens_cost_zero(self):
        self.assertEqual(
            calculate_cost_usd(
                "deepseek-flash", 0, 0, when=self.MONDAY_PEAK
            ),
            0.0,
        )


class GeminiPricingTests(unittest.TestCase):
    def test_promo_window_boundaries(self):
        cases = [
            (utc_dt(2026, 11, 30, 23, 59, 59), "standard", 1.50, 7.50, 0.15),
            (utc_dt(2026, 12, 1, 0, 0, 0), "promo", 0.75, 3.75, 0.075),
            (utc_dt(2026, 12, 25, 12, 0, 0), "promo", 0.75, 3.75, 0.075),
            (utc_dt(2026, 12, 31, 23, 59, 59), "promo", 0.75, 3.75, 0.075),
            (utc_dt(2027, 1, 1, 0, 0, 0), "standard", 1.50, 7.50, 0.15),
        ]
        for moment, period, input_price, output_price, cache_price in cases:
            with self.subTest(moment=moment):
                price = get_effective_price("gemini-3.8-flash", when=moment)
                self.assertEqual(price.period, period)
                self.assertAlmostEqual(price.input_price, input_price)
                self.assertAlmostEqual(price.output_price, output_price)
                self.assertAlmostEqual(price.cache_read_price, cache_price)

    def test_promo_window_uses_utc_dates(self):
        # 01:00+02:00 del 1-dic = 30-nov 23:00 UTC -> estándar.
        price = get_effective_price(
            "gemini-3.8-flash",
            when=datetime(2026, 12, 1, 1, 0, tzinfo=timezone(timedelta(hours=2))),
        )
        self.assertEqual(price.period, "standard")
        # 01:00+02:00 del 1-ene-2027 = 31-dic-2026 23:00 UTC -> promo.
        price = get_effective_price(
            "gemini-3.8-flash",
            when=datetime(2027, 1, 1, 1, 0, tzinfo=timezone(timedelta(hours=2))),
        )
        self.assertEqual(price.period, "promo")

    def test_promo_cost_vs_2027(self):
        self.assertAlmostEqual(
            calculate_cost_usd(
                "gemini-3.8-flash", 1_000_000, 1_000_000, when=utc_dt(2026, 12, 25)
            ),
            4.50,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "gemini-3.8-flash", 1_000_000, 1_000_000, when=utc_dt(2027, 1, 1)
            ),
            9.00,
        )

    def test_promo_cache_cost_vs_2027(self):
        # 0.3M miss + 0.2M hit + 0.1M out.
        promo = calculate_cost_usd(
            "gemini-3.8-flash",
            500_000,
            100_000,
            cached_input_tokens=200_000,
            when=utc_dt(2026, 12, 25),
        )
        self.assertAlmostEqual(promo, 0.615)
        standard = calculate_cost_usd(
            "gemini-3.8-flash",
            500_000,
            100_000,
            cached_input_tokens=200_000,
            when=utc_dt(2027, 1, 1),
        )
        self.assertAlmostEqual(standard, 1.23)

    def test_other_gemini_models_have_no_promo(self):
        for model_id, input_price, output_price, cache_price in (
            ("gemini-2.5-flash-lite", 0.10, 0.40, 0.01),
            ("gemini-3.1-flash-lite", 0.25, 1.50, 0.025),
            ("gemini-3.5-flash-lite", 0.30, 2.50, 0.03),
        ):
            with self.subTest(model=model_id):
                price = get_effective_price(
                    model_id, when=utc_dt(2026, 12, 25)
                )
                self.assertEqual(price.period, "base")
                self.assertAlmostEqual(price.input_price, input_price)
                self.assertAlmostEqual(price.output_price, output_price)
                self.assertAlmostEqual(price.cache_read_price, cache_price)
                self.assertAlmostEqual(
                    calculate_cost_usd(
                        model_id,
                        1_000_000,
                        1_000_000,
                        when=utc_dt(2026, 12, 25),
                    ),
                    input_price + output_price,
                )

    def test_gemini_static_cost(self):
        self.assertAlmostEqual(
            calculate_cost_usd(
                "gemini-2.5-flash-lite",
                1_000_000,
                1_000_000,
                when=utc_dt(2026, 12, 25),
            ),
            0.50,
        )


class AlibabaPricingTests(unittest.TestCase):
    def test_qwen37_base_tier_cost(self):
        self.assertAlmostEqual(
            calculate_cost_usd("qwen3.7-flash-2026-07-15", 1_000_000, 1_000_000),
            0.16,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "qwen3.7-flash-2026-07-15",
                1_000_000,
                0,
                cached_input_tokens=1_000_000,
            ),
            0.006,
        )
        # Tramo base (<= 32K): 24.000 miss * 0.03 + 8.000 hit * 0.006
        # + 4.000 out * 0.13, todo entre 1M.
        self.assertAlmostEqual(
            calculate_cost_usd(
                "qwen3.7-flash-2026-07-15",
                32_000,
                4_000,
                cached_input_tokens=8_000,
            ),
            0.001288,
        )

    def test_qwen37_effective_price(self):
        price = get_effective_price("qwen3.7-flash-2026-07-15")
        self.assertEqual(price.period, "base")
        self.assertAlmostEqual(price.input_price, 0.03)
        self.assertAlmostEqual(price.output_price, 0.13)
        self.assertAlmostEqual(price.cache_read_price, 0.006)

    def test_qwen38_flash_cost(self):
        self.assertAlmostEqual(
            calculate_cost_usd("qwen3.8-flash", 1_000_000, 1_000_000), 0.62
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "qwen3.8-flash", 1_000_000, 0, cached_input_tokens=1_000_000
            ),
            0.016,
        )

    def test_qwen4_without_cache_price_charges_cached_as_input(self):
        price = get_effective_price("qwen4-35b-a3b")
        self.assertEqual(price.period, "base")
        self.assertIsNone(price.cache_read_price)
        self.assertAlmostEqual(
            calculate_cost_usd("qwen4-35b-a3b", 1_000_000, 1_000_000), 0.42
        )
        # Sin cache_read_price, los tokens cacheados se cobran a input_price.
        self.assertAlmostEqual(
            calculate_cost_usd(
                "qwen4-35b-a3b", 1_000_000, 0, cached_input_tokens=1_000_000
            ),
            0.06,
        )

    def test_alibaba_prices_do_not_depend_on_date(self):
        for when in (utc_dt(2026, 12, 25), utc_dt(2027, 1, 1), None):
            with self.subTest(when=when):
                self.assertAlmostEqual(
                    calculate_cost_usd(
                        "qwen3.8-flash", 1_000_000, 1_000_000, when=when
                    ),
                    0.62,
                )


class CostValidationTests(unittest.TestCase):
    def test_negative_tokens_raise(self):
        for kwargs in (
            {"input_tokens": -1, "output_tokens": 0},
            {"input_tokens": 0, "output_tokens": -1},
            {"input_tokens": 10, "output_tokens": 0, "cached_input_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    calculate_cost_usd("qwen3.8-flash", **kwargs)

    def test_cached_tokens_cannot_exceed_input(self):
        with self.assertRaises(ValueError):
            calculate_cost_usd(
                "qwen3.8-flash", 100, 0, cached_input_tokens=101
            )

    def test_non_integral_tokens_raise(self):
        with self.assertRaises(ValueError):
            calculate_cost_usd("qwen3.8-flash", 1.5, 0)
        with self.assertRaises(ValueError):
            calculate_cost_usd("qwen3.8-flash", float("nan"), 0)
        with self.assertRaises(ValueError):
            calculate_cost_usd("qwen3.8-flash", 0, float("inf"))

    def test_non_numeric_tokens_raise_type_error(self):
        for value in ("1000", None, True, [1000]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    calculate_cost_usd("qwen3.8-flash", value, 0)

    def test_integral_float_tokens_are_accepted(self):
        self.assertAlmostEqual(
            calculate_cost_usd("qwen3.8-flash", 1_000_000.0, 1_000_000.0), 0.62
        )

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError) as ctx:
            calculate_cost_usd("modelo-inexistente", 1, 1)
        self.assertIn("modelo-inexistente", str(ctx.exception))

    def test_invalid_when_raises_type_error(self):
        with self.assertRaises(TypeError):
            calculate_cost_usd(
                "qwen3.8-flash", 1, 1, when="2026-12-25T00:00:00Z"
            )
        with self.assertRaises(TypeError):
            get_effective_price("qwen3.8-flash", when=date(2026, 12, 25))

    def test_unknown_model_effective_price_raises(self):
        with self.assertRaises(ValueError):
            get_effective_price("modelo-inexistente")


if __name__ == "__main__":
    unittest.main()

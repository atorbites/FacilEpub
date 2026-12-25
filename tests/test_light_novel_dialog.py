"""Pruebas del diálogo de presets, funciones y estimador de novela ligera.

Se ejecutan con Qt en modo offscreen y sin red: el diálogo recibe los
proveedores ya normalizados por la App y no consulta claves ni servicios.
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
import unittest
from unittest import mock

from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
)

from src import light_novel_core as core
from src import light_novel_dialog as dialog_module
from src.ai_catalog import MODEL_SPECS, PROVIDER_SPECS
from src.light_novel_dialog import LightNovelDialog, LightNovelSelection

BOOK = core.BookStats(characters=117_141, segments=3_755)
PRESET_IDS = tuple(core.PRESET_ORDER)
AI_PRESET_IDS = tuple(pid for pid in PRESET_IDS if core.PRESET_SPECS[pid].requires_ai)
ALL_PROVIDERS = ["alibaba", "deepseek", "gemini"]


class LightNovelDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def make_dialog(self, **kwargs):
        kwargs.setdefault("configured_providers", [])
        kwargs.setdefault("book_stats", BOOK)
        dialog = LightNovelDialog(**kwargs)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def set_combo(self, combo, value):
        index = combo.findData(value)
        self.assertGreaterEqual(
            index, 0, f"{value!r} no está en {combo.objectName()!r}"
        )
        combo.setCurrentIndex(index)

    def assert_google_config(self, dialog):
        config = dialog.current_config()
        self.assertEqual(config.preset_id, "google_100")
        self.assertEqual(config.coverage, "google")
        self.assertIsNone(config.quality)
        for function, setting in config.functions.items():
            self.assertNotIn(setting.method, core.AI_METHODS[function], function)
            self.assertIsNone(setting.model_id, function)
            self.assertEqual(setting.fallback, "none", function)

    # ------------------------------------------------------------ presets
    def test_table_shows_the_eight_core_functions(self):
        dialog = self.make_dialog(configured_providers=["deepseek"], preferred_provider="deepseek")
        self.assertEqual(len(core.FUNCTIONS), 8)
        self.assertEqual(dialog.table.rowCount(), len(core.FUNCTIONS))
        self.assertEqual(set(dialog.method_combos), set(core.FUNCTIONS))
        self.assertEqual(set(dialog.model_combos), set(core.FUNCTIONS))
        self.assertEqual(set(dialog.fallback_combos), set(core.FUNCTIONS))
        for row, function in enumerate(core.FUNCTIONS):
            self.assertEqual(
                dialog.function_labels[function].text(), core.FUNCTION_LABELS[function]
            )
            self.assertIs(dialog.table.cellWidget(row, 1), dialog.method_combos[function])
            self.assertIs(dialog.table.cellWidget(row, 2), dialog.model_combos[function])
            self.assertIs(dialog.table.cellWidget(row, 3), dialog.fallback_combos[function])

    def test_preset_buttons_are_the_seven_presets_plus_custom(self):
        dialog = self.make_dialog(
            configured_providers=["deepseek", "alibaba"],
            preferred_provider="deepseek",
        )
        expected = set(PRESET_IDS) | {"custom"}
        self.assertEqual(set(dialog.preset_buttons), expected)
        self.assertEqual(len(dialog.preset_buttons), 8)
        for preset_id in PRESET_IDS:
            button = dialog.preset_buttons[preset_id]
            self.assertTrue(button.isEnabled(), preset_id)
            self.assertEqual(button.text(), core.PRESET_SPECS[preset_id].label)
            self.assertIn(core.PRESET_SPECS[preset_id].description, button.toolTip())
        custom = dialog.preset_buttons["custom"]
        self.assertTrue(custom.isEnabled())
        self.assertEqual(custom.text(), "Personalizado")
        # Orden del núcleo, sin duplicados ni proveedores desconocidos.
        self.assertEqual(
            [dialog.provider_combo.itemData(i) for i in range(dialog.provider_combo.count())],
            ["alibaba", "deepseek"],
        )
        self.assertEqual(
            [dialog.provider_combo.itemText(i) for i in range(dialog.provider_combo.count())],
            [PROVIDER_SPECS["alibaba"].label, PROVIDER_SPECS["deepseek"].label],
        )
        self.assertEqual(dialog.provider_combo.currentData(), "deepseek")

    def test_without_ai_providers_only_google_and_local_methods(self):
        dialog = self.make_dialog()
        self.assertTrue(dialog.preset_buttons["google_100"].isEnabled())
        self.assertTrue(dialog.preset_buttons["google_100"].isChecked())
        self.assertTrue(dialog.preset_buttons["custom"].isEnabled())
        for preset_id in AI_PRESET_IDS:
            button = dialog.preset_buttons[preset_id]
            self.assertFalse(button.isEnabled(), preset_id)
            self.assertIn("No disponible", button.toolTip(), preset_id)
        self.assertIn("requiere un proveedor de IA", dialog.preset_buttons["hybrid_economy"].toolTip())
        self.assertFalse(dialog.provider_combo.isEnabled())
        availability = dialog.availability_label.text()
        self.assertIn("Sin proveedores", availability)
        self.assertIn("100% Google", availability)

        for function in core.FUNCTIONS:
            combo = dialog.method_combos[function]
            methods = [combo.itemData(i) for i in range(combo.count())]
            self.assertTrue(methods, function)
            for method in methods:
                self.assertIn(method, core.ALLOWED_METHODS[function], function)
                self.assertNotIn(method, core.AI_METHODS[function], function)
            # Los métodos locales siguen disponibles en standby.
            self.assertFalse(dialog.model_combos[function].isEnabled(), function)
            self.assertEqual(dialog.model_combos[function].itemText(0), "—", function)
            self.assertFalse(dialog.fallback_combos[function].isEnabled(), function)
            self.assertEqual(dialog.fallback_combos[function].itemText(0), "—", function)

        self.assertEqual(
            [dialog.method_combos["voice"].itemData(i) for i in range(dialog.method_combos["voice"].count())],
            ["google"],
        )
        self.assertEqual(
            [dialog.method_combos["qa"].itemData(i) for i in range(dialog.method_combos["qa"].count())],
            ["rules"],
        )
        self.assertEqual(
            [
                dialog.method_combos["metadata"].itemData(i)
                for i in range(dialog.method_combos["metadata"].count())
            ],
            ["keep", "google", "same_as_narration"],
        )
        self.assertEqual(
            [dialog.method_combos["analysis"].itemData(i) for i in range(dialog.method_combos["analysis"].count())],
            ["manual"],
        )

        selection = dialog.selection()
        self.assertEqual(selection.config.preset_id, "google_100")
        self.assertIsNone(selection.preferred_provider)
        self.assertEqual(selection.estimate_usd, 0.0)
        self.assertEqual(selection.max_budget_usd, 1.0)
        self.assertFalse(selection.custom)

        # Un preset con IA deshabilitado no se puede activar ni por click.
        dialog.preset_buttons["hybrid_balanced"].click()
        self.assert_google_config(dialog)
        # Personalizado sigue disponible y no usa IA.
        dialog.preset_buttons["custom"].click()
        custom = dialog.current_config()
        self.assertEqual(custom.coverage, "custom")
        self.assertEqual(custom.preset_id, "custom")
        self.assertTrue(dialog.selection().custom)
        for function, setting in custom.functions.items():
            self.assertNotIn(setting.method, core.AI_METHODS[function], function)
        self.assertTrue(dialog.preset_buttons["custom"].isChecked())

    def test_each_preset_resolves_with_preferred_provider(self):
        providers = ["deepseek", "alibaba"]
        preferred = "deepseek"
        dialog = self.make_dialog(
            configured_providers=providers,
            preferred_provider=preferred,
            max_budget_usd=100.0,
        )
        for preset_id in PRESET_IDS:
            dialog.preset_buttons[preset_id].click()
            expected = core.resolve_preset(
                preset_id, providers, preferred_provider=preferred
            )
            self.assertEqual(dialog.current_config(), expected, preset_id)
            self.assertEqual(dialog.selected_preset_id(), preset_id)
            self.assertTrue(dialog.preset_buttons[preset_id].isChecked(), preset_id)
            self.assertFalse(dialog.preset_buttons["custom"].isChecked(), preset_id)
            selection = dialog.selection()
            self.assertEqual(selection.config, expected, preset_id)
            self.assertEqual(selection.preferred_provider, preferred, preset_id)
            self.assertFalse(selection.custom, preset_id)
            if preset_id == "google_100":
                self.assertEqual(selection.estimate_usd, 0.0)
        # El modo Personalizado conserva las funciones del último preset.
        last = dialog.current_config()
        dialog.preset_buttons["custom"].click()
        self.assertEqual(dialog.selected_preset_id(), "custom")
        self.assertEqual(dialog.current_config().preset_id, "custom")
        self.assertEqual(dialog.current_config().coverage, "custom")
        self.assertEqual(dialog.current_config().functions, last.functions)
        self.assertEqual(dialog.current_config().quality, last.quality)
        self.assertTrue(dialog.preset_buttons["custom"].isChecked())
        self.assertTrue(dialog.selection().custom)
        for preset_id in PRESET_IDS:
            self.assertFalse(dialog.preset_buttons[preset_id].isChecked(), preset_id)

    # ----------------------------------------------------------- proveedor
    def test_changing_provider_reresolves_preset_but_not_custom(self):
        providers = ["alibaba", "deepseek"]
        dialog = self.make_dialog(
            configured_providers=providers,
            preferred_provider="alibaba",
            max_budget_usd=100.0,
        )
        dialog.preset_buttons["ai_balanced"].click()
        self.assertEqual(dialog.current_config().setting("narration").model_id, "qwen4-35b-a3b")

        self.set_combo(dialog.provider_combo, "deepseek")
        expected = core.resolve_preset(
            "ai_balanced", providers, preferred_provider="deepseek"
        )
        self.assertEqual(dialog.current_config(), expected)
        self.assertEqual(dialog.current_config().setting("narration").model_id, "deepseek-flash")
        self.assertEqual(dialog.selected_preset_id(), "ai_balanced")
        self.assertTrue(dialog.preset_buttons["ai_balanced"].isChecked())
        self.assertEqual(dialog.selection().preferred_provider, "deepseek")

        # En Personalizado el proveedor preferido no re-resuelve las funciones.
        dialog.preset_buttons["custom"].click()
        before = dict(dialog.current_config().functions)
        self.set_combo(dialog.provider_combo, "alibaba")
        after = dialog.current_config()
        self.assertEqual(after.functions, before)
        self.assertEqual(after.setting("narration").model_id, "deepseek-flash")
        self.assertEqual(dialog.selected_preset_id(), "custom")
        self.assertTrue(dialog.selection().custom)
        self.assertEqual(dialog.selection().preferred_provider, "alibaba")

    def test_preferred_provider_fallback_and_gemini_availability(self):
        dialog = self.make_dialog(configured_providers=["deepseek", "alibaba"])
        self.assertEqual(
            [dialog.provider_combo.itemData(i) for i in range(dialog.provider_combo.count())],
            ["alibaba", "deepseek"],
        )
        # Sin preferencia guardada se usa el orden del núcleo (Alibaba primero).
        self.assertEqual(dialog.provider_combo.currentData(), "alibaba")
        self.assertEqual(dialog.selection().preferred_provider, "alibaba")
        availability = dialog.availability_label.text()
        self.assertIn("DeepSeek", availability)
        self.assertIn("Alibaba Cloud (Qwen)", availability)

        # Un preferido guardado no usable no rompe: se usa el primero usable.
        fallback = self.make_dialog(
            configured_providers=["alibaba"], preferred_provider="gemini"
        )
        self.assertEqual(fallback.provider_combo.currentData(), "alibaba")
        self.assertIn("no está disponible", fallback.notice_label.text())
        self.assertIn("Gemini", fallback.notice_label.text())
        self.assertEqual(fallback.selection().preferred_provider, "alibaba")

        # Gemini se ofrece en la UI cuando la App lo declara usable; sin red.
        gemini = self.make_dialog(
            configured_providers=ALL_PROVIDERS,
            preferred_provider="gemini",
            max_budget_usd=100.0,
        )
        self.assertEqual(
            [gemini.provider_combo.itemData(i) for i in range(gemini.provider_combo.count())],
            ["alibaba", "deepseek", "gemini"],
        )
        self.assertEqual(gemini.provider_combo.currentData(), "gemini")
        self.assertIn("Gemini", gemini.availability_label.text())
        gemini.preset_buttons["ai_economy"].click()
        self.assertEqual(
            gemini.current_config().setting("narration").model_id,
            "gemini-2.5-flash-lite",
        )
        self.assertEqual(gemini.selection().preferred_provider, "gemini")

    # ---------------------------------------------------------- funciones
    def test_ai_methods_models_and_fallbacks_follow_usable_providers(self):
        dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            max_budget_usd=100.0,
        )
        self.assertEqual(
            [dialog.method_combos["voice"].itemData(i) for i in range(dialog.method_combos["voice"].count())],
            ["google", "ai"],
        )
        self.assertEqual(
            [dialog.method_combos["qa"].itemData(i) for i in range(dialog.method_combos["qa"].count())],
            ["rules", "rules_ai_sample", "rules_ai_full"],
        )
        self.assertIn(
            "same_as_narration",
            [dialog.method_combos["metadata"].itemData(i) for i in range(dialog.method_combos["metadata"].count())],
        )

        dialog.preset_buttons["ai_balanced"].click()
        config = dialog.current_config()
        for function in core.FUNCTIONS:
            model_combo = dialog.model_combos[function]
            self.assertTrue(model_combo.isEnabled(), function)
            model_ids = [model_combo.itemData(i) for i in range(model_combo.count())]
            self.assertTrue(model_ids, function)
            for model_id in model_ids:
                self.assertEqual(MODEL_SPECS[model_id].provider, "alibaba", function)
            self.assertEqual(model_combo.currentData(), config.setting(function).model_id, function)

            fallback_combo = dialog.fallback_combos[function]
            self.assertEqual(
                [fallback_combo.itemData(i) for i in range(fallback_combo.count())],
                list(core.ALLOWED_FALLBACKS[function]),
                function,
            )
            self.assertEqual(
                fallback_combo.isEnabled(),
                len(core.ALLOWED_FALLBACKS[function]) > 1,
                function,
            )
            self.assertEqual(
                fallback_combo.currentData(),
                config.setting(function).fallback,
                function,
            )
        self.assertFalse(dialog.fallback_combos["analysis"].isEnabled())
        self.assertFalse(dialog.fallback_combos["context"].isEnabled())
        self.assertTrue(dialog.fallback_combos["voice"].isEnabled())

        # Con varios proveedores se ofrecen todos sus modelos (y solo esos).
        all_dialog = self.make_dialog(
            configured_providers=["deepseek", "alibaba", "gemini"],
            preferred_provider="gemini",
            max_budget_usd=100.0,
        )
        all_dialog.preset_buttons["ai_economy"].click()
        expected = core.resolve_preset(
            "ai_economy",
            ["alibaba", "deepseek", "gemini"],
            preferred_provider="gemini",
        )
        self.assertEqual(all_dialog.current_config(), expected)
        self.assertEqual(
            all_dialog.current_config().setting("narration").model_id,
            "gemini-2.5-flash-lite",
        )
        all_models = [
            all_dialog.model_combos["voice"].itemData(i)
            for i in range(all_dialog.model_combos["voice"].count())
        ]
        self.assertEqual(len(all_models), len(MODEL_SPECS))
        self.assertEqual(
            {MODEL_SPECS[model_id].provider for model_id in all_models},
            {"alibaba", "deepseek", "gemini"},
        )
        self.assertEqual(
            len(set(all_models)), len(all_models), "Sin modelos duplicados"
        )
        model_texts = [
            all_dialog.model_combos["voice"].itemText(i)
            for i in range(all_dialog.model_combos["voice"].count())
        ]
        self.assertTrue(any("Gemini" in text for text in model_texts))
        self.assertTrue(any("DeepSeek" in text for text in model_texts))
        self.assertTrue(any("Qwen" in text for text in model_texts))

    def test_editing_function_marks_custom_and_preserves_valid_fallback(self):
        dialog = self.make_dialog(
            configured_providers=["deepseek"],
            preferred_provider="deepseek",
            max_budget_usd=100.0,
        )
        dialog.preset_buttons["hybrid_balanced"].click()
        self.assertEqual(dialog.current_config().setting("voice").fallback, "google")

        self.set_combo(dialog.model_combos["voice"], "deepseek-v4-pro")
        config = dialog.current_config()
        self.assertEqual(config.preset_id, "custom")
        self.assertEqual(config.coverage, "custom")
        self.assertEqual(config.quality, "balanced")
        self.assertEqual(config.setting("voice").method, "ai")
        self.assertEqual(config.setting("voice").model_id, "deepseek-v4-pro")
        # El respaldo válido del preset se conserva al cambiar solo el modelo.
        self.assertEqual(config.setting("voice").fallback, "google")
        self.assertEqual(dialog.selected_preset_id(), "custom")
        self.assertTrue(dialog.preset_buttons["custom"].isChecked())
        self.assertFalse(dialog.preset_buttons["hybrid_balanced"].isChecked())
        config.validate()
        selection = dialog.selection()
        self.assertTrue(selection.custom)
        self.assertEqual(selection.config, config)

        # Al pasar a un método local, el respaldo deja de aplicar.
        self.set_combo(dialog.method_combos["voice"], "google")
        config = dialog.current_config()
        self.assertEqual(config.setting("voice").method, "google")
        self.assertIsNone(config.setting("voice").model_id)
        self.assertEqual(config.setting("voice").fallback, "none")
        self.assertEqual(dialog.selected_preset_id(), "custom")
        self.assertFalse(dialog.model_combos["voice"].isEnabled())
        self.assertEqual(dialog.model_combos["voice"].itemText(0), "—")
        self.assertFalse(dialog.fallback_combos["voice"].isEnabled())

        # Volver a un preset lo resuelve de nuevo y descarta lo personalizado.
        dialog.preset_buttons["hybrid_balanced"].click()
        expected = core.resolve_preset(
            "hybrid_balanced", ["deepseek"], preferred_provider="deepseek"
        )
        self.assertEqual(dialog.current_config(), expected)
        self.assertEqual(dialog.selected_preset_id(), "hybrid_balanced")
        self.assertFalse(dialog.selection().custom)
        self.assertTrue(dialog.preset_buttons["hybrid_balanced"].isChecked())

    def test_switch_to_ai_uses_default_model_for_preferred_provider(self):
        dialog = self.make_dialog(
            configured_providers=["deepseek"],
            preferred_provider="deepseek",
            max_budget_usd=100.0,
        )
        dialog.preset_buttons["google_100"].click()
        self.assertIsNone(dialog.current_config().quality)
        self.set_combo(dialog.method_combos["analysis"], "ai")
        config = dialog.current_config()
        self.assertEqual(config.coverage, "custom")
        self.assertEqual(config.setting("analysis").method, "ai")
        # Sin nivel de calidad se usa el modelo equilibrado del proveedor.
        self.assertEqual(config.setting("analysis").model_id, "deepseek-flash")
        self.assertEqual(config.setting("analysis").fallback, "none")
        self.assertTrue(dialog.model_combos["analysis"].isEnabled())
        self.assertEqual(dialog.model_combos["analysis"].currentData(), "deepseek-flash")
        self.assertEqual(dialog.fallback_combos["analysis"].currentData(), "none")
        config.validate()
        dialog.selection()

        # Con calidad explícita se usa el modelo de ese nivel.
        dialog.preset_buttons["hybrid_quality"].click()
        self.set_combo(dialog.method_combos["narration"], "ai")
        config = dialog.current_config()
        self.assertEqual(config.setting("narration").method, "ai")
        self.assertEqual(config.setting("narration").model_id, "deepseek-v4-pro")
        self.assertEqual(dialog.selected_preset_id(), "custom")

    def test_same_as_narration_blocks_own_model_and_fallback(self):
        dialog = self.make_dialog(
            configured_providers=["deepseek"],
            preferred_provider="deepseek",
            max_budget_usd=100.0,
        )
        dialog.preset_buttons["ai_balanced"].click()
        narration_model = dialog.current_config().setting("narration").model_id
        self.set_combo(dialog.method_combos["metadata"], "same_as_narration")
        config = dialog.current_config()
        self.assertEqual(config.coverage, "custom")
        self.assertEqual(config.functions["metadata"].method, "same_as_narration")
        self.assertFalse(dialog.model_combos["metadata"].isEnabled())
        self.assertEqual(dialog.model_combos["metadata"].itemText(0), "—")
        self.assertFalse(dialog.fallback_combos["metadata"].isEnabled())
        self.assertEqual(dialog.fallback_combos["metadata"].itemText(0), "—")
        effective = config.setting("metadata")
        self.assertEqual(effective.method, "ai")
        self.assertEqual(effective.model_id, narration_model)
        self.assertEqual(effective.fallback, config.setting("narration").fallback)
        self.assertIn("Igual que narración", dialog.model_combos["metadata"].toolTip())
        config.validate()
        dialog.selection()

        # Si narración no usa IA, los metadatos heredan Google.
        google_dialog = self.make_dialog(
            configured_providers=["deepseek"],
            preferred_provider="deepseek",
        )
        google_dialog.preset_buttons["google_100"].click()
        self.set_combo(google_dialog.method_combos["metadata"], "same_as_narration")
        config = google_dialog.current_config()
        self.assertEqual(config.setting("metadata").method, "google")
        self.assertIsNone(config.setting("metadata").model_id)
        self.assertEqual(config.setting("metadata").fallback, "none")
        self.assertFalse(google_dialog.model_combos["metadata"].isEnabled())
        self.assertFalse(google_dialog.fallback_combos["metadata"].isEnabled())
        google_dialog.selection()

    def test_invalid_edits_are_rejected_with_clear_errors(self):
        dialog = self.make_dialog(
            configured_providers=["deepseek"],
            preferred_provider="deepseek",
            max_budget_usd=100.0,
        )
        dialog.preset_buttons["hybrid_balanced"].click()
        before = dialog.current_config()
        self.assertEqual(before.setting("voice").model_id, "deepseek-flash")
        self.assertEqual(before.setting("voice").fallback, "google")

        # IA sin modelo: el núcleo lo rechaza y la UI muestra el motivo.
        ok = dialog._commit_function_setting(
            "voice",
            core.FunctionSetting(method="ai", model_id=None, fallback="google"),
        )
        self.assertFalse(ok)
        self.assertIn("No se pudo aplicar", dialog.error_label.text())
        self.assertIn(core.FUNCTION_LABELS["voice"], dialog.error_label.text())
        self.assertEqual(dialog.current_config(), before)
        self.assertEqual(dialog.method_combos["voice"].currentData(), "ai")
        self.assertEqual(dialog.model_combos["voice"].currentData(), "deepseek-flash")
        self.assertEqual(dialog.fallback_combos["voice"].currentData(), "google")
        self.assertEqual(dialog.selection().config, before)

        # Respaldo no permitido para análisis.
        ok = dialog._commit_function_setting(
            "analysis",
            core.FunctionSetting(
                method="ai", model_id="deepseek-flash", fallback="google"
            ),
        )
        self.assertFalse(ok)
        self.assertIn("No se pudo aplicar", dialog.error_label.text())
        self.assertEqual(dialog.current_config(), before)

        # same_as_narration no admite respaldo propio.
        ok = dialog._commit_function_setting(
            "metadata",
            core.FunctionSetting(method="same_as_narration", fallback="google"),
        )
        self.assertFalse(ok)
        self.assertIn("same_as_narration", dialog.error_label.text())
        self.assertEqual(dialog.current_config(), before)

        # Un cambio válido limpia el error y pasa a Personalizado.
        self.set_combo(dialog.model_combos["voice"], "deepseek-v4-pro")
        self.assertEqual(dialog.error_label.text(), "")
        self.assertEqual(
            dialog.current_config().setting("voice").model_id, "deepseek-v4-pro"
        )
        self.assertEqual(dialog.selected_preset_id(), "custom")

    # ---------------------------------------------------------- estimador
    def test_estimate_recalculates_on_preset_function_and_provider(self):
        # Alibaba no tiene tarifas dependientes de la hora: el valor es estable.
        dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            max_budget_usd=100.0,
        )
        self.assertEqual(dialog.current_estimate().total_usd, 0.0)
        self.assertIsNotNone(dialog.current_estimate())
        total_text = dialog.estimate_total_label.text()
        self.assertIn("Total estimado:", total_text)
        self.assertIn("USD", total_text)
        initial_total_text = total_text
        breakdown = dialog.estimate_breakdown_label.text()
        self.assertEqual(len(breakdown.splitlines()), len(core.FUNCTIONS))
        for function in core.FUNCTIONS:
            self.assertIn(core.FUNCTION_LABELS[function], breakdown)
        self.assertIn("$", breakdown)
        note = dialog.estimate_note_label.text().lower()
        self.assertIn("sin caché", note)
        self.assertIn("reintentos", note)
        self.assertIn("fallbacks", note)

        dialog.preset_buttons["ai_economy"].click()
        economy = core.estimate_cost(dialog.current_config(), BOOK).total_usd
        self.assertEqual(dialog.current_estimate().total_usd, economy)
        self.assertNotEqual(dialog.estimate_total_label.text(), initial_total_text)
        self.assertIn("Total estimado:", dialog.estimate_total_label.text())

        dialog.preset_buttons["ai_quality"].click()
        quality = core.estimate_cost(dialog.current_config(), BOOK).total_usd
        self.assertEqual(dialog.current_estimate().total_usd, quality)
        self.assertGreater(quality, economy)

        # Editar una función con costo (QA) actualiza el desglose y el total.
        self.set_combo(dialog.method_combos["qa"], "rules")
        self.assertEqual(dialog.selected_preset_id(), "custom")
        edited = core.estimate_cost(dialog.current_config(), BOOK).total_usd
        self.assertEqual(dialog.current_estimate().total_usd, edited)
        self.assertLess(edited, quality)
        self.assertEqual(
            len(dialog.estimate_breakdown_label.text().splitlines()),
            len(core.FUNCTIONS),
        )

        # Cambiar el proveedor preferido en un preset re-resuelve y recalcula.
        provider_dialog = self.make_dialog(
            configured_providers=["alibaba", "deepseek"],
            preferred_provider="alibaba",
            max_budget_usd=100.0,
        )
        provider_dialog.preset_buttons["ai_balanced"].click()
        alibaba_estimate = provider_dialog.current_estimate().total_usd
        self.set_combo(provider_dialog.provider_combo, "deepseek")
        deepseek_estimate = provider_dialog.current_estimate().total_usd
        self.assertNotEqual(deepseek_estimate, alibaba_estimate)
        self.assertGreater(deepseek_estimate, 0.0)
        self.assertEqual(
            provider_dialog.current_config(),
            core.resolve_preset(
                "ai_balanced",
                ["alibaba", "deepseek"],
                preferred_provider="deepseek",
            ),
        )
        self.assertEqual(provider_dialog.selected_preset_id(), "ai_balanced")

    def test_estimator_shows_dash_and_blocks_accept_when_it_cannot_validate(self):
        dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            max_budget_usd=100.0,
        )
        dialog.preset_buttons["ai_economy"].click()
        self.assertTrue(dialog.accept_btn.isEnabled())
        with mock.patch.object(
            dialog_module, "estimate_cost", side_effect=ValueError("fallo simulado")
        ):
            dialog._refresh_estimate()
            self.assertEqual(dialog.estimate_total_label.text(), "Total estimado: —")
            self.assertEqual(dialog.estimate_breakdown_label.text(), "—")
            self.assertEqual(dialog.footer_summary_label.text(), "Total estimado: —")
            self.assertIsNone(dialog.current_estimate())
            self.assertFalse(dialog.accept_btn.isEnabled())
            with self.assertRaises(ValueError):
                dialog.selection()
        dialog._refresh_estimate()
        self.assertIsNotNone(dialog.current_estimate())
        self.assertIn("Total estimado:", dialog.footer_summary_label.text())
        self.assertTrue(dialog.accept_btn.isEnabled())

    # ---------------------------------------------------------- presupuesto
    def test_budget_blocks_until_raised_or_unlimited(self):
        dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            max_budget_usd=0.01,
        )
        self.assertAlmostEqual(dialog.budget_spin.value(), 0.01)
        dialog.preset_buttons["ai_quality"].click()
        estimate = dialog.current_estimate().total_usd
        self.assertGreater(estimate, 0.01)

        with self.assertRaises(ValueError) as caught:
            dialog.selection()
        self.assertIn("presupuesto", str(caught.exception).lower())
        self.assertIn("supera el presupuesto", dialog.budget_warning_label.text())
        self.assertIn("superado", dialog.footer_summary_label.text())
        self.assertIn("Total estimado:", dialog.footer_summary_label.text())
        self.assertFalse(dialog.accept_btn.isEnabled())

        # Aceptar no cierra ni lanza excepción mientras el presupuesto no alcance.
        dialog.accept()
        self.assertNotEqual(int(dialog.result()), int(QDialog.DialogCode.Accepted))
        self.assertIn("presupuesto", dialog.error_label.text().lower())

        # «Sin límite» permite continuar y devuelve None.
        dialog.unlimited_checkbox.setChecked(True)
        self.assertFalse(dialog.budget_spin.isEnabled())
        self.assertEqual(dialog.budget_warning_label.text(), "")
        self.assertIn("Sin límite", dialog.footer_summary_label.text())
        self.assertTrue(dialog.accept_btn.isEnabled())
        selection = dialog.selection()
        self.assertIsNone(selection.max_budget_usd)
        self.assertEqual(selection.estimate_usd, estimate)

        # Al volver al límite, subir el presupuesto lo permite y se puede aceptar.
        dialog.unlimited_checkbox.setChecked(False)
        self.assertTrue(dialog.budget_spin.isEnabled())
        self.assertIn("supera el presupuesto", dialog.budget_warning_label.text())
        self.assertFalse(dialog.accept_btn.isEnabled())
        dialog.budget_spin.setValue(10.0)
        self.assertEqual(dialog.budget_warning_label.text(), "")
        self.assertNotIn("superado", dialog.footer_summary_label.text())
        self.assertIn("Presupuesto:", dialog.footer_summary_label.text())
        self.assertTrue(dialog.accept_btn.isEnabled())
        selection = dialog.selection()
        self.assertEqual(selection.max_budget_usd, 10.0)
        self.assertEqual(selection.estimate_usd, estimate)
        dialog.accept()
        self.assertEqual(int(dialog.result()), int(QDialog.DialogCode.Accepted))
        self.assertEqual(dialog.error_label.text(), "")

    def test_budget_initialization_defaults_and_invalid_values(self):
        default = self.make_dialog(configured_providers=[])
        self.assertEqual(default.budget_spin.value(), 1.0)
        self.assertFalse(default.unlimited_checkbox.isChecked())
        self.assertTrue(default.budget_spin.isEnabled())
        self.assertEqual(default.selection().max_budget_usd, 1.0)

        explicit = self.make_dialog(configured_providers=[], max_budget_usd=2.5)
        self.assertEqual(explicit.budget_spin.value(), 2.5)
        self.assertEqual(explicit.selection().max_budget_usd, 2.5)

        invalid = self.make_dialog(configured_providers=[], max_budget_usd=-3)
        self.assertEqual(invalid.budget_spin.value(), 1.0)
        self.assertIn("presupuesto guardado", invalid.notice_label.text())
        self.assertEqual(invalid.selection().max_budget_usd, 1.0)

        infinite = self.make_dialog(
            configured_providers=[], max_budget_usd=float("inf")
        )
        self.assertTrue(infinite.unlimited_checkbox.isChecked())
        self.assertFalse(infinite.budget_spin.isEnabled())
        self.assertIsNone(infinite.selection().max_budget_usd)

        # Un presupuesto de 0.00 no bloquea una configuración sin costo de IA.
        zero = self.make_dialog(configured_providers=[], max_budget_usd=0.0)
        self.assertEqual(zero.budget_spin.value(), 0.0)
        selection = zero.selection()
        self.assertEqual(selection.estimate_usd, 0.0)
        self.assertEqual(selection.max_budget_usd, 0.0)
        self.assertTrue(zero.accept_btn.isEnabled())

    # ------------------------------------------------------ guardado / carga
    def test_saved_config_roundtrip_preset_and_custom(self):
        providers = ["alibaba"]
        preferred = "alibaba"
        preset = core.resolve_preset(
            "ai_balanced", providers, preferred_provider=preferred
        )
        dialog = self.make_dialog(
            configured_providers=providers,
            saved_config=preset.to_dict(),
            preferred_provider=preferred,
            max_budget_usd=100.0,
        )
        self.assertEqual(dialog.notice_label.text(), "")
        self.assertEqual(dialog.current_config(), preset)
        self.assertEqual(dialog.selected_preset_id(), "ai_balanced")
        self.assertTrue(dialog.preset_buttons["ai_balanced"].isChecked())
        selection = dialog.selection()
        self.assertIsInstance(selection, LightNovelSelection)
        self.assertEqual(
            selection,
            LightNovelSelection(
                config=preset,
                preferred_provider=preferred,
                max_budget_usd=100.0,
                estimate_usd=core.estimate_cost(preset, BOOK).total_usd,
                custom=False,
            ),
        )

        custom = preset.with_function(
            "qa", core.FunctionSetting(method="rules")
        )
        custom_dialog = self.make_dialog(
            configured_providers=providers,
            saved_config=custom.to_dict(),
            preferred_provider=preferred,
            max_budget_usd=100.0,
        )
        self.assertEqual(custom_dialog.notice_label.text(), "")
        self.assertEqual(custom_dialog.current_config(), custom)
        self.assertEqual(custom_dialog.selected_preset_id(), "custom")
        self.assertTrue(custom_dialog.preset_buttons["custom"].isChecked())
        self.assertFalse(custom_dialog.preset_buttons["ai_balanced"].isChecked())
        custom_selection = custom_dialog.selection()
        self.assertTrue(custom_selection.custom)
        self.assertEqual(
            custom_selection,
            LightNovelSelection(
                config=custom,
                preferred_provider=preferred,
                max_budget_usd=100.0,
                estimate_usd=core.estimate_cost(custom, BOOK).total_usd,
                custom=True,
            ),
        )

        # Reabrir con lo devuelto por selection() reproduce la misma selección.
        reopened = self.make_dialog(
            configured_providers=providers,
            saved_config=custom_selection.config.to_dict(),
            preferred_provider=custom_selection.preferred_provider,
            max_budget_usd=custom_selection.max_budget_usd,
        )
        self.assertEqual(reopened.selection(), custom_selection)

    def test_invalid_saved_config_falls_back_to_google(self):
        dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            saved_config={"functions": {"analysis": {"method": "ai"}}},
        )
        self.assertIn("No se pudo cargar", dialog.notice_label.text())
        self.assert_google_config(dialog)
        self.assertTrue(dialog.preset_buttons["google_100"].isChecked())
        selection = dialog.selection()
        self.assertEqual(selection.estimate_usd, 0.0)
        self.assertFalse(selection.custom)

        not_a_mapping = self.make_dialog(
            configured_providers=["alibaba"],
            saved_config=["no", "es", "un", "dict"],
        )
        self.assertIn("No se pudo cargar", not_a_mapping.notice_label.text())
        self.assert_google_config(not_a_mapping)
        not_a_mapping.selection()

        # Configuración con métodos inválidos (falta el modelo de IA).
        invalid = core.resolve_preset(
            "ai_balanced", ["alibaba"], preferred_provider="alibaba"
        ).to_dict()
        invalid["functions"]["voice"]["model_id"] = None
        invalid_dialog = self.make_dialog(
            configured_providers=["alibaba"],
            saved_config=invalid,
        )
        self.assertIn("No se pudo cargar", invalid_dialog.notice_label.text())
        self.assert_google_config(invalid_dialog)
        invalid_dialog.selection()

    def test_saved_config_with_unusable_providers_offers_valid_config_with_notice(self):
        deepseek = ["deepseek"]
        ai = core.resolve_preset(
            "ai_balanced", deepseek, preferred_provider="deepseek"
        )

        # Un preset conocido se vuelve a resolver con el proveedor disponible.
        dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            saved_config=ai.to_dict(),
            max_budget_usd=100.0,
        )
        notice = dialog.notice_label.text()
        self.assertIn("no disponibles", notice)
        self.assertIn("DeepSeek", notice)
        self.assertEqual(dialog.current_config().preset_id, "ai_balanced")
        self.assertEqual(
            dialog.current_config().setting("narration").model_id,
            "qwen4-35b-a3b",
        )
        self.assertEqual(dialog.selected_preset_id(), "ai_balanced")
        self.assertFalse(dialog.selection().custom)
        dialog.current_config().validate()

        # Un Personalizado que dependía de un proveedor no usable cae a Google.
        custom = ai.with_function("qa", core.FunctionSetting(method="rules"))
        custom_dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            saved_config=custom.to_dict(),
            max_budget_usd=100.0,
        )
        self.assertIn("no disponibles", custom_dialog.notice_label.text())
        self.assertIn("100% Google", custom_dialog.notice_label.text())
        self.assert_google_config(custom_dialog)
        self.assertEqual(custom_dialog.selected_preset_id(), "google_100")
        self.assertFalse(custom_dialog.selection().custom)

        # Sin ningún proveedor IA tampoco se conserva una configuración con IA.
        no_providers = self.make_dialog(
            configured_providers=[],
            saved_config=ai.to_dict(),
        )
        self.assertIn("no disponibles", no_providers.notice_label.text())
        self.assert_google_config(no_providers)
        no_providers.selection()

    # -------------------------------------------------- selección y seguridad
    def test_selection_raises_when_configuration_is_invalid(self):
        preset = core.resolve_preset(
            "ai_balanced", ["alibaba"], preferred_provider="alibaba"
        )
        dialog = self.make_dialog(
            configured_providers=["alibaba"],
            preferred_provider="alibaba",
            saved_config=preset.to_dict(),
            max_budget_usd=100.0,
        )
        config = dialog.current_config()
        # Fuerza una combinación inválida en la configuración ya cargada.
        config.functions["voice"] = core.FunctionSetting(method="manual")
        with self.assertRaises(ValueError) as caught:
            dialog.selection()
        self.assertIn("no es válida", str(caught.exception))
        dialog.accept()
        self.assertNotEqual(int(dialog.result()), int(QDialog.DialogCode.Accepted))
        self.assertIn("no es válida", dialog.error_label.text())

    def test_no_network_no_secret_store_and_no_key_widgets(self):
        for forbidden in (
            "SecretStore",
            "AIProvidersDialog",
            "create_ai_client",
            "requests",
            "httpx",
            "urlopen",
        ):
            self.assertFalse(hasattr(dialog_module, forbidden), forbidden)

        with mock.patch(
            "socket.socket", side_effect=AssertionError("no se debe abrir red")
        ), mock.patch(
            "socket.create_connection",
            side_effect=AssertionError("no se debe abrir red"),
        ):
            dialog = self.make_dialog(
                configured_providers=ALL_PROVIDERS,
                preferred_provider="deepseek",
                max_budget_usd=100.0,
            )
            dialog.preset_buttons["ai_quality"].click()
            self.set_combo(dialog.provider_combo, "gemini")
            dialog.preset_buttons["hybrid_balanced"].click()
            self.set_combo(dialog.model_combos["voice"], "deepseek-v4-pro")
            selection = dialog.selection()
            self.assertIsInstance(selection, LightNovelSelection)
            self.assertTrue(selection.custom)

        # No hay campos para pegar claves: el único QLineEdit es el interno
        # del control de presupuesto (QDoubleSpinBox).
        self.assertIsInstance(dialog.budget_spin, QDoubleSpinBox)
        line_edits = dialog.findChildren(QLineEdit)
        self.assertEqual(len(line_edits), 1)
        self.assertTrue(dialog.budget_spin.isAncestorOf(line_edits[0]))
        self.assertEqual(line_edits[0].echoMode(), QLineEdit.EchoMode.Normal)
        self.assertEqual(dialog.findChildren(QTextEdit), [])
        self.assertEqual(dialog.findChildren(QPlainTextEdit), [])
        self.assertFalse(hasattr(dialog, "secret_store"))

        # Ningún texto visible contiene algo con forma de clave.
        texts = [label.text() for label in dialog.findChildren(QLabel)]
        texts.extend(button.text() for button in dialog.findChildren(QPushButton))
        for combo in dialog.findChildren(QComboBox):
            texts.extend(combo.itemText(i) for i in range(combo.count()))
        joined = "\n".join(texts)
        self.assertNotRegex(joined, re.compile(r"sk-[A-Za-z0-9]{8,}"))
        self.assertNotIn("api_key", joined.lower())
        self.assertNotIn("api key=", joined.lower())


if __name__ == "__main__":
    unittest.main()

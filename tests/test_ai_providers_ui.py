"""Pruebas de la UI de proveedores IA y de la migración de claves (Hito 1)."""
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit, QMessageBox

from src import gui_pyside
from src.ai_providers_dialog import (
    AIProvidersDialog,
    parse_alibaba_csv,
    parse_plain_key_file,
)


class FakeSecretStore:
    """Almacén en memoria con la misma interfaz que SecretStore."""

    def __init__(self, initial=None):
        self.data = dict(initial or {})
        self.fail_on_set = False
        self.fail_on_read = False
        self.fail_on_masked = False

    def get(self, provider):
        if self.fail_on_read:
            raise RuntimeError("no se pudo descifrar")
        return self.data.get(provider)

    def set(self, provider, value):
        if self.fail_on_set:
            raise RuntimeError("fallo simulado de almacenamiento")
        if not value:
            self.data.pop(provider, None)
        else:
            self.data[provider] = value

    def delete(self, provider):
        return self.data.pop(provider, None) is not None

    def has(self, provider):
        return provider in self.data

    def names(self):
        return list(self.data)

    def masked(self, provider):
        if self.fail_on_masked:
            raise RuntimeError("no se pudo descifrar")
        value = self.data.get(provider)
        return ("••••" + value[-4:]) if value else None


class ProviderDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def make_dialog(self, store=None, settings=None, callback=None, log_path=None):
        store = store or FakeSecretStore()
        dlg = AIProvidersDialog(
            secret_store=store,
            provider_settings=settings or {},
            settings_changed_callback=callback,
            diagnostic_log_path=log_path,
        )
        self.addCleanup(dlg.deleteLater)
        return dlg, store

    def wait_idle(self, dlg, timeout=3.0):
        deadline = time.monotonic() + timeout
        while (
            dlg._pending_saves or dlg._pending_imports
        ) and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.005)
        QApplication.processEvents()
        self.assertFalse(
            dlg._pending_saves or dlg._pending_imports,
            "La operación asíncrona de proveedor no terminó a tiempo.",
        )

    def test_three_providers_and_password_fields(self):
        dlg, _ = self.make_dialog()
        self.assertEqual(set(dlg.cards), {"deepseek", "gemini", "alibaba"})
        for provider, card in dlg.cards.items():
            self.assertEqual(card.key_edit.echoMode(), QLineEdit.EchoMode.Password)
            self.assertIn("Sin clave", card.key_status.text())
        # Alibaba exige URL base; los otros no la muestran.
        self.assertIsNotNone(dlg.cards["alibaba"].base_url_edit)
        self.assertIsNone(dlg.cards["deepseek"].base_url_edit)

    def test_save_key_is_masked_and_cleared(self):
        secret = "sk-prueba-1234567890"
        dlg, store = self.make_dialog()
        card = dlg.cards["deepseek"]
        card.key_edit.setText(secret)
        dlg._save_provider("deepseek")
        self.wait_idle(dlg)
        self.assertEqual(store.get("deepseek"), secret)
        self.assertEqual(card.key_edit.text(), "")
        self.assertEqual(card.test_status.text(), "Clave guardada. Puedes probar la conexión.")
        self.assertIn("Clave guardada", card.key_status.text())
        self.assertIn("7890", card.key_status.text())
        for label in (card.key_status, card.test_status):
            self.assertNotIn(secret, label.text())

    def test_alibaba_saves_base_url_without_exposing_key(self):
        secret = "sk-alibaba-9876543210"
        saved = []
        dlg, store = self.make_dialog(
            settings={"alibaba": {"base_url": "https://old.example/compatible-mode/v1"}},
            callback=saved.append,
        )
        card = dlg.cards["alibaba"]
        card.key_edit.setText(secret)
        card.base_url_edit.setText("https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1")
        dlg._save_provider("alibaba")
        self.wait_idle(dlg)
        self.assertEqual(store.get("alibaba"), secret)
        self.assertEqual(len(saved), 1)
        self.assertEqual(
            saved[0]["alibaba"]["base_url"],
            "https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1",
        )
        self.assertNotIn(secret, json.dumps(saved[0]))
        self.assertNotIn(secret, card.key_status.text())
        self.assertEqual(card.key_edit.text(), "")

    def test_save_is_async_and_close_waits_for_save(self):
        class SlowStore(FakeSecretStore):
            def __init__(self):
                super().__init__()
                self.started = threading.Event()
                self.release = threading.Event()

            def set(self, provider, value):
                self.started.set()
                self.release.wait(3.0)
                super().set(provider, value)

        store = SlowStore()
        self.addCleanup(store.release.set)
        secret = "sk-lenta-1234567890"
        dlg, _ = self.make_dialog(store=store)
        card = dlg.cards["deepseek"]
        card.key_edit.setText(secret)
        started = time.monotonic()
        dlg._save_provider("deepseek")
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.5)
        self.assertTrue(store.started.wait(1.0))
        self.assertIn("Guardando", card.test_status.text())
        self.assertFalse(card.save_btn.isEnabled())
        self.assertFalse(card.key_edit.isEnabled())
        self.assertIn("deepseek", dlg._pending_saves)
        # No se puede cerrar mientras el guardado está pendiente.
        dlg.accept()
        dlg.reject()
        self.assertIn("deepseek", dlg._pending_saves)
        store.release.set()
        self.wait_idle(dlg)
        self.assertEqual(store.get("deepseek"), secret)
        self.assertEqual(card.key_edit.text(), "")
        self.assertIn("Clave guardada", card.test_status.text())
        self.assertTrue(card.save_btn.isEnabled())
        self.assertNotIn("deepseek", dlg._pending_saves)

    def test_import_reads_file_in_background(self):
        tmp = Path(tempfile.gettempdir()) / f"facilepub-import-{uuid.uuid4().hex}"
        tmp.mkdir()
        self.addCleanup(shutil.rmtree, tmp, True)
        key_file = tmp / "key.txt"
        secret = "sk-importada-1234567890"
        key_file.write_text(secret + "\n", encoding="utf-8")
        dlg, _ = self.make_dialog()
        card = dlg.cards["deepseek"]
        with mock.patch.object(
            QFileDialog, "getOpenFileName", return_value=(str(key_file), "")
        ):
            dlg._import_provider("deepseek")
        self.assertIn("deepseek", dlg._pending_imports)
        self.wait_idle(dlg)
        self.assertEqual(card.key_edit.text(), secret)
        self.assertIn("Clave cargada", card.test_status.text())
        self.assertTrue(card.save_btn.isEnabled())

    def test_import_alibaba_csv_in_background(self):
        tmp = Path(tempfile.gettempdir()) / f"facilepub-import-{uuid.uuid4().hex}"
        tmp.mkdir()
        self.addCleanup(shutil.rmtree, tmp, True)
        csv_file = tmp / "api.csv"
        csv_file.write_text(
            "apiKey,sk-alibaba-importada-1234\n"
            "openAiCompatible,https://ws.ejemplo/compatible-mode/v1\n",
            encoding="utf-8",
        )
        dlg, _ = self.make_dialog()
        card = dlg.cards["alibaba"]
        with mock.patch.object(
            QFileDialog, "getOpenFileName", return_value=(str(csv_file), "")
        ):
            dlg._import_provider("alibaba")
        self.wait_idle(dlg)
        self.assertEqual(card.key_edit.text(), "sk-alibaba-importada-1234")
        self.assertEqual(
            card.base_url_edit.text(), "https://ws.ejemplo/compatible-mode/v1"
        )
        self.assertIn("CSV cargados", card.test_status.text())

    def test_provider_log_records_steps_without_key(self):
        tmp = Path(tempfile.gettempdir()) / f"facilepub-log-{uuid.uuid4().hex}"
        tmp.mkdir()
        self.addCleanup(shutil.rmtree, tmp, True)
        log_path = tmp / "provider.log"
        secret = "sk-no-debe-aparecer-9876"
        dlg, _ = self.make_dialog(log_path=log_path)
        card = dlg.cards["deepseek"]
        card.key_edit.setText(secret)
        dlg._save_provider("deepseek")
        self.wait_idle(dlg)
        text = log_path.read_text(encoding="utf-8")
        self.assertIn("save-start provider=deepseek", text)
        self.assertIn("save-ok provider=deepseek", text)
        self.assertNotIn(secret, text)

    def test_delete_key_removes_it_and_hides_value(self):
        secret = "sk-borrar-abcdef"
        store = FakeSecretStore({"gemini": secret})
        dlg, _ = self.make_dialog(store=store)
        with mock.patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ) as question:
            dlg._delete_provider("gemini")
        question.assert_called_once()
        self.assertIsNone(store.get("gemini"))
        self.assertIn("Sin clave", dlg.cards["gemini"].key_status.text())
        self.assertIn("eliminada", dlg.cards["gemini"].test_status.text())
        self.assertNotIn(secret, dlg.cards["gemini"].key_status.text())

    def test_delete_cancel_keeps_key(self):
        store = FakeSecretStore({"gemini": "sk-mantener-abcd"})
        dlg, _ = self.make_dialog(store=store)
        with mock.patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.No
        ):
            dlg._delete_provider("gemini")
        self.assertEqual(store.get("gemini"), "sk-mantener-abcd")

    def test_store_read_error_is_not_shown_as_missing_key(self):
        store = FakeSecretStore({"deepseek": "sk-guardada-1234"})
        store.fail_on_masked = True
        dlg, _ = self.make_dialog(store=store)
        status = dlg.cards["deepseek"].key_status.text()
        self.assertIn("No se pudo leer el almacén", status)
        self.assertNotIn("Sin clave", status)

    def test_stored_key_read_error_is_reported_when_testing(self):
        store = FakeSecretStore({"deepseek": "sk-guardada-1234"})
        store.fail_on_read = True
        dlg, _ = self.make_dialog(store=store)
        with mock.patch("src.ai_providers_dialog.threading.Thread") as thread_cls:
            dlg._test_provider("deepseek")
        thread_cls.assert_not_called()
        self.assertIn("No se pudo leer la clave guardada", dlg.cards["deepseek"].test_status.text())

    def test_test_without_key_does_not_launch_request(self):
        dlg, _ = self.make_dialog()
        with mock.patch("src.ai_providers_dialog.threading.Thread") as thread_cls:
            dlg._test_provider("deepseek")
        thread_cls.assert_not_called()
        self.assertIn("API key", dlg.cards["deepseek"].test_status.text())

    def test_alibaba_test_requires_base_url(self):
        store = FakeSecretStore({"alibaba": "sk-alibaba-1234"})
        dlg, _ = self.make_dialog(store=store)
        with mock.patch("src.ai_providers_dialog.threading.Thread") as thread_cls:
            dlg._test_provider("alibaba")
        thread_cls.assert_not_called()
        self.assertIn("URL base", dlg.cards["alibaba"].test_status.text())

    def test_store_failure_does_not_show_key(self):
        secret = "sk-no-se-guarda-1234"
        store = FakeSecretStore()
        store.fail_on_set = True
        dlg, _ = self.make_dialog(store=store)
        card = dlg.cards["deepseek"]
        card.key_edit.setText(secret)
        dlg._save_provider("deepseek")
        self.wait_idle(dlg)
        self.assertIsNone(store.get("deepseek"))
        self.assertNotIn(secret, card.test_status.text())
        self.assertIn("No se pudo guardar", card.test_status.text())

    def test_connection_test_updates_status_and_reenables_buttons(self):
        class ImmediateThread:
            def __init__(self, target=None, daemon=None, name=None):
                self._target = target

            def start(self):
                self._target()

        class FakeClient:
            def test_connection(self):
                return {"ok": True, "model_count": 7}

        dlg, _ = self.make_dialog()
        card = dlg.cards["deepseek"]
        card.key_edit.setText("sk-prueba-conexion-1234")
        with mock.patch("src.ai_providers_dialog.threading.Thread", ImmediateThread), \
             mock.patch("src.ai_providers_dialog.create_ai_client", return_value=FakeClient()):
            dlg._test_provider("deepseek")
        self.assertIn("Conexión correcta (7 modelos visibles)", card.test_status.text())
        self.assertTrue(card.test_btn.isEnabled())
        self.assertTrue(card.save_btn.isEnabled())

    def test_connection_failure_redacts_key(self):
        class ImmediateThread:
            def __init__(self, target=None, daemon=None, name=None):
                self._target = target

            def start(self):
                self._target()

        secret = "sk-error-con-clave-9999"
        dlg, _ = self.make_dialog()
        card = dlg.cards["deepseek"]
        card.key_edit.setText(secret)
        with mock.patch("src.ai_providers_dialog.threading.Thread", ImmediateThread), \
             mock.patch(
                 "src.ai_providers_dialog.create_ai_client",
                 side_effect=RuntimeError(f"falló con {secret}"),
             ):
            dlg._test_provider("deepseek")
        self.assertIn("falló con ***", card.test_status.text())
        self.assertNotIn(secret, card.test_status.text())
        self.assertTrue(card.test_btn.isEnabled())


class ImportParserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.gettempdir()) / f"facilepub-keys-{os.getpid()}-{uuid.uuid4().hex}"
        self.tmp.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_parse_plain_key_file(self):
        path = self.tmp / "key.txt"
        path.write_text("\n  sk-desde-archivo-1234  \n", encoding="utf-8-sig")
        self.assertEqual(parse_plain_key_file(str(path)), "sk-desde-archivo-1234")
        empty = self.tmp / "empty.txt"
        empty.write_text("\n\n", encoding="utf-8")
        self.assertEqual(parse_plain_key_file(str(empty)), "")

    def test_parse_alibaba_csv(self):
        path = self.tmp / "api.csv"
        path.write_text(
            "id,1454279\n"
            "apiKey,sk-alibaba-secreta-5678\n"
            "openAiCompatible,https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1\n"
            "workspaceName,Default Workspace\n",
            encoding="utf-8",
        )
        data = parse_alibaba_csv(str(path))
        self.assertEqual(data["api_key"], "sk-alibaba-secreta-5678")
        self.assertEqual(
            data["base_url"], "https://ws.ejemplo.maas.aliyuncs.com/compatible-mode/v1"
        )
        self.assertEqual(data["workspace_name"], "Default Workspace")


class AppProviderIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(tempfile.gettempdir()) / f"facilepub-app-{os.getpid()}-{uuid.uuid4().hex}"
        self.tmp.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.store = FakeSecretStore()
        self.patches = [
            mock.patch.object(gui_pyside, "get_google_request_usage", return_value=(0, 200000, "2026-01-01")),
            mock.patch.object(Path, "home", return_value=self.tmp),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])

    def make_app(self):
        app = gui_pyside.App(secret_store=self.store)
        self.addCleanup(self._close_app, app)
        return app

    def _close_app(self, app):
        try:
            app.current_worker = None
            app._shutdown_analysis_pool()
            app.hide()
            app.deleteLater()
            self.qapp.processEvents()
        except Exception:
            pass

    def test_provider_button_exists(self):
        app = self.make_app()
        self.assertTrue(hasattr(app, "ai_providers_btn"))
        self.assertIn("Proveedores de IA", app.ai_providers_btn.text())

    def test_open_providers_uses_secret_store_and_callback(self):
        app = self.make_app()
        with mock.patch.object(gui_pyside, "AIProvidersDialog") as dialog_cls:
            dialog = dialog_cls.return_value
            dialog.exec_.return_value = 0
            app.open_ai_providers()
        dialog_cls.assert_called_once()
        args, kwargs = dialog_cls.call_args
        self.assertIs(kwargs["secret_store"], self.store)
        callback = kwargs["settings_changed_callback"]
        self.assertIs(callback.__self__, app)
        self.assertIs(callback.__func__, app._save_ai_provider_settings.__func__)
        dialog.exec_.assert_called_once()

    def test_usa_carpeta_alternativa_y_lee_configuracion_antigua(self):
        fallback = self.tmp / "datos"
        fallback.mkdir()
        legacy_config = self.tmp / ".facilepub_config.json"
        legacy_config.write_text(
            json.dumps({"remove_blank": True, "model": "Google"}),
            encoding="utf-8",
        )
        with mock.patch.object(
            gui_pyside, "resolve_app_data_dir", return_value=fallback
        ):
            app = self.make_app()
        self.assertEqual(app.data_dir, fallback)
        self.assertEqual(app.config_path, fallback / ".facilepub_config.json")
        self.assertTrue(app.chk_remove_blank.isChecked())
        self.assertTrue(app.save_preferences())
        self.assertTrue((fallback / ".facilepub_config.json").exists())

    def test_legacy_plaintext_keys_are_migrated_and_removed_from_config(self):
        config_path = self.tmp / ".facilepub_config.json"
        config_path.write_text(
            json.dumps(
                {
                    "remove_blank": True,
                    "model": "Google",
                    "model_configs": {
                        "Google": {"api_key": "clave-google-vieja-1111"},
                        "LibreTranslate": {
                            "url": "https://lt.example",
                            "api_key": "clave-lt-vieja-2222",
                        },
                    },
                    "output_same": True,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        app = self.make_app()
        self.assertEqual(self.store.get("google"), "clave-google-vieja-1111")
        self.assertEqual(self.store.get("libretranslate"), "clave-lt-vieja-2222")
        data = json.loads(config_path.read_text(encoding="utf-8"))
        raw = json.dumps(data, ensure_ascii=False)
        self.assertNotIn("clave-google-vieja-1111", raw)
        self.assertNotIn("clave-lt-vieja-2222", raw)
        self.assertNotIn("api_key", raw)
        self.assertEqual(data["model_configs"]["LibreTranslate"]["url"], "https://lt.example")
        self.assertTrue(data["remove_blank"])
        # La configuración antigua se conserva y no se pierde el resto.
        self.assertTrue(app.chk_remove_blank.isChecked())

    def test_provider_settings_persist(self):
        app = self.make_app()
        app._save_ai_provider_settings(
            {"alibaba": {"base_url": "https://ws.ejemplo/compatible-mode/v1"}}
        )
        data = json.loads((self.tmp / ".facilepub_config.json").read_text(encoding="utf-8"))
        self.assertEqual(
            data["ai_provider_settings"]["alibaba"]["base_url"],
            "https://ws.ejemplo/compatible-mode/v1",
        )

    def test_provider_settings_only_persist_whitelisted_base_urls(self):
        app = self.make_app()
        app.ai_provider_settings = {
            "alibaba": {
                "base_url": "https://ws.ejemplo/compatible-mode/v1",
                "api_key": "no-debe-persistirse-1234",
            },
            "evil": {"base_url": "https://malo.example", "api_key": "otro-secreto"},
        }
        app.save_preferences()
        data = json.loads((self.tmp / ".facilepub_config.json").read_text(encoding="utf-8"))
        self.assertEqual(
            data["ai_provider_settings"],
            {"alibaba": {"base_url": "https://ws.ejemplo/compatible-mode/v1"}},
        )
        raw = json.dumps(data, ensure_ascii=False)
        self.assertNotIn("no-debe-persistirse-1234", raw)
        self.assertNotIn("otro-secreto", raw)
        self.assertNotIn("malo.example", raw)

    def test_tooltip_resets_when_last_key_is_deleted(self):
        self.store.data["deepseek"] = "sk-tooltip-1234"
        app = self.make_app()
        app._update_ai_providers_button()
        self.assertIn("1", app.ai_providers_btn.text())
        self.store.delete("deepseek")
        app._update_ai_providers_button()
        self.assertEqual(app.ai_providers_btn.text(), "Proveedores de IA…")
        self.assertIn("Configurar API keys", app.ai_providers_btn.toolTip())

    def test_tooltip_shows_read_error(self):
        self.store.fail_on_masked = True
        app = self.make_app()
        app._update_ai_providers_button()
        self.assertIn("revisar", app.ai_providers_btn.text())
        self.assertIn("No se pudo leer", app.ai_providers_btn.toolTip())

    def test_migration_runs_before_widget_preferences_and_survives_invalid_values(self):
        config_path = self.tmp / ".facilepub_config.json"
        config_path.write_text(
            json.dumps(
                {
                    "model_configs": {"Google": {"api_key": "clave-google-antes-1111"}},
                    "google_rate_delay": "valor-invalido",
                    "output_custom_dirs": ["a", "b", "c", "d", "e"],
                    "output_custom_enabled": [True, False, True],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        app = self.make_app()
        self.assertEqual(self.store.get("google"), "clave-google-antes-1111")
        data = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertNotIn("api_key", json.dumps(data, ensure_ascii=False))
        self.assertIn("Algunas preferencias", app._config_error_message or "")

    def test_migration_failure_to_clean_config_is_logged(self):
        config_path = self.tmp / ".facilepub_config.json"
        config_path.write_text(
            json.dumps(
                {"model_configs": {"Google": {"api_key": "clave-google-antes-2222"}}},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with mock.patch(
            "src.gui_pyside.os.replace", side_effect=OSError("disco lleno")
        ):
            app = self.make_app()
        self.assertEqual(self.store.get("google"), "clave-google-antes-2222")
        self.assertIn("No se pudo limpiar", app._config_error_message or "")
        self.assertNotIn("clave-google-antes-2222", app._config_error_message or "")
        # El archivo sigue con la clave porque no se pudo escribir; el aviso
        # queda registrado en la app.
        raw = config_path.read_text(encoding="utf-8")
        self.assertIn("clave-google-antes-2222", raw)

    def test_save_preferences_reports_write_failure(self):
        app = self.make_app()
        with mock.patch(
            "src.gui_pyside.os.replace", side_effect=OSError("sin permisos")
        ):
            ok = app.save_preferences()
            with self.assertRaises(RuntimeError):
                app._save_ai_provider_settings({"alibaba": {"base_url": "https://x.example"}})
        self.assertFalse(ok)
        self.assertIn("No se pudo guardar", app._config_error_message or "")

    def test_secret_store_failure_degrades_gracefully(self):
        with mock.patch.object(
            gui_pyside, "SecretStore", side_effect=RuntimeError("sin DPAPI")
        ):
            app = gui_pyside.App(secret_store=None)
            self.addCleanup(self._close_app, app)
            self.assertIsNone(app.secret_store)
            # El botón existe aunque el sistema no pueda crear el almacén.
            self.assertTrue(hasattr(app, "ai_providers_btn"))

    def test_config_never_writes_api_key_even_if_present(self):
        app = self.make_app()
        app.model_configs = {
            "Google": {"api_key": "clave-no-debe-escribirse-9999"},
            "LibreTranslate": {"url": "https://x.example"},
        }
        app.save_preferences()
        raw = (self.tmp / ".facilepub_config.json").read_text(encoding="utf-8")
        self.assertNotIn("clave-no-debe-escribirse-9999", raw)
        self.assertNotIn("api_key", raw)


if __name__ == "__main__":
    unittest.main()

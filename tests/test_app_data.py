"""Pruebas de selección de la carpeta de datos escribible."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import app_data


class AppDataDirTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="facilepub-appdata-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_usa_el_primer_candidato_escribible(self):
        not_writable = self.tmp / "soy_un_archivo"
        not_writable.write_text("x", encoding="utf-8")
        writable = self.tmp / "datos"
        chosen = app_data.resolve_app_data_dir([not_writable, writable])
        self.assertEqual(chosen, writable)
        self.assertEqual(list(writable.glob(".facilepub_write_probe_*")), [])

    def test_ningun_candidato_escribible_devuelve_carpeta_del_proyecto(self):
        not_writable = self.tmp / "soy_un_archivo"
        not_writable.write_text("x", encoding="utf-8")
        chosen = app_data.resolve_app_data_dir([not_writable])
        self.assertEqual(chosen, app_data.project_data_dir())

    def test_variable_de_entorno_es_el_primer_candidato(self):
        override = self.tmp / "override"
        with mock.patch.dict(
            os.environ, {app_data.ENV_DATA_DIR: str(override)}, clear=False
        ):
            candidates = app_data.default_candidate_dirs()
        self.assertEqual(candidates[0], override)

    def test_candidatos_por_defecto_y_deduplicacion(self):
        home = self.tmp / "home"
        local = self.tmp / "local"
        roaming = self.tmp / "roaming"
        with mock.patch.object(Path, "home", return_value=home), mock.patch.dict(
            os.environ,
            {
                app_data.ENV_DATA_DIR: "",
                "LOCALAPPDATA": str(local),
                "APPDATA": str(roaming),
            },
            clear=False,
        ):
            candidates = app_data.default_candidate_dirs()
        self.assertEqual(candidates[0], home)
        self.assertIn(local / app_data.APP_DIR_NAME, candidates)
        self.assertIn(roaming / app_data.APP_DIR_NAME, candidates)
        self.assertIn(app_data.project_data_dir(), candidates)
        self.assertEqual(len(candidates), len(set(candidates)))


if __name__ == "__main__":
    unittest.main()

"""Pruebas de fallo rápido ante permisos denegados al guardar secretos."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from src.secret_store import SecretStore, SecretStoreError


class _IdentityBackend:
    def protect(self, data: bytes) -> bytes:
        return data

    def unprotect(self, data: bytes) -> bytes:
        return data


class SecretStorePermissionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="facilepub-perm-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.path = self.tmp / "secrets.dat"
        self.store = SecretStore(self.path, backend=_IdentityBackend())

    def test_permission_denied_fails_fast_instead_of_retrying_forever(self):
        with mock.patch(
            "src.secret_store.os.open",
            side_effect=PermissionError(13, "Permiso denegado"),
        ):
            started = time.monotonic()
            with self.assertRaises(SecretStoreError) as ctx:
                self.store.set("deepseek", "sk-prueba-permiso")
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0)
        self.assertFalse(self.path.exists())
        self.assertNotIn("sk-prueba-permiso", str(ctx.exception))
        self.assertIn("No se pudo escribir el almacén", str(ctx.exception))

    def test_temp_name_collision_retries_a_bounded_number_of_times(self):
        with mock.patch(
            "src.secret_store.os.open",
            side_effect=FileExistsError(17, "Ya existe"),
        ) as open_mock:
            with self.assertRaises(SecretStoreError):
                self.store.set("deepseek", "sk-prueba-colision")
        self.assertEqual(open_mock.call_count, 16)
        self.assertFalse(self.path.exists())
        leftovers = list(self.tmp.glob("*.tmp"))
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()

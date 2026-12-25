"""Pruebas del almacén seguro de claves de API (``src.secret_store``).

Usan un backend falso reversible (XOR con flujo SHA-256) y directorios
temporales. No leen claves reales ni hacen llamadas de red. En Windows se
incluye además una prueba de round-trip real con DPAPI.
"""

import base64
import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import secret_store
from src.secret_store import SecretStore, SecretStoreError, WindowsDPAPIBackend

SECRET = "sk-prueba-NO-REAL-7f3a9c2e1b4d6f80c118"
SECRET_GEMINI = "gemini-prueba-NO-REAL-0011223344556677beef"
SECRET_ALIBABA = "sk-alibaba-prueba-NO-REAL-a1b2c3d4e5f60718293a"
SECRET_CORTO = "abc123"

_FILE_FORMAT = "facilepub-secrets"


class FakeBackend:
    """Backend reversible de pruebas: XOR con flujo SHA-256 y nonce aleatorio.

    No es criptografía real; solo permite ejercitar el almacén sin DPAPI.
    """

    MAGIC = b"FKB1"
    NONCE_SIZE = 16

    def __init__(self, seed: bytes = b"semilla-de-pruebas-no-secreta"):
        self.seed = seed
        self.protect_calls = 0
        self.unprotect_calls = 0

    def _stream(self, nonce: bytes, size: int) -> bytes:
        stream = bytearray()
        counter = 0
        while len(stream) < size:
            stream.extend(hashlib.sha256(self.seed + nonce + counter.to_bytes(4, "big")).digest())
            counter += 1
        return bytes(stream[:size])

    @staticmethod
    def _xor(data: bytes, stream: bytes) -> bytes:
        return bytes(a ^ b for a, b in zip(data, stream))

    def protect(self, data: bytes) -> bytes:
        self.protect_calls += 1
        raw = bytes(data)
        nonce = os.urandom(self.NONCE_SIZE)
        return self.MAGIC + nonce + self._xor(raw, self._stream(nonce, len(raw)))

    def unprotect(self, data: bytes) -> bytes:
        self.unprotect_calls += 1
        raw = bytes(data)
        if not raw.startswith(self.MAGIC) or len(raw) < len(self.MAGIC) + self.NONCE_SIZE:
            raise ValueError("blob falso inválido")
        nonce = raw[len(self.MAGIC) : len(self.MAGIC) + self.NONCE_SIZE]
        payload = raw[len(self.MAGIC) + self.NONCE_SIZE :]
        return self._xor(payload, self._stream(nonce, len(payload)))


class BackendFijo:
    """Devuelve siempre el payload indicado al descifrar (para validar contenido)."""

    def __init__(self, payload: bytes):
        self.payload = payload

    def protect(self, data: bytes) -> bytes:
        return b"blob-fijo"

    def unprotect(self, data: bytes) -> bytes:
        return self.payload


class BackendQueFalla:
    """Backend cuyos errores incluyen datos sensibles (para probar que no se filtran)."""

    def protect(self, data: bytes) -> bytes:
        raise RuntimeError(f"error simulado al cifrar: {data!r}")

    def unprotect(self, data: bytes) -> bytes:
        raise RuntimeError(f"error simulado al descifrar: {SECRET!r} {data!r}")


class _BaseSecretStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="facilepub-secretstore-")
        self.addCleanup(self._tmpdir.cleanup)
        self.tmp = Path(self._tmpdir.name)
        self.path = self.tmp / "secrets.dat"
        self.backend = FakeBackend()
        self.store = SecretStore(self.path, backend=self.backend)

    def _nombres_archivo(self):
        return sorted(p.name for p in self.tmp.iterdir())

    def _envelope(self, blob: bytes, *, version=1, fmt=_FILE_FORMAT) -> bytes:
        envelope = {
            "format": fmt,
            "version": version,
            "ciphertext": base64.b64encode(blob).decode("ascii"),
        }
        return json.dumps(envelope).encode("utf-8")

    def _escribir_corrupto(self, contenido: bytes) -> None:
        self.path.write_bytes(contenido)


class SecretStoreBasicoTests(_BaseSecretStoreTests):
    def test_round_trip_normaliza_nombre_y_valor(self):
        self.store.set("  DeepSeek  ", f"  {SECRET}  ")
        self.assertEqual(self.store.get("deepseek"), SECRET)
        self.assertEqual(self.store.get("  DEEPSEEK "), SECRET)
        self.assertTrue(self.store.has("DeepSeek"))
        self.assertEqual(self.store.names(), ["deepseek"])
        self.assertEqual(self.store.masked(" deepseek "), "••••c118")

        # Se recortan los espacios exteriores del valor, no los interiores.
        self.store.set("gemini", "  gemini clave interna  ")
        self.assertEqual(self.store.get("gemini"), "gemini clave interna")
        self.assertEqual(self.store.names(), ["deepseek", "gemini"])

    def test_valores_unicode(self):
        clave = "clave-áéíóú-中文-🔑"
        self.store.set("Proveedor-Ñandú", clave)
        self.assertEqual(self.store.get("proveedor-ñandú"), clave)
        otra = SecretStore(self.path, backend=FakeBackend())
        self.assertEqual(otra.get("proveedor-ñandú"), clave)
        self.assertEqual(otra.names(), ["proveedor-ñandú"])
        self.assertEqual(otra.masked("proveedor-ñandú"), "••••" + clave[-4:])

    def test_persistencia_entre_instancias_y_cambios_externos(self):
        self.store.set("deepseek", SECRET)
        otra = SecretStore(self.path, backend=FakeBackend())
        self.assertEqual(otra.get("deepseek"), SECRET)
        self.assertEqual(otra.names(), ["deepseek"])
        self.assertEqual(otra.masked("deepseek"), "••••c118")

        otra.set("gemini", SECRET_GEMINI)
        # La primera instancia detecta el cambio externo (tamaño/mtime) y recarga.
        self.assertEqual(self.store.names(), ["deepseek", "gemini"])
        self.assertEqual(self.store.get("gemini"), SECRET_GEMINI)

    def test_backend_con_otra_semilla_no_descifra_ni_sobrescribe(self):
        self.store.set("deepseek", SECRET)
        antes = self.path.read_bytes()
        otro = SecretStore(self.path, backend=FakeBackend(seed=b"otra-semilla"))
        with self.assertRaises(SecretStoreError):
            otro.get("deepseek")
        with self.assertRaises(SecretStoreError):
            otro.set("gemini", SECRET_GEMINI)
        self.assertEqual(self.path.read_bytes(), antes)
        self.assertEqual(self._nombres_archivo(), ["secrets.dat"])
        self.assertEqual(self.store.get("deepseek"), SECRET)

    def test_delete_has_names(self):
        self.store.set("alibaba", SECRET_ALIBABA)
        self.store.set("deepseek", SECRET)
        self.store.set("gemini", SECRET_GEMINI)
        self.assertEqual(self.store.names(), ["alibaba", "deepseek", "gemini"])
        self.assertTrue(self.store.has("deepseek"))

        self.assertTrue(self.store.delete(" DEEPSEEK "))
        self.assertFalse(self.store.has("deepseek"))
        self.assertIsNone(self.store.get("deepseek"))
        self.assertIsNone(self.store.masked("deepseek"))
        self.assertFalse(self.store.delete("deepseek"))
        self.assertEqual(self.store.names(), ["alibaba", "gemini"])
        self.assertTrue(self.path.exists())

        # Borrar la última clave elimina el archivo (decisión documentada).
        self.assertTrue(self.store.delete("alibaba"))
        self.assertTrue(self.store.delete("gemini"))
        self.assertFalse(self.path.exists())
        self.assertEqual(self._nombres_archivo(), [])
        self.assertEqual(SecretStore(self.path, backend=FakeBackend()).names(), [])

    def test_masked(self):
        self.store.set("deepseek", SECRET)
        self.store.set("gemini", SECRET_GEMINI)
        self.store.set("alibaba", SECRET_ALIBABA)
        self.store.set("corto", SECRET_CORTO)

        self.assertEqual(self.store.masked("deepseek"), "••••c118")
        self.assertEqual(len(self.store.masked("deepseek")), 8)
        self.assertEqual(self.store.masked("deepseek").count("•"), 4)
        self.assertEqual(self.store.masked("gemini"), "••••beef")
        self.assertEqual(self.store.masked("alibaba"), "••••293a")
        self.assertEqual(self.store.masked("corto"), "••••")
        self.assertIsNone(self.store.masked("inexistente"))

        for nombre, valor in (
            ("deepseek", SECRET),
            ("gemini", SECRET_GEMINI),
            ("alibaba", SECRET_ALIBABA),
            ("corto", SECRET_CORTO),
        ):
            with self.subTest(proveedor=nombre):
                enmascarado = self.store.masked(nombre)
                self.assertNotEqual(enmascarado, valor)
                self.assertNotIn(valor, enmascarado)
                self.assertTrue(enmascarado.startswith("••••"))
                if len(valor) >= 8:
                    self.assertEqual(enmascarado[4:], valor[-4:])
                    self.assertNotIn(valor[-6:], enmascarado)

    def test_masked_casos_limite(self):
        casos = {
            "abcdefgh": "••••efgh",
            "abcdefg": "••••",
            "abcd": "••••",
            "a": "••••",
            # El candidato coincidiría con la clave completa: solo viñetas.
            "••••abcd": "••••",
            "••••": "••••••••",
            "••••••••": "••••",
        }
        for valor, esperado in casos.items():
            with self.subTest(valor=valor):
                self.store.set("p", valor)
                enmascarado = self.store.masked("p")
                self.assertEqual(enmascarado, esperado)
                self.assertNotEqual(enmascarado, valor)

    def test_set_vacio_borra(self):
        self.store.set("deepseek", SECRET)
        self.store.set("gemini", SECRET_GEMINI)
        for vacio in ("", "   ", "\t\n", "\u00a0"):
            with self.subTest(valor=repr(vacio)):
                self.store.set("deepseek", SECRET)
                self.store.set("deepseek", vacio)
                self.assertFalse(self.store.has("deepseek"))
                self.assertIsNone(self.store.get("deepseek"))
                self.assertEqual(self.store.names(), ["gemini"])
                self.assertTrue(self.path.exists())

        self.store.set("gemini", "   ")
        self.assertFalse(self.path.exists())
        self.assertEqual(self._nombres_archivo(), [])

        # Un set vacío sobre un proveedor inexistente no crea archivo.
        self.store.set("nuevo", "")
        self.store.set("nuevo", " \t ")
        self.assertFalse(self.path.exists())
        self.assertEqual(self.store.names(), [])

    def test_ruta_por_defecto_y_personalizada(self):
        # No se escribe ni se lee el archivo real del usuario en esta prueba.
        por_defecto = SecretStore(backend=FakeBackend())
        self.assertEqual(por_defecto.path, Path.home() / ".facilepub_secrets.dat")
        self.assertIn("SecretStore", repr(por_defecto))

        personalizada = SecretStore(str(self.tmp / "otra.dat"), backend=FakeBackend())
        self.assertEqual(personalizada.path, self.tmp / "otra.dat")

    def test_backend_invalido(self):
        with self.assertRaises(TypeError):
            SecretStore(self.path, backend=object())
        solo_protect = type(
            "SoloProtect", (), {"protect": staticmethod(lambda data: data)}
        )()
        with self.assertRaises(TypeError):
            SecretStore(self.path, backend=solo_protect)
        self.assertFalse(self.path.exists())

    def test_nombres_invalidos(self):
        for malo in ("", "   ", "\t\n"):
            with self.subTest(nombre=repr(malo)):
                with self.assertRaises(ValueError):
                    self.store.get(malo)
                with self.assertRaises(ValueError):
                    self.store.has(malo)
                with self.assertRaises(ValueError):
                    self.store.masked(malo)
                with self.assertRaises(ValueError):
                    self.store.delete(malo)
                with self.assertRaises(ValueError):
                    self.store.set(malo, SECRET)
        with self.assertRaises(TypeError):
            self.store.get(None)
        with self.assertRaises(TypeError):
            self.store.set(None, SECRET)
        with self.assertRaises(TypeError):
            self.store.set("deepseek", None)
        self.assertFalse(self.path.exists())


class SecretStoreArchivoTests(_BaseSecretStoreTests):
    def test_archivo_sin_texto_plano(self):
        registros = {
            "deepseek": SECRET,
            "gemini": SECRET_GEMINI,
            "alibaba": SECRET_ALIBABA,
        }
        for nombre, valor in registros.items():
            self.store.set(nombre, valor)

        raw = self.path.read_bytes()
        self.assertTrue(raw.strip())
        envelope = json.loads(raw.decode("utf-8"))
        self.assertEqual(envelope["format"], _FILE_FORMAT)
        self.assertEqual(envelope["version"], 1)
        self.assertEqual(set(envelope), {"format", "version", "ciphertext"})
        blob = base64.b64decode(envelope["ciphertext"], validate=True)

        sondas = set()
        for valor in registros.values():
            sondas.update({valor, valor[:12], valor[12:24], valor[-12:], valor[-8:]})
        sondas.update({"sk-prueba", "gemini-prueba", "alibaba-prueba", "NO-REAL"})
        for sonda in sorted(sondas):
            with self.subTest(sonda=sonda):
                self.assertNotIn(sonda.encode("utf-8"), raw)
                self.assertNotIn(sonda.encode("utf-8"), blob)

    def test_sin_temporales_residuales(self):
        self.store.set("a", "clave-a-12345678")
        self.store.set("b", "clave-b-12345678")
        self.store.delete("a")
        self.assertEqual(self._nombres_archivo(), ["secrets.dat"])

        self.store.set("a", "clave-a-12345678")
        self.store.delete("b")
        self.store.delete("a")
        self.assertEqual(self._nombres_archivo(), [])

    def test_escritura_fallida_conserva_archivo_y_limpia_temporales(self):
        self.store.set("deepseek", SECRET)
        antes = self.path.read_bytes()

        with mock.patch(
            "src.secret_store.os.replace", side_effect=OSError(13, "fallo simulado")
        ):
            with self.assertRaises(SecretStoreError) as ctx:
                self.store.set("gemini", SECRET_GEMINI)

        self.assertNotIn(SECRET_GEMINI, str(ctx.exception))
        self.assertEqual(self.path.read_bytes(), antes)
        self.assertIsNone(self.store.get("gemini"))
        self.assertEqual(self.store.get("deepseek"), SECRET)
        self.assertEqual(self._nombres_archivo(), ["secrets.dat"])

        # Tras el fallo, la siguiente escritura funciona y persiste.
        self.store.set("gemini", SECRET_GEMINI)
        self.assertEqual(SecretStore(self.path, backend=FakeBackend()).get("gemini"), SECRET_GEMINI)
        self.assertEqual(self._nombres_archivo(), ["secrets.dat"])

    def test_archivo_corrupto_lanza_error_sin_sobrescribir(self):
        casos = [
            ("vacio", b""),
            ("texto_arbitrario", b"esto no es un almacen de secretos\n"),
            ("json_lista", b"[1, 2, 3]"),
            ("formato_desconocido", self._envelope(b"blob-x", fmt="otro")),
            ("version_no_soportada", self._envelope(b"blob-x", version=2)),
            ("version_texto", self._envelope(b"blob-x", version="1")),
            (
                "sin_ciphertext",
                json.dumps({"format": _FILE_FORMAT, "version": 1}).encode("utf-8"),
            ),
            (
                "base64_invalido",
                json.dumps(
                    {"format": _FILE_FORMAT, "version": 1, "ciphertext": "@@@no-base64@@@"}
                ).encode("utf-8"),
            ),
            (
                "ciphertext_no_texto",
                json.dumps({"format": _FILE_FORMAT, "version": 1, "ciphertext": 1234}).encode(
                    "utf-8"
                ),
            ),
            # Envelope válido, pero el blob no lo puede descifrar el backend.
            ("blob_no_descifrable", self._envelope(b"basura-no-cifrada")),
        ]
        for nombre, contenido in casos:
            with self.subTest(caso=nombre):
                self.path.write_bytes(contenido)
                store = SecretStore(self.path, backend=FakeBackend())
                operaciones = [
                    ("get", lambda: store.get("deepseek")),
                    ("has", lambda: store.has("deepseek")),
                    ("masked", lambda: store.masked("deepseek")),
                    ("names", lambda: store.names()),
                    ("set", lambda: store.set("gemini", SECRET_GEMINI)),
                    ("set_vacio", lambda: store.set("deepseek", "")),
                    ("delete", lambda: store.delete("deepseek")),
                ]
                for etiqueta, operacion in operaciones:
                    with self.subTest(caso=nombre, operacion=etiqueta):
                        with self.assertRaises(SecretStoreError) as ctx:
                            operacion()
                        self.assertNotIn(SECRET, str(ctx.exception))
                        self.assertNotIn(SECRET_GEMINI, str(ctx.exception))
                self.assertEqual(self.path.read_bytes(), contenido)
                self.assertEqual(self._nombres_archivo(), ["secrets.dat"])

    def test_archivo_corrupto_tras_cargar_se_detecta_sin_sobrescribir(self):
        self.store.set("deepseek", SECRET)
        self.assertEqual(self.store.get("deepseek"), SECRET)
        self.store.set("gemini", SECRET_GEMINI)

        corrupto = b"archivo corrupto escrito por fuera"
        self.path.write_bytes(corrupto)

        for operacion in (
            lambda: self.store.get("deepseek"),
            lambda: self.store.names(),
            lambda: self.store.delete("deepseek"),
            lambda: self.store.set("alibaba", SECRET_ALIBABA),
        ):
            with self.subTest(operacion=operacion):
                with self.assertRaises(SecretStoreError):
                    operacion()
        self.assertEqual(self.path.read_bytes(), corrupto)
        self.assertEqual(self._nombres_archivo(), ["secrets.dat"])

    def test_contenido_descifrado_invalido(self):
        payloads = {
            "no_json": b"esto no es json",
            "json_lista": b"[]",
            "json_null": b"null",
            "valor_no_texto": json.dumps({"deepseek": 123}).encode("utf-8"),
            "nombre_vacio": json.dumps({"   ": "clave"}).encode("utf-8"),
            "valor_vacio": json.dumps({"deepseek": "   "}).encode("utf-8"),
            "duplicado_normalizado": json.dumps({"DeepSeek": "a", "deepseek": "b"}).encode(
                "utf-8"
            ),
        }
        for nombre, payload in payloads.items():
            with self.subTest(caso=nombre):
                self.path.write_bytes(self._envelope(b"blob-fijo"))
                store = SecretStore(self.path, backend=BackendFijo(payload))
                with self.assertRaises(SecretStoreError) as ctx:
                    store.get("deepseek")
                self.assertNotIn(SECRET, str(ctx.exception))
                self.assertEqual(self.path.read_bytes(), self._envelope(b"blob-fijo"))

    def test_contenido_descifrado_se_normaliza_al_cargar(self):
        payload = json.dumps(
            {" DeepSeek ": "  clave-xyz-1234  ", "GEMINI": "clave-gemini-5678"}
        ).encode("utf-8")
        self.path.write_bytes(self._envelope(b"blob-fijo"))
        store = SecretStore(self.path, backend=BackendFijo(payload))
        self.assertEqual(store.names(), ["deepseek", "gemini"])
        self.assertEqual(store.get("deepseek"), "clave-xyz-1234")
        self.assertEqual(store.get("gemini"), "clave-gemini-5678")

    def test_repr_no_incluye_secretos_ni_carga_el_archivo(self):
        self.store.set("deepseek", SECRET)
        self.store.set("gemini", SECRET_GEMINI)
        for texto in (repr(self.store), str(self.store), f"{self.store!r}"):
            self.assertNotIn(SECRET, texto)
            self.assertNotIn(SECRET_GEMINI, texto)
            self.assertIn("SecretStore", texto)

        inexistente = SecretStore(self.tmp / "no-existe.dat", backend=FakeBackend())
        self.assertIn("SecretStore", repr(inexistente))
        self.assertFalse((self.tmp / "no-existe.dat").exists())

    def test_excepciones_no_incluyen_secretos(self):
        store = SecretStore(self.path, backend=BackendQueFalla())

        with self.assertRaises(SecretStoreError) as ctx:
            store.set("deepseek", SECRET)
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertNotIn(SECRET, repr(ctx.exception))
        self.assertIsNone(ctx.exception.__cause__)
        self.assertIsNone(ctx.exception.__context__)
        self.assertFalse(self.path.exists())
        self.assertEqual(self._nombres_archivo(), [])

        self.path.write_bytes(self._envelope(b"blob-cualquiera"))
        with self.assertRaises(SecretStoreError) as ctx:
            store.get("deepseek")
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertNotIn("error simulado", str(ctx.exception))
        self.assertIsNone(ctx.exception.__cause__)
        self.assertIsNone(ctx.exception.__context__)
        self.assertEqual(self.path.read_bytes(), self._envelope(b"blob-cualquiera"))

    def test_sin_salida_en_consola(self):
        salida = io.StringIO()
        errores = io.StringIO()
        with contextlib.redirect_stdout(salida), contextlib.redirect_stderr(errores):
            self.store.set("deepseek", SECRET)
            self.store.set("gemini", SECRET_GEMINI)
            self.store.get("deepseek")
            self.store.has("deepseek")
            self.store.masked("deepseek")
            self.store.names()
            self.store.delete("deepseek")
            self.path.write_bytes(b"corrupto")
            with self.assertRaises(SecretStoreError):
                self.store.get("gemini")
            with self.assertRaises(SecretStoreError):
                self.store.set("alibaba", SECRET_ALIBABA)
        self.assertEqual(salida.getvalue(), "")
        self.assertEqual(errores.getvalue(), "")


class SecretStoreSinBackendTests(_BaseSecretStoreTests):
    def test_sin_backend_por_defecto_falla_sin_escribir(self):
        ruta = self.tmp / "sin-backend" / "secrets.dat"
        with mock.patch.object(secret_store, "_create_default_backend", return_value=None):
            store = SecretStore(ruta)
            operaciones = {
                "get": lambda: store.get("deepseek"),
                "has": lambda: store.has("deepseek"),
                "masked": lambda: store.masked("deepseek"),
                "names": lambda: store.names(),
                "set": lambda: store.set("deepseek", SECRET),
                "set_vacio": lambda: store.set("deepseek", ""),
                "delete": lambda: store.delete("deepseek"),
            }
            for etiqueta, operacion in operaciones.items():
                with self.subTest(operacion=etiqueta):
                    with self.assertRaises(SecretStoreError) as ctx:
                        operacion()
                    self.assertIn("backend", str(ctx.exception).lower())
                    self.assertNotIn(SECRET, str(ctx.exception))
            self.assertFalse(ruta.exists())
            self.assertFalse(ruta.parent.exists())
            self.assertIn("SecretStore", repr(store))


@unittest.skipUnless(os.name == "nt", "DPAPI solo está disponible en Windows")
class DPAPITests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="facilepub-secretstore-dpapi-")
        self.addCleanup(self._tmpdir.cleanup)
        self.tmp = Path(self._tmpdir.name)
        self.path = self.tmp / "secrets.dat"

    def test_roundtrip_real_con_dpapi(self):
        secreto = "cadena-de-prueba-no-real-dpapi-9a8b7c6d5e4f"
        store = SecretStore(self.path)
        store.set("deepseek", secreto)
        store.set("gemini", SECRET_GEMINI)

        raw = self.path.read_bytes()
        self.assertTrue(raw.strip())
        envelope = json.loads(raw.decode("utf-8"))
        self.assertEqual(envelope["format"], _FILE_FORMAT)
        self.assertEqual(envelope["version"], 1)
        blob = base64.b64decode(envelope["ciphertext"], validate=True)
        sondas = (
            "cadena-de-prueba-no-real-dpapi-9a8b7c6d5e4f",
            "cadena-de-prueba",
            "9a8b7c6d5e4f",
            SECRET_GEMINI,
            "0011223344556677beef",
            "NO-REAL",
        )
        for sonda in sondas:
            with self.subTest(sonda=sonda):
                self.assertNotIn(sonda.encode("utf-8"), raw)
                self.assertNotIn(sonda.encode("utf-8"), blob)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["secrets.dat"])

        otra = SecretStore(self.path)
        self.assertEqual(otra.get("deepseek"), secreto)
        self.assertEqual(otra.get("gemini"), SECRET_GEMINI)
        self.assertEqual(otra.names(), ["deepseek", "gemini"])
        self.assertEqual(otra.masked("deepseek"), "••••" + secreto[-4:])

        self.assertTrue(otra.delete("deepseek"))
        tercera = SecretStore(self.path)
        self.assertFalse(tercera.has("deepseek"))
        self.assertEqual(tercera.get("gemini"), SECRET_GEMINI)
        tercera.set("gemini", "")
        self.assertFalse(self.path.exists())
        self.assertEqual(SecretStore(self.path).names(), [])

    def test_backend_dpapi_directo(self):
        backend = WindowsDPAPIBackend()
        datos = b"datos-de-prueba-no-reales \x00\x01\xff"
        blob = backend.protect(datos)
        self.assertNotEqual(blob, datos)
        self.assertNotIn(b"datos-de-prueba", blob)
        self.assertEqual(backend.unprotect(blob), datos)

        alterado = bytearray(blob)
        alterado[-1] ^= 0x01
        with self.assertRaises(SecretStoreError):
            backend.unprotect(bytes(alterado))
        with self.assertRaises(SecretStoreError):
            backend.unprotect(b"esto-no-es-un-blob-dpapi")
        with self.assertRaises(SecretStoreError):
            backend.protect("no son bytes")


if __name__ == "__main__":
    unittest.main()

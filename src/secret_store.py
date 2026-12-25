"""Almacén seguro de claves de API de FacilEpub.

El almacén persiste un mapeo ``{proveedor: clave}`` cifrado. En Windows usa
DPAPI (ámbito del usuario actual, sin interfaz de usuario y con una entropía
fija de la aplicación). En otras plataformas exige inyectar un backend con
``protect(data)``/``unprotect(data)``; si no se inyecta, las operaciones fallan
con :class:`SecretStoreError` en lugar de guardar texto plano.

Formato del archivo (UTF-8, JSON)::

    {"format": "facilepub-secrets", "version": 1, "ciphertext": "<base64>"}

``ciphertext`` es el base64 del blob que devuelve ``backend.protect``. El blob
contiene, cifrado, un objeto JSON con las claves por proveedor. La escritura es
atómica (temporal en el mismo directorio y ``os.replace``). Si el archivo no se
puede leer, descifrar o validar, se lanza :class:`SecretStoreError` y no se
sobrescribe: un archivo dañado nunca se interpreta como un almacén vacío.

Decisiones de la API:

* Los nombres de proveedor se normalizan con ``strip().lower()``.
* Los valores se guardan sin espacios en los extremos. Un valor vacío o solo
  con espacios borra la entrada (``set(proveedor, "")`` equivale a ``delete``).
* Si se borra la última entrada, se elimina el archivo del almacén.
* ``masked`` muestra solo los últimos 4 caracteres cuando la clave tiene 8 o
  más; en claves cortas muestra únicamente viñetas. Nunca devuelve la clave
  completa.
* Las excepciones y ``repr`` no incluyen claves. No se imprime ni se registra
  nada.
* La carga es perezosa y se refresca si el archivo cambia fuera de la instancia
  (se compara tamaño y ``mtime``). No hay bloqueo entre procesos.

Uso típico::

    store = SecretStore()
    store.set("deepseek", api_key)
    clave = store.get("deepseek")
    store.delete("deepseek")
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import threading
from pathlib import Path
from typing import Callable, Optional, Protocol

__all__ = ["SecretBackend", "SecretStore", "SecretStoreError", "WindowsDPAPIBackend"]

DEFAULT_SECRETS_FILENAME = ".facilepub_secrets.dat"

_FILE_FORMAT = "facilepub-secrets"
_FILE_VERSION = 1

_MASK_PREFIX = "••••"
_MASK_VISIBLE_CHARS = 4
_MASK_MIN_LENGTH = 8

_DPAPI_ENTROPY = b"FacileEpub.SecretStore.dpapi.v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01

_DpapiFunction = Callable[[bytes], bytes]
_dpapi_protect: Optional[_DpapiFunction] = None
_dpapi_unprotect: Optional[_DpapiFunction] = None
_DPAPI_LOCK = threading.Lock()


class SecretStoreError(RuntimeError):
    """Error del almacén seguro de secretos.

    Los mensajes nunca incluyen claves ni el contenido descifrado del almacén.
    """


class SecretBackend(Protocol):
    """Protocolo de un backend de cifrado inyectable."""

    def protect(self, data: bytes) -> bytes:
        """Devuelve una versión cifrada de ``data``."""

    def unprotect(self, data: bytes) -> bytes:
        """Devuelve los datos originales a partir de un blob de ``protect``."""


def _normalize_provider(provider: str) -> str:
    """Normaliza el nombre del proveedor: sin espacios exteriores y en minúsculas."""
    if not isinstance(provider, str):
        raise TypeError("El nombre del proveedor debe ser una cadena de texto.")
    name = provider.strip().lower()
    if not name:
        raise ValueError("El nombre del proveedor no puede estar vacío.")
    return name


def _validate_backend(backend: object) -> SecretBackend:
    """Comprueba que un backend inyectado expone ``protect`` y ``unprotect``."""
    if not callable(getattr(backend, "protect", None)) or not callable(
        getattr(backend, "unprotect", None)
    ):
        raise TypeError("El backend debe exponer protect(data) y unprotect(data).")
    return backend  # type: ignore[return-value]


def _build_dpapi_functions() -> tuple[_DpapiFunction, _DpapiFunction]:
    """Construye las funciones de DPAPI de Windows (ámbito de usuario).

    Se usa ``CryptProtectData``/``CryptUnprotectData`` de ``crypt32`` con
    ``CRYPTPROTECT_UI_FORBIDDEN`` (sin diálogos), sin el flag de máquina local
    (ámbito del usuario actual) y con una entropía fija de la aplicación.
    """
    if os.name != "nt":  # pragma: no cover - solo se ejecuta en Windows
        raise SecretStoreError("DPAPI solo está disponible en Windows.")

    import ctypes
    from ctypes import wintypes

    class _DataBlob(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_char)),
        ]

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    def _input_blob(data: bytes):
        # create_string_buffer añade un NUL; cbData limita la longitud real.
        buffer = ctypes.create_string_buffer(data)
        blob = _DataBlob()
        blob.cbData = len(data)
        blob.pbData = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))
        return buffer, blob

    def _free_output(blob: _DataBlob) -> None:
        if blob.pbData:
            kernel32.LocalFree(ctypes.cast(blob.pbData, ctypes.c_void_p))
            blob.pbData = ctypes.POINTER(ctypes.c_char)()
            blob.cbData = 0

    def protect(data: bytes) -> bytes:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise SecretStoreError("DPAPI solo puede cifrar datos binarios.")
        raw = bytes(data)
        # La tupla mantiene vivos los buffers durante la llamada a DPAPI.
        buffers = (_input_blob(_DPAPI_ENTROPY), _input_blob(raw))
        entropy_blob = buffers[0][1]
        input_blob = buffers[1][1]
        output_blob = _DataBlob()
        ok = crypt32.CryptProtectData(
            ctypes.byref(input_blob),
            None,
            ctypes.byref(entropy_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(output_blob),
        )
        del buffers  # ya no se necesitan tras la llamada a DPAPI
        if not ok:
            code = ctypes.get_last_error()
            raise SecretStoreError(f"DPAPI no pudo cifrar los datos (código de Windows {code}).")
        try:
            if not output_blob.pbData or output_blob.cbData == 0:
                raise SecretStoreError("DPAPI devolvió un resultado vacío.")
            return ctypes.string_at(output_blob.pbData, output_blob.cbData)
        finally:
            _free_output(output_blob)

    def unprotect(data: bytes) -> bytes:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise SecretStoreError("DPAPI solo puede descifrar datos binarios.")
        raw = bytes(data)
        if not raw:
            raise SecretStoreError("DPAPI no puede descifrar datos vacíos.")
        # La tupla mantiene vivos los buffers durante la llamada a DPAPI.
        buffers = (_input_blob(_DPAPI_ENTROPY), _input_blob(raw))
        entropy_blob = buffers[0][1]
        input_blob = buffers[1][1]
        output_blob = _DataBlob()
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(input_blob),
            None,
            ctypes.byref(entropy_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(output_blob),
        )
        del buffers  # ya no se necesitan tras la llamada a DPAPI
        if not ok:
            code = ctypes.get_last_error()
            raise SecretStoreError(f"DPAPI no pudo descifrar los datos (código de Windows {code}).")
        try:
            if not output_blob.pbData or output_blob.cbData == 0:
                raise SecretStoreError("DPAPI devolvió un resultado vacío.")
            return ctypes.string_at(output_blob.pbData, output_blob.cbData)
        finally:
            _free_output(output_blob)

    return protect, unprotect


def _get_dpapi_functions() -> tuple[_DpapiFunction, _DpapiFunction]:
    """Devuelve las funciones DPAPI, cargándolas una sola vez."""
    global _dpapi_protect, _dpapi_unprotect
    protect_fn = _dpapi_protect
    unprotect_fn = _dpapi_unprotect
    if protect_fn is not None and unprotect_fn is not None:
        return protect_fn, unprotect_fn
    with _DPAPI_LOCK:
        if _dpapi_protect is None or _dpapi_unprotect is None:
            _dpapi_protect, _dpapi_unprotect = _build_dpapi_functions()
        return _dpapi_protect, _dpapi_unprotect


class WindowsDPAPIBackend:
    """Backend por defecto: DPAPI de Windows con ámbito del usuario actual."""

    def protect(self, data: bytes) -> bytes:
        protect_fn, _ = _get_dpapi_functions()
        return protect_fn(data)

    def unprotect(self, data: bytes) -> bytes:
        _, unprotect_fn = _get_dpapi_functions()
        return unprotect_fn(data)


def _create_default_backend() -> Optional[SecretBackend]:
    """Devuelve el backend DPAPI en Windows y ``None`` en otras plataformas."""
    if os.name == "nt":
        return WindowsDPAPIBackend()
    return None


def _protect_payload(backend: SecretBackend, payload: bytes) -> bytes:
    """Cifra el payload con el backend; cualquier fallo se vuelve genérico."""
    try:
        protected = backend.protect(payload)
    except Exception:
        protected = None
    if protected is None:
        raise SecretStoreError("No se pudo cifrar el almacén de secretos.")
    if not isinstance(protected, (bytes, bytearray, memoryview)):
        raise SecretStoreError("El backend de cifrado devolvió un tipo no válido.")
    blob = bytes(protected)
    if not blob:
        raise SecretStoreError("El backend de cifrado devolvió un resultado vacío.")
    return blob


def _unprotect_payload(backend: SecretBackend, blob: bytes) -> bytes:
    """Descifra el blob con el backend; cualquier fallo se vuelve genérico."""
    try:
        payload = backend.unprotect(blob)
    except Exception:
        payload = None
    if payload is None:
        raise SecretStoreError(
            "No se pudo descifrar el almacén de secretos: el archivo puede estar dañado "
            "o pertenecer a otro usuario o equipo."
        )
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise SecretStoreError("El backend de descifrado devolvió un tipo no válido.")
    return bytes(payload)


def _encode_payload(data: dict[str, str]) -> bytes:
    """Serializa el mapeo de secretos a UTF-8 (destino: cifrado)."""
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _parse_payload(payload: bytes) -> dict[str, str]:
    """Valida y normaliza el contenido descifrado del almacén."""
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        decoded = None
    if not isinstance(decoded, dict):
        raise SecretStoreError("El contenido descifrado del almacén de secretos no es válido.")
    data: dict[str, str] = {}
    for raw_name, raw_value in decoded.items():
        if not isinstance(raw_name, str) or not isinstance(raw_value, str):
            raise SecretStoreError(
                "El contenido descifrado del almacén de secretos tiene entradas no válidas."
            )
        name = raw_name.strip().lower()
        value = raw_value.strip()
        if not name or not value:
            raise SecretStoreError(
                "El contenido descifrado del almacén de secretos tiene entradas vacías no válidas."
            )
        if name in data:
            raise SecretStoreError(
                "El contenido descifrado del almacén de secretos tiene proveedores duplicados."
            )
        data[name] = value
    return data


def _encode_envelope(blob: bytes) -> bytes:
    """Construye el archivo JSON con el blob cifrado en base64."""
    envelope = {
        "format": _FILE_FORMAT,
        "version": _FILE_VERSION,
        "ciphertext": base64.b64encode(blob).decode("ascii"),
    }
    return (
        json.dumps(envelope, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode("utf-8")


def _parse_envelope(raw: bytes) -> bytes:
    """Valida el archivo y devuelve el blob cifrado; nunca incluye su contenido en errores."""
    try:
        envelope = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        envelope = None
    if not isinstance(envelope, dict):
        raise SecretStoreError(
            "El archivo del almacén de secretos está corrupto o no tiene un formato válido."
        )
    if envelope.get("format") != _FILE_FORMAT:
        raise SecretStoreError(
            "El archivo no es un almacén de secretos de FacilEpub o está corrupto."
        )
    version = envelope.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != _FILE_VERSION:
        raise SecretStoreError(
            "El archivo del almacén de secretos usa una versión no soportada o está corrupto."
        )
    ciphertext = envelope.get("ciphertext")
    if not isinstance(ciphertext, str) or not ciphertext:
        raise SecretStoreError(
            "El archivo del almacén de secretos está corrupto: falta el bloque cifrado."
        )
    try:
        blob = base64.b64decode(ciphertext.encode("ascii"), validate=True)
    except (binascii.Error, ValueError):
        blob = b""
    if not blob:
        raise SecretStoreError(
            "El archivo del almacén de secretos está corrupto: el bloque cifrado no es "
            "base64 válido."
        )
    return blob


def _mask_secret(value: str) -> str:
    """Enmascara una clave mostrando como máximo sus últimos 4 caracteres.

    Si el resultado coincidiera con la clave completa (caso patológico, p. ej.
    una clave formada por viñetas), se devuelven solo viñetas.
    """
    if len(value) >= _MASK_MIN_LENGTH:
        candidate = _MASK_PREFIX + value[-_MASK_VISIBLE_CHARS:]
        if candidate != value:
            return candidate
    if value == _MASK_PREFIX:
        return _MASK_PREFIX * 2
    return _MASK_PREFIX


class SecretStore:
    """Almacén persistente de claves de API por proveedor.

    Parámetros
    ----------
    path:
        Ruta del archivo del almacén. Por defecto
        ``Path.home() / ".facilepub_secrets.dat"``. El llamador puede pasar otra
        ruta (por ejemplo, la carpeta de datos de la aplicación).
    backend:
        Objeto con ``protect(data: bytes) -> bytes`` y
        ``unprotect(data: bytes) -> bytes``. Si es ``None``, en Windows se usa
        DPAPI de ámbito de usuario; en otras plataformas no hay backend y las
        operaciones que lean o escriban lanzan :class:`SecretStoreError`.

    La instancia es segura para uso concurrente dentro del mismo proceso
    (``RLock``) y carga el archivo de forma perezosa. Los datos descifrados se
    mantienen en memoria solo mientras vive la instancia.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        backend: SecretBackend | None = None,
    ) -> None:
        if path is None:
            self._path = Path.home() / DEFAULT_SECRETS_FILENAME
        else:
            self._path = Path(path).expanduser()
        if backend is None:
            self._backend: Optional[SecretBackend] = _create_default_backend()
        else:
            self._backend = _validate_backend(backend)
        self._data: Optional[dict[str, str]] = None
        self._signature: Optional[tuple[int, int]] = None
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        """Ruta del archivo del almacén (no implica que el archivo exista)."""
        return self._path

    def __repr__(self) -> str:
        # No se cargan ni se muestran datos del almacén.
        return f"<SecretStore path={str(self._path)!r}>"

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def get(self, provider: str) -> Optional[str]:
        """Devuelve la clave del proveedor o ``None`` si no está guardada."""
        name = _normalize_provider(provider)
        with self._lock:
            return self._ensure_loaded().get(name)

    def set(self, provider: str, value: str) -> None:
        """Guarda ``value`` para ``provider``.

        Un valor vacío o compuesto solo por espacios borra la entrada, igual que
        :meth:`delete`. El valor se guarda sin espacios en los extremos.
        """
        name = _normalize_provider(provider)
        if not isinstance(value, str):
            raise TypeError("El valor de la clave debe ser una cadena de texto.")
        clean_value = value.strip()
        with self._lock:
            if not clean_value:
                self._remove(name)
                return
            data = self._ensure_loaded()
            updated = dict(data)
            updated[name] = clean_value
            self._write_mapping(updated)
            self._data = updated
            self._signature = self._signature_after_write()

    def delete(self, provider: str) -> bool:
        """Borra la clave del proveedor; devuelve ``True`` si existía."""
        name = _normalize_provider(provider)
        with self._lock:
            return self._remove(name)

    def has(self, provider: str) -> bool:
        """Indica si hay una clave guardada para el proveedor."""
        name = _normalize_provider(provider)
        with self._lock:
            return name in self._ensure_loaded()

    def names(self) -> list[str]:
        """Lista ordenada de los proveedores con clave guardada."""
        with self._lock:
            return sorted(self._ensure_loaded())

    def masked(self, provider: str) -> Optional[str]:
        """Devuelve una vista enmascarada de la clave, o ``None`` si no existe.

        Para claves de 8 o más caracteres muestra ``••••`` seguido de los
        últimos 4; para claves más cortas muestra solo ``••••``. Nunca devuelve
        la clave completa.
        """
        name = _normalize_provider(provider)
        with self._lock:
            value = self._ensure_loaded().get(name)
        if value is None:
            return None
        return _mask_secret(value)

    # ------------------------------------------------------------------
    # Carga y persistencia
    # ------------------------------------------------------------------
    def _require_backend(self) -> SecretBackend:
        backend = self._backend
        if backend is None:
            raise SecretStoreError(
                "No hay backend de cifrado disponible. El almacén seguro usa DPAPI de "
                "Windows o un backend inyectado con protect(data) y unprotect(data); "
                "no se guardará texto plano."
            )
        return backend

    def _file_signature(self) -> Optional[tuple[int, int]]:
        """Firma (mtime_ns, tamaño) del archivo, o ``None`` si no existe."""
        try:
            info = self._path.stat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise SecretStoreError(
                f"No se pudo consultar el almacén de secretos en {self._path}: "
                f"{exc.strerror or type(exc).__name__}."
            ) from None
        return (info.st_mtime_ns, info.st_size)

    def _ensure_loaded(self) -> dict[str, str]:
        """Carga el archivo si hace falta y refresca si cambió fuera de la instancia."""
        self._require_backend()
        if self._data is not None and self._file_signature() == self._signature:
            return self._data
        data, signature = self._load_from_disk()
        self._data = data
        self._signature = signature
        return data

    def _load_from_disk(self) -> tuple[dict[str, str], Optional[tuple[int, int]]]:
        try:
            raw = self._path.read_bytes()
        except FileNotFoundError:
            return {}, None
        except OSError as exc:
            raise SecretStoreError(
                f"No se pudo leer el almacén de secretos en {self._path}: "
                f"{exc.strerror or type(exc).__name__}."
            ) from None
        blob = _parse_envelope(raw)
        backend = self._require_backend()
        payload = _unprotect_payload(backend, blob)
        data = _parse_payload(payload)
        signature = self._file_signature()
        if signature is None:
            # El archivo desapareció entre la lectura y la comprobación.
            return {}, None
        return data, signature

    def _signature_after_write(self) -> Optional[tuple[int, int]]:
        try:
            return self._file_signature()
        except SecretStoreError:
            return None

    def _write_mapping(self, data: dict[str, str]) -> None:
        backend = self._require_backend()
        payload = _encode_payload(data)
        blob = _protect_payload(backend, payload)
        self._atomic_write(_encode_envelope(blob))

    def _create_temp_file(self, parent: Path) -> tuple[int, str]:
        """Crea un temporal único con reintentos acotados.

        No se usa ``tempfile.mkstemp``: en Windows, si el directorio rechaza
        la escritura (por ejemplo, por una política de seguridad) pero
        ``os.access`` dice que es escribible, su bucle interno de reintentos
        puede tardar millones de intentos. Aquí cualquier error de permisos
        se propaga de inmediato.
        """
        for _ in range(16):
            tmp_name = parent / (
                f".{self._path.name}.{os.getpid()}.{os.urandom(8).hex()}.tmp"
            )
            try:
                fd = os.open(tmp_name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                return fd, str(tmp_name)
            except FileExistsError:
                continue
        raise OSError("No se pudo crear un archivo temporal único")

    def _atomic_write(self, content: bytes) -> None:
        """Escribe en un temporal del mismo directorio y lo reemplaza atómicamente."""
        parent = self._path.parent
        tmp_name: Optional[str] = None
        fd: Optional[int] = None
        try:
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp_name = self._create_temp_file(parent)
            handle = os.fdopen(fd, "wb")
            fd = None  # el descriptor pasa a ser propiedad de handle
            with handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
            os.replace(tmp_name, self._path)
            tmp_name = None
        except OSError as exc:
            raise SecretStoreError(
                f"No se pudo escribir el almacén de secretos en {self._path}: "
                f"{exc.strerror or type(exc).__name__}."
            ) from None
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _unlink_store(self) -> None:
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise SecretStoreError(
                f"No se pudo eliminar el almacén de secretos en {self._path}: "
                f"{exc.strerror or type(exc).__name__}."
            ) from None

    def _remove(self, name: str) -> bool:
        data = self._ensure_loaded()
        if name not in data:
            return False
        remaining = dict(data)
        del remaining[name]
        if remaining:
            self._write_mapping(remaining)
            self._data = remaining
            self._signature = self._signature_after_write()
        else:
            self._unlink_store()
            self._data = {}
            self._signature = None
        return True

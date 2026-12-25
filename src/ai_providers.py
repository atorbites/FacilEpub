"""Clientes HTTP para los proveedores de IA por API del Hito 1.

Proveedores soportados
----------------------
* **DeepSeek** y **Alibaba Cloud (Qwen)**: API compatible con OpenAI
  (``POST {base_url}/chat/completions`` y ``GET {base_url}/models``). La clave
  viaja en la cabecera ``Authorization: Bearer ...``.
* **Gemini**: API REST de Google
  (``POST {base_url}/models/{model}:generateContent`` y
  ``GET {base_url}/models``). La clave viaja **solo** en la cabecera
  ``x-goog-api-key``; nunca se añade a la URL ni a la query.

Comportamiento común
--------------------
* Sin streaming ni reintentos en el cliente: ``AIProviderError.retryable``
  indica si el fallo es potencialmente transitorio para que el llamador decida.
  El orquestador de novela ligera aplica reintentos acotados.
* Los errores HTTP usan el mensaje estructurado ``error.message`` de la
  respuesta (si existe), se sanean (se redacta la clave si apareciera), se
  colapsan espacios y se truncan. Nunca se incluyen cabeceras, la clave ni el
  cuerpo completo de la petición o de la respuesta.
* Los errores de red también se sanean y se truncan.
* ``timeout`` es configurable por cliente y se aplica a cada petición.
* ``Usage.cached_input_tokens`` es un subconjunto de ``input_tokens``.
  En DeepSeek y Alibaba, ``output_tokens`` es ``completion_tokens`` (que ya
  incluye los tokens de razonamiento). En Gemini, ``output_tokens`` es
  ``candidatesTokenCount`` y ``reasoning_tokens`` es ``thoughtsTokenCount``;
  como Gemini factura los pensamientos como salida, para estimar coste con
  thinking activado hay que sumar ``reasoning_tokens`` a ``output_tokens``.
* La API key se guarda en el atributo privado ``_api_key`` y no se muestra en
  ``repr``, en ``str`` ni en los mensajes de error.
"""

from __future__ import annotations

from dataclasses import dataclass
import http
import math
import time
from typing import Any, Optional
from urllib.parse import quote, urlsplit

import requests

try:  # ejecución como paquete (src.ai_providers) o directa (python src/ai_providers.py)
    from .ai_catalog import ProviderSpec, get_provider
except ImportError:  # pragma: no cover - modo script
    from ai_catalog import ProviderSpec, get_provider


DEFAULT_TIMEOUT = 120
ERROR_MESSAGE_LIMIT = 300
_ALLOWED_MESSAGE_ROLES = frozenset({"system", "user", "assistant"})
_RETRYABLE_HTTP_STATUS = frozenset({408, 409, 425, 429})
_GEMINI_MODELS_PREFIX = "models/"


class AIProviderError(Exception):
    """Error de comunicación o de configuración con un proveedor de IA.

    ``status_code`` es el código HTTP cuando existe; ``retryable`` indica si el
    fallo es potencialmente transitorio (timeout, conexión, 408/409/425/429 o
    5xx). El mensaje nunca contiene la API key ni cabeceras de la petición.
    """

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


class AIProviderConfigError(AIProviderError):
    """Configuración inválida: proveedor, clave, URL base, timeout o parámetros."""


@dataclass(frozen=True)
class Usage:
    """Consumo de tokens de una respuesta."""

    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass(frozen=True)
class AIResponse:
    """Respuesta normalizada de un proveedor."""

    provider: str
    model: str
    text: str
    usage: Usage
    latency_s: float


def _clean_error_text(
    text: Any,
    *,
    secret: str = "",
    limit: int = ERROR_MESSAGE_LIMIT,
) -> str:
    """Colapsa espacios, redacta la clave y trunca un texto de error."""
    value = " ".join(str(text).split())
    if secret:
        value = value.replace(secret, "[redacted]")
        encoded = quote(secret, safe="")
        if encoded != secret:
            value = value.replace(encoded, "[redacted]")
    if len(value) > limit:
        value = value[: limit - 3].rstrip() + "..."
    return value


def _extract_error_detail(payload: Any) -> str:
    """Extrae el mensaje de error estructurado sin volcar el payload."""
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            for key in ("message", "msg", "detail"):
                value = error.get(key)
                if isinstance(value, str) and value.strip():
                    return value
            return ""
        if isinstance(error, str) and error.strip():
            return error
        for key in ("message", "msg", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return ""
    if isinstance(payload, str):
        return payload
    return ""


def _http_error_message(label: str, status: int, detail: str) -> str:
    try:
        phrase = http.HTTPStatus(status).phrase
    except ValueError:
        phrase = ""
    status_text = f"HTTP {status}" + (f" {phrase}" if phrase else "")
    prefix = f"Error de la API de {label} ({status_text})"
    return f"{prefix}: {detail}" if detail else prefix


def _is_retryable_status(status: int) -> bool:
    return status in _RETRYABLE_HTTP_STATUS or 500 <= status <= 599


def _int_or_zero(value: Any) -> int:
    """Convierte un contador de usage a entero no negativo (0 si falta)."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        try:
            return max(0, int(value))
        except (OverflowError, ValueError):
            return 0
    if isinstance(value, str):
        try:
            return max(0, int(value.strip()))
        except ValueError:
            return 0
    return 0


def _require_dict(payload: Any, label: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise AIProviderError(
            f"Respuesta inesperada de {label}: se esperaba un objeto JSON."
        )
    return payload


def _validate_api_key(api_key: Any, spec: ProviderSpec) -> str:
    if not isinstance(api_key, str):
        raise AIProviderConfigError(
            f"La API key de {spec.label} debe ser una cadena de texto."
        )
    key = api_key.strip()
    if not key:
        raise AIProviderConfigError(f"Falta la API key de {spec.label}.")
    if not key.isascii() or any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
        raise AIProviderConfigError(
            f"La API key de {spec.label} contiene caracteres no válidos."
        )
    return key


def _resolve_base_url(spec: ProviderSpec, base_url: Optional[str]) -> str:
    if base_url is not None and not isinstance(base_url, str):
        raise AIProviderConfigError(
            f"La URL base de {spec.label} debe ser una cadena de texto."
        )
    raw = (base_url or "").strip()
    if not raw:
        raw = spec.default_base_url
    if not raw:
        raise AIProviderConfigError(
            f"{spec.label} requiere la URL base de tu workspace "
            "(p. ej. https://ws-...maas.aliyuncs.com/compatible-mode/v1)."
        )
    raw = raw.rstrip("/")
    parts = urlsplit(raw)
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or parts.username is not None
        or parts.password is not None
        or "?" in raw
        or "#" in raw
        or any(ch.isspace() for ch in raw)
    ):
        raise AIProviderConfigError(
            f"URL base inválida para {spec.label}: usa http(s)://host[/ruta], "
            "sin credenciales, query ni fragmento."
        )
    return raw


def _validate_timeout(timeout: Any) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise AIProviderConfigError("El timeout debe ser un número positivo de segundos.")
    value = float(timeout)
    if not math.isfinite(value) or value <= 0:
        raise AIProviderConfigError("El timeout debe ser un número positivo de segundos.")
    return value


def _validate_messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, (list, tuple)) or not messages:
        raise AIProviderConfigError(
            "'messages' debe ser una lista no vacía de mensajes."
        )
    validated: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise AIProviderConfigError(
                f"El mensaje {index} debe ser un diccionario con 'role' y 'content'."
            )
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or role not in _ALLOWED_MESSAGE_ROLES:
            raise AIProviderConfigError(
                f"Rol no válido en el mensaje {index}: {role!r}. "
                "Usa 'system', 'user' o 'assistant'."
            )
        if not isinstance(content, str):
            raise AIProviderConfigError(
                f"El contenido del mensaje {index} debe ser texto."
            )
        validated.append({"role": role, "content": content})
    return validated


def _validate_model(model: Any) -> str:
    if not isinstance(model, str) or not model.strip():
        raise AIProviderConfigError("El modelo debe ser una cadena no vacía.")
    return model.strip()


def _validate_generation_params(max_tokens: Any, temperature: Any) -> None:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise AIProviderConfigError("max_tokens debe ser un entero positivo.")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or temperature < 0
    ):
        raise AIProviderConfigError("temperature debe ser un número mayor o igual que 0.")


def _response_status(response: Any) -> int:
    """Obtiene el status HTTP de una respuesta real o de un mock de prueba."""
    status = getattr(response, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    if isinstance(status, str):
        try:
            return int(status)
        except ValueError:
            pass
    ok = getattr(response, "ok", None)
    if ok is False:
        return 500
    return 200


def _openai_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    pieces.append(text)
            elif isinstance(part, str):
                pieces.append(part)
        return "".join(pieces)
    return str(content)


def _strip_models_prefix(name: str) -> str:
    if name.lower().startswith(_GEMINI_MODELS_PREFIX):
        return name[len(_GEMINI_MODELS_PREFIX):]
    return name


def _gemini_model_id(model: str) -> str:
    model_id = _strip_models_prefix(model.strip())
    if not model_id:
        raise AIProviderConfigError("El modelo de Gemini no puede estar vacío.")
    return model_id


def _gemini_supports_thinking_budget_zero(model: str) -> bool:
    """Indica si se intenta desactivar el thinking con ``thinkingBudget: 0``.

    Las familias Flash/Flash-Lite del catálogo lo admiten. Las familias Pro
    (``gemini-*-pro``) no permiten desactivar el razonamiento, así que se omite
    ``thinkingConfig`` en lugar de enviar un valor que la API rechazaría.
    """
    return "pro" not in _gemini_model_id(model).lower().split("-")


class AIClient:
    """Base común de los clientes de proveedores de IA por API.

    ``api_key`` se guarda en ``_api_key`` (privada) y nunca se incluye en
    ``repr`` ni en los mensajes de error. Los clientes concretos se crean con
    ``create_ai_client``.
    """

    provider: str

    def __init__(
        self,
        provider: str,
        api_key: str,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        try:
            spec = get_provider(provider)
        except ValueError as exc:
            raise AIProviderConfigError(str(exc)) from None
        self._spec = spec
        self.provider = spec.id
        self._api_key = _validate_api_key(api_key, spec)
        self.base_url = _resolve_base_url(spec, base_url)
        self.timeout = _validate_timeout(timeout)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider={self.provider!r}, "
            f"base_url={self.base_url!r}, timeout={self.timeout!r})"
        )

    # ------------------------------------------------------------------
    # Hooks que implementan los clientes concretos
    # ------------------------------------------------------------------
    def _auth_headers(self) -> dict[str, str]:
        raise NotImplementedError

    def _models_url(self) -> str:
        return f"{self.base_url}/models"

    def _chat_url(self, model: str) -> str:
        raise NotImplementedError

    def _build_chat_body(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        thinking: bool,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _parse_chat_response(self, payload: Any) -> tuple[str, Usage]:
        raise NotImplementedError

    def _parse_models(self, payload: Any) -> list[str]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Utilidades HTTP
    # ------------------------------------------------------------------
    def _chat_headers(self) -> dict[str, str]:
        return {**self._auth_headers(), "Content-Type": "application/json"}

    def _network_detail(self, exc: Exception) -> str:
        detail = _clean_error_text(str(exc), secret=self._api_key, limit=160)
        return detail or type(exc).__name__

    def _send_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, float]:
        """Realiza una petición HTTP y devuelve (payload_json, latencia_s).

        No hace streaming ni reintentos. Cualquier fallo se traduce a
        ``AIProviderError`` con un mensaje saneado.
        """
        started = time.perf_counter()
        try:
            if method == "GET":
                response = requests.get(url, headers=headers, timeout=self.timeout)
            else:
                response = requests.post(
                    url, headers=headers, json=body, timeout=self.timeout
                )
        except requests.exceptions.Timeout:
            raise AIProviderError(
                f"Tiempo de espera agotado (timeout) al contactar con "
                f"{self._spec.label} ({self.timeout:g} s).",
                retryable=True,
            ) from None
        except requests.exceptions.ConnectionError as exc:
            raise AIProviderError(
                f"No se pudo conectar con {self._spec.label}: "
                f"{self._network_detail(exc)}",
                retryable=True,
            ) from None
        except requests.exceptions.RequestException as exc:
            raise AIProviderError(
                f"Error de red al contactar con {self._spec.label}: "
                f"{self._network_detail(exc)}",
                retryable=False,
            ) from None

        status = _response_status(response)
        if not 200 <= status < 300:
            error_payload: Any = None
            try:
                error_payload = response.json()
            except (ValueError, TypeError):
                error_payload = None
            detail = _clean_error_text(
                _extract_error_detail(error_payload), secret=self._api_key
            )
            # El mensaje final completo (prefijo + detalle) también se acota.
            message = _clean_error_text(
                _http_error_message(self._spec.label, status, detail),
                secret=self._api_key,
            )
            raise AIProviderError(
                message,
                status_code=status,
                retryable=_is_retryable_status(status),
            )

        try:
            payload = response.json()
        except (ValueError, TypeError):
            raise AIProviderError(
                f"Respuesta JSON inválida de {self._spec.label} (HTTP {status}).",
                status_code=status,
                retryable=False,
            ) from None
        return payload, time.perf_counter() - started

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def test_connection(self) -> dict[str, Any]:
        """Comprueba credenciales y conectividad con ``GET {base_url}/models``.

        Devuelve un diccionario con ``provider``, ``ok``, ``base_url``,
        ``models`` (ids sin el prefijo ``models/`` en Gemini), ``model_count`` y
        ``latency_s``. Lanza ``AIProviderError`` si la petición falla.
        """
        payload, latency_s = self._send_json(
            "GET", self._models_url(), self._auth_headers()
        )
        models = self._parse_models(payload)
        return {
            "provider": self.provider,
            "ok": True,
            "base_url": self.base_url,
            "models": models,
            "model_count": len(models),
            "latency_s": round(latency_s, 6),
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        json_mode: bool = False,
        thinking: bool = False,
    ) -> AIResponse:
        """Envía una conversación y devuelve una ``AIResponse`` normalizada.

        ``messages`` es una lista de diccionarios
        ``{"role": "system"|"user"|"assistant", "content": str}``.
        ``thinking=False`` desactiva el razonamiento del proveedor cuando su API
        lo permite (DeepSeek: ``thinking.type = disabled``; Alibaba:
        ``enable_thinking = false``; Gemini: ``thinkingBudget = 0`` en familias
        Flash/Flash-Lite). ``thinking=True`` deja el comportamiento por defecto
        de la familia. No se usa streaming.

        Los argumentos inválidos lanzan ``AIProviderConfigError`` (subclase de
        ``AIProviderError``) antes de hacer ninguna petición.
        """
        normalized_messages = _validate_messages(messages)
        model_id = _validate_model(model)
        _validate_generation_params(max_tokens, temperature)

        body = self._build_chat_body(
            normalized_messages,
            model_id,
            max_tokens=max_tokens,
            temperature=float(temperature),
            json_mode=bool(json_mode),
            thinking=bool(thinking),
        )
        payload, latency_s = self._send_json(
            "POST", self._chat_url(model_id), self._chat_headers(), body
        )
        text, usage = self._parse_chat_response(payload)
        return AIResponse(
            provider=self.provider,
            model=model_id,
            text=text,
            usage=usage,
            latency_s=latency_s,
        )


class _OpenAICompatibleClient(AIClient):
    """Base de los endpoints compatibles con OpenAI (DeepSeek y Alibaba)."""

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _chat_url(self, model: str) -> str:
        return f"{self.base_url}/chat/completions"

    def _parse_models(self, payload: Any) -> list[str]:
        data = _require_dict(payload, self._spec.label)
        items = data.get("data")
        if not isinstance(items, list):
            raise AIProviderError(
                f"Respuesta inesperada de {self._spec.label}: "
                "/models no devolvió una lista 'data'."
            )
        return [
            item["id"]
            for item in items
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]

    def _parse_chat_response(self, payload: Any) -> tuple[str, Usage]:
        data = _require_dict(payload, self._spec.label)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AIProviderError(
                f"Respuesta inesperada de {self._spec.label}: no contiene 'choices'."
            )
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise AIProviderError(
                f"Respuesta inesperada de {self._spec.label}: "
                "el primer 'choice' no contiene 'message'."
            )
        text = _openai_content_text(message.get("content"))
        usage_data = data.get("usage")
        if not isinstance(usage_data, dict):
            usage_data = {}
        return text, self._parse_usage(usage_data)

    def _parse_usage(self, usage_data: dict[str, Any]) -> Usage:
        raise NotImplementedError


class DeepSeekClient(_OpenAICompatibleClient):
    """Cliente de DeepSeek (API compatible con OpenAI).

    ``thinking=False`` envía ``{"thinking": {"type": "disabled"}}`` en el body.
    ``thinking=True`` omite la clave y usa el comportamiento por defecto del
    modelo. ``json_mode=True`` envía
    ``{"response_format": {"type": "json_object"}}``.
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        super().__init__("deepseek", api_key, base_url, timeout)

    def _build_chat_body(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        thinking: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if not thinking:
            body["thinking"] = {"type": "disabled"}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return body

    def _parse_usage(self, usage_data: dict[str, Any]) -> Usage:
        details = usage_data.get("completion_tokens_details")
        reasoning = (
            _int_or_zero(details.get("reasoning_tokens"))
            if isinstance(details, dict)
            else 0
        )
        cached = usage_data.get("prompt_cache_hit_tokens")
        if cached is None:
            # Fallback defensivo por si el endpoint devuelve el formato OpenAI
            # estándar de tokens cacheados.
            prompt_details = usage_data.get("prompt_tokens_details")
            if isinstance(prompt_details, dict):
                cached = prompt_details.get("cached_tokens")
        return Usage(
            input_tokens=_int_or_zero(usage_data.get("prompt_tokens")),
            output_tokens=_int_or_zero(usage_data.get("completion_tokens")),
            cached_input_tokens=_int_or_zero(cached),
            reasoning_tokens=reasoning,
        )


class AlibabaClient(_OpenAICompatibleClient):
    """Cliente de Alibaba Cloud Model Studio / Qwen (API compatible con OpenAI).

    Requiere la URL base del workspace (``create_ai_client`` la exige).
    ``thinking=False`` envía ``"enable_thinking": false`` en el body;
    ``thinking=True`` omite la clave y usa el comportamiento por defecto del
    modelo. ``json_mode=True`` envía
    ``{"response_format": {"type": "json_object"}}``.
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        super().__init__("alibaba", api_key, base_url, timeout)

    def _build_chat_body(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        thinking: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if not thinking:
            body["enable_thinking"] = False
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return body

    def _parse_usage(self, usage_data: dict[str, Any]) -> Usage:
        prompt_details = usage_data.get("prompt_tokens_details")
        cached = (
            prompt_details.get("cached_tokens")
            if isinstance(prompt_details, dict)
            else None
        )
        if cached is None:
            cached = usage_data.get("prompt_cache_hit_tokens")
        details = usage_data.get("completion_tokens_details")
        reasoning = (
            _int_or_zero(details.get("reasoning_tokens"))
            if isinstance(details, dict)
            else 0
        )
        return Usage(
            input_tokens=_int_or_zero(usage_data.get("prompt_tokens")),
            output_tokens=_int_or_zero(usage_data.get("completion_tokens")),
            cached_input_tokens=_int_or_zero(cached),
            reasoning_tokens=reasoning,
        )


class GeminiClient(AIClient):
    """Cliente de Google Gemini (API REST ``generateContent``).

    * La API key viaja solo en la cabecera ``x-goog-api-key``; nunca en la URL.
    * ``thinking=False`` envía
      ``generationConfig.thinkingConfig.thinkingBudget = 0`` en familias
      Flash/Flash-Lite (los modelos del catálogo). En familias Pro
      (``gemini-*-pro``) no se envía porque la API no permite desactivar el
      razonamiento; ``thinking=True`` omite ``thinkingConfig`` y usa el valor
      por defecto del modelo. Si una familia futura rechazara
      ``thinkingBudget = 0``, el error HTTP se propaga como ``AIProviderError``.
    * ``json_mode=True`` usa ``generationConfig.responseMimeType =
      "application/json"``.
    * Los mensajes ``system`` se envían en ``systemInstruction``; el resto se
      mapea a ``contents`` con roles ``user``/``model``.
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        super().__init__("gemini", api_key, base_url, timeout)

    def _auth_headers(self) -> dict[str, str]:
        # La clave va exclusivamente en la cabecera; nunca en la URL/query.
        return {"x-goog-api-key": self._api_key}

    def _chat_url(self, model: str) -> str:
        model_id = _gemini_model_id(model)
        return f"{self.base_url}/models/{model_id}:generateContent"

    def _build_chat_body(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        thinking: bool,
    ) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        system_texts: list[str] = []
        for message in messages:
            role = message["role"]
            if role == "system":
                system_texts.append(message["content"])
                continue
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": message["content"]}],
                }
            )
        if not contents:
            raise AIProviderConfigError(
                "Gemini requiere al menos un mensaje de usuario o asistente; "
                "los mensajes 'system' van en systemInstruction."
            )

        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        if not thinking and _gemini_supports_thinking_budget_zero(model):
            generation_config["thinkingConfig"] = {"thinkingBudget": 0}

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_texts:
            body["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}]
            }
        return body

    def _parse_models(self, payload: Any) -> list[str]:
        data = _require_dict(payload, self._spec.label)
        items = data.get("models")
        if not isinstance(items, list):
            raise AIProviderError(
                f"Respuesta inesperada de {self._spec.label}: "
                "/models no devolvió una lista 'models'."
            )
        models: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if isinstance(name, str) and name:
                models.append(_strip_models_prefix(name))
        return models

    def _parse_chat_response(self, payload: Any) -> tuple[str, Usage]:
        data = _require_dict(payload, self._spec.label)
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback")
            block_reason = (
                feedback.get("blockReason") if isinstance(feedback, dict) else None
            )
            suffix = (
                f" (blockReason={block_reason})"
                if isinstance(block_reason, str) and block_reason
                else ""
            )
            raise AIProviderError(
                f"{self._spec.label} no devolvió candidatos{suffix}."
            )
        first = candidates[0]
        if not isinstance(first, dict):
            raise AIProviderError(
                f"Respuesta inesperada de {self._spec.label}: "
                "el primer candidato no es un objeto."
            )
        finish_reason = first.get("finishReason")
        content = first.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        text = ""
        if isinstance(parts, list) and parts:
            first_part = parts[0]
            if isinstance(first_part, dict) and isinstance(first_part.get("text"), str):
                # Contrato Gemini: el texto está en candidates[0].content.parts[0].text.
                text = first_part["text"]
        if (
            not text
            and isinstance(finish_reason, str)
            and finish_reason not in {"STOP", "MAX_TOKENS"}
        ):
            raise AIProviderError(
                f"{self._spec.label} no devolvió texto "
                f"(finishReason={finish_reason})."
            )

        usage_meta = data.get("usageMetadata")
        if not isinstance(usage_meta, dict):
            usage_meta = {}
        # Gemini expone thoughtsTokenCount aparte de candidatesTokenCount.
        usage = Usage(
            input_tokens=_int_or_zero(usage_meta.get("promptTokenCount")),
            output_tokens=_int_or_zero(usage_meta.get("candidatesTokenCount")),
            cached_input_tokens=_int_or_zero(
                usage_meta.get("cachedContentTokenCount")
            ),
            reasoning_tokens=_int_or_zero(usage_meta.get("thoughtsTokenCount")),
        )
        return text, usage


_CLIENT_CLASSES: dict[str, type[AIClient]] = {
    "deepseek": DeepSeekClient,
    "gemini": GeminiClient,
    "alibaba": AlibabaClient,
}


def create_ai_client(
    provider: str,
    api_key: str,
    base_url: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> AIClient:
    """Crea el cliente del proveedor indicado.

    * Valida que el proveedor exista en el catálogo y que la API key no esté
      vacía.
    * Para Alibaba Cloud (Qwen) exige ``base_url`` (URL del workspace, p. ej.
      ``https://ws-...ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1``).
    * Para DeepSeek y Gemini usa la URL base por defecto del catálogo si
      ``base_url`` es ``None`` o está vacía; si se indica, se respeta.
    * ``timeout`` se expresa en segundos y debe ser positivo.
    """
    try:
        spec = get_provider(provider)
    except ValueError as exc:
        raise AIProviderConfigError(str(exc)) from None
    client_class = _CLIENT_CLASSES[spec.id]
    return client_class(api_key=api_key, base_url=base_url, timeout=timeout)


__all__ = [
    "AIClient",
    "AIProviderConfigError",
    "AIProviderError",
    "AIResponse",
    "AlibabaClient",
    "DEFAULT_TIMEOUT",
    "DeepSeekClient",
    "GeminiClient",
    "Usage",
    "create_ai_client",
]

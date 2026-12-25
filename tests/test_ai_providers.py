"""Pruebas de los clientes HTTP de proveedores IA.

Todas las peticiones se simulan con ``unittest.mock``: no se leen claves reales
ni se realizan llamadas de red.
"""

import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from unittest import mock

import requests

from src.ai_catalog import calculate_cost_usd
from src.ai_providers import (
    DEFAULT_TIMEOUT,
    AIClient,
    AIProviderConfigError,
    AIProviderError,
    AIResponse,
    AlibabaClient,
    DeepSeekClient,
    GeminiClient,
    Usage,
    create_ai_client,
)

SECRET = "sk-test-SUPER-SECRET-1234567890"
GEMINI_SECRET = "AIza-test-SUPER-SECRET-0987654321"
ALIBABA_BASE = "https://ws-test.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
UTC = timezone.utc

POST = "src.ai_providers.requests.post"
GET = "src.ai_providers.requests.get"


def make_response(payload=None, status=200, json_error=None):
    """Crea una respuesta falsa parecida a ``requests.Response``."""
    response = mock.Mock(name="response")
    response.status_code = status
    response.ok = 200 <= status < 300
    if json_error is not None:
        response.json.side_effect = json_error
    else:
        response.json.return_value = payload
    return response


def openai_ok(text="Hola", usage=None):
    payload = {
        "id": "chatcmpl-test",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}}
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def openai_error(message="boom", code=None, error_type=None):
    error = {"message": message}
    if code is not None:
        error["code"] = code
    if error_type is not None:
        error["type"] = error_type
    return {"error": error}


def gemini_ok(text="Hola", usage_metadata=None, finish_reason="STOP"):
    payload = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": finish_reason,
            }
        ]
    }
    if usage_metadata is not None:
        payload["usageMetadata"] = usage_metadata
    return payload


def chat_error(client, *, response=None, side_effect=None, model="deepseek-flash"):
    """Ejecuta ``client.chat`` esperando ``AIProviderError`` y devuelve (exc, llamadas)."""
    with mock.patch(POST) as post:
        if side_effect is not None:
            post.side_effect = side_effect
        else:
            post.return_value = response
        try:
            client.chat([{"role": "user", "content": "hola"}], model)
        except AIProviderError as exc:
            return exc, post.call_count
    raise AssertionError("Se esperaba AIProviderError")


class ExceptionAndDataTests(unittest.TestCase):
    def test_ai_provider_error_defaults(self):
        exc = AIProviderError("fallo")
        self.assertEqual(str(exc), "fallo")
        self.assertEqual(exc.message, "fallo")
        self.assertIsNone(exc.status_code)
        self.assertFalse(exc.retryable)

    def test_ai_provider_error_fields(self):
        exc = AIProviderError("límite", status_code=429, retryable=True)
        self.assertEqual(exc.status_code, 429)
        self.assertTrue(exc.retryable)

    def test_config_error_is_a_provider_error(self):
        exc = AIProviderConfigError("config inválida")
        self.assertIsInstance(exc, AIProviderError)
        self.assertIsNone(exc.status_code)
        self.assertFalse(exc.retryable)

    def test_usage_and_response_are_frozen_dataclasses(self):
        usage = Usage(10, 20, 3, 4)
        self.assertEqual(usage.input_tokens, 10)
        self.assertEqual(usage.output_tokens, 20)
        self.assertEqual(usage.cached_input_tokens, 3)
        self.assertEqual(usage.reasoning_tokens, 4)
        with self.assertRaises(FrozenInstanceError):
            usage.input_tokens = 99  # type: ignore[misc]

        response = AIResponse(
            provider="deepseek",
            model="deepseek-flash",
            text="hola",
            usage=usage,
            latency_s=0.25,
        )
        self.assertEqual(response.provider, "deepseek")
        self.assertEqual(response.model, "deepseek-flash")
        self.assertEqual(response.text, "hola")
        self.assertIs(response.usage, usage)
        self.assertEqual(response.latency_s, 0.25)
        with self.assertRaises(FrozenInstanceError):
            response.text = "otro"  # type: ignore[misc]


class ClientFactoryTests(unittest.TestCase):
    def test_default_clients(self):
        deepseek = create_ai_client("deepseek", SECRET)
        self.assertIsInstance(deepseek, DeepSeekClient)
        self.assertIsInstance(deepseek, AIClient)
        self.assertEqual(deepseek.provider, "deepseek")
        self.assertEqual(deepseek.base_url, "https://api.deepseek.com")
        self.assertEqual(deepseek.timeout, float(DEFAULT_TIMEOUT))

        gemini = create_ai_client("gemini", GEMINI_SECRET)
        self.assertIsInstance(gemini, GeminiClient)
        self.assertEqual(gemini.provider, "gemini")
        self.assertEqual(
            gemini.base_url,
            "https://generativelanguage.googleapis.com/v1beta",
        )

        alibaba = create_ai_client("alibaba", SECRET, base_url=ALIBABA_BASE)
        self.assertIsInstance(alibaba, AlibabaClient)
        self.assertEqual(alibaba.provider, "alibaba")
        self.assertEqual(alibaba.base_url, ALIBABA_BASE)

    def test_provider_is_normalized(self):
        client = create_ai_client("  DeepSeek  ", SECRET)
        self.assertIsInstance(client, DeepSeekClient)
        self.assertEqual(client.provider, "deepseek")

    def test_custom_base_url_strips_trailing_slash(self):
        deepseek = create_ai_client(
            "deepseek", SECRET, base_url="https://proxy.example.test/v1/"
        )
        self.assertEqual(deepseek.base_url, "https://proxy.example.test/v1")

        gemini = create_ai_client(
            "gemini", GEMINI_SECRET, base_url="https://gemini.example.test/v1beta/"
        )
        self.assertEqual(gemini.base_url, "https://gemini.example.test/v1beta")

        alibaba = create_ai_client(
            "alibaba", SECRET, base_url=ALIBABA_BASE + "/"
        )
        self.assertEqual(alibaba.base_url, ALIBABA_BASE)

    def test_empty_base_url_uses_default_for_deepseek_and_gemini(self):
        self.assertEqual(
            create_ai_client("deepseek", SECRET, base_url="").base_url,
            "https://api.deepseek.com",
        )
        self.assertEqual(
            create_ai_client("gemini", GEMINI_SECRET, base_url="   ").base_url,
            "https://generativelanguage.googleapis.com/v1beta",
        )

    def test_custom_timeout(self):
        client = create_ai_client("deepseek", SECRET, timeout=12.5)
        self.assertEqual(client.timeout, 12.5)

    def test_unknown_provider_raises_config_error(self):
        for provider in ("openai", "local", "", None, 123):
            with self.subTest(provider=provider):
                with self.assertRaises(AIProviderConfigError) as ctx:
                    create_ai_client(provider, SECRET)
                message = str(ctx.exception)
                self.assertNotIn(SECRET, message)
                if isinstance(provider, str):
                    self.assertIn(provider, message)

    def test_empty_or_invalid_api_key_raises_config_error(self):
        cases = ("", "   ", None, 123, "bad\nkey", "clave-ñ", "bad\x00key")
        for api_key in cases:
            with self.subTest(api_key=api_key):
                with self.assertRaises(AIProviderConfigError) as ctx:
                    create_ai_client("deepseek", api_key)
                message = str(ctx.exception)
                if isinstance(api_key, str) and api_key.strip():
                    self.assertNotIn(api_key, message)
                    self.assertNotIn(api_key.replace("\n", ""), message)

    def test_empty_api_key_message_names_provider(self):
        with self.assertRaises(AIProviderConfigError) as ctx:
            create_ai_client("gemini", "")
        self.assertIn("Gemini", str(ctx.exception))

    def test_alibaba_requires_base_url(self):
        for base_url in (None, "", "   "):
            with self.subTest(base_url=base_url):
                with self.assertRaises(AIProviderConfigError) as ctx:
                    create_ai_client("alibaba", SECRET, base_url=base_url)
                message = str(ctx.exception)
                self.assertIn("Alibaba", message)
                self.assertIn("URL", message.upper())
                self.assertNotIn(SECRET, message)

    def test_alibaba_direct_constructor_also_requires_base_url(self):
        with self.assertRaises(AIProviderConfigError):
            AlibabaClient(api_key=SECRET)

    def test_invalid_timeout_raises_config_error(self):
        for timeout in (0, -1, float("nan"), float("inf"), True, "30", None):
            with self.subTest(timeout=timeout):
                with self.assertRaises(AIProviderConfigError):
                    create_ai_client("deepseek", SECRET, timeout=timeout)

    def test_invalid_base_url_raises_config_error(self):
        cases = (
            "ftp://example.test",
            "example.test",
            "https://example.test/v1?key=abc",
            "https://example.test/v1#frag",
            "https://user:pass@example.test/v1",
            "https://example.test/v 1",
            123,
        )
        for base_url in cases:
            with self.subTest(base_url=base_url):
                with self.assertRaises(AIProviderConfigError) as ctx:
                    create_ai_client("deepseek", SECRET, base_url=base_url)
                message = str(ctx.exception)
                self.assertNotIn(SECRET, message)
                if isinstance(base_url, str):
                    self.assertNotIn("abc", message)
                    self.assertNotIn("pass", message)

    def test_http_base_url_is_allowed(self):
        client = create_ai_client(
            "alibaba", SECRET, base_url="http://localhost:8080/v1"
        )
        self.assertEqual(client.base_url, "http://localhost:8080/v1")

    def test_repr_never_exposes_api_key(self):
        clients = (
            (create_ai_client("deepseek", SECRET), SECRET),
            (create_ai_client("gemini", GEMINI_SECRET), GEMINI_SECRET),
            (create_ai_client("alibaba", SECRET, base_url=ALIBABA_BASE), SECRET),
        )
        for client, secret in clients:
            with self.subTest(client=type(client).__name__):
                text = repr(client)
                self.assertNotIn(secret, text)
                self.assertNotIn(secret, str(client))
                self.assertIn("provider=", text)
                self.assertIn("base_url=", text)
                self.assertIn("timeout=", text)
                self.assertNotIn("api_key", text)

    def test_api_key_is_not_a_public_attribute(self):
        client = create_ai_client("deepseek", SECRET)
        self.assertFalse(hasattr(client, "api_key"))
        self.assertEqual(client._api_key, SECRET)


class DeepSeekClientTests(unittest.TestCase):
    def setUp(self):
        self.client = create_ai_client("deepseek", SECRET, timeout=30)
        self.messages = [
            {"role": "system", "content": "Eres un traductor."},
            {"role": "user", "content": "Hola"},
        ]

    @mock.patch(POST)
    def test_chat_builds_request_and_parses_usage(self, post):
        post.return_value = make_response(
            openai_ok(
                "Bonjour",
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 25,
                    "prompt_cache_hit_tokens": 40,
                    "completion_tokens_details": {"reasoning_tokens": 7},
                },
            )
        )
        response = self.client.chat(
            self.messages,
            "deepseek-flash",
            max_tokens=256,
            temperature=0.1,
            json_mode=True,
            thinking=False,
        )

        self.assertEqual(post.call_count, 1)
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.deepseek.com/chat/completions")
        self.assertNotIn(SECRET, args[0])
        self.assertEqual(
            kwargs["headers"],
            {
                "Authorization": f"Bearer {SECRET}",
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(kwargs["timeout"], 30.0)

        body = kwargs["json"]
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["messages"], self.messages)
        self.assertEqual(body["max_tokens"], 256)
        self.assertAlmostEqual(body["temperature"], 0.1)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["response_format"], {"type": "json_object"})

        self.assertIsInstance(response, AIResponse)
        self.assertEqual(response.provider, "deepseek")
        self.assertEqual(response.model, "deepseek-flash")
        self.assertEqual(response.text, "Bonjour")
        self.assertEqual(response.usage, Usage(100, 25, 40, 7))
        self.assertGreaterEqual(response.latency_s, 0.0)

    @mock.patch(POST)
    def test_default_parameters(self, post):
        post.return_value = make_response(openai_ok("ok"))
        self.client.chat(self.messages, "deepseek-flash")
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["max_tokens"], 1024)
        self.assertAlmostEqual(body["temperature"], 0.2)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertNotIn("response_format", body)

    @mock.patch(POST)
    def test_thinking_enabled_omits_disable_flag(self, post):
        post.return_value = make_response(openai_ok("ok"))
        self.client.chat(
            self.messages, "deepseek-v4-pro", thinking=True, json_mode=True
        )
        body = post.call_args.kwargs["json"]
        self.assertNotIn("thinking", body)
        self.assertEqual(body["response_format"], {"type": "json_object"})

    @mock.patch(POST)
    def test_usage_defaults_when_missing(self, post):
        post.return_value = make_response(
            {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        )
        response = self.client.chat(self.messages, "deepseek-flash")
        self.assertEqual(response.usage, Usage(0, 0, 0, 0))
        self.assertEqual(response.text, "ok")

    @mock.patch(POST)
    def test_usage_without_optional_fields(self, post):
        post.return_value = make_response(
            openai_ok("ok", usage={"prompt_tokens": 10, "completion_tokens": 5})
        )
        response = self.client.chat(self.messages, "deepseek-flash")
        self.assertEqual(response.usage, Usage(10, 5, 0, 0))

    @mock.patch(GET)
    def test_test_connection(self, get):
        get.return_value = make_response(
            {
                "object": "list",
                "data": [
                    {"id": "deepseek-flash"},
                    {"id": "deepseek-v4-pro"},
                    {"id": "deepseek-chat"},
                ],
            }
        )
        result = self.client.test_connection()

        args, kwargs = get.call_args
        self.assertEqual(args[0], "https://api.deepseek.com/models")
        self.assertNotIn(SECRET, args[0])
        self.assertEqual(kwargs["headers"], {"Authorization": f"Bearer {SECRET}"})
        self.assertEqual(kwargs["timeout"], 30.0)
        self.assertNotIn("json", kwargs)

        self.assertTrue(result["ok"])
        self.assertEqual(result["provider"], "deepseek")
        self.assertEqual(result["base_url"], "https://api.deepseek.com")
        self.assertEqual(
            result["models"],
            ["deepseek-flash", "deepseek-v4-pro", "deepseek-chat"],
        )
        self.assertEqual(result["model_count"], 3)
        self.assertGreaterEqual(result["latency_s"], 0.0)

    @mock.patch(GET)
    def test_test_connection_unexpected_models_payload(self, get):
        get.return_value = make_response({"object": "list"}, status=200)
        with self.assertRaises(AIProviderError) as ctx:
            self.client.test_connection()
        self.assertIn("/models", str(ctx.exception))
        self.assertNotIn(SECRET, str(ctx.exception))

    def test_test_connection_http_error(self):
        with mock.patch(GET) as get:
            get.return_value = make_response(
                openai_error("Invalid API key"), status=401
            )
            with self.assertRaises(AIProviderError) as ctx:
                self.client.test_connection()
        exc = ctx.exception
        self.assertEqual(exc.status_code, 401)
        self.assertFalse(exc.retryable)
        self.assertIn("401", str(exc))
        self.assertNotIn(SECRET, str(exc))

    def test_error_statuses_and_retryable_flags(self):
        cases = (
            (400, False, "Bad request"),
            (401, False, "Invalid API key"),
            (403, False, "Forbidden"),
            (429, True, "Rate limit reached"),
            (500, True, "Internal server error"),
            (503, True, "Service unavailable"),
        )
        for status, retryable, message in cases:
            with self.subTest(status=status):
                exc, calls = chat_error(
                    self.client,
                    response=make_response(openai_error(message), status=status),
                )
                self.assertEqual(calls, 1)
                self.assertEqual(exc.status_code, status)
                self.assertIs(exc.retryable, retryable)
                text = str(exc)
                self.assertIn("DeepSeek", text)
                self.assertIn(str(status), text)
                self.assertIn(message, text)
                self.assertNotIn(SECRET, text)
                self.assertNotIn("Authorization", text)
                self.assertNotIn("Bearer", text)

    def test_error_message_redacts_key_and_truncates(self):
        long_message = f"Bad key {SECRET} " + "y" * 1000
        exc, calls = chat_error(
            self.client,
            response=make_response(openai_error(long_message), status=400),
        )
        self.assertEqual(calls, 1)
        text = str(exc)
        self.assertEqual(exc.status_code, 400)
        self.assertFalse(exc.retryable)
        self.assertNotIn(SECRET, text)
        self.assertIn("[redacted]", text)
        self.assertLess(len(text), 500)
        self.assertTrue(text.endswith("..."))

    def test_error_without_json_body(self):
        exc, calls = chat_error(
            self.client,
            response=make_response(
                status=502, json_error=ValueError("no es json")
            ),
        )
        self.assertEqual(calls, 1)
        self.assertEqual(exc.status_code, 502)
        self.assertTrue(exc.retryable)
        self.assertIn("HTTP 502", str(exc))
        self.assertNotIn(SECRET, str(exc))

    def test_error_with_string_error_payload(self):
        exc, _ = chat_error(
            self.client,
            response=make_response({"error": "fallo plano"}, status=400),
        )
        self.assertIn("fallo plano", str(exc))

    def test_network_timeout(self):
        exc, calls = chat_error(
            self.client, side_effect=requests.exceptions.Timeout("t")
        )
        self.assertEqual(calls, 1)
        self.assertIsNone(exc.status_code)
        self.assertTrue(exc.retryable)
        self.assertIn("timeout", str(exc).lower())
        self.assertNotIn(SECRET, str(exc))

    def test_network_connection_error(self):
        exc, calls = chat_error(
            self.client,
            side_effect=requests.exceptions.ConnectionError("sin red"),
        )
        self.assertEqual(calls, 1)
        self.assertIsNone(exc.status_code)
        self.assertTrue(exc.retryable)
        self.assertIn("conectar", str(exc).lower())
        self.assertIn("sin red", str(exc))
        self.assertNotIn(SECRET, str(exc))

    def test_other_request_exception_is_not_retryable(self):
        exc, calls = chat_error(
            self.client,
            side_effect=requests.exceptions.RequestException("raro"),
        )
        self.assertEqual(calls, 1)
        self.assertIsNone(exc.status_code)
        self.assertFalse(exc.retryable)
        self.assertIn("raro", str(exc))
        self.assertNotIn(SECRET, str(exc))

    def test_malformed_json_response(self):
        exc, calls = chat_error(
            self.client,
            response=make_response(
                status=200, json_error=ValueError("json roto")
            ),
        )
        self.assertEqual(calls, 1)
        self.assertEqual(exc.status_code, 200)
        self.assertFalse(exc.retryable)
        self.assertIn("JSON", str(exc))
        self.assertNotIn(SECRET, str(exc))

    def test_missing_choices(self):
        exc, _ = chat_error(
            self.client, response=make_response({"usage": {}}, status=200)
        )
        self.assertIn("choices", str(exc))
        self.assertNotIn(SECRET, str(exc))

    def test_missing_message(self):
        exc, _ = chat_error(
            self.client, response=make_response({"choices": [{}]}, status=200)
        )
        self.assertIn("message", str(exc))
        self.assertNotIn(SECRET, str(exc))


class AlibabaClientTests(unittest.TestCase):
    def setUp(self):
        self.client = create_ai_client(
            "alibaba", SECRET, base_url=ALIBABA_BASE + "/", timeout=15
        )
        self.messages = [{"role": "user", "content": "Hola"}]

    @mock.patch(POST)
    def test_chat_url_headers_body_and_usage(self, post):
        post.return_value = make_response(
            openai_ok(
                "Hola de vuelta",
                usage={
                    "prompt_tokens": 120,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 70},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            )
        )
        response = self.client.chat(
            self.messages,
            "qwen3.8-flash",
            max_tokens=128,
            temperature=0.4,
            json_mode=True,
            thinking=False,
        )

        self.assertEqual(post.call_count, 1)
        args, kwargs = post.call_args
        self.assertEqual(args[0], ALIBABA_BASE + "/chat/completions")
        self.assertNotIn(SECRET, args[0])
        self.assertEqual(
            kwargs["headers"],
            {
                "Authorization": f"Bearer {SECRET}",
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(kwargs["timeout"], 15.0)

        body = kwargs["json"]
        self.assertEqual(body["model"], "qwen3.8-flash")
        self.assertEqual(body["messages"], self.messages)
        self.assertEqual(body["max_tokens"], 128)
        self.assertAlmostEqual(body["temperature"], 0.4)
        self.assertIs(body["stream"], False)
        self.assertIs(body["enable_thinking"], False)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("thinking", body)

        self.assertEqual(response.provider, "alibaba")
        self.assertEqual(response.model, "qwen3.8-flash")
        self.assertEqual(response.text, "Hola de vuelta")
        self.assertEqual(response.usage, Usage(120, 40, 70, 5))
        self.assertGreaterEqual(response.latency_s, 0.0)

    @mock.patch(POST)
    def test_thinking_enabled_omits_enable_thinking(self, post):
        post.return_value = make_response(openai_ok("ok"))
        self.client.chat(self.messages, "qwen4-35b-a3b", thinking=True)
        body = post.call_args.kwargs["json"]
        self.assertNotIn("enable_thinking", body)
        self.assertNotIn("response_format", body)
        self.assertIn("model", body)

    @mock.patch(GET)
    def test_test_connection(self, get):
        get.return_value = make_response(
            {
                "object": "list",
                "data": [{"id": "qwen3.8-flash"}, {"id": "qwen4-35b-a3b"}],
            }
        )
        result = self.client.test_connection()
        args, kwargs = get.call_args
        self.assertEqual(args[0], ALIBABA_BASE + "/models")
        self.assertEqual(kwargs["headers"], {"Authorization": f"Bearer {SECRET}"})
        self.assertEqual(kwargs["timeout"], 15.0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["provider"], "alibaba")
        self.assertEqual(result["base_url"], ALIBABA_BASE)
        self.assertEqual(result["models"], ["qwen3.8-flash", "qwen4-35b-a3b"])
        self.assertEqual(result["model_count"], 2)

    def test_error_redacts_key(self):
        exc, _ = chat_error(
            self.client,
            response=make_response(
                openai_error(f"Invalid API key: {SECRET}"), status=401
            ),
            model="qwen3.8-flash",
        )
        text = str(exc)
        self.assertEqual(exc.status_code, 401)
        self.assertFalse(exc.retryable)
        self.assertIn("Alibaba", text)
        self.assertNotIn(SECRET, text)
        self.assertIn("[redacted]", text)


class GeminiClientTests(unittest.TestCase):
    def setUp(self):
        self.client = create_ai_client("gemini", GEMINI_SECRET, timeout=25)
        self.messages = [{"role": "user", "content": "Hola"}]

    @mock.patch(POST)
    def test_chat_url_headers_body_and_usage(self, post):
        post.return_value = make_response(
            gemini_ok(
                "Bonjour",
                usage_metadata={
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 30,
                    "cachedContentTokenCount": 50,
                    "thoughtsTokenCount": 4,
                },
            )
        )
        response = self.client.chat(
            self.messages,
            "gemini-2.5-flash-lite",
            max_tokens=512,
            temperature=0.3,
            json_mode=True,
            thinking=False,
        )

        self.assertEqual(post.call_count, 1)
        args, kwargs = post.call_args
        expected_url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-2.5-flash-lite:generateContent"
        )
        self.assertEqual(args[0], expected_url)
        self.assertNotIn(GEMINI_SECRET, args[0])
        self.assertNotIn("key=", args[0])
        self.assertEqual(
            kwargs["headers"],
            {
                "x-goog-api-key": GEMINI_SECRET,
                "Content-Type": "application/json",
            },
        )
        self.assertNotIn("Authorization", kwargs["headers"])
        self.assertEqual(kwargs["timeout"], 25.0)

        body = kwargs["json"]
        self.assertEqual(
            body["contents"],
            [{"role": "user", "parts": [{"text": "Hola"}]}],
        )
        self.assertEqual(
            body["generationConfig"],
            {
                "temperature": 0.3,
                "maxOutputTokens": 512,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
            },
        )
        self.assertNotIn("systemInstruction", body)

        self.assertIsInstance(response, AIResponse)
        self.assertEqual(response.provider, "gemini")
        self.assertEqual(response.model, "gemini-2.5-flash-lite")
        self.assertEqual(response.text, "Bonjour")
        self.assertEqual(response.usage, Usage(120, 30, 50, 4))
        self.assertGreaterEqual(response.latency_s, 0.0)

    @mock.patch(POST)
    def test_thinking_enabled_omits_thinking_config(self, post):
        post.return_value = make_response(gemini_ok("ok"))
        self.client.chat(
            self.messages, "gemini-2.5-flash-lite", thinking=True
        )
        generation_config = post.call_args.kwargs["json"]["generationConfig"]
        self.assertNotIn("thinkingConfig", generation_config)
        self.assertNotIn("responseMimeType", generation_config)
        self.assertEqual(generation_config["maxOutputTokens"], 1024)
        self.assertAlmostEqual(generation_config["temperature"], 0.2)

    @mock.patch(POST)
    def test_system_messages_and_history_mapping(self, post):
        post.return_value = make_response(gemini_ok("ok"))
        messages = [
            {"role": "system", "content": "Sistema 1"},
            {"role": "user", "content": "Uno"},
            {"role": "assistant", "content": "Dos"},
            {"role": "user", "content": "Tres"},
            {"role": "system", "content": "Sistema 2"},
        ]
        self.client.chat(messages, "gemini-2.5-flash-lite", thinking=False)
        body = post.call_args.kwargs["json"]
        self.assertEqual(
            body["contents"],
            [
                {"role": "user", "parts": [{"text": "Uno"}]},
                {"role": "model", "parts": [{"text": "Dos"}]},
                {"role": "user", "parts": [{"text": "Tres"}]},
            ],
        )
        self.assertEqual(
            body["systemInstruction"],
            {"parts": [{"text": "Sistema 1\n\nSistema 2"}]},
        )

    @mock.patch(POST)
    def test_system_only_messages_raise_config_error(self, post):
        with self.assertRaises(AIProviderConfigError):
            self.client.chat(
                [{"role": "system", "content": "Solo sistema"}],
                "gemini-2.5-flash-lite",
            )
        post.assert_not_called()

    @mock.patch(POST)
    def test_pro_model_omits_thinking_budget(self, post):
        post.return_value = make_response(gemini_ok("ok"))
        self.client.chat([{"role": "user", "content": "Hola"}], "gemini-2.5-pro")
        args, kwargs = post.call_args
        self.assertTrue(args[0].endswith("/models/gemini-2.5-pro:generateContent"))
        self.assertNotIn("thinkingConfig", kwargs["json"]["generationConfig"])

    @mock.patch(POST)
    def test_models_prefix_is_not_duplicated_in_url(self, post):
        post.return_value = make_response(gemini_ok("ok"))
        self.client.chat(
            [{"role": "user", "content": "Hola"}], "models/gemini-2.5-flash-lite"
        )
        url = post.call_args.args[0]
        self.assertTrue(
            url.endswith("/models/gemini-2.5-flash-lite:generateContent")
        )
        self.assertNotIn("models/models", url)

    @mock.patch(POST)
    def test_text_is_taken_from_first_part(self, post):
        payload = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Primera"}, {"text": "Segunda"}],
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        post.return_value = make_response(payload)
        response = self.client.chat(
            [{"role": "user", "content": "Hola"}], "gemini-2.5-flash-lite"
        )
        self.assertEqual(response.text, "Primera")

    @mock.patch(POST)
    def test_usage_defaults_when_missing(self, post):
        post.return_value = make_response(gemini_ok("ok"))
        response = self.client.chat(
            [{"role": "user", "content": "Hola"}], "gemini-2.5-flash-lite"
        )
        self.assertEqual(response.usage, Usage(0, 0, 0, 0))

    def test_no_candidates_reports_block_reason(self):
        exc, _ = chat_error(
            self.client,
            response=make_response(
                {"promptFeedback": {"blockReason": "SAFETY"}}, status=200
            ),
            model="gemini-2.5-flash-lite",
        )
        text = str(exc)
        self.assertIn("Gemini", text)
        self.assertIn("SAFETY", text)
        self.assertNotIn(GEMINI_SECRET, text)

    def test_blocked_candidate_without_text_raises(self):
        exc, _ = chat_error(
            self.client,
            response=make_response(
                {"candidates": [{"finishReason": "SAFETY"}]}, status=200
            ),
            model="gemini-2.5-flash-lite",
        )
        text = str(exc)
        self.assertIn("SAFETY", text)
        self.assertIn("texto", text)
        self.assertNotIn(GEMINI_SECRET, text)

    @mock.patch(GET)
    def test_test_connection(self, get):
        get.return_value = make_response(
            {
                "models": [
                    {"name": "models/gemini-2.5-flash-lite"},
                    {"name": "models/gemini-3.8-flash"},
                ]
            }
        )
        result = self.client.test_connection()
        args, kwargs = get.call_args
        self.assertEqual(
            args[0],
            "https://generativelanguage.googleapis.com/v1beta/models",
        )
        self.assertNotIn(GEMINI_SECRET, args[0])
        self.assertNotIn("key=", args[0])
        self.assertEqual(
            kwargs["headers"], {"x-goog-api-key": GEMINI_SECRET}
        )
        self.assertNotIn("Authorization", kwargs["headers"])
        self.assertEqual(kwargs["timeout"], 25.0)
        self.assertNotIn("json", kwargs)
        self.assertTrue(result["ok"])
        self.assertEqual(result["provider"], "gemini")
        self.assertEqual(
            result["base_url"],
            "https://generativelanguage.googleapis.com/v1beta",
        )
        self.assertEqual(
            result["models"], ["gemini-2.5-flash-lite", "gemini-3.8-flash"]
        )
        self.assertEqual(result["model_count"], 2)

    def test_error_redacts_echoed_key(self):
        exc, calls = chat_error(
            self.client,
            response=make_response(
                {
                    "error": {
                        "code": 400,
                        "message": f"API key not valid: {GEMINI_SECRET}",
                        "status": "INVALID_ARGUMENT",
                    }
                },
                status=400,
            ),
            model="gemini-2.5-flash-lite",
        )
        self.assertEqual(calls, 1)
        text = str(exc)
        self.assertEqual(exc.status_code, 400)
        self.assertFalse(exc.retryable)
        self.assertIn("Gemini", text)
        self.assertIn("400", text)
        self.assertIn("API key not valid", text)
        self.assertNotIn(GEMINI_SECRET, text)
        self.assertIn("[redacted]", text)
        self.assertNotIn("x-goog-api-key", text)

    @mock.patch(POST)
    def test_parallel_style_usage_counts(self, post):
        """thoughtsTokenCount se expone aparte de candidatesTokenCount."""
        post.return_value = make_response(
            gemini_ok(
                "ok",
                usage_metadata={
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "thoughtsTokenCount": 3,
                },
            )
        )
        response = self.client.chat(
            [{"role": "user", "content": "Hola"}], "gemini-2.5-flash-lite"
        )
        self.assertEqual(response.usage.output_tokens, 5)
        self.assertEqual(response.usage.reasoning_tokens, 3)
        self.assertEqual(response.usage.cached_input_tokens, 0)


class ChatValidationTests(unittest.TestCase):
    def setUp(self):
        self.client = create_ai_client("deepseek", SECRET)
        self.messages = [{"role": "user", "content": "Hola"}]

    @mock.patch(POST)
    def test_invalid_messages_raise_before_request(self, post):
        cases = (
            None,
            [],
            (),
            "hola",
            ["no-es-dict"],
            [{"role": "user"}],
            [{"role": "tool", "content": "x"}],
            [{"role": ["user"], "content": "x"}],
            [{"role": "user", "content": 5}],
        )
        for messages in cases:
            with self.subTest(messages=messages):
                with self.assertRaises(AIProviderConfigError):
                    self.client.chat(messages, "deepseek-flash")
        post.assert_not_called()

    @mock.patch(POST)
    def test_invalid_model_raises_before_request(self, post):
        for model in ("", "   ", None, 42, ["deepseek-flash"]):
            with self.subTest(model=model):
                with self.assertRaises(AIProviderConfigError):
                    self.client.chat(self.messages, model)
        post.assert_not_called()

    @mock.patch(POST)
    def test_invalid_max_tokens_raises_before_request(self, post):
        for max_tokens in (0, -1, 1.5, "10", None, True):
            with self.subTest(max_tokens=max_tokens):
                with self.assertRaises(AIProviderConfigError):
                    self.client.chat(
                        self.messages, "deepseek-flash", max_tokens=max_tokens
                    )
        post.assert_not_called()

    @mock.patch(POST)
    def test_invalid_temperature_raises_before_request(self, post):
        for temperature in (-0.1, float("nan"), float("inf"), "0.2", None, True):
            with self.subTest(temperature=temperature):
                with self.assertRaises(AIProviderConfigError):
                    self.client.chat(
                        self.messages,
                        "deepseek-flash",
                        temperature=temperature,
                    )
        post.assert_not_called()

    @mock.patch(POST)
    def test_valid_boundary_parameters_are_sent(self, post):
        post.return_value = make_response(openai_ok("ok"))
        self.client.chat(
            [{"role": "user", "content": "Hola"}],
            "deepseek-flash",
            max_tokens=1,
            temperature=0,
        )
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["max_tokens"], 1)
        self.assertEqual(body["temperature"], 0.0)


class PriceCalculationSmokeTests(unittest.TestCase):
    """Casos de coste exigidos al módulo de proveedores."""

    def test_deepseek_peak_off_peak_and_cache(self):
        peak = datetime(2026, 12, 21, 2, 0, tzinfo=UTC)
        off_peak = datetime(2026, 12, 21, 5, 0, tzinfo=UTC)
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash", 1_000_000, 1_000_000, when=peak
            ),
            1.50,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash", 1_000_000, 1_000_000, when=off_peak
            ),
            0.75,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash",
                1_000_000,
                500_000,
                cached_input_tokens=600_000,
                when=peak,
            ),
            0.7236,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "deepseek-flash",
                1_000_000,
                500_000,
                cached_input_tokens=600_000,
                when=off_peak,
            ),
            0.3618,
        )

    def test_gemini_38_promo_vs_2027(self):
        self.assertAlmostEqual(
            calculate_cost_usd(
                "gemini-3.8-flash",
                1_000_000,
                1_000_000,
                when=datetime(2026, 12, 25, tzinfo=UTC),
            ),
            4.50,
        )
        self.assertAlmostEqual(
            calculate_cost_usd(
                "gemini-3.8-flash",
                1_000_000,
                1_000_000,
                when=datetime(2027, 1, 1, tzinfo=UTC),
            ),
            9.00,
        )

    def test_alibaba_qwen37_base_tier(self):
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


if __name__ == "__main__":
    unittest.main()

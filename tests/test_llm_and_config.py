"""Offline unit tests for navagent.config and navagent.llm providers."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from navagent.config import LLMConfigError, load_dotenv, load_llm_config
from navagent.llm import (
    ChatMessage,
    LLMFailureError,
    LLMResponse,
    OllamaClient,
    OpenAICompatibleClient,
    StubLLMClient,
    ToolCall,
    ToolSpec,
    create_llm_client,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_SAMPLE_TOOLS = (
    ToolSpec(
        name="generate_routes",
        description="Generate candidate routes.",
        parameters={
            "type": "object",
            "properties": {"strategy": {"type": "string"}},
            "required": ["strategy"],
        },
    ),
)


class _FakeHTTPResponse:
    """Minimal context-manager HTTP response stub."""

    def __init__(self, payload: dict[str, object] | bytes) -> None:
        if isinstance(payload, bytes):
            self._raw = payload
        else:
            self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class TestConfigAndDotenv(unittest.TestCase):
    """Tests for .env parsing, non-overriding env semantics, and provider config."""

    def test_env_example_contains_exact_required_variables(self) -> None:
        example_text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        for var in (
            "LLM_PROVIDER",
            "LLM_BASE_URL",
            "LLM_MODEL",
            "LLM_API_KEY",
            "OLLAMA_BASE_URL",
            "OLLAMA_MODEL",
        ):
            self.assertIn(var, example_text)
        self.assertNotIn("OPENAI_", example_text)

    def test_dotenv_does_not_override_existing_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "# Comment line",
                        "LLM_PROVIDER=openai_compatible",
                        'LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"',
                        "LLM_MODEL=model-from-dotenv",
                        "export LLM_API_KEY='placeholder-test-secret'",
                    ]
                ),
                encoding="utf-8",
            )
            existing = {"LLM_MODEL": "model-already-in-env"}
            cfg = load_llm_config(env_path=env_file, environ=existing)
            self.assertEqual(cfg.provider, "openai_compatible")
            self.assertEqual(
                cfg.base_url,
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            self.assertEqual(cfg.model, "model-already-in-env")
            self.assertEqual(cfg.api_key, "placeholder-test-secret")
            # Ensure api_key never appears in repr or safe dict.
            self.assertNotIn("placeholder-test-secret", repr(cfg))
            self.assertNotIn("placeholder-test-secret", str(cfg.to_safe_dict()))

    def test_load_dotenv_updates_os_environ_without_overriding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "TEST_NAV_KEEP=from_file\nTEST_NAV_NEW=new_from_file\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TEST_NAV_KEEP": "from_os"}, clear=False):
                os.environ.pop("TEST_NAV_NEW", None)
                applied = load_dotenv(env_file)
                self.assertEqual(os.environ["TEST_NAV_KEEP"], "from_os")
                self.assertEqual(os.environ["TEST_NAV_NEW"], "new_from_file")
                self.assertEqual(applied, {"TEST_NAV_NEW": "new_from_file"})

    def test_provider_selection_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_env = Path(tmp) / "missing.env"

            cfg_openai = load_llm_config(
                env_path=missing_env,
                environ={
                    "LLM_PROVIDER": "openai_compatible",
                    "LLM_BASE_URL": "https://api.example.com/v1",
                    "LLM_MODEL": "example-model",
                    "LLM_API_KEY": "dummy-key",
                },
            )
            self.assertIsInstance(create_llm_client(cfg_openai), OpenAICompatibleClient)

            cfg_ollama = load_llm_config(
                env_path=missing_env,
                environ={
                    "LLM_PROVIDER": "ollama",
                    "OLLAMA_BASE_URL": "http://localhost:11434/",
                    "OLLAMA_MODEL": "qwen2.5:7b-instruct",
                },
            )
            ollama_client = create_llm_client(cfg_ollama)
            self.assertIsInstance(ollama_client, OllamaClient)
            assert isinstance(ollama_client, OllamaClient)
            self.assertEqual(ollama_client.endpoint_url, "http://localhost:11434/api/chat")

            cfg_stub = load_llm_config(
                env_path=missing_env,
                environ={"LLM_PROVIDER": "stub"},
            )
            self.assertIsInstance(create_llm_client(cfg_stub), StubLLMClient)

            # Reject legacy or unknown provider names and missing required variables.
            for bad_env in (
                {},
                {"LLM_PROVIDER": "openai", "LLM_BASE_URL": "u", "LLM_MODEL": "m", "LLM_API_KEY": "k"},
                {"LLM_PROVIDER": "unknown"},
                {"LLM_PROVIDER": "openai_compatible", "LLM_MODEL": "m", "LLM_API_KEY": "k"},
                {"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "u", "LLM_API_KEY": "k"},
                {"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "u", "LLM_MODEL": "m"},
                {"LLM_PROVIDER": "ollama"},
            ):
                with self.subTest(bad_env=bad_env):
                    with self.assertRaises(LLMConfigError):
                        load_llm_config(env_path=missing_env, environ=bad_env)


class TestHTTPClientsOffline(unittest.TestCase):
    """Tests for OpenAI-compatible and Ollama URLs, tool calling, and secret redaction."""

    def test_openai_url_joining_never_adds_v1(self) -> None:
        c1 = OpenAICompatibleClient(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            model="gemini-model",
            api_key="dummy",
        )
        self.assertEqual(
            c1.endpoint_url,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
        c2 = OpenAICompatibleClient(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-model",
            api_key="dummy",
        )
        self.assertEqual(
            c2.endpoint_url,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
        c3 = OpenAICompatibleClient(
            base_url="https://api.openai.com/v1",
            model="gpt-model",
            api_key="dummy",
        )
        self.assertEqual(
            c3.endpoint_url,
            "https://api.openai.com/v1/chat/completions",
        )

    def test_openai_native_tool_calling_and_secret_safety(self) -> None:
        captured: list[tuple[str, dict[str, object], dict[str, str], float]] = []
        secret = "sk-test-secret-do-not-leak-98765"

        def fake_opener(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
            captured.append((req.full_url, body, dict(req.headers), timeout))  # type: ignore[attr-defined]
            return _FakeHTTPResponse(
                {
                    "model": "test-model",
                    "choices": [
                        {
                            "message": {
                                "content": "Calling route generator.",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "generate_routes",
                                            "arguments": '{"strategy": "shortest"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                }
            )

        with patch("urllib.request.urlopen", side_effect=AssertionError("Must not call real network")):
            client = OpenAICompatibleClient(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                model="test-model",
                api_key=secret,
                timeout_s=12.5,
                backoff_base_s=0.0,
                opener=fake_opener,
            )
            self.assertNotIn(secret, repr(client))

            resp = client.chat(
                [
                    ChatMessage(role="system", content="You are a drone planner."),
                    ChatMessage(role="user", content="Find 3 routes."),
                    ChatMessage(
                        role="assistant",
                        tool_calls=(ToolCall(id="c0", name="generate_routes", arguments={"strategy": "direct"}),),
                    ),
                    ChatMessage(role="tool", tool_call_id="c0", name="generate_routes", content='{"valid": false}'),
                ],
                _SAMPLE_TOOLS,
            )

        self.assertEqual(len(captured), 1)
        url, req_body, req_headers, timeout = captured[0]
        self.assertEqual(
            url,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )
        self.assertEqual(timeout, 12.5)
        self.assertEqual(req_headers["Authorization"], f"Bearer {secret}")
        self.assertEqual(req_body["tools"][0]["function"]["name"], "generate_routes")  # type: ignore[index]
        self.assertEqual(resp.text, "Calling route generator.")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "generate_routes")
        self.assertEqual(resp.tool_calls[0].arguments, {"strategy": "shortest"})

    def test_ollama_native_tool_calling_offline(self) -> None:
        captured: list[tuple[str, dict[str, object]]] = []

        def fake_opener(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
            captured.append((req.full_url, body))  # type: ignore[attr-defined]
            return _FakeHTTPResponse(
                {
                    "model": "qwen2.5:7b-instruct",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "generate_routes",
                                    "arguments": {"strategy": "clearance"},
                                }
                            }
                        ],
                    },
                }
            )

        with patch("urllib.request.urlopen", side_effect=AssertionError("Must not call real network")):
            client = OllamaClient(
                base_url="http://localhost:11434",
                model="qwen2.5:7b-instruct",
                backoff_base_s=0.0,
                opener=fake_opener,
            )
            resp = client.chat(
                [{"role": "user", "content": "Find max clearance route."}],
                _SAMPLE_TOOLS,
            )

        self.assertEqual(len(captured), 1)
        url, req_body = captured[0]
        self.assertEqual(url, "http://localhost:11434/api/chat")
        self.assertFalse(req_body["stream"])
        self.assertEqual(req_body["tools"][0]["function"]["name"], "generate_routes")  # type: ignore[index]
        self.assertIsNone(resp.text)
        self.assertEqual(resp.tool_calls[0].name, "generate_routes")
        self.assertEqual(resp.tool_calls[0].arguments, {"strategy": "clearance"})


class TestRetriesAndMalformedReplies(unittest.TestCase):
    """Tests for bounded retries (<= 3), backoff, malformed replies, and error secrecy."""

    def test_retries_and_recovers_within_three_attempts(self) -> None:
        sleeps: list[float] = []
        retries: list[tuple[int, str]] = []
        client = StubLLMClient(
            [
                TimeoutError("timed out"),
                {"tool_calls": [{"id": "1", "name": "generate_routes", "arguments": "{bad json"}]},
                {"tool_calls": [{"id": "2", "name": "unknown_tool", "arguments": {}}]},
                LLMResponse(
                    text=None,
                    tool_calls=(ToolCall(id="3", name="generate_routes", arguments={"strategy": "shortest"}),),
                ),
            ],
            max_retries=3,
            backoff_base_s=0.1,
            sleep_fn=sleeps.append,
            retry_callback=lambda attempt, msg: retries.append((attempt, msg)),
        )

        resp = client.chat([{"role": "user", "content": "Plan"}], _SAMPLE_TOOLS)
        self.assertEqual(resp.tool_calls[0].arguments, {"strategy": "shortest"})
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(sleeps, [0.1, 0.2, 0.4])
        self.assertEqual([r[0] for r in retries], [1, 2, 3])

    def test_exhausted_retries_raise_llm_failure(self) -> None:
        failure_cases: list[tuple[str, list[object]]] = [
            ("timeouts", [TimeoutError("t")] * 4),
            (
                "invalid_tool_json",
                [{"tool_calls": [{"name": "generate_routes", "arguments": "{broken"}]}] * 4,
            ),
            (
                "non_dict_tool_args",
                [{"tool_calls": [{"name": "generate_routes", "arguments": "[1, 2]"}]}] * 4,
            ),
            (
                "unknown_tool_name",
                [{"tool_calls": [{"name": "invent_coords", "arguments": {}}]}] * 4,
            ),
            ("empty_reply", [LLMResponse(text="   ", tool_calls=())] * 4),
        ]

        for label, scripted in failure_cases:
            with self.subTest(case=label):
                sleeps: list[float] = []
                client = StubLLMClient(
                    scripted,
                    max_retries=3,
                    backoff_base_s=0.05,
                    sleep_fn=sleeps.append,
                )
                with self.assertRaises(LLMFailureError):
                    client.chat([{"role": "user", "content": "Plan"}], _SAMPLE_TOOLS)
                self.assertEqual(len(client.calls), 4)
                self.assertEqual(len(sleeps), 3)

    def test_http_503_retries_and_http_401_redacts_secrets(self) -> None:
        attempts = 0

        def opener_503_then_ok(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise urllib.error.HTTPError(
                    req.full_url,  # type: ignore[attr-defined]
                    503,
                    "Service Unavailable",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b"busy"),
                )
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": "Recovered after 503."}}]}
            )

        client_ok = OpenAICompatibleClient(
            base_url="https://api.example.com/v1",
            model="m",
            api_key="sk-secret-503",
            max_retries=3,
            backoff_base_s=0.0,
            opener=opener_503_then_ok,
        )
        resp = client_ok.chat([{"role": "user", "content": "Hi"}])
        self.assertEqual(resp.text, "Recovered after 503.")
        self.assertEqual(attempts, 3)

        secret = "AIzaTestFakeSecretKeyValue12345"
        logged_retries: list[str] = []

        def opener_401(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            raise urllib.error.HTTPError(
                req.full_url,  # type: ignore[attr-defined]
                401,
                "Unauthorized",
                {},  # type: ignore[arg-type]
                io.BytesIO(f"Invalid Bearer {secret}".encode("utf-8")),
            )

        client_401 = OpenAICompatibleClient(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            model="m",
            api_key=secret,
            max_retries=3,
            backoff_base_s=0.0,
            opener=opener_401,
            retry_callback=lambda _, msg: logged_retries.append(msg),
        )
        with self.assertRaises(LLMFailureError) as ctx:
            client_401.chat([{"role": "user", "content": "Hi"}])
        self.assertNotIn(secret, str(ctx.exception))
        self.assertEqual(logged_retries, [])

    def test_openai_preserves_extra_content_thought_signature_across_turns(self) -> None:
        captured_bodies: list[dict[str, object]] = []
        sig = "encrypted-google-thought-signature-abc123"

        def opener_two_turns(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
            captured_bodies.append(body)
            if len(captured_bodies) == 1:
                return _FakeHTTPResponse(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": None,
                                    "extra_content": {"google": {"thought_signature": "msg-sig"}},
                                    "tool_calls": [
                                        {
                                            "id": "call_sig_1",
                                            "type": "function",
                                            "function": {
                                                "name": "generate_routes",
                                                "arguments": '{"strategy": "shortest"}',
                                            },
                                            "extra_content": {"google": {"thought_signature": sig}},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                )
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": "Finished with signature preserved."}}]}
            )

        with patch("urllib.request.urlopen", side_effect=AssertionError("Must not call real network")):
            client = OpenAICompatibleClient(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                model="gemini-model",
                api_key="dummy-key",
                backoff_base_s=0.0,
                opener=opener_two_turns,
            )
            r1 = client.chat([{"role": "user", "content": "Plan"}], _SAMPLE_TOOLS)
            r2 = client.chat(
                [
                    ChatMessage(role="user", content="Plan"),
                    ChatMessage(
                        role="assistant",
                        content=r1.text,
                        tool_calls=r1.tool_calls,
                        extra_content=r1.extra_content,
                    ),
                    ChatMessage(
                        role="tool",
                        tool_call_id=r1.tool_calls[0].id,
                        name="generate_routes",
                        content='{"ok": true}',
                    ),
                ],
                _SAMPLE_TOOLS,
            )

        self.assertEqual(r2.text, "Finished with signature preserved.")
        self.assertEqual(len(captured_bodies), 2)
        sent_assistant = captured_bodies[1]["messages"][1]  # type: ignore[index]
        self.assertEqual(
            sent_assistant["extra_content"],  # type: ignore[index]
            {"google": {"thought_signature": "msg-sig"}},
        )
        self.assertEqual(
            sent_assistant["tool_calls"][0]["extra_content"],  # type: ignore[index]
            {"google": {"thought_signature": sig}},
        )

    def test_http_clients_retry_malformed_http_and_tool_replies(self) -> None:
        openai_payloads: list[bytes | dict[str, object]] = [
            b"not valid json",
            {"choices": []},
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {"id": "1", "function": {"name": "generate_routes", "arguments": "{bad"}}
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "Valid after retries",
                            "tool_calls": [],
                        }
                    }
                ]
            },
        ]

        def openai_opener(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(openai_payloads.pop(0))

        with patch("urllib.request.urlopen", side_effect=AssertionError("Must not call real network")):
            client = OpenAICompatibleClient(
                base_url="https://api.example.com/v1",
                model="m",
                api_key="dummy-key",
                max_retries=3,
                backoff_base_s=0.0,
                opener=openai_opener,
            )
            resp = client.chat([{"role": "user", "content": "Go"}], _SAMPLE_TOOLS)
        self.assertEqual(resp.text, "Valid after retries")
        self.assertEqual(openai_payloads, [])

        ollama_bad_payloads: list[dict[str, object]] = [
            {"message": {"role": "assistant", "content": ""}},
            {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "ghost_tool", "arguments": {}}}]}},
            {"message": {"role": "assistant", "content": "   "}},
            {"error": "temporary model overload"},
        ]

        def ollama_opener(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(ollama_bad_payloads.pop(0))

        with patch("urllib.request.urlopen", side_effect=AssertionError("Must not call real network")):
            ollama = OllamaClient(
                base_url="http://localhost:11434",
                model="qwen2.5:7b-instruct",
                max_retries=3,
                backoff_base_s=0.0,
                opener=ollama_opener,
            )
            with self.assertRaises(LLMFailureError):
                ollama.chat([{"role": "user", "content": "Go"}], _SAMPLE_TOOLS)
        self.assertEqual(ollama_bad_payloads, [])


if __name__ == "__main__":
    unittest.main()

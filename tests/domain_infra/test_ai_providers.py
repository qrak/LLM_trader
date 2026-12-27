
import asyncio
import json
import os
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from google.genai import errors

import src.platforms.ai_providers.anthropic_compatible as anthropic_module
import src.platforms.ai_providers.base as base_module
import src.platforms.ai_providers.openai_compatible as openai_compatible_module
import src.platforms.ai_providers.openrouter as openrouter_module
from src.config import loader as loader_module
from src.config.loader import VALID_PROVIDERS, Config
from src.config.markets import MarketSpec
from src.logger.market_log_context import MarketLogContext, MarketLogIdentity
from src.managers.provider_orchestrator import ProviderOrchestrator
from src.managers.provider_types import ProviderClients
from src.platforms.ai_providers.anthropic_compatible import AnthropicCompatibleClient
from src.platforms.ai_providers.base import BaseAIClient, CommandCodeRequestPacer
from src.platforms.ai_providers.deepseek import DeepSeekClient
from src.platforms.ai_providers.google import GoogleAIClient
from src.platforms.ai_providers.openai_compatible import OpenAICompatibleClient
from src.platforms.ai_providers.openrouter import OpenRouterClient
from src.platforms.ai_providers.response_models import ChatResponseModel
from src.utils import decorators as decorators_module
from tests.conftest import make_config

_OPENROUTER_MODELS = {"OPENROUTER_BASE_MODEL": "primary/model"}
_DEEPSEEK_USAGE_EXTRA = {
    "completion_tokens_details": SimpleNamespace(reasoning_tokens=5),
    "prompt_cache_hit_tokens": 7,
    "prompt_cache_miss_tokens": 4,
}
_GO_USAGE_EXTRA = {
    "cost": 0.0,
    "opencode": SimpleNamespace(billing_source="go", allowance=0.0041, list_cost=0.0101),
}


class _ControlledClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._real_sleep = asyncio.sleep

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay
        await self._real_sleep(0)


@pytest.fixture(autouse=True)
def _no_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(decorators_module, "_add_jitter", lambda _delay: 0.0)


def _google_client() -> GoogleAIClient:
    return GoogleAIClient(api_key="test-key", model="gemini-test", logger=MagicMock())


def _openrouter_client() -> OpenRouterClient:
    return OpenRouterClient(
        api_key="test-key", base_url="https://example.test/api/v1", logger=MagicMock()
    )


def _deepseek_client() -> DeepSeekClient:
    return DeepSeekClient(
        api_key="test-key", base_url="https://api.deepseek.test", logger=MagicMock()
    )


def _opencode_client(session_id: str = "llm-trader-test") -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://opencode.ai/inference/go/openai/v1",
        logger=MagicMock(),
        default_headers={"User-Agent": "llm-trader/1.0", "x-opencode-session": session_id},
    )


def _commandcode_client(request_pacer: CommandCodeRequestPacer | None = None) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://api.commandcode.ai/provider/v1",
        logger=MagicMock(),
        default_headers={"User-Agent": "llm-trader/1.0", "CommandCode-Session-Id": "llm-trader-test"},
        request_pacer=request_pacer,
    )


def _custom_client(protocol: str = "openai", headers: dict[str, str] | None = None) -> Any:
    if protocol == "anthropic":
        return AnthropicCompatibleClient(
            api_key="test-key", base_url="https://api.anthropic.test/v1", logger=MagicMock(),
            default_headers=headers,
        )
    return OpenAICompatibleClient(
        api_key="test-key", base_url="http://localhost:1234/v1", logger=MagicMock(),
        default_headers=headers,
    )


def _sdk_response(
    text: str | None = "ok",
    tokens: tuple[int, int, int] | None = (1, 2, 3),
    *,
    usage_extra: dict[str, Any] | None = None,
    response_id: str = "gen-123",
    model: str = "test-model",
    role: str = "assistant",
) -> SimpleNamespace:

    message = SimpleNamespace(role=role, content=text)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = None
    if tokens is not None:
        usage = SimpleNamespace(
            prompt_tokens=tokens[0],
            completion_tokens=tokens[1],
            total_tokens=tokens[2],
            **(usage_extra or {}),
        )
    return SimpleNamespace(choices=[choice], usage=usage, id=response_id, model=model)


def _google_sdk_response(text: str = "ok", cached_tokens: int = 0) -> SimpleNamespace:

    content = SimpleNamespace(parts=[SimpleNamespace(text=text)])
    candidate = SimpleNamespace(content=content)
    usage = SimpleNamespace(
        prompt_token_count=1, candidates_token_count=2, total_token_count=3,
        cached_content_token_count=cached_tokens,
    )
    return SimpleNamespace(candidates=[candidate], usage_metadata=usage)


def _openai_sdk(create: Any, models_list: Any | None = None) -> SimpleNamespace:

    models = SimpleNamespace(list=models_list) if models_list else SimpleNamespace()
    return SimpleNamespace(
        models=models, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def _rendered_info(logger: MagicMock) -> list[str]:
    lines: list[str] = []
    for call in logger.info.call_args_list:
        if not call.args:
            continue
        message = call.args[0]
        args = call.args[1:]
        lines.append(str(message % args if args and isinstance(message, str) else message))
    return lines


def _orchestrator_config(**overrides: Any) -> SimpleNamespace:

    config = make_config(**overrides)
    config.get_model_config = lambda _model: {"max_tokens": 16}
    return config


def _orchestrator(
    config: SimpleNamespace | None = None, **clients: Any
) -> ProviderOrchestrator:

    return ProviderOrchestrator(
        logger=MagicMock(),
        config=config if config else _orchestrator_config(),
        clients=ProviderClients(**clients),
    )


class _RecordingProvider:
    def __init__(self, responses: list[ChatResponseModel | None]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def chat_completion(
        self, model: str, _messages: list[dict[str, Any]], _model_config: dict[str, Any]
    ) -> ChatResponseModel | None:
        self.calls.append(("text", model))
        return self.responses.pop(0)


class _FakeHttpxResponse:
    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("GET", "https://example.test/api/v1/generation")
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=request,
                response=httpx.Response(self.status_code, request=request),
            )


class _FakeHttpxClient:
    def __init__(self, response: _FakeHttpxResponse) -> None:
        self._response = response
        self.requests: list[dict[str, Any]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb) -> bool:
        return False

    async def get(
        self, url: str, params: Any = None, headers: Any = None
    ) -> _FakeHttpxResponse:
        self.requests.append({"url": url, "params": params, "headers": headers})
        return self._response


def _patch_httpx(monkeypatch: pytest.MonkeyPatch, response: _FakeHttpxResponse) -> _FakeHttpxClient:

    fake = _FakeHttpxClient(response)
    monkeypatch.setattr(openrouter_module.httpx, "AsyncClient", lambda **_kwargs: fake)
    return fake


class TestClientConstructionAndShutdown:
    @pytest.mark.parametrize(
        ("factory", "base_url"),
        [
            (_openrouter_client, "https://example.test/api/v1"),
            (_deepseek_client, "https://api.deepseek.test"),
            (_custom_client, "http://localhost:1234/v1"),
        ],
        ids=["openrouter", "deepseek", "custom"],
    )
    async def test_initialize_client_builds_sdk_with_provider_credentials_and_no_sdk_retries(
        self, factory: Any, base_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []

        def fake_async_openai(**kwargs: Any) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace()

        monkeypatch.setattr(openai_compatible_module, "AsyncOpenAI", fake_async_openai)
        client = factory()

        await client._initialize_client()

        assert calls == [
            {
                "api_key": "test-key",
                "base_url": base_url,
                "default_headers": {},
                "timeout": httpx.Timeout(connect=30.0, read=600.0, write=600.0, pool=600.0),
                "max_retries": 0,
            }
        ]
        assert client._client is not None

    async def test_close_awaits_sdk_teardown_and_clears_the_handle(self) -> None:

        for factory in (_openrouter_client, _deepseek_client, _custom_client):
            client = factory()
            close_mock = AsyncMock()
            client._client = SimpleNamespace(close=close_mock)

            await client.close()

            close_mock.assert_awaited_once()
            assert client._client is None, factory.__name__

        google = _google_client()
        aclose = AsyncMock()
        google.client = SimpleNamespace(aio=SimpleNamespace(aclose=aclose))

        await google.close()

        aclose.assert_awaited_once()
        assert google.client is None


class TestSharedBaseContract:
    def test_shared_base_helpers_are_inherited_by_every_client(self) -> None:
        for factory in (
            _google_client,
            _openrouter_client,
            _deepseek_client,
            _custom_client,
            _opencode_client,
            _commandcode_client,
        ):
            client = factory()
            assert isinstance(client, BaseAIClient)

            client.api_key = "secret-api-key"
            assert client._sanitize_error_message("boom secret-api-key") == "boom [REDACTED_API_KEY]"
            assert client._sanitize_error_message(
                "boom https://api.example/v1?token=SECRET"
            ) == "boom https://api.example/v1?[REDACTED]"

            assert client._detect_unsupported_param(
                "got an unexpected keyword argument 'reasoning_effort'"
            ) == "reasoning_effort"
            assert client._detect_unsupported_param("unknown parameter: 'top_k'") == "top_k"
            assert client._detect_unsupported_param(
                "Additional properties are not allowed ('thinking_budget' was unexpected)"
            ) == "thinking_budget"
            assert client._detect_unsupported_param("plain provider failure") is None
            assert client._detect_unsupported_param(
                "Error code: 400 - Unsupported parameter: 'reasoning_effort' is not supported with this model"
            ) == "reasoning_effort"
            assert client._detect_unsupported_param("Error code: 400 - Invalid parameter: 'top_p'.") == "top_p"

    async def test_an_unhandled_provider_error_never_logs_the_api_key(self) -> None:

        logger = MagicMock()
        client = _openrouter_client()
        client.logger = logger
        client.api_key = "sk-live-SECRET-123456"
        client._client = _openai_sdk(AsyncMock(side_effect=RuntimeError("400 bad request sk-live-SECRET-123456")))

        await client._chat("m", [{"role": "user", "content": "x"}], {})

        logged = " ".join(str(arg) for call in logger.error.call_args_list for arg in call.args)
        assert "sk-live-SECRET-123456" not in logged
        assert "[REDACTED_API_KEY]" in logged

    async def test_timeout_log_includes_exception_and_cause_classes_without_cause_secret(self) -> None:
        logger = MagicMock()
        client = _commandcode_client()
        client.logger = logger
        cause = httpx.ConnectTimeout("connect timeout https://secret.example/?token=SECRET")
        error = RuntimeError("Request timed out.")
        error.__cause__ = cause
        client._client = _openai_sdk(AsyncMock(side_effect=error))

        await client._chat("m", [{"role": "user", "content": "x"}], {})

        logged = " ".join(str(arg) for call in logger.error.call_args_list for arg in call.args)
        assert "RuntimeError cause=ConnectTimeout" in logged
        assert "Request timed out." in logged
        assert "SECRET" not in logged

    async def test_timeout_log_uses_unknown_cause_when_exception_has_no_cause(self) -> None:
        logger = MagicMock()
        client = _commandcode_client()
        client.logger = logger
        client._client = _openai_sdk(AsyncMock(side_effect=RuntimeError("Request timed out.")))

        await client._chat("m", [{"role": "user", "content": "x"}], {})

        logged = " ".join(str(arg) for call in logger.error.call_args_list for arg in call.args)
        assert "RuntimeError cause=unknown" in logged


class TestGoogleGenerationConfig:
    @pytest.mark.parametrize(
        ("model_config", "include_thinking", "expect_thinking"),
        [
            ({"max_tokens": 123, "thinking_level": "medium"}, True, True),
            ({"max_tokens": 123}, False, False),
            ({"max_tokens": 123, "thinking_level": "high"}, False, False),
            ({"max_tokens": 123, "thinking_level": "ultra"}, True, False),
            (
                {"max_tokens": 123, "temperature": 0.7, "top_p": 0.9, "top_k": 40},
                False,
                False,
            ),
        ],
        ids=[
            "thinking",
            "no-thinking",
            "thinking-off",
            "unknown-thinking-level",
            "sampling-ignored",
        ],
    )
    def test_generation_config_sends_tokens_and_thinking(
        self,
        model_config: dict[str, Any],
        include_thinking: bool,
        expect_thinking: bool,
    ) -> None:

        client = _google_client()

        config = client._create_generation_config(
            model_config,
            include_thinking=include_thinking,
        )
        dumped = config.model_dump(exclude_none=False)

        assert dumped["max_output_tokens"] == 123
        assert dumped["temperature"] is None
        assert dumped["top_p"] is None
        assert dumped["top_k"] is None
        assert (config.thinking_config is not None) is expect_thinking


class TestGoogleThinkingFallback:
    def test_unsupported_feature_detection_uses_sdk_error_details(self) -> None:

        client = _google_client()
        thinking_error = errors.APIError(
            400, {"error": {"message": "Invalid thinking_config field", "status": "INVALID_ARGUMENT"}}
        )
        code_error = errors.APIError(
            400, {"error": {"message": "unsupported code_execution tool", "status": "INVALID_ARGUMENT"}}
        )

        assert client._should_retry_without_thinking(thinking_error)
        assert not client._should_retry_without_thinking(code_error)
        assert not client._should_retry_without_thinking(
            errors.APIError(403, {"error": {"message": "Invalid thinking_config field"}})
        )
        assert not client._should_retry_without_thinking(ValueError("network hiccup"))

    async def test_chat_completion_retries_without_thinking_only_for_thinking_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        client = _google_client()
        generate_content = AsyncMock(
            side_effect=[
                ValueError("400 invalid thinking_config field"),
                _google_sdk_response("ok"),
            ]
        )
        client.client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        )

        response = await client.chat_completion(
            model="gemini-test",
            messages=[{"role": "user", "content": "hello"}],
            model_config={"max_tokens": 123, "thinking_level": "high"},
        )

        assert response.choices[0].message.content == "ok"
        assert response.usage.prompt_tokens == 1
        assert response.usage.completion_tokens == 2
        assert response.usage.total_tokens == 3
        assert generate_content.await_count == 2
        first_config = generate_content.await_args_list[0].kwargs["config"]
        second_config = generate_content.await_args_list[1].kwargs["config"]
        assert first_config.thinking_config is not None
        assert second_config.thinking_config is None

        failing = _google_client()
        rejections = AsyncMock(side_effect=ValueError("400 invalid model"))
        failing.client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=rejections))
        )
        handler = MagicMock(return_value=None)
        monkeypatch.setattr(failing, "_handle_exception", handler)

        assert (
            await failing.chat_completion(
                model="gemini-test",
                messages=[{"role": "user", "content": "hello"}],
                model_config={"max_tokens": 123, "thinking_level": "high"},
            )
            is None
        )
        assert rejections.await_count == 1
        handler.assert_called_once()


class TestOpenRouterRequestWiring:
    async def test_chat_completion_forwards_config_without_consuming_reasoning(self) -> None:

        client = _openrouter_client()
        create = AsyncMock(return_value=_sdk_response())
        client._client = _openai_sdk(create)
        shared_config = {"max_tokens": 128, "openrouter_reasoning_effort": "max"}

        first = await client.chat_completion(
            model="openrouter/model",
            messages=[{"role": "user", "content": "hello"}],
            model_config=shared_config,
        )
        second = await client.chat_completion(
            model="openrouter/model",
            messages=[{"role": "user", "content": "again"}],
            model_config=shared_config,
        )

        assert first.choices[0].message.content == "ok"
        assert second.usage.total_tokens == 3
        assert create.await_count == 2
        for call in create.await_args_list:
            assert call.kwargs["model"] == "openrouter/model"
            assert call.kwargs["max_tokens"] == 128
            assert call.kwargs["extra_body"] == {"reasoning": {"effort": "max"}}
            assert "reasoning" not in call.kwargs
            assert "openrouter_reasoning_effort" not in call.kwargs
        assert create.await_args_list[0].kwargs["messages"] == [
            {"role": "user", "content": "hello"}
        ]
        assert shared_config["openrouter_reasoning_effort"] == "max"

    async def test_chat_completion_filters_unsupported_params_and_keeps_penalties(self) -> None:

        client = _openrouter_client()
        create = AsyncMock(return_value=_sdk_response())
        client._client = _openai_sdk(create)

        await client.chat_completion(
            model="openrouter/model",
            messages=[{"role": "user", "content": "hello"}],
            model_config={
                "temperature": 0.7,
                "top_k": 40,
                "frequency_penalty": 0.1,
                "presence_penalty": 0.2,
                "freq_penalty": 0.3,
                "pres_penalty": 0.4,
                "thinking_budget": 100,
            },
        )

        sent = create.await_args.kwargs
        assert sent["temperature"] == 0.7
        assert sent["frequency_penalty"] == 0.1
        assert "presence_penalty" not in sent
        assert sent["extra_body"] == {"top_k": 40}
        assert "top_k" not in sent
        assert "freq_penalty" not in sent
        assert "pres_penalty" not in sent
        assert "thinking_budget" not in sent

    async def test_top_k_goes_into_extra_body_because_create_has_no_such_keyword(self) -> None:

        client = _opencode_client()
        create = AsyncMock(return_value=_sdk_response())
        client._client = _openai_sdk(create)

        await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hello"}],
            model_config={"max_tokens": 64, "temperature": 0.3, "top_p": 0.8, "top_k": 20},
        )

        sent = create.await_args.kwargs
        assert sent["temperature"] == 0.3
        assert sent["top_p"] == 0.8
        assert "top_k" not in sent
        assert sent["extra_body"] == {"top_k": 20}

    async def test_generation_cost_maps_the_rest_payload(self, monkeypatch: pytest.MonkeyPatch) -> None:

        client = _openrouter_client()
        fake = _patch_httpx(
            monkeypatch,
            _FakeHttpxResponse(
                200,
                {
                    "data": {
                        "model": "openrouter/model",
                        "total_cost": 0.001,
                        "tokens_prompt": 11,
                        "tokens_completion": 22,
                        "native_tokens_prompt": 33,
                        "native_tokens_completion": 44,
                    }
                },
            ),
        )

        cost = await client.get_generation_cost("gen-123", retry_delay=0)

        assert cost == {
            "model": "openrouter/model",
            "total_cost": 0.001,
            "prompt_tokens": 11,
            "completion_tokens": 22,
            "native_prompt_tokens": 33,
            "native_completion_tokens": 44,
        }
        request = fake.requests[0]
        assert request["url"] == "https://example.test/api/v1/generation"
        assert request["params"] == {"id": "gen-123"}
        assert request["headers"]["Authorization"] == "Bearer test-key"

        _patch_httpx(monkeypatch, _FakeHttpxResponse(200, {"data": None}))

        assert await client.get_generation_cost("gen-123", retry_delay=0) is None
        assert client.logger.warning.call_count == 0
        assert client.logger.debug.call_count == 0

    @pytest.mark.parametrize(
        ("status", "payload", "expect_debug"),
        [
            (404, {"error": {"message": "not found"}}, True),
            (500, {}, False),
            (429, {"error": {"message": "rate limited"}}, False),
            (401, {"error": {"message": "unauthorized"}}, False),
        ],
        ids=["not-indexed", "server-error", "rate-limited", "unauthorized"],
    )
    async def test_generation_cost_degrades_to_none_on_indexing_and_http_failures(
        self, monkeypatch: pytest.MonkeyPatch, status: int, payload: Any, expect_debug: bool
    ) -> None:

        client = _openrouter_client()
        _patch_httpx(monkeypatch, _FakeHttpxResponse(status, payload))

        assert await client.get_generation_cost("gen-123", retry_delay=0) is None
        assert client.logger.warning.call_count == (0 if expect_debug else 1)
        assert client.logger.debug.call_count == (1 if expect_debug else 0)


class TestDeepSeekRequestWiring:
    @pytest.mark.parametrize("empty_payload", [{}, {"choices": []}, {"choices": None}])
    async def test_empty_http_completion_is_retried_unchanged(
        self, empty_payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        content = '{"analysis": {"signal": "HOLD"}}'
        sleep = AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        requests: list[bytes] = []

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request.content)
            payload = empty_payload if len(requests) == 1 else {
                "id": "recovered",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            }
            return httpx.Response(200, json=payload)

        client = _deepseek_client()
        client._client = openai_compatible_module.AsyncOpenAI(
            api_key="test-key", base_url="https://api.deepseek.test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), max_retries=0,
        )
        kwargs = {
            "model": "deepseek-flash", "messages": [{"role": "user", "content": "Return JSON"}],
            "model_config": {"response_format": {"type": "json_object"}},
        }
        try:
            response = await client.chat_completion(**kwargs)
        finally:
            await client.close()

        assert response.choices[0].message.content == content
        assert len(requests) == 2
        assert requests[0] == requests[1]
        sleep.assert_awaited_once()

    @pytest.mark.parametrize("code", [401, 503])
    async def test_http_error_envelope_keeps_its_cause_and_retry_classification(
        self, code: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleep = AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        requests: list[bytes] = []

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request.content)
            return httpx.Response(200, json={"error": {"code": code, "message": "provider failure test-key"}})

        client = _deepseek_client()
        client._client = openai_compatible_module.AsyncOpenAI(
            api_key="test-key", base_url="https://api.deepseek.test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), max_retries=0,
        )
        try:
            response = await client.chat_completion(
                model="deepseek-flash", messages=[{"role": "user", "content": "Return JSON"}], model_config={},
            )
        finally:
            await client.close()

        assert response.error is not None
        assert str(code) in response.error
        assert "[REDACTED_API_KEY]" in response.error
        assert "test-key" not in response.error
        assert len(requests) == (6 if code == 503 else 1)
        assert sleep.await_count == len(requests) - 1
        assert all(body == requests[0] for body in requests)

    async def test_chat_completion_forwards_reasoning_effort_and_logs_cache_counters(self) -> None:

        client = _deepseek_client()
        create = AsyncMock(
            return_value=_sdk_response(
                "deepseek ok",
                (11, 22, 33),
                usage_extra=_DEEPSEEK_USAGE_EXTRA,
                response_id="ds-123",
                model="deepseek-flash",
            )
        )
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "hello"}],
            model_config={"max_tokens": 128, "reasoning_effort": "max"},
        )

        assert response.choices[0].message.content == "deepseek ok"
        assert response.usage.prompt_tokens == 11
        assert response.usage.completion_tokens == 22
        assert response.usage.total_tokens == 33
        sent = create.await_args.kwargs
        assert sent["model"] == "deepseek-flash"
        assert sent["reasoning_effort"] == "max"
        assert sent["max_tokens"] == 128
        assert sent["messages"] == [{"role": "user", "content": "hello"}]
        log_call = client.logger.info.call_args
        assert log_call[0][0] == (
            "DeepSeek token breakdown: prompt=%s, completion=%s (incl. reasoning=%s), "
            "total=%s, cache_hit=%s, cache_miss=%s, finish_reason=%s"
        )
        assert log_call[0][1:] == (11, 22, 5, 33, 7, 4, "stop")

    async def test_chat_completion_drops_rejected_parameter_and_retries(self) -> None:

        client = _deepseek_client()
        calls: list[dict[str, Any]] = []

        async def create(**kwargs: Any) -> SimpleNamespace:
            calls.append(kwargs)
            if len(calls) == 1:
                raise TypeError("got an unexpected keyword argument 'reasoning_effort'")
            return _sdk_response("retried ok", (11, 22, 33), usage_extra=_DEEPSEEK_USAGE_EXTRA)

        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "hello"}],
            model_config={"max_tokens": 8, "reasoning_effort": "max"},
        )

        assert response.choices[0].message.content == "retried ok"
        assert calls[0] == {
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "reasoning_effort": "max",
        }
        assert calls[1] == {
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
        }

    async def test_chat_completion_gives_up_when_parameter_rejection_persists(self) -> None:

        client = _deepseek_client()
        attempts: list[dict[str, Any]] = []

        async def create(**kwargs: Any) -> SimpleNamespace:
            attempts.append(kwargs)
            raise TypeError("got an unexpected keyword argument 'reasoning_effort'")

        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "hello"}],
            model_config={"max_tokens": 8, "reasoning_effort": "max"},
        )

        assert response is None
        assert len(attempts) == 2
        assert "reasoning_effort" in attempts[0]
        assert "reasoning_effort" not in attempts[1]

    async def test_json_output_mode_travels_with_the_request(self) -> None:

        json_mode = {"max_tokens": 128, "reasoning_effort": "max", "response_format": {"type": "json_object"}}
        text_client = _deepseek_client()
        text_create = AsyncMock(return_value=_sdk_response("{}", (11, 22, 33)))
        text_client._client = _openai_sdk(text_create)

        await text_client.chat_completion(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "hello"}],
            model_config=json_mode,
        )

        assert text_create.await_args.kwargs["response_format"] == {"type": "json_object"}

    async def test_empty_reply_is_resent_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:

        async def no_sleep(_delay: float) -> None:
            return None

        monkeypatch.setattr(asyncio, "sleep", no_sleep)
        client = _deepseek_client()
        calls: list[dict[str, Any]] = []
        replies = [
            _sdk_response("", (11, 22, 33), usage_extra=_DEEPSEEK_USAGE_EXTRA),
            _sdk_response(
                '{"analysis": {"signal": "HOLD"}}', (11, 22, 33), usage_extra=_DEEPSEEK_USAGE_EXTRA
            ),
        ]

        async def create(**kwargs: Any) -> SimpleNamespace:
            calls.append(kwargs)
            return replies[min(len(calls), len(replies)) - 1]

        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "hello"}],
            model_config={"max_tokens": 128, "response_format": {"type": "json_object"}},
        )

        assert len(calls) == 2
        assert calls[0] == calls[1]
        assert response.choices[0].message.content == '{"analysis": {"signal": "HOLD"}}'


class TestOpenAICompatibleWiring:
    async def test_unusable_reply_is_retried_until_a_json_reply_arrives(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        client = OpenAICompatibleClient(
            api_key="test-key",
            base_url="https://opencode.ai/inference/go/openai/v1",
            logger=MagicMock(),
            retry_on_empty=True,
        )
        calls: list[dict[str, Any]] = []
        replies = [
            _sdk_response("1) WHAT IS HAPPENING: cut before the JSON"),
            _sdk_response('```json\n{"analysis": {"signal": "HOLD"}}\n```'),
        ]

        async def create(**kwargs: Any) -> SimpleNamespace:
            calls.append(kwargs)
            return replies[min(len(calls), len(replies)) - 1]

        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert len(calls) == 2
        assert response.choices[0].message.content.startswith("```json")
        warnings = [str(call) for call in client.logger.warning.call_args_list]
        assert any("prose without a JSON object (finish_reason=stop)" in warning for warning in warnings)

    @pytest.mark.parametrize(
        ("factory", "url", "headers"),
        [
            (
                _opencode_client,
                "https://opencode.ai/inference/go/openai/v1/chat/completions",
                {"user-agent": "llm-trader/1.0", "x-opencode-session": "llm-trader-test"},
            ),
            (
                _commandcode_client,
                "https://api.commandcode.ai/provider/v1/chat/completions",
                {"user-agent": "llm-trader/1.0", "CommandCode-Session-Id": "llm-trader-test"},
            ),
            (_custom_client, "http://localhost:1234/v1/chat/completions", {}),
        ],
        ids=["opencode", "commandcode", "custom"],
    )
    async def test_endpoint_headers_and_model_reach_the_wire(
        self, factory: Any, url: str, headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:

        seen: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={
                "id": "gen-1", "object": "chat.completion", "created": 1, "model": "vendor/model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            })

        real_async_openai = openai_compatible_module.AsyncOpenAI

        def build_client(**kwargs: Any) -> Any:
            return real_async_openai(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))

        monkeypatch.setattr(openai_compatible_module, "AsyncOpenAI", build_client)
        client = factory()
        try:
            response = await client.chat_completion("vendor/model", [{"role": "user", "content": "hi"}], {"max_tokens": 8})
        finally:
            await client.close()

        assert response.choices[0].message.content == "ok"
        assert len(seen) == 1
        assert str(seen[0].url) == url
        for name, value in headers.items():
            assert seen[0].headers[name] == value
        if "x-opencode-session" not in headers:
            assert "x-opencode-session" not in seen[0].headers
        assert json.loads(seen[0].content)["model"] == "vendor/model"

    async def test_reasoning_effort_is_forwarded_only_when_the_config_carries_it(self) -> None:

        client = _commandcode_client()
        create = AsyncMock(return_value=_sdk_response("ok"))
        client._client = _openai_sdk(create)

        await client.chat_completion("m", [{"role": "user", "content": "hello"}], {"max_tokens": 64, "reasoning_effort": "high"})
        await client.chat_completion("m", [{"role": "user", "content": "hello"}], {"max_tokens": 64})

        assert create.await_args_list[0].kwargs["reasoning_effort"] == "high"
        assert "reasoning_effort" not in create.await_args_list[1].kwargs

    async def test_custom_endpoint_never_receives_the_openrouter_knob(self) -> None:

        client = _custom_client()
        create = AsyncMock(return_value=_sdk_response("ok"))
        client._client = _openai_sdk(create)

        await client.chat_completion(
            "local-model",
            [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"}],
            {"max_tokens": 64, "openrouter_reasoning_effort": "max"},
        )

        sent = create.await_args.kwargs
        assert "openrouter_reasoning_effort" not in sent
        assert sent["messages"][0] == {"role": "system", "content": "rules"}


class TestAnthropicCompatibleClient:
    @staticmethod
    def _wire(monkeypatch: pytest.MonkeyPatch, handle: Any) -> None:
        real = anthropic_module.httpx.AsyncClient
        monkeypatch.setattr(
            anthropic_module.httpx, "AsyncClient",
            lambda **kwargs: real(**kwargs, transport=httpx.MockTransport(handle)),
        )

    async def test_request_shape_and_response_mapping(self, monkeypatch: pytest.MonkeyPatch) -> None:

        seen: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={
                "id": "msg_1", "model": "claude-x", "type": "message", "role": "assistant",
                "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 11, "output_tokens": 22},
            })

        self._wire(monkeypatch, handle)
        client = _custom_client("anthropic")
        try:
            response = await client.chat_completion(
                "claude-x",
                [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"}],
                {"max_tokens": 64, "temperature": 1.0, "reasoning_effort": "high", "response_format": {"type": "json_object"}},
            )
        finally:
            await client.close()

        body = json.loads(seen[0].content)
        assert str(seen[0].url) == "https://api.anthropic.test/v1/messages"
        assert seen[0].headers["x-api-key"] == "test-key"
        assert seen[0].headers["anthropic-version"] == "2023-06-01"
        assert body == {"model": "claude-x", "max_tokens": 64, "system": "rules",
                        "messages": [{"role": "user", "content": "hi"}]}
        assert response.choices[0].message.content == "Hello"
        assert response.choices[0].finish_reason == "length"
        assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (11, 22, 33)
        assert response.id == "msg_1"

    @pytest.mark.parametrize(
        ("status", "prefix", "attempts"),
        [(429, "rate_limit:", 6), (529, "overloaded:", 6), (503, "overloaded:", 6), (401, "authentication:", 1)],
        ids=["rate-limited", "anthropic-overloaded", "unavailable", "bad-key"],
    )
    async def test_http_errors_map_to_retry_classes(
        self, status: int, prefix: str, attempts: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        seen: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(status, json={"type": "error", "error": {"type": "x", "message": "overloaded" if status == 529 else "nope"}})

        self._wire(monkeypatch, handle)
        client = _custom_client("anthropic")
        try:
            response = await client.chat_completion("claude-x", [{"role": "user", "content": "hi"}], {"max_tokens": 8})
        finally:
            await client.close()

        assert response.error.startswith(prefix)
        assert len(seen) == attempts


class TestMalformedPayloadDegradation:
    async def test_malformed_sdk_payloads_have_pinned_degradation(self) -> None:

        client = _deepseek_client()
        current: dict[str, Any] = {}

        async def create(**_kwargs: Any) -> Any:
            return current["payload"]

        client._client = _openai_sdk(create)

        async def invoke(payload: Any) -> ChatResponseModel | None:
            current["payload"] = payload
            return await client.chat_completion(
                model="deepseek-flash",
                messages=[{"role": "user", "content": "hi"}],
                model_config={},
            )

        no_choices = await invoke(SimpleNamespace(usage=None, id="x", model="m"))
        assert no_choices.error.startswith("Response creation error:")
        assert no_choices.choices == []

        empty_choices = await invoke(SimpleNamespace(choices=None, usage=None, id="x", model="m"))
        assert empty_choices.choices == []
        assert empty_choices.error is None
        assert empty_choices.usage is None

        none_usage = await invoke(_sdk_response("ok", None))
        assert none_usage.choices[0].message.content == "ok"
        assert none_usage.usage is None

        truncated = await invoke(
            _sdk_response(
                '{"signal": "BUY", "entry_price": 5', usage_extra=_DEEPSEEK_USAGE_EXTRA
            )
        )
        assert truncated.choices[0].message.content == '{"signal": "BUY", "entry_price": 5'
        assert truncated.error is None

        none_content = await invoke(_sdk_response(None, usage_extra=_DEEPSEEK_USAGE_EXTRA))
        assert none_content is not None
        assert none_content.choices[0].message.content == ""


class TestProviderRouting:
    async def test_the_configured_provider_serves_the_request_once(self) -> None:

        provider = _RecordingProvider([ChatResponseModel.from_content("HOLD")])
        orchestrator = _orchestrator(deepseek=provider)

        text = await orchestrator.get_text_response("deepseek", [{"role": "user", "content": "hi"}])

        assert text.success
        assert text.provider == "deepseek"
        assert text.model == "deepseek-flash"
        assert provider.calls == [("text", "deepseek-flash")]

    async def test_a_failed_model_is_not_followed_by_any_other_model(self) -> None:

        provider = _RecordingProvider([ChatResponseModel.from_error("rate_limit: busy")])
        orchestrator = _orchestrator(_orchestrator_config(**_OPENROUTER_MODELS), openrouter=provider)

        result = await orchestrator.get_text_response("openrouter", [{"role": "user", "content": "hello"}])

        assert not result.success
        assert result.model == "primary/model"
        assert provider.calls == [("text", "primary/model")]

    async def test_a_model_override_is_sent_as_given(self) -> None:

        provider = _RecordingProvider([ChatResponseModel.from_content("ok")])
        orchestrator = _orchestrator(_orchestrator_config(**_OPENROUTER_MODELS), openrouter=provider)

        result = await orchestrator.get_text_response(
            "openrouter", [{"role": "user", "content": "hello"}], model="override/model"
        )

        assert result.success
        assert provider.calls == [("text", "override/model")]

    async def test_an_unconfigured_provider_names_its_missing_setting(self) -> None:

        orchestrator = _orchestrator()

        result = await orchestrator.get_text_response("custom", [{"role": "user", "content": "hi"}])

        assert not result.success
        assert result.error == "Provider 'custom' is not available"
        orchestrator.logger.error.assert_called_once_with(
            "%s client not initialized. Check %s", "Custom endpoint", "custom_base_url in the configuration"
        )


class TestLoaderWiring:
    def test_provider_registry_and_deepseek_model_config_wiring(self) -> None:

        assert VALID_PROVIDERS == {"googleai", "openrouter", "deepseek", "opencode", "commandcode", "meta", "custom"}

        config = Config()
        model_config = config.get_model_config(config.DEEPSEEK_MODEL)

        assert "reasoning_effort" in model_config
        assert "openrouter_reasoning_effort" not in model_config
        assert model_config["response_format"] == {"type": "json_object"}

    def test_meta_model_config_sends_only_output_cap_and_reasoning_effort(self, tmp_path, monkeypatch) -> None:

        ini = tmp_path / "config.ini"
        ini.write_text(
            "[general]\ncrypto_pairs = BTC/USDC\ntimeframes = 4h\ncandle_limit = 999\n"
            "ai_chart_candle_limit = 125\nmarket_type = spot\n"
            "[ai_providers]\nprovider = meta\n"
            "[model_config]\nmax_tokens = 1024\nmeta_max_tokens = 12345\nmeta_reasoning_effort = max\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(loader_module, "CONFIG_DIR", tmp_path)
        monkeypatch.setattr(loader_module, "CONFIG_FILES", ("config.ini",))
        monkeypatch.setattr(loader_module, "KEYS_ENV_PATH", tmp_path / "missing.env")
        with patch.dict(os.environ, {"META_AI_API_KEY": "test-meta-key"}, clear=True):
            config = Config()

        assert config.get_model_config(config.META_MODEL) == {"max_tokens": 12345, "reasoning_effort": "max"}

    async def test_meta_client_sends_no_sampling_or_json_mode_parameters(self) -> None:

        client = OpenAICompatibleClient(
            api_key="test-meta-key", base_url="https://api.meta.ai/v1", logger=MagicMock()
        )
        create = AsyncMock(return_value=_sdk_response())
        client._client = _openai_sdk(create)

        await client.chat_completion(
            model="muse-ember-1.1",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 12345, "reasoning_effort": "max"},
        )

        kwargs = create.await_args.kwargs
        assert set(kwargs) == {"model", "messages", "max_tokens", "reasoning_effort"}
        assert kwargs["reasoning_effort"] == "max"

    @pytest.mark.parametrize("provider", ["all", "local", "blockrun"])
    def test_retired_provider_names_are_rejected(self, provider: str) -> None:

        unvalidated = Config.__new__(Config)
        unvalidated._config_data = {"ai_providers": {"provider": provider}}
        unvalidated._markets = (MarketSpec("BTC/USDC", "4h", "auto", "default"),)

        with pytest.raises(ValueError, match=f"Invalid AI provider '{provider}'"):
            unvalidated._validate_provider()

    def test_custom_provider_needs_a_base_url_and_a_known_protocol(self) -> None:

        missing_url = Config.__new__(Config)
        missing_url._config_data = {"ai_providers": {"provider": "custom"}}
        missing_url._markets = (MarketSpec("BTC/USDC", "4h", "auto", "default"),)
        with pytest.raises(RuntimeError, match="custom_base_url"):
            missing_url._validate_provider()

        bad_protocol = Config.__new__(Config)
        bad_protocol._config_data = {"ai_providers": {"provider": "custom", "custom_base_url": "http://x/v1", "custom_protocol": "grpc"}}
        bad_protocol._markets = (MarketSpec("BTC/USDC", "4h", "auto", "default"),)
        with pytest.raises(ValueError, match="custom_protocol"):
            bad_protocol._validate_provider()


class TestProviderClientsContainer:
    def test_all_lists_only_the_injected_clients(self) -> None:

        client = _custom_client()

        assert ProviderClients(custom=client).all() == [client]
        assert ProviderClients().all() == []


class TestReportedCost:
    async def test_go_allowance_is_read_from_the_usage_payload(self) -> None:

        client = _opencode_client()
        create = AsyncMock(return_value=_sdk_response(usage_extra=_GO_USAGE_EXTRA))
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None
        assert response.usage is not None
        assert response.usage.reported_cost == pytest.approx(0.0041)

    async def test_zero_balance_cost_is_not_taken_for_the_reported_amount(self) -> None:

        client = _opencode_client()
        create = AsyncMock(return_value=_sdk_response(usage_extra={"cost": 0.0}))
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None
        assert response.usage is not None
        assert response.usage.reported_cost is None

    async def test_usage_without_a_reported_amount_leaves_the_cost_to_the_estimate(self) -> None:

        client = _opencode_client()
        create = AsyncMock(return_value=_sdk_response())
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None
        assert response.usage is not None
        assert response.usage.reported_cost is None


def test_sdk_timeout_logs_transport_type_without_changing_retry_error():
    client = _opencode_client()
    error = RuntimeError("Request timed out.")
    error.__cause__ = httpx.ReadTimeout("sensitive detail")
    response = client.handle_common_errors(error)
    assert response.error == "timeout: Request timed out."
    client.logger.error.assert_called_once_with("Timeout error: %s (%s)", str(error), "ReadTimeout")


class TestContextLengthError:
    @pytest.mark.parametrize(
        "message",
        [
            "This model's maximum context length is 8192 tokens. However, your messages resulted in 9000 tokens.",
            "prompt is too long: 9500 tokens > 8192 maximum",
            "The input token count (9500) exceeds the maximum number of tokens allowed (8192).",
            "context_length_exceeded: prompt has 9500 tokens",
        ],
    )
    def test_too_long_prompt_is_classified_as_context_length(self, message: str) -> None:

        client = _opencode_client()
        logger = client.logger

        result = client.handle_common_errors(RuntimeError(message))

        assert result is not None
        assert result.error is not None and result.error.startswith("context_length:")
        logger.error.assert_called()
        assert "Prompt exceeds the model context" in logger.error.call_args.args[0]


class TestCacheUsage:
    async def test_opencode_gateway_cache_counters_reach_the_usage_model(self) -> None:

        client = _opencode_client()
        create = AsyncMock(return_value=_sdk_response(usage_extra={
            "cost": 0.00412,
            "opencode": SimpleNamespace(tokens=SimpleNamespace(
                cache_read=8000, cache_write_5m=100, cache_write_1h=40,
            )),
        }))
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None
        assert response.usage is not None
        assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (8000, 140)

    async def test_absent_cache_fields_are_not_treated_as_a_reported_zero(self) -> None:

        client = _opencode_client()
        create = AsyncMock(return_value=_sdk_response())
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None and response.usage is not None
        assert response.usage.cache_reported is False

    async def test_explicit_zero_cache_fields_are_marked_reported(self) -> None:

        client = _opencode_client()
        create = AsyncMock(return_value=_sdk_response(usage_extra={
            "opencode": SimpleNamespace(tokens=SimpleNamespace(
                cache_read=0, cache_write_5m=0, cache_write_1h=0,
            )),
        }))
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None and response.usage is not None
        assert response.usage.cache_reported is True
        assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (0, 0)

    async def test_commandcode_openai_style_details_fill_both_counters(self) -> None:

        client = _commandcode_client()
        create = AsyncMock(return_value=_sdk_response(usage_extra={
            "prompt_tokens_details": SimpleNamespace(cached_tokens=1234, cache_write_tokens=56),
        }))
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek/deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None
        assert response.usage is not None
        assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (1234, 56)

    async def test_deepseek_native_cache_hit_tokens_fill_only_the_read_counter(self) -> None:

        client = _deepseek_client()
        create = AsyncMock(return_value=_sdk_response(usage_extra=_DEEPSEEK_USAGE_EXTRA))
        client._client = _openai_sdk(create)

        response = await client.chat_completion(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "hi"}],
            model_config={"max_tokens": 32},
        )

        assert response is not None
        assert response.usage is not None
        assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (7, 0)

    def test_anthropic_cache_fields_are_mapped(self) -> None:

        client = _custom_client("anthropic")

        response = client._to_response({
            "id": "msg_1",
            "model": "claude-x",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {
                "input_tokens": 11, "output_tokens": 22,
                "cache_read_input_tokens": 900, "cache_creation_input_tokens": 300,
            },
        })

        assert response.usage is not None
        assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (900, 300)

    async def test_google_cached_content_tokens_are_mapped(self) -> None:

        client = _google_client()
        client.client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(return_value=_google_sdk_response(cached_tokens=64)),
            ))
        )

        response = await client.chat_completion(
            model="gemini-test",
            messages=[{"role": "user", "content": "hello"}],
            model_config={"max_tokens": 123},
        )

        assert response.usage is not None
        assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (64, 0)

class TestCommandCodePacing:
    async def test_first_slot_is_immediate_and_idle_skips_the_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        clock = _ControlledClock()
        monkeypatch.setattr(base_module, "monotonic", clock.monotonic)
        monkeypatch.setattr(base_module.asyncio, "sleep", clock.sleep)
        pacer = CommandCodeRequestPacer()

        assert await pacer.wait_for_slot() == (0, -1)
        clock.now += 0.04
        assert await pacer.wait_for_slot() == (60, 100)
        assert await pacer.wait_for_slot() == (100, 100)
        clock.now += 5.0
        assert await pacer.wait_for_slot() == (0, 5000)
        assert clock.sleeps == [pytest.approx(0.06), pytest.approx(0.1)]

    async def test_cancelled_waiter_releases_the_lock_without_consuming_a_slot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        clock = _ControlledClock()
        monkeypatch.setattr(base_module, "monotonic", clock.monotonic)
        pacer = CommandCodeRequestPacer()
        assert await pacer.wait_for_slot() == (0, -1)
        sleep_started = asyncio.Event()

        async def blocking_sleep(_delay: float) -> None:
            sleep_started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(base_module.asyncio, "sleep", blocking_sleep)
        waiter = asyncio.create_task(pacer.wait_for_slot())
        await asyncio.wait_for(sleep_started.wait(), timeout=1.0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        sleeps: list[float] = []

        async def advancing_sleep(delay: float) -> None:
            sleeps.append(delay)
            clock.now += delay

        monkeypatch.setattr(base_module.asyncio, "sleep", advancing_sleep)
        assert await pacer.wait_for_slot() == (100, 100)
        assert sleeps == [pytest.approx(0.1)]

    async def test_failed_attempt_logs_connect_timeout_and_trace_spans_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        clock = _ControlledClock()
        monkeypatch.setattr(base_module, "monotonic", clock.monotonic)
        monkeypatch.setattr(base_module.asyncio, "sleep", clock.sleep)
        client = _commandcode_client(CommandCodeRequestPacer())
        client.api_key = "sk-live-SECRET-123456"
        starts: list[float] = []

        async def create(**_kwargs: Any) -> SimpleNamespace:
            starts.append(clock.now)
            if len(starts) == 1:
                cause = httpx.ConnectTimeout("connect timeout https://secret.example/?token=SECRET")
                error = RuntimeError("Request timed out.")
                error.__cause__ = cause
                raise error
            return _sdk_response("ok")

        client._client = _openai_sdk(create)
        identity = MarketLogIdentity(market_id="btc", label="BTC/USDC 1h")
        with MarketLogContext.bind(identity):
            response = await client.chat_completion(
                "deepseek/deepseek-v4.1-flash",
                [{"role": "user", "content": "SECRET_PROMPT"}],
                {"max_tokens": 8},
            )

        assert response.choices[0].message.content == "ok"
        assert starts == [0.0, 0.1]
        info = _rendered_info(client.logger)
        start_lines = [line for line in info if line.startswith("Provider attempt start:")]
        result_lines = [line for line in info if line.startswith("Provider attempt:")]
        assert len(start_lines) == 2
        assert len(result_lines) == 2
        call_ids = {line.split("call_id=")[1].split()[0] for line in result_lines}
        assert len(call_ids) == 1
        assert len(next(iter(call_ids))) == 12
        assert all("provider=commandcode" in line for line in result_lines)
        assert all("market='BTC/USDC 1h'" in line for line in result_lines)
        assert all("model=deepseek/deepseek-v4.1-flash" in line for line in result_lines)
        assert "attempt=1" in result_lines[0] and "attempt=2" in result_lines[1]
        assert "interval_ms=-1" in start_lines[0] and "queue_ms=0" in start_lines[0]
        assert "interval_ms=100" in start_lines[1] and "queue_ms=100" in start_lines[1]
        assert "outcome=error" in result_lines[0]
        assert "error=ConnectTimeout" in result_lines[0]
        assert "result_class=RuntimeError" in result_lines[0]
        assert "cause=ConnectTimeout" in result_lines[0]
        assert "outcome=ok" in result_lines[1]
        assert "error=none" in result_lines[1]
        assert "result_class=success" in result_lines[1]
        assert "cause=none" in result_lines[1]
        assert all("attempt_ms=" in line for line in result_lines)
        logged = " ".join(info + [str(call) for call in client.logger.warning.call_args_list])
        assert "SECRET_PROMPT" not in logged
        assert "sk-live-SECRET-123456" not in logged

    async def test_long_retry_backoff_adds_no_queue_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        clock = _ControlledClock()
        monkeypatch.setattr(base_module, "monotonic", clock.monotonic)
        monkeypatch.setattr(base_module.asyncio, "sleep", clock.sleep)
        monkeypatch.setattr(decorators_module, "_add_jitter", lambda _delay: 2.0)
        client = _commandcode_client(CommandCodeRequestPacer())
        starts: list[float] = []

        async def create(**_kwargs: Any) -> SimpleNamespace:
            starts.append(clock.now)
            if len(starts) == 1:
                cause = httpx.ConnectTimeout("connect timeout")
                error = RuntimeError("Request timed out.")
                error.__cause__ = cause
                raise error
            return _sdk_response("ok")

        client._client = _openai_sdk(create)
        response = await client.chat_completion(
            "m", [{"role": "user", "content": "hi"}], {"max_tokens": 8}
        )

        assert response.choices[0].message.content == "ok"
        assert len(starts) == 2
        assert starts[1] - starts[0] == pytest.approx(2.0)
        assert clock.sleeps == [pytest.approx(2.0)]
        result_lines = [
            line for line in _rendered_info(client.logger) if line.startswith("Provider attempt:")
        ]
        assert len(result_lines) == 2
        assert "attempt=1" in result_lines[0] and "attempt=2" in result_lines[1]
        assert "queue_ms=0" in result_lines[1]
        assert "interval_ms=2000" in result_lines[1]

    async def test_param_retry_uses_the_limiter_and_keeps_call_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        clock = _ControlledClock()
        monkeypatch.setattr(base_module, "monotonic", clock.monotonic)
        monkeypatch.setattr(base_module.asyncio, "sleep", clock.sleep)
        client = _commandcode_client(CommandCodeRequestPacer())
        sent: list[dict[str, Any]] = []

        async def create(**kwargs: Any) -> SimpleNamespace:
            sent.append(dict(kwargs))
            if len(sent) == 1:
                raise RuntimeError("unexpected keyword argument 'max_tokens'")
            return _sdk_response("ok")

        client._client = _openai_sdk(create)
        response = await client.chat_completion(
            "m", [{"role": "user", "content": "hi"}], {"max_tokens": 8, "temperature": 0.2}
        )

        assert response.choices[0].message.content == "ok"
        assert len(sent) == 2
        assert sent[1]["temperature"] == 0.2
        assert "max_tokens" not in sent[1]
        result_lines = [
            line for line in _rendered_info(client.logger) if line.startswith("Provider attempt:")
        ]
        assert len(result_lines) == 2
        call_ids = {line.split("call_id=")[1].split()[0] for line in result_lines}
        assert len(call_ids) == 1
        assert "attempt=1" in result_lines[0] and "attempt=2" in result_lines[1]
        assert "outcome=error" in result_lines[0]
        assert "result_class=RuntimeError" in result_lines[0]
        assert "outcome=ok" in result_lines[1]
        assert clock.sleeps == [pytest.approx(0.1)]

    async def test_cancelled_sdk_attempt_logs_cancelled_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        clock = _ControlledClock()
        monkeypatch.setattr(base_module, "monotonic", clock.monotonic)
        monkeypatch.setattr(base_module.asyncio, "sleep", clock.sleep)
        client = _commandcode_client(CommandCodeRequestPacer())
        started = asyncio.Event()
        never = asyncio.Event()

        async def create(**_kwargs: Any) -> SimpleNamespace:
            started.set()
            await never.wait()

        client._client = _openai_sdk(create)
        identity = MarketLogIdentity(market_id="eth", label="ETH/USDC 1h")
        with MarketLogContext.bind(identity):
            task = asyncio.create_task(
                client.chat_completion("m", [{"role": "user", "content": "hi"}], {"max_tokens": 8})
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        result_lines = [
            line for line in _rendered_info(client.logger) if line.startswith("Provider attempt:")
        ]
        assert len(result_lines) == 1
        assert "outcome=error" in result_lines[0]
        assert "error=cancelled" in result_lines[0]
        assert "result_class=CancelledError" in result_lines[0]
        assert "cause=unknown" in result_lines[0]
        assert "attempt=1" in result_lines[0]
        assert "interval_ms=-1" in result_lines[0]

    async def test_non_commandcode_clients_do_not_wait_or_log_attempts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        sleeping = AsyncMock(side_effect=AssertionError("unexpected sleep"))
        monkeypatch.setattr(base_module.asyncio, "sleep", sleeping)
        trace_scope = MagicMock(side_effect=AssertionError("trace created"))
        monkeypatch.setattr(decorators_module.ApiCallTrace, "scope", trace_scope)
        reply = _sdk_response('{"signal": "HOLD"}')
        for client in (
            _opencode_client(),
            _deepseek_client(),
            _custom_client(),
            _openrouter_client(),
        ):
            client._client = _openai_sdk(AsyncMock(return_value=reply))
            response = await client.chat_completion(
                "m", [{"role": "user", "content": "hi"}], {"max_tokens": 8}
            )
            assert response.choices[0].message.content == '{"signal": "HOLD"}'
            assert client.request_pacer is None
            assert not any(
                line.startswith("Provider attempt") for line in _rendered_info(client.logger)
            )
        sleeping.assert_not_awaited()
        trace_scope.assert_not_called()

    async def test_nested_decorated_call_does_not_inherit_call_id(self) -> None:

        seen: list[tuple[str, str]] = []

        class _Traced:
            request_pacer = object()
            logger = MagicMock()

            @decorators_module.retry_api_call()
            async def inner(self) -> str:
                current = decorators_module.ApiCallTrace.current()
                assert current is not None
                seen.append(("inner", current.call_id))
                return "{}"

            @decorators_module.retry_api_call()
            async def outer(self) -> str:
                current = decorators_module.ApiCallTrace.current()
                assert current is not None
                seen.append(("outer", current.call_id))
                await self.inner()
                after = decorators_module.ApiCallTrace.current()
                assert after is not None
                seen.append(("outer_after", after.call_id))
                return "{}"

        assert await _Traced().outer() == "{}"
        assert [label for label, _ in seen] == ["outer", "inner", "outer_after"]
        assert seen[0][1] == seen[2][1]
        assert seen[0][1] != seen[1][1]

    async def test_paced_commandcode_client_keeps_headers_on_the_wire(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        seen: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={
                "id": "gen-1", "object": "chat.completion", "created": 1, "model": "vendor/model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            })

        real_async_openai = openai_compatible_module.AsyncOpenAI

        def build_client(**kwargs: Any) -> Any:
            return real_async_openai(
                **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
            )

        monkeypatch.setattr(openai_compatible_module, "AsyncOpenAI", build_client)
        client = _commandcode_client(CommandCodeRequestPacer())
        try:
            response = await client.chat_completion(
                "vendor/model", [{"role": "user", "content": "hi"}], {"max_tokens": 8}
            )
        finally:
            await client.close()

        assert response.choices[0].message.content == "ok"
        assert len(seen) == 1
        assert str(seen[0].url) == "https://api.commandcode.ai/provider/v1/chat/completions"
        assert seen[0].headers["user-agent"] == "llm-trader/1.0"
        assert seen[0].headers["CommandCode-Session-Id"] == "llm-trader-test"


class TestCustomHeadersOnTheWire:
    @staticmethod
    async def _send(client: Any) -> list[Any]:
        if isinstance(client, AnthropicCompatibleClient):
            seen: list[Any] = []

            def handle(request: Any) -> Any:
                seen.append(request)
                return httpx.Response(200, json={
                    "id": "m", "model": "model-x", "type": "message", "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                })

            original = anthropic_module.httpx.AsyncClient
            real = original

            class _Transport:
                def __new__(cls, **kwargs: Any) -> Any:
                    return real(**kwargs, transport=httpx.MockTransport(handle))

            anthropic_module.httpx.AsyncClient = _Transport
            try:
                try:
                    await client.chat_completion("model-x", [{"role": "user", "content": "hi"}], {"max_tokens": 8})
                finally:
                    await client.close()
            finally:
                anthropic_module.httpx.AsyncClient = original
            return seen

        seen = []

        def handle_openai(request: Any) -> Any:
            seen.append(request)
            return httpx.Response(200, json={
                "id": "c", "object": "chat.completion", "created": 1, "model": "model-x",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })

        real_async_openai = openai_compatible_module.AsyncOpenAI
        original = openai_compatible_module.AsyncOpenAI
        openai_compatible_module.AsyncOpenAI = lambda **kwargs: real_async_openai(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle_openai))
        )
        try:
            try:
                await client.chat_completion("model-x", [{"role": "user", "content": "hi"}], {"max_tokens": 8})
            finally:
                await client.close()
        finally:
            openai_compatible_module.AsyncOpenAI = original
        return seen

    @pytest.mark.parametrize("protocol", ["openai", "anthropic"])
    async def test_custom_headers_reach_the_wire(self, protocol: str) -> None:
        headers = {"CommandCode-Session-Id": "llm-trader-test", "X-Custom-Header": "value"}

        seen = await self._send(_custom_client(protocol, headers))

        assert len(seen) == 1
        for name, value in headers.items():
            assert seen[0].headers[name] == value
        if protocol == "anthropic":
            assert seen[0].headers["anthropic-version"] == "2023-06-01"

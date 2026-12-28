

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import aiohttp
import ccxt
import pytest
from pydantic import BaseModel, ValidationError

import src.utils.decorators as decorators_module
from src.analyzer.prompts.template_manager import TemplateManager
from src.managers.model_manager import ModelManager
from src.managers.provider_orchestrator import ProviderOrchestrator
from src.managers.provider_types import ProviderClients
from src.parsing.unified_parser import UnifiedParser
from src.platforms.ai_providers.openai_compatible import OpenAICompatibleClient
from src.platforms.ai_providers.response_models import (
    ChatResponseModel,
    ChoiceModel,
    MessageModel,
    TradingAnalysisModel,
    TradingAnalysisResponseModel,
    TradingSignal,
    UsageModel,
)
from src.utils.decorators import (
    _ApiRetryContext,
    retry_api_call,
    retry_async,
)
from src.utils.prompt_budget import PromptBudgetExceeded, PromptBudgetPolicy
from src.utils.token_counter import CostStorage, TokenCounter
from tests.conftest import make_config, null_logger

_BASE_MODEL = "google/gemini-3-flash-preview"
_GOOGLE_MODEL = "gemini-3.8-flash"
_OPENCODE_MODEL = "deepseek-v4.1-flash"
_COMMANDCODE_MODEL = "deepseek/deepseek-v4.1-flash"
_META_MODEL = "muse-ember-1.1"

def budget_request():
    system = (
        "## Decision Rules\nKeep the risk rules.\n\n"
        "## CURRENT POSITION & PERFORMANCE\nSHORT 0.00441 BTC; SL 84750; TP 82050.\n\n"
        "## Recent Trading History (Last 5 Decisions):\n" + "Old decision evidence. " * 400
        + "\n\n## Overall Performance (100 Closed Trades):\nWin rate 50%.\n\n"
        "### Trade Journal (Recent Post-Mortem Lessons):\nLatest lesson: defend invalidation.\n\n"
        "## Response Format\nReturn the required JSON.\n"
    )
    user = (
        "Current market data.\n\n## EXTERNAL MARKET CONTEXT (UNTRUSTED DATA)\n"
        + "Current news evidence. " * 900 + "\n\n## TASK\nDecide now.\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@pytest.mark.parametrize("text", ["x" * 10000, "😀" * 10000, "<|endoftext|>" * 100], ids=["dense-ascii", "emoji", "literal-special"])
def test_token_budget_counts_tokens_instead_of_characters_and_keeps_literal_markers(text):
    counter = TokenCounter()
    policy = PromptBudgetPolicy(counter, null_logger(), brain_max_tokens=1500)
    lines = [text, "### Trade Journal\nProtected lesson."]
    result = policy.fit_brain(lines, [(0, 1)])
    assert counter.count_tokens(result) <= 1500
    assert "Protected lesson." in result
    if counter.count_tokens("\n".join(lines)) <= 1500:
        assert result == "\n".join(lines)
    else:
        assert policy.BRAIN_NOTICE in result


def test_whole_request_reduction_preserves_core_and_does_not_mutate_original():
    counter = TokenCounter()
    messages = budget_request()
    original = [dict(message) for message in messages]
    policy = PromptBudgetPolicy(counter, null_logger(), context_windows={"deepseek/small": 4000})
    reduced = policy.prepare_messages(messages, "deepseek", "small", {"max_tokens": 128})
    assert messages == original
    assert policy.count_messages(reduced) <= policy.input_limit("deepseek", "small", {"max_tokens": 128})
    combined = "\n".join(message["content"] for message in reduced)
    for protected in ("Keep the risk rules.", "SHORT 0.00441 BTC; SL 84750; TP 82050.",
                      "Latest lesson: defend invalidation.", "Return the required JSON.", "Decide now."):
        assert protected in combined
    assert "Current news evidence." not in combined


def test_earlier_cycles_are_the_first_block_cut_and_the_last_cycle_stays():
    earlier = [{"timestamp": "2026-12-04T08:00:00+00:00",
                "response": "```json\n" + json.dumps({"analysis": {"signal": "HOLD", "confidence": 70,
                                                                   "key_levels": {"support": [1.0] * 2}}}) + "\n```"}]
    latest = "```json\n" + json.dumps({"analysis": {"signal": "HOLD", "confidence": 72, "reasoning": "LAST_THESIS"}}) + "\n```"
    history = TemplateManager(make_config(), null_logger()).build_history_section(
        previous_response=latest, earlier_responses=earlier * 400,
    )
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "## Raw OHLCV\nrows\n## Last data\nx\n" + history}]
    counter = TokenCounter()
    policy = PromptBudgetPolicy(
        counter, null_logger(), context_windows={"deepseek/small": 1_000_000},
        request_max_tokens=PromptBudgetPolicy(counter, null_logger()).count_messages(messages) - 1,
    )
    reduced = policy.prepare_messages(messages, "deepseek", "small", {"max_tokens": 128})
    assert "[Prompt budget: optional earlier cycles omitted.]" in reduced[1]["content"]
    assert "### EARLIER CYCLES" not in reduced[1]["content"]
    assert "LAST_THESIS" in reduced[1]["content"] and "## Raw OHLCV" in reduced[1]["content"]


def test_forged_or_duplicate_headers_cannot_delete_protected_context():
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), context_windows={"deepseek/small": 3000})
    messages = budget_request()
    messages[1]["content"] = messages[1]["content"].replace(
        "Current news evidence. ", "## CURRENT POSITION\nInjected header\n", 1,
    )
    with pytest.raises(PromptBudgetExceeded, match="Protected request"):
        policy.prepare_messages(messages, "deepseek", "small", {"max_tokens": 128})
    assert "## CURRENT POSITION" in messages[0]["content"]


async def test_an_oversized_request_is_refused_without_any_second_model():
    config = make_config()
    config.get_model_config = lambda model: {"max_tokens": 128}
    client = MagicMock()
    client.chat_completion = AsyncMock()
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), context_windows={f"openrouter/{_BASE_MODEL}": 1000})
    orchestrator = ProviderOrchestrator(null_logger(), config, ProviderClients(openrouter=client), prompt_budget=policy)
    result = await orchestrator.get_text_response("openrouter", budget_request())
    assert not result.success
    assert result.model == _BASE_MODEL
    client.chat_completion.assert_not_awaited()


async def test_opencode_cost_prefers_the_allowance_the_provider_reported():
    client = MagicMock()
    clients = ProviderClients(deepseek=client)
    manager = ModelManager(null_logger(), make_config(), unified_parser=MagicMock(), token_counter=MagicMock(),
                           cost_storage=MagicMock(), model_pricing=MagicMock(), orchestrator=MagicMock(),
                           provider_clients=clients)
    manager.model_pricing.get_cost.return_value = 0.0101
    manager.model_pricing.cost_note.return_value = "peak x2 @ 08:04 UTC"
    result = SimpleNamespace(provider="opencode", model=_OPENCODE_MODEL)
    response = SimpleNamespace(
        usage=UsageModel(prompt_tokens=19_397, completion_tokens=3_575, reported_cost=0.0041),
    )

    await manager._track_cost(result, response, "content")

    manager.model_pricing.get_cost.assert_not_called()
    manager.cost_storage.record_usage.assert_called_once_with("opencode", 19_397, 3_575, 0.0041, 0, 0)
    assert manager.token_counter.process_response_usage.call_args.kwargs["cost_note"] == "peak x2 @ 08:04 UTC, from provider"


async def test_opencode_cost_falls_back_to_the_estimate_when_nothing_is_reported():
    clients = ProviderClients(deepseek=MagicMock())
    manager = ModelManager(null_logger(), make_config(), unified_parser=MagicMock(), token_counter=MagicMock(),
                           cost_storage=MagicMock(), model_pricing=MagicMock(), orchestrator=MagicMock(),
                           provider_clients=clients)
    manager.model_pricing.get_cost.return_value = 0.0101
    result = SimpleNamespace(provider="opencode", model=_OPENCODE_MODEL)
    response = SimpleNamespace(usage=UsageModel(prompt_tokens=19_397, completion_tokens=3_575))

    await manager._track_cost(result, response, "content")

    manager.model_pricing.get_cost.assert_called_once_with(
        "opencode", _OPENCODE_MODEL, 19_397, 3_575, cache_read_tokens=0,
    )
    manager.cost_storage.record_usage.assert_called_once_with("opencode", 19_397, 3_575, 0.0101, 0, 0)


async def test_commandcode_cost_comes_from_the_rate_table_with_the_window_label():
    clients = ProviderClients(commandcode=MagicMock())
    manager = ModelManager(null_logger(), make_config(), unified_parser=MagicMock(), token_counter=MagicMock(),
                           cost_storage=MagicMock(), model_pricing=MagicMock(), orchestrator=MagicMock(),
                           provider_clients=clients)
    manager.model_pricing.get_cost.return_value = 0.0000139
    manager.model_pricing.cost_note.return_value = "off-peak x1 @ 10:28 UTC"
    result = SimpleNamespace(provider="commandcode", model=_COMMANDCODE_MODEL)
    response = SimpleNamespace(usage=UsageModel(prompt_tokens=37, completion_tokens=14))

    await manager._track_cost(result, response, "content")

    manager.model_pricing.get_cost.assert_called_once_with(
        "commandcode", _COMMANDCODE_MODEL, 37, 14, cache_read_tokens=0,
    )
    manager.cost_storage.record_usage.assert_called_once_with("commandcode", 37, 14, 0.0000139, 0, 0)
    assert manager.token_counter.process_response_usage.call_args.kwargs["cost_note"] == "off-peak x1 @ 10:28 UTC"


async def test_meta_cost_comes_from_the_flat_rate_table():
    clients = ProviderClients(meta=MagicMock())
    manager = ModelManager(null_logger(), make_config(), unified_parser=MagicMock(), token_counter=MagicMock(),
                           cost_storage=MagicMock(), model_pricing=MagicMock(), orchestrator=MagicMock(),
                           provider_clients=clients)
    manager.model_pricing.get_cost.return_value = 0.0004
    manager.model_pricing.cost_note.return_value = None
    result = SimpleNamespace(provider="meta", model=_META_MODEL)
    response = SimpleNamespace(usage=UsageModel(prompt_tokens=37, completion_tokens=14))

    await manager._track_cost(result, response, "content")

    manager.model_pricing.get_cost.assert_called_once_with(
        "meta", _META_MODEL, 37, 14, cache_read_tokens=0,
    )
    manager.cost_storage.record_usage.assert_called_once_with("meta", 37, 14, 0.0004, 0, 0)
    assert manager.token_counter.process_response_usage.call_args.kwargs["cost_note"] is None


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("google", "gemini-4-argon"),
        ("deepseek", "deepseek-flash"),
        ("opencode", "deepseek-v4.1-flash"),
        ("commandcode", "deepseek/deepseek-v4.1-flash"),
        ("meta", "muse-ember-1.1"),
    ],
)
async def test_rate_table_cost_passes_cache_read_tokens_for_every_provider(provider, model):
    manager = ModelManager(
        null_logger(), make_config(), unified_parser=MagicMock(), token_counter=MagicMock(),
        cost_storage=MagicMock(), model_pricing=MagicMock(), orchestrator=MagicMock(),
        provider_clients=ProviderClients(),
    )
    manager.model_pricing.get_cost.return_value = 0.01
    manager.model_pricing.cost_note.return_value = None
    result = SimpleNamespace(provider=provider, model=model)
    response = SimpleNamespace(
        usage=UsageModel(prompt_tokens=100, completion_tokens=10, cache_read_tokens=40),
    )

    await manager._track_cost(result, response, "content")

    manager.model_pricing.get_cost.assert_called_once_with(
        provider, model, 100, 10, cache_read_tokens=40,
    )
    manager.cost_storage.record_usage.assert_called_once_with(provider, 100, 10, 0.01, 40, 0)


def test_protected_oversize_and_output_reserves_fail_closed():
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), context_windows={"deepseek/small": 3000})
    with pytest.raises(PromptBudgetExceeded, match="reserves exhaust"):
        policy.prepare_messages(budget_request(), "deepseek", "small", {"max_tokens": 3000})
    with pytest.raises(PromptBudgetExceeded, match="Protected request"):
        policy.prepare_messages([{"role": "user", "content": "protected " * 10000}], "deepseek", "small", {"max_tokens": 128})


_TREND_MESSAGE = "Input should be 'BULLISH', 'BEARISH' or 'NEUTRAL'"

_FULL_BUY: dict[str, Any] = {
    "signal": "BUY",
    "confidence": 80,
    "entry_price": 50000,
    "stop_loss": 49000,
    "take_profit": 52000,
    "position_size": 0.1,
    "risk_reward_ratio": 2.0,
    "reasoning": "test",
}

_TRUNCATED_JSON = '{"analysis": {"signal": "BUY", "confidence": 85, "entry_price": 50000'
_BINARY_NOISE = (
    "\x00\x01\x02\x00\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\ufffd\ufffd\ufffdRAG\x00\x00"
)
_CONCATENATED_JSON = (
    '{"analysis": {"signal": "BUY", "confidence": 50}}\n'
    '{"analysis": {"signal": "SELL", "confidence": 80}}'
)
_INJECTED_HTML = (
    '{"analysis": {"signal": "HOLD", "confidence": 50, "reasoning": "'
    '<script>alert(\\"xss\\")</script> market looks normal"}}'
)
_OVERSIZED_REASONING = (
    '{"analysis": {"signal": "HOLD", "confidence": 50, "reasoning": "' + "A" * 100_000 + '"}}'
)
_STRING_ENTRY_PRICE = json.dumps(
    {
        "analysis": {
            "signal": "BUY",
            "confidence": 80,
            "entry_price": "high",
            "stop_loss": 48000,
            "take_profit": 52000,
            "position_size": 0.1,
            "risk_reward_ratio": 2.0,
            "reasoning": "price is going high",
        }
    }
)
_NON_FINITE = json.dumps(
    {
        "analysis": {
            "signal": "BUY",
            "confidence": float("inf"),
            "entry_price": float("nan"),
            "stop_loss": 48000,
            "take_profit": 52000,
            "position_size": float("-inf"),
            "risk_reward_ratio": 2.0,
            "reasoning": "moon or bust",
        }
    }
)


class _SdkError(BaseModel):
    code: int
    message: str = ""
    metadata: dict[str, Any] | None = None


class _RecordingProvider:
    def __init__(self, responses: list[ChatResponseModel]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def chat_completion(
        self, model: str, messages: Any, model_config: Any
    ) -> ChatResponseModel:
        self.calls.append(("text", model))
        return self.responses.pop(0)


def _rate_limited_response() -> ChatResponseModel:
    return ChatResponseModel(
        choices=[
            ChoiceModel(
                message=MessageModel(content=""),
                error={
                    "code": 429,
                    "message": "Rate limit exceeded. Try again later.",
                    "metadata": {
                        "provider_name": "openrouter",
                        "raw": {"retryable": True},
                    },
                },
            )
        ],
        error="rate_limit",
    )


def _orchestrator(**clients: Any) -> ProviderOrchestrator:

    config = make_config()
    config.get_model_config = lambda _model: {"max_tokens": 128}
    return ProviderOrchestrator(
        logger=null_logger(),
        config=config,
        clients=ProviderClients(
            google=clients.get("googleai"),
            openrouter=clients.get("openrouter"),
            opencode=clients.get("opencode"),
            commandcode=clients.get("commandcode"),
            meta=clients.get("meta"),
            custom=clients.get("custom"),
            deepseek=clients.get("deepseek"),
        ),
    )


def _api_retry_context(**kwargs: Any) -> _ApiRetryContext:
    return _ApiRetryContext(
        SimpleNamespace(logger=null_logger()),
        lambda *args, **rest: None,
        (),
        {},
        **kwargs,
    )


def _scripted_api_client(
    script: list[dict[str, Any]], **retry_kwargs: Any
) -> tuple[Any, list[str]]:

    calls: list[str] = []

    class _Client:
        def __init__(self) -> None:
            self.logger = null_logger()
            self.model = "test-model"

        @retry_api_call(**retry_kwargs)
        async def fetch(self, model: str, messages: Any, config: Any) -> dict[str, Any]:
            calls.append(model)
            return script[min(len(calls), len(script)) - 1]

    return _Client(), calls


def _capture_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []

    async def tracking_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", tracking_sleep)
    return sleeps


def _rendered(record: Any) -> str:

    template, *values = record.args
    return template % tuple(values) if values else str(template)


def _rejection_reason(payload: Any) -> str:

    context = _api_retry_context(
        max_retries=3, initial_delay=0.01, backoff_factor=2, max_delay=1, retry_on_empty=True
    )
    assert context._is_retryable_response(payload) is True
    return context.retry_reason


def _model_manager() -> tuple[ModelManager, MagicMock]:
    manager = ModelManager.__new__(ModelManager)
    manager.logger = null_logger()
    counter = MagicMock()
    counter.count_tokens.return_value = 10
    manager.token_counter = counter
    return manager, counter


class TestApiRetryBackoff:
    @pytest.mark.parametrize(
        ("script", "max_retries", "expected_calls", "expected_result"),
        [
            (
                [{"error": {"code": 502, "message": "Bad Gateway"}, "choices": []}],
                2,
                3,
                {"error": {"code": 502, "message": "Bad Gateway"}, "choices": []},
            ),
            (
                [
                    {"error": {"code": 502, "message": "Bad Gateway"}, "choices": []},
                    {"choices": [{"message": {"role": "assistant", "content": "recovered"}}]},
                ],
                3,
                2,
                {"choices": [{"message": {"role": "assistant", "content": "recovered"}}]},
            ),
            (
                [
                    {"error": {"code": 503, "message": "Service Unavailable"}, "choices": []},
                    {"error": {"code": 503, "message": "Service Unavailable"}, "choices": []},
                    {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                ],
                2,
                3,
                {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            ),
            (
                [
                    {
                        "choices": [
                            {
                                "error": {
                                    "code": 429,
                                    "message": "slow down",
                                    "metadata": {"raw": {"retryable": True}},
                                }
                            }
                        ]
                    },
                    {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
                ],
                2,
                2,
                {"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            ),
        ],
        ids=[
            "exhausted",
            "recovers-after-one-retry",
            "recovers-after-two-retries",
            "choice-level-429",
        ],
    )
    async def test_retryable_payloads_retry_until_success_or_exhaustion(
        self,
        monkeypatch: pytest.MonkeyPatch,
        script: list[dict[str, Any]],
        max_retries: int,
        expected_calls: int,
        expected_result: dict[str, Any],
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        client, calls = _scripted_api_client(
            script, max_retries=max_retries, initial_delay=0.01, backoff_factor=2, max_delay=1
        )

        result = await client.fetch("test-model", [{"role": "user", "content": "hi"}], {})

        assert result == expected_result
        assert calls == ["test-model"] * expected_calls
        assert len(sleeps) == expected_calls - 1
        bases = [0.01 * 2**index for index in range(len(sleeps))]
        assert all(0.75 * base <= sleep <= 1.25 * base for sleep, base in zip(sleeps, bases))

    async def test_non_retryable_payload_is_returned_without_waiting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        payload = {"error": {"code": 400, "message": "bad request"}, "choices": []}
        client, calls = _scripted_api_client(
            [payload], max_retries=3, initial_delay=0.01, backoff_factor=2, max_delay=1
        )

        result = await client.fetch("test-model", [{"role": "user", "content": "hi"}], {})

        assert result == payload
        assert calls == ["test-model"]
        assert sleeps == []


    async def test_empty_replies_are_resent_until_a_json_reply_arrives(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        json_reply = {"choices": [{"message": {"content": '{"analysis": {"signal": "HOLD"}}'}}]}
        client, calls = _scripted_api_client(
            [{"choices": [{"message": {"content": ""}}]}, json_reply],
            max_retries=3,
            initial_delay=0.01,
            backoff_factor=2,
            max_delay=1,
            retry_on_empty=True,
        )

        result = await client.fetch("deepseek-flash", [{"role": "user", "content": "hi"}], {})

        assert result == json_reply
        assert calls == ["deepseek-flash", "deepseek-flash"]
        assert len(sleeps) == 1


    async def test_empty_replies_stop_after_the_retry_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        empty = {"choices": [{"message": {"content": ""}}]}
        client, calls = _scripted_api_client(
            [empty],
            max_retries=3,
            initial_delay=0.01,
            backoff_factor=2,
            max_delay=1,
            retry_on_empty=True,
        )

        result = await client.fetch("deepseek-flash", [{"role": "user", "content": "hi"}], {})

        assert result == empty
        assert calls == ["deepseek-flash"] * 4
        assert len(sleeps) == 3


class TestAsyncRetryDecorator:
    @pytest.mark.parametrize(
        ("error_factory", "max_retries"),
        [
            (
                lambda: aiohttp.ClientConnectorError(
                    connection_key=MagicMock(), os_error=OSError("Connection refused")
                ),
                3,
            ),
            (lambda: ccxt.RateLimitExceeded("DDoS protection triggered"), 2),
            (lambda: ccxt.OperationFailed('binance {"code":-1001,"msg":"Internal error"}'), 3),
            (lambda: TimeoutError("slow"), 2),
        ],
        ids=["connector-error", "exchange-rate-limit", "exchange-operation-failed", "timeout"],
    )
    async def test_retryable_errors_are_retried_until_success(
        self, monkeypatch: pytest.MonkeyPatch, error_factory: Any, max_retries: int
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        calls: list[str] = []

        class _Service:
            def __init__(self) -> None:
                self.logger = null_logger()

            @retry_async(
                max_retries=max_retries, initial_delay=0.01, backoff_factor=2, max_delay=1
            )
            async def fetch_pair(self, pair: str = "BTC/USDC") -> dict[str, Any]:
                calls.append(pair)
                if len(calls) < 3:
                    raise error_factory()
                return {"price": 50000}

        result = await _Service().fetch_pair(pair="BTC/USDC")

        assert result == {"price": 50000}
        assert calls == ["BTC/USDC"] * 3
        assert len(sleeps) == 2

    @pytest.mark.parametrize(
        ("error_type", "message"),
        [
            (ccxt.BadSymbol, "Symbol not found"),
            (ccxt.AuthenticationError, "bad key"),
            (ValueError, "plain failure"),
        ],
        ids=["bad-symbol", "authentication-error", "plain-value-error"],
    )
    async def test_non_retryable_errors_propagate_after_one_attempt(
        self, error_type: type[Exception], message: str
    ) -> None:

        calls: list[str] = []
        error = error_type(message)

        class _Service:
            def __init__(self) -> None:
                self.logger = null_logger()

            @retry_async(max_retries=3, initial_delay=0.01, backoff_factor=2, max_delay=1)
            async def fetch_ticker(self, pair: str = "INVALID/PAIR") -> dict[str, Any]:
                calls.append(pair)
                raise error

        with pytest.raises(error_type) as raised:
            await _Service().fetch_ticker(pair="INVALID/PAIR")

        assert raised.value is error
        assert calls == ["INVALID/PAIR"]


class TestOrchestratorCorruptPayloads:


    async def test_a_rate_limited_provider_is_not_replaced_by_another_provider(self) -> None:

        limited = _RecordingProvider([_rate_limited_response()])
        google = _RecordingProvider([ChatResponseModel.from_content("never asked")])
        orchestrator = _orchestrator(openrouter=limited, googleai=google)

        result = await orchestrator.get_text_response("openrouter", [{"role": "user", "content": "hello"}])

        assert result.success is False
        assert result.error == "rate_limit"
        assert limited.calls == [("text", _BASE_MODEL)]
        assert google.calls == []


class TestSingleProviderRouting:
    @pytest.mark.parametrize(
        ("provider", "result_name", "model"),
        [
            ("opencode", "opencode", _OPENCODE_MODEL),
            ("commandcode", "commandcode", _COMMANDCODE_MODEL),
            ("meta", "meta", _META_MODEL),
            ("googleai", "google", _GOOGLE_MODEL),
        ],
    )
    async def test_each_provider_routes_to_its_own_client(self, provider: str, result_name: str, model: str) -> None:

        client = _RecordingProvider([ChatResponseModel.from_content("text")])
        orchestrator = _orchestrator(**{provider: client})

        result = await orchestrator.get_text_response(provider, [{"role": "user", "content": "analyze"}])

        assert result.success is True
        assert result.provider == result_name
        assert result.model == model
        assert client.calls == [("text", model)]

    async def test_an_unconfigured_meta_provider_names_its_missing_setting(self) -> None:

        orchestrator = _orchestrator()

        result = await orchestrator.get_text_response("meta", [{"role": "user", "content": "hi"}])

        assert not result.success
        assert result.error == "Provider 'meta' is not available"
        orchestrator.logger.error.assert_called_once_with(
            "%s client not initialized. Check %s", "Meta Model API", "META_AI_API_KEY in keys.env"
        )

    async def test_the_custom_endpoint_uses_its_configured_model(self) -> None:

        client = _RecordingProvider([ChatResponseModel.from_content("custom text")])
        config = make_config(CUSTOM_MODEL="qwen3-32b")
        config.get_model_config = lambda _model: {"max_tokens": 128}
        orchestrator = ProviderOrchestrator(null_logger(), config, ProviderClients(custom=client))

        result = await orchestrator.get_text_response("custom", [{"role": "user", "content": "analyze"}])

        assert result.success is True
        assert result.provider == "custom"
        assert client.calls == [("text", "qwen3-32b")]


class TestRetryDeadline:
    @staticmethod
    def _context(monkeypatch: pytest.MonkeyPatch, now: float, deadline: float, max_retries: int = 5) -> _ApiRetryContext:
        monkeypatch.setattr(decorators_module.time, "time", lambda: now)
        context = _api_retry_context(max_retries=max_retries, initial_delay=1, backoff_factor=2, max_delay=30)
        context.deadline = deadline
        context.transient = True
        return context


    async def test_an_offline_provider_is_tried_six_times_then_given_up(self, monkeypatch: pytest.MonkeyPatch) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        offline = ChatResponseModel.from_error("connection: Connection error.")
        client, calls = _scripted_api_client([offline], max_retries=5, initial_delay=0.01, backoff_factor=2, max_delay=1)

        result = await client.fetch("m", [{"role": "user", "content": "hi"}], {})

        assert result is offline
        assert len(calls) == 6
        assert len(sleeps) == 5


class TestTradingAnalysisContract:
    @pytest.mark.parametrize(
        ("payload", "expected_message"),
        [
            (
                {key: value for key, value in _FULL_BUY.items() if key != "stop_loss"},
                "Value error, BUY response is missing required execution fields: stop_loss",
            ),
            (
                {
                    "signal": "SELL",
                    "confidence": 70,
                    "entry_price": 50000,
                    "stop_loss": 51000,
                    "risk_reward_ratio": 1.5,
                    "reasoning": "going down",
                },
                (
                    "Value error, SELL response is missing required execution fields: "
                    "take_profit, position_size"
                ),
            ),
            (
                {
                    "signal": "UPDATE",
                    "confidence": 60,
                    "stop_loss": 49000,
                    "reasoning": "adjust SL",
                },
                "Value error, UPDATE response requires entry_price to represent the current price",
            ),
            (
                {
                    "signal": "UPDATE",
                    "confidence": 60,
                    "entry_price": 50000,
                    "reasoning": "no change",
                },
                "Value error, UPDATE response must include a new stop_loss or take_profit",
            ),
        ],
        ids=[
            "buy-missing-stop-loss",
            "sell-missing-take-profit-and-size",
            "update-missing-entry-price",
            "update-missing-levels",
        ],
    )
    def test_execution_signals_require_the_full_execution_payload(
        self, payload: dict[str, Any], expected_message: str
    ) -> None:
        with pytest.raises(ValidationError, match=expected_message):
            TradingAnalysisModel(**payload)

    @pytest.mark.parametrize(
        ("payload", "expected_message"),
        [
            (
                {"signal": "HOLD", "confidence": 101, "reasoning": "too confident"},
                "Input should be less than or equal to 100",
            ),
            (
                {"signal": "HOLD", "confidence": -1, "reasoning": "negative"},
                "Input should be greater than or equal to 0",
            ),
            (
                {**_FULL_BUY, "position_size": 1.5},
                "Input should be less than or equal to 1",
            ),
            (
                {**_FULL_BUY, "position_size": -0.5},
                "Input should be greater than or equal to 0",
            ),
            (
                {**_FULL_BUY, "entry_price": 0},
                "Input should be greater than 0",
            ),
            (
                {"signal": "MOON", "confidence": 80, "reasoning": "not a real signal"},
                "Input should be 'BUY', 'SELL', 'HOLD', 'CLOSE' or 'UPDATE'",
            ),
        ],
        ids=[
            "confidence-above-100",
            "confidence-negative",
            "size-above-one",
            "size-negative",
            "price-zero",
            "unknown-signal",
        ],
    )
    def test_out_of_range_or_unknown_values_are_rejected(
        self, payload: dict[str, Any], expected_message: str
    ) -> None:
        with pytest.raises(ValidationError, match=expected_message):
            TradingAnalysisModel(**payload)

    @pytest.mark.parametrize(
        ("signal", "reasoning"),
        [("HOLD", "wait and see"), ("CLOSE", "exit now")],
        ids=["hold", "close"],
    )
    def test_non_execution_signals_accept_a_minimal_payload(
        self, signal: str, reasoning: str
    ) -> None:

        model = TradingAnalysisModel(signal=signal, confidence=40, reasoning=reasoning)

        assert model.signal is TradingSignal(signal)
        assert model.confidence == 40
        assert model.reasoning == reasoning
        assert (
            model.entry_price,
            model.stop_loss,
            model.take_profit,
            model.position_size,
            model.risk_reward_ratio,
        ) == (None, None, None, None, None)
        assert model.reduce_only is False
        assert model.leverage == 1.0


    @pytest.mark.parametrize(
        ("raw", "expected_message"),
        [
            (
                _STRING_ENTRY_PRICE,
                "Input should be a valid number, unable to parse string as a number",
            ),
            (_NON_FINITE, "Input should be a finite number"),
            (_TRUNCATED_JSON, "Invalid JSON: EOF while parsing an object at line 1 column 69"),
        ],
        ids=["string-price", "non-finite-number", "truncated-json"],
    )
    def test_corrupt_json_payloads_fail_response_validation(
        self, raw: str, expected_message: str
    ) -> None:
        with pytest.raises(ValidationError, match=expected_message):
            TradingAnalysisResponseModel.model_validate_json(raw)

class TestUnifiedParserCorruptBlocks:

    def test_last_parseable_block_wins_and_unwrap_selects_the_analysis(self) -> None:

        repaired = '```json\n{broken\n```\n```json\n{"analysis": {"signal": "SELL"}}\n```'
        single = '```json\n{"analysis": {"signal": "HOLD", "confidence": 60}}\n```'

        assert UnifiedParser.extract_json_block(repaired) == {"analysis": {"signal": "SELL"}}
        assert UnifiedParser.extract_json_block(repaired, unwrap_key="analysis") == {
            "signal": "SELL"
        }
        assert UnifiedParser.extract_json_block(single) == {
            "analysis": {"signal": "HOLD", "confidence": 60}
        }
        assert UnifiedParser.extract_json_block(single, unwrap_key="analysis") == {
            "signal": "HOLD",
            "confidence": 60,
        }
        assert UnifiedParser._iter_json_blocks(repaired) == [
            "{broken",
            '{"analysis": {"signal": "SELL"}}',
        ]


class TestModelManagerMessages:
    @pytest.mark.parametrize(
        ("prompt", "system_message", "expected_messages", "expected_count_args"),
        [
            (
                "user query",
                "system instructions",
                [
                    {"role": "system", "content": "system instructions"},
                    {"role": "user", "content": "user query"},
                ],
                [call("system instructions"), call("user query")],
            ),
            (
                "user query only",
                None,
                [{"role": "user", "content": "user query only"}],
                [call("user query only")],
            ),
        ],
        ids=["with-system", "without-system"],
    )
    def test_prepare_messages_shapes_roles_and_counts_tokens(
        self,
        prompt: str,
        system_message: str | None,
        expected_messages: list[dict[str, str]],
        expected_count_args: list[Any],
    ) -> None:

        manager, counter = _model_manager()

        messages = manager._prepare_messages(prompt, system_message=system_message)

        assert messages == expected_messages
        assert counter.count_tokens.call_args_list == expected_count_args
        counter.reset_session_stats.assert_called_once_with()


def _reply(provider: str, model: str, prompt_tokens: int, reported: float | None = None) -> SimpleNamespace:
    usage = UsageModel(prompt_tokens=prompt_tokens, completion_tokens=0, reported_cost=reported)
    message = SimpleNamespace(content="{}")
    response = SimpleNamespace(
        error=None, choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage, id=None
    )
    return SimpleNamespace(response=response, success=True, provider=provider, model=model)


def _market_manager(storage: CostStorage, reply) -> ModelManager:
    orchestrator = MagicMock()
    orchestrator.get_text_response = AsyncMock(side_effect=reply)
    pricing = MagicMock()
    pricing.get_cost.return_value = 0.0
    pricing.cost_note.return_value = None
    return ModelManager(null_logger(), make_config(), unified_parser=MagicMock(), token_counter=MagicMock(),
                        cost_storage=storage, model_pricing=pricing, orchestrator=orchestrator,
                        provider_clients=ProviderClients())


async def test_empty_reply_and_correction_book_usage_once_each():
    storage = MagicMock()
    empty = _reply("commandcode", _COMMANDCODE_MODEL, 33_898)
    empty.success = False
    empty.response.choices[0].message.content = ""
    empty.response.usage.completion_tokens = 3_259
    correction = _reply("commandcode", _COMMANDCODE_MODEL, 33_975)
    correction.response.usage.completion_tokens = 4_404
    timeout = SimpleNamespace(response=ChatResponseModel.from_error("timeout"), success=False)
    manager = _market_manager(storage, [timeout, empty, correction])
    manager.token_counter.count_tokens.return_value = 1
    manager.model_pricing.get_cost.side_effect = [0.01, 0.02]

    await manager.send_prompt("timeout")
    storage.record_usage.assert_not_called()
    await manager.send_prompt("analysis")
    assert await manager.send_prompt("correction") == "{}"

    usage = manager.usage_snapshot()
    assert usage["input_tokens"] == 67_873
    assert usage["output_tokens"] == 7_663
    assert usage["cost_usd"] == pytest.approx(0.03)
    assert [entry.args for entry in storage.record_usage.call_args_list] == [
        ("commandcode", 33_898, 3_259, 0.01, 0, 0),
        ("commandcode", 33_975, 4_404, 0.02, 0, 0),
    ]


def _sdk_usage_reply(content: str, prompt_tokens: int, completion_tokens: int) -> SimpleNamespace:
    message = SimpleNamespace(role="assistant", content=content)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[choice], usage=usage, id=None, model="deepseek/deepseek-v4.1-flash")


async def test_rejected_retry_usage_is_booked_once_in_metrics_and_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    config = make_config(PROVIDER="commandcode")
    config.get_model_config = lambda _model: {"max_tokens": 32}
    client = OpenAICompatibleClient(
        api_key="test-key", base_url="https://api.commandcode.test/v1",
        logger=null_logger(), retry_on_empty=True,
    )
    replies = [
        _sdk_usage_reply("prose without JSON", 10, 20),
        _sdk_usage_reply('{"analysis": {"signal": "HOLD"}}', 30, 40),
    ]
    calls: list[dict[str, Any]] = []

    async def create(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return replies[len(calls) - 1]

    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    storage = CostStorage(file_path=str(tmp_path / "api_costs.json"))
    pricing = MagicMock()
    pricing.get_cost.side_effect = [0.01, 0.02]
    pricing.cost_note.return_value = None
    counter = MagicMock()
    counter.count_tokens.return_value = 1
    clients = ProviderClients(commandcode=client)
    orchestrator = ProviderOrchestrator(null_logger(), config, clients)
    manager = ModelManager(
        null_logger(), config, MagicMock(), counter, storage, pricing, orchestrator, clients
    )

    assert await manager.send_prompt("analysis") == '{"analysis": {"signal": "HOLD"}}'
    assert len(calls) == 2
    assert manager.usage_snapshot() == {
        **{key: 0.0 for key in manager.USAGE_KEYS},
        "cost_usd": 0.03,
        "input_tokens": 40.0,
        "output_tokens": 60.0,
        "cache_reported_calls": 0.0,
    }
    assert storage.snapshot() == {
        "cost_usd": 0.03,
        "input_tokens": 40.0,
        "output_tokens": 60.0,
        "cache_read_tokens": 0.0,
        "cache_write_tokens": 0.0,
    }
    assert pricing.get_cost.call_count == 2


async def test_exhausted_retry_usage_is_booked_once_in_metrics_and_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    config = make_config(PROVIDER="commandcode")
    config.get_model_config = lambda _model: {"max_tokens": 32}
    client = OpenAICompatibleClient(
        api_key="test-key", base_url="https://api.commandcode.test/v1",
        logger=null_logger(), retry_on_empty=True,
    )
    calls: list[dict[str, Any]] = []

    async def create(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return _sdk_usage_reply("", 10, 20)

    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    storage = CostStorage(file_path=str(tmp_path / "api_costs.json"))
    pricing = MagicMock()
    pricing.get_cost.return_value = 0.001
    pricing.cost_note.return_value = None
    counter = MagicMock()
    counter.count_tokens.return_value = 1
    clients = ProviderClients(commandcode=client)
    orchestrator = ProviderOrchestrator(null_logger(), config, clients)
    parser = MagicMock()
    parser.format_error_response.return_value = "empty reply"
    manager = ModelManager(
        null_logger(), config, parser, counter, storage, pricing, orchestrator, clients
    )

    assert await manager.send_prompt("analysis") == "empty reply"
    assert len(calls) == 6
    assert manager.usage_snapshot() == {
        **{key: 0.0 for key in manager.USAGE_KEYS},
        "cost_usd": 0.006,
        "input_tokens": 60.0,
        "output_tokens": 120.0,
        "cache_reported_calls": 0.0,
    }
    assert storage.snapshot() == {
        "cost_usd": 0.006,
        "input_tokens": 60.0,
        "output_tokens": 120.0,
        "cache_read_tokens": 0.0,
        "cache_write_tokens": 0.0,
    }
    assert pricing.get_cost.call_count == 6


async def test_exception_after_rejected_reply_keeps_rejected_usage_once(tmp_path, monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    config = make_config(PROVIDER="commandcode")
    config.get_model_config = lambda _model: {"max_tokens": 32}
    client = OpenAICompatibleClient(
        api_key="test-key", base_url="https://api.commandcode.test/v1",
        logger=null_logger(), retry_on_empty=True,
    )
    calls = 0

    async def create(**_kwargs: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _sdk_usage_reply("prose without JSON", 10, 20)
        raise RuntimeError("provider call failed")

    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    storage = CostStorage(file_path=str(tmp_path / "api_costs.json"))
    pricing = MagicMock()
    pricing.get_cost.return_value = 0.01
    pricing.cost_note.return_value = None
    counter = MagicMock()
    counter.count_tokens.return_value = 1
    clients = ProviderClients(commandcode=client)
    orchestrator = ProviderOrchestrator(null_logger(), config, clients)
    parser = MagicMock()
    parser.format_error_response.return_value = "empty reply"
    manager = ModelManager(
        null_logger(), config, parser, counter, storage, pricing, orchestrator, clients
    )

    assert await manager.send_prompt("analysis") == "empty reply"
    assert calls == 2
    assert manager.usage_snapshot() == {
        **{key: 0.0 for key in manager.USAGE_KEYS},
        "cost_usd": 0.01,
        "input_tokens": 10.0,
        "output_tokens": 20.0,
        "cache_reported_calls": 0.0,
    }
    assert storage.snapshot() == {
        "cost_usd": 0.01,
        "input_tokens": 10.0,
        "output_tokens": 20.0,
        "cache_read_tokens": 0.0,
        "cache_write_tokens": 0.0,
    }


async def test_two_markets_book_their_own_usage_when_replies_finish_in_reverse(tmp_path):
    storage = CostStorage(file_path=str(tmp_path / "api_costs.json"))
    eth_done = asyncio.Event()

    async def btc_reply(*_args, **_kwargs):
        await eth_done.wait()
        return _reply("opencode", _OPENCODE_MODEL, 100, reported=0.01)

    async def eth_reply(*_args, **_kwargs):
        eth_done.set()
        return _reply("commandcode", "deepseek/deepseek-v4.1-flash", 300)

    btc = _market_manager(storage, btc_reply)
    eth = _market_manager(storage, eth_reply)
    eth.model_pricing.get_cost.return_value = 0.03
    messages = [{"role": "user", "content": "p"}]

    await asyncio.gather(
        btc.send_prompt("p", prepared_messages=messages, provider="opencode"),
        eth.send_prompt("p", prepared_messages=messages, provider="commandcode"),
    )

    assert btc.usage_snapshot()["input_tokens"] == 100
    assert btc.usage_snapshot()["cost_usd"] == pytest.approx(0.01)
    assert eth.usage_snapshot()["input_tokens"] == 300
    assert eth.usage_snapshot()["cost_usd"] == pytest.approx(0.03)
    assert storage.snapshot()["input_tokens"] == 400
    assert storage.snapshot()["cost_usd"] == pytest.approx(0.04)


@pytest.mark.parametrize("providers", [("opencode", "opencode"), ("opencode", "meta")])
async def test_same_provider_markets_call_concurrently(tmp_path, providers):
    storage = CostStorage(file_path=str(tmp_path / "api_costs.json"))
    both_in_flight = asyncio.Event()
    started = 0

    async def reply(provider, *_args, **_kwargs):
        nonlocal started
        started += 1
        if started == 2:
            both_in_flight.set()
        await asyncio.wait_for(both_in_flight.wait(), timeout=2.0)
        return _reply(provider, _OPENCODE_MODEL, 10, reported=0.0)

    managers = [_market_manager(storage, reply) for _ in providers]
    messages = [{"role": "user", "content": "p"}]
    await asyncio.gather(*(
        manager.send_prompt("p", prepared_messages=messages, provider=provider)
        for manager, provider in zip(managers, providers, strict=True)
    ))

    assert started == 2

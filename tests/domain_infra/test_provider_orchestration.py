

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
from src.platforms.ai_providers.response_models import (
    ChatResponseModel,
    ChoiceModel,
    MessageModel,
    TradingAnalysisModel,
    TradingAnalysisResponseModel,
    TradingSignal,
    TrendDirection,
    UsageModel,
)
from src.utils.decorators import (
    _add_jitter,
    _ApiRetryContext,
    retry_api_call,
    retry_async,
)
from src.utils.prompt_budget import PromptBudgetExceeded, PromptBudgetPolicy
from src.utils.timeframe_validator import TimeframeValidator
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


@pytest.mark.parametrize("with_rules", [False, True])
def test_stop_width_evidence_is_trimmed_without_a_trade_journal(with_rules):
    protected = "## Decision Rules\nKeep the risk rules.\n\n"
    rules = (
        "### Learned Trading Rules (relevant to current conditions):\n"
        "- RULE_BODY Fade the third push.\n\n"
    )
    stop = (
        "### Learned Stop/TP Width Evidence (advisory, not a cap):\n"
        "- STOP_WIDTH_BODY " + "stop width evidence " * 200 + "\n\n"
    )
    tail = "## TASK\nDecide now.\n"
    _start, _end, label = next(
        entry for entry in PromptBudgetPolicy.OPTIONAL_SECTIONS
        if entry[0] == "### Learned Stop/TP Width Evidence"
    )
    rules_notice = "[Prompt budget: optional semantic rules omitted.]\n\n"
    stop_notice = f"[Prompt budget: optional {label} omitted.]\n\n"
    messages = [{"role": "user", "content": protected + (rules if with_rules else "") + stop + tail}]
    counter = TokenCounter()
    expected = protected + (rules_notice if with_rules else "") + stop_notice + tail
    limit = PromptBudgetPolicy(counter, null_logger()).count_messages([{"role": "user", "content": expected}])
    policy = PromptBudgetPolicy(counter, null_logger(), request_max_tokens=limit)

    reduced = policy.prepare_messages(messages, "deepseek", "small", {"max_tokens": 128})

    content = reduced[0]["content"]
    assert policy.count_messages(reduced) <= limit
    assert "STOP_WIDTH_BODY" not in content
    assert stop_notice.strip() in content
    assert "Keep the risk rules." in content
    assert "## TASK" in content
    if with_rules:
        assert "RULE_BODY" not in content
        assert rules_notice.strip() in content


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


@pytest.mark.parametrize("override", ["small", "unknown"])
async def test_provider_model_override_is_budgeted_before_any_client_call(override):
    config = make_config()
    config.get_model_config = lambda model: {"max_tokens": 128}
    client = MagicMock()
    client.chat_completion = AsyncMock(return_value=ChatResponseModel(choices=[ChoiceModel(message=MessageModel(content="ok"))]))
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), context_windows={"deepseek/small": 4000})
    orchestrator = ProviderOrchestrator(null_logger(), config, ProviderClients(deepseek=client), prompt_budget=policy)
    result = await orchestrator.get_text_response("deepseek", budget_request(), model=override)
    assert result.success
    assert result.model == override
    sent = client.chat_completion.await_args.args[1]
    if override == "unknown":
        assert "[Prompt budget:" not in "\n".join(message["content"] for message in sent)
    else:
        assert policy.count_messages(sent) <= policy.input_limit("deepseek", "small", {"max_tokens": 128})


async def test_an_unknown_model_over_the_request_ceiling_is_refused_before_any_call():
    config = make_config()
    config.get_model_config = lambda model: {"max_tokens": 128}
    client = MagicMock()
    client.chat_completion = AsyncMock()
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), request_max_tokens=100)
    orchestrator = ProviderOrchestrator(null_logger(), config, ProviderClients(deepseek=client), prompt_budget=policy)
    result = await orchestrator.get_text_response("deepseek", budget_request(), model="unknown")
    assert not result.success
    assert "exceeds" in result.error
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

    manager.model_pricing.get_cost.assert_called_once_with("opencode", _OPENCODE_MODEL, 19_397, 3_575)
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

    manager.model_pricing.get_cost.assert_called_once_with("commandcode", _COMMANDCODE_MODEL, 37, 14)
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

    manager.model_pricing.get_cost.assert_called_once_with("meta", _META_MODEL, 37, 14)
    manager.cost_storage.record_usage.assert_called_once_with("meta", 37, 14, 0.0004, 0, 0)
    assert manager.token_counter.process_response_usage.call_args.kwargs["cost_note"] is None


@pytest.mark.parametrize("output", [None, 0, -1, True])
def test_missing_or_invalid_output_budget_is_not_guessed(output):
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), context_windows={"deepseek/small": 3000})
    config = {} if output is None else {"max_tokens": output}
    with pytest.raises(PromptBudgetExceeded, match="output token reserve"):
        policy.prepare_messages(budget_request(), "deepseek", "small", config)


def test_protected_oversize_and_output_reserves_fail_closed():
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), context_windows={"deepseek/small": 3000})
    with pytest.raises(PromptBudgetExceeded, match="reserves exhaust"):
        policy.prepare_messages(budget_request(), "deepseek", "small", {"max_tokens": 3000})
    with pytest.raises(PromptBudgetExceeded, match="Protected request"):
        policy.prepare_messages([{"role": "user", "content": "protected " * 10000}], "deepseek", "small", {"max_tokens": 128})


@pytest.mark.parametrize("structured", [False, True], ids=["narrative-fallback", "structured-thesis"])
def test_long_previous_reasoning_survives_when_the_whole_request_fits(structured):
    config = make_config(MODEL_VERBOSITY="full")
    counter = TokenCounter()
    text = ("Closed-candle evidence and tactical invalidation details. " * 2000).strip()
    text += "\nINVALIDATION_AT_END: close below support invalidates the prior thesis."
    assert counter.count_tokens(text) > 16000
    previous = "```json\n" + json.dumps({"analysis": {"signal": "HOLD", "confidence": 70, "reasoning": text}}) + "\n```" if structured else text
    template = TemplateManager(config, null_logger())
    messages = [{"role": "system", "content": template.build_history_section(previous_response=previous)}]
    logger = MagicMock()
    policy = PromptBudgetPolicy(counter, logger)
    model_config = {"max_tokens": 65536}
    sent = policy.prepare_messages(messages, "deepseek", "deepseek-flash", model_config)
    logger.debug.assert_called_once_with(
        "Prompt budget fits %s/%s: estimated input=%d/%d tokens",
        "deepseek", "deepseek-flash", policy.count_messages(messages),
        policy.input_limit("deepseek", "deepseek-flash", model_config),
    )
    assert sent is messages
    assert text in sent[0]["content"]
    assert sent[0]["content"].count("INVALIDATION_AT_END") == 1
    assert "truncated for prompt safety" not in sent[0]["content"]
    assert policy.count_messages(sent) < policy.input_limit("deepseek", "deepseek-flash", {"max_tokens": 65536})


async def test_oversized_previous_python_feedback_is_not_silently_discarded_or_sent():
    config = make_config(MODEL_VERBOSITY="full")
    config.get_model_config = lambda model: {"max_tokens": 128}
    previous = "R/R validation of previous cycle: rejected entry; corrected R/R 1.20.\n"
    previous += "Closed-candle evidence and tactical invalidation details. " * 2000
    system = TemplateManager(config, null_logger()).build_history_section(previous_response=previous)
    messages = [{"role": "system", "content": system}]
    policy = PromptBudgetPolicy(TokenCounter(), null_logger(), context_windows={"deepseek/small": 10000})
    client = MagicMock()
    client.chat_completion = AsyncMock()
    orchestrator = ProviderOrchestrator(null_logger(), config, ProviderClients(deepseek=client), prompt_budget=policy)
    result = await orchestrator.get_text_response("deepseek", messages, model="small")
    assert not result.success
    assert "Protected request" in result.error
    assert "### R/R FEEDBACK" in messages[0]["content"]
    client.chat_completion.assert_not_awaited()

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


class TestRetryJitterAndBackoff:
    def test_jitter_keeps_every_delay_inside_a_quarter_of_its_base(self) -> None:

        ratios = [
            _add_jitter(base) / base
            for base in (0.01, 0.5, 1.0, 2.0, 5.0, 10.0)
            for _ in range(50)
        ]

        assert len(ratios) == 300
        assert min(ratios) >= 0.75
        assert max(ratios) <= 1.25
        assert len(set(ratios)) > 1

    def test_zero_delay_survives_jitter_unchanged(self) -> None:
        assert _add_jitter(0.0) == 0.0
        assert len({_add_jitter(1.0) for _ in range(100)}) > 1

    @pytest.mark.parametrize(
        ("initial_delay", "backoff_factor", "max_delay", "expected_bases"),
        [
            (0.01, 2, 60, [0.01, 0.02, 0.04]),
            (10, 2, 15, [10, 15, 15]),
        ],
        ids=["uncapped", "capped-at-max-delay"],
    )
    async def test_wait_grows_by_the_backoff_factor_and_stops_at_max_delay(
        self,
        monkeypatch: pytest.MonkeyPatch,
        initial_delay: float,
        backoff_factor: float,
        max_delay: float,
        expected_bases: list[float],
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        context = _api_retry_context(
            max_retries=3,
            initial_delay=initial_delay,
            backoff_factor=backoff_factor,
            max_delay=max_delay,
        )

        for attempt in range(4):
            if not context._should_retry(attempt):
                break
            await context._wait_and_increment(attempt)

        bases = [
            min(initial_delay * backoff_factor**index, max_delay) for index in range(3)
        ]
        assert bases == expected_bases
        assert len(sleeps) == 3
        assert all(0.75 * base <= sleep <= 1.25 * base for sleep, base in zip(sleeps, bases))
        assert sleeps[0] < sleeps[-1] * 1.5
        assert (
            _api_retry_context(
                max_retries=3, initial_delay=1, backoff_factor=2, max_delay=60
            )._should_retry(3)
            is False
        )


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

    def test_reply_without_a_json_object_is_only_retryable_when_opted_in(self) -> None:

        empty = {"choices": [{"message": {"content": "  "}}]}
        prose = {"choices": [{"message": {"content": "1) MARKET STRUCTURE: no json here"}}]}
        object_reply = {"choices": [{"message": {"content": '{"analysis": {}}'}}]}
        degenerate = {"choices": [{"message": {"content": '{"type": "json_object"}'}}]}
        truncated = {"choices": [{"message": {"content": '{"analysis": {"signal": "BUY"'}}]}
        tool_call = {"choices": [{"message": {"content": None, "tool_calls": [{"id": "x"}]}}]}
        opted_in = _api_retry_context(
            max_retries=3, initial_delay=0.01, backoff_factor=2, max_delay=1, retry_on_empty=True
        )
        opted_out = _api_retry_context(
            max_retries=3, initial_delay=0.01, backoff_factor=2, max_delay=1
        )

        measured = {
            "opted-in-blank": opted_in._is_retryable_response(empty),
            "opted-in-prose": opted_in._is_retryable_response(prose),
            "opted-in-object": opted_in._is_retryable_response(object_reply),
            "opted-in-degenerate": opted_in._is_retryable_response(degenerate),
            "opted-in-truncated": opted_in._is_retryable_response(truncated),
            "opted-in-none-content": opted_in._is_retryable_response(tool_call),
            "opted-out-blank": opted_out._is_retryable_response(empty),
            "opted-out-degenerate": opted_out._is_retryable_response(degenerate),
        }

        assert measured == {
            "opted-in-blank": True,
            "opted-in-prose": True,
            "opted-in-object": False,
            "opted-in-degenerate": True,
            "opted-in-truncated": True,
            "opted-in-none-content": False,
            "opted-out-blank": False,
            "opted-out-degenerate": False,
        }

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

    async def test_decisionless_json_reply_is_resent_until_a_decision_arrives(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        degenerate = {"choices": [{"message": {"content": '{"type": "json_object"}'}}]}
        decision = {
            "choices": [
                {
                    "message": {
                        "content": '{"narrative": "1) MARKET STRUCTURE: range", '
                        '"analysis": {"signal": "HOLD", "confidence": 70}}'
                    }
                }
            ]
        }
        client, calls = _scripted_api_client(
            [degenerate, decision],
            max_retries=3,
            initial_delay=0.01,
            backoff_factor=2,
            max_delay=1,
            retry_on_empty=True,
        )

        result = await client.fetch("deepseek-flash", [{"role": "user", "content": "hi"}], {})

        assert result == decision
        assert calls == ["deepseek-flash", "deepseek-flash"]
        assert len(sleeps) == 1

    async def test_post_mortem_reply_is_sent_once(self, monkeypatch: pytest.MonkeyPatch) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        post_mortem = {
            "choices": [
                {
                    "message": {
                        "content": '{"verdict": "thesis_invalidated_clean_exit", '
                        '"llm_analysis": "the floor failed", '
                        '"expected_vs_actual": "a bounce versus a slide", '
                        '"lesson_learned": "When X, do Y."}'
                    }
                }
            ]
        }
        client, calls = _scripted_api_client(
            [post_mortem],
            max_retries=3,
            initial_delay=0.01,
            backoff_factor=2,
            max_delay=1,
            retry_on_empty=True,
        )

        result = await client.fetch("deepseek-flash", [{"role": "user", "content": "pm"}], {})

        assert result == post_mortem
        assert calls == ["deepseek-flash"]
        assert sleeps == []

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

    def test_error_classification_table(self) -> None:

        table: list[tuple[Any, bool]] = [
            ({"code": 500}, True),
            ({"code": 502}, True),
            ({"code": 503}, True),
            ({"code": 504}, True),
            ({"code": 429, "message": "rate limit"}, False),
            ({"code": 429, "metadata": {"raw": {"retryable": True}}}, True),
            ({"code": 400, "metadata": {"raw": {"retryable": False}}}, False),
            ({"code": 400}, False),
            ("timeout", True),
            ("rate_limit", False),
            ("rate_limit: 429", True),
            ("connection: refused", True),
            ("authentication: bad key", False),
            ("Service Unavailable", False),
            (None, False),
            ({}, False),
        ]

        measured = {repr(value): _ApiRetryContext._should_retry_api_error(value) for value, _expected in table}

        assert measured == {repr(value): expected for value, expected in table}

    @pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": None}])
    async def test_missing_choices_exhaust_the_opted_in_retry_budget(
        self, payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps = _capture_sleeps(monkeypatch)
        client, calls = _scripted_api_client(
            [payload], max_retries=3, initial_delay=0.01, backoff_factor=2,
            max_delay=1, retry_on_empty=True,
        )

        result = await client.fetch("deepseek-flash", [{"role": "user", "content": "JSON"}], {})

        assert result == payload
        assert len(calls) == 4
        assert len(sleeps) == 3
        client.logger.error.assert_called_once()

    @pytest.mark.parametrize(
        "payload",
        [{"error": {"code": 401}}, {"choices": [{"error": {"code": 400}}]}],
    )
    def test_json_retry_opt_in_does_not_override_explicit_permanent_errors(
        self, payload: dict[str, Any]
    ) -> None:
        context = _api_retry_context(
            max_retries=3, initial_delay=0.01, backoff_factor=2,
            max_delay=1, retry_on_empty=True,
        )

        assert context._is_retryable_response(payload) is False

    @pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": None}])
    def test_missing_choices_are_not_retried_without_opt_in(self, payload: dict[str, Any]) -> None:
        context = _api_retry_context(
            max_retries=3, initial_delay=0.01, backoff_factor=2, max_delay=1,
        )

        assert context._is_retryable_response(payload) is False

    def test_response_shapes_that_count_as_retryable(self) -> None:

        context = _api_retry_context(
            max_retries=2, initial_delay=0.01, backoff_factor=2, max_delay=1
        )
        table: list[tuple[Any, bool]] = [
            ({"error": {"code": 503}}, True),
            ({"error": "timeout"}, True),
            ({"choices": [{"error": {"code": 503}}]}, True),
            (
                {"choices": [{"error": {"code": 429, "metadata": {"raw": {"retryable": True}}}}]},
                True,
            ),
            ({"choices": [{"message": {"content": "hi"}}]}, False),
            (None, False),
            (SimpleNamespace(error=_SdkError(code=503)), True),
            (SimpleNamespace(error=SimpleNamespace(code=503, message="x")), False),
            (SimpleNamespace(choices=[SimpleNamespace(error=_SdkError(code=503))]), True),
            (SimpleNamespace(choices=[SimpleNamespace(error=None)]), False),
        ]

        measured = [context._is_retryable_response(value) for value, _expected in table]

        assert measured == [expected for _value, expected in table]

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ({"error": "timeout: Request timed out."}, "provider error (timeout)"),
            ({"error": "connection: Connection error."}, "provider error (connection)"),
            ({"choices": [{"error": "timeout: Request timed out."}]}, "provider error (timeout)"),
            (ChatResponseModel.from_error("timeout: Request timed out."), "provider error (timeout)"),
            (SimpleNamespace(error={"code": 503}), "provider error (503)"),
        ],
    )
    def test_retry_reason_uses_transient_prefix_when_code_is_missing(self, payload, expected):
        assert _rejection_reason(payload) == expected

    def test_error_label_never_embeds_unrecognized_message_text(self):
        assert _ApiRetryContext._error_label({"message": "timeout: Request timed out."}) == "(timeout)"
        assert _ApiRetryContext._error_label("mystery detail") == "(unspecified)"

    def test_sdk_error_with_explicit_none_metadata_is_not_retryable(self) -> None:

        context = _api_retry_context(
            max_retries=2, initial_delay=0.01, backoff_factor=2, max_delay=1
        )

        assert context._is_retryable_response(SimpleNamespace(error=_SdkError(code=400))) is False
        retryable = _SdkError(code=400, metadata={"raw": {"retryable": True}})
        assert context._is_retryable_response(SimpleNamespace(error=retryable)) is True

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ({"choices": []}, "reply carried no choices"),
            ({"choices": [{"message": {"content": "  "}}]}, "empty reply"),
            (
                {"choices": [{"message": {"content": "1) MARKET STRUCTURE: no json"}}]},
                "prose without a JSON object",
            ),
            (
                {"choices": [{"message": {"content": "1) MARKET STRUCTURE: no json"}, "finish_reason": "length"}]},
                "truncated at the output cap (finish_reason=length)",
            ),
            (
                {"choices": [{"message": {"content": "1) MARKET STRUCTURE: no json"}, "finish_reason": "stop"}]},
                "prose without a JSON object (finish_reason=stop)",
            ),
            (
                {"choices": [{"message": {"content": '{"type": "json_object"}'}}]},
                "object without a payload key",
            ),
            (
                {"choices": [{"message": {"content": '{"narrative": "cut'}, "finish_reason": "length"}]},
                "truncated at the output cap (finish_reason=length)",
            ),
            (
                {"choices": [{"message": {"content": '{"narrative": "cut'}, "finish_reason": "max_tokens"}]},
                "truncated at the output cap (finish_reason=max_tokens)",
            ),
            (
                {"choices": [{"message": {"content": '{"narrative": "cut'}, "finish_reason": "content_filter"}]},
                "reply stopped by the content filter",
            ),
            (
                {"choices": [{"message": {"content": '{"narrative": "x", }'}, "finish_reason": "stop"}]},
                "malformed JSON",
            ),
            (
                {"choices": [{"message": {"content": '{"analysis": {"signal": "BUY"'}, "finish_reason": "insufficient_system_resource"}]},
                "reply interrupted by the provider (finish_reason=insufficient_system_resource)",
            ),
            (
                {"choices": [{"message": {"content": "no json"}, "finish_reason": "aborted"}]},
                "reply interrupted by the provider (finish_reason=aborted)",
            ),
        ],
    )
    def test_rejection_reasons_are_named(self, payload: dict[str, Any], expected: str) -> None:

        assert expected in _rejection_reason(payload)

    def test_malformed_json_reports_the_decoder_position(self) -> None:

        reason = _rejection_reason(
            {"choices": [{"message": {"content": '{"narrative": "x", }'}, "finish_reason": "stop"}]}
        )

        assert "char" in reason
        assert "finish_reason=stop" in reason

    def test_sdk_reply_is_named_by_its_finish_reason(self) -> None:

        truncated = ChatResponseModel(
            choices=[
                ChoiceModel(message=MessageModel(content='{"narrative": "cut'), finish_reason="length")
            ]
        )

        assert "truncated at the output cap (finish_reason=length)" in _rejection_reason(truncated)

    def test_rejected_content_is_logged_in_full(self) -> None:

        content = '{"narrative": "' + "A" * 2000 + '", "analysis": {"signal": "BU'
        context = _api_retry_context(
            max_retries=3, initial_delay=0.01, backoff_factor=2, max_delay=1, retry_on_empty=True
        )

        rejected = context._is_retryable_response(
            {"choices": [{"message": {"content": content}, "finish_reason": "length"}]}
        )

        lines = [_rendered(record) for record in context.logger.warning.call_args_list]
        assert rejected is True
        assert any(content in line for line in lines)
        assert any("completion_tokens=?" in line for line in lines)

    async def test_content_retry_line_names_the_reason_and_no_api_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        sleeps = _capture_sleeps(monkeypatch)
        empty = {"choices": [{"message": {"content": ""}}]}
        answer = {"choices": [{"message": {"content": '{"analysis": {"signal": "HOLD"}}'}}]}
        client, _calls = _scripted_api_client(
            [empty, answer], max_retries=3, initial_delay=0.01, backoff_factor=2,
            max_delay=1, retry_on_empty=True,
        )

        assert await client.fetch("deepseek-flash", [{"role": "user", "content": "hi"}], {}) == answer

        lines = [_rendered(record) for record in client.logger.warning.call_args_list]
        retry_line = next(line for line in lines if line.startswith("Retrying model"))
        assert "API returned error" not in retry_line
        assert "retry 1 of 3" in retry_line
        assert "empty reply" in retry_line
        assert len(sleeps) == 1

    async def test_stale_reason_is_cleared_between_attempts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        _capture_sleeps(monkeypatch)
        prose = {"choices": [{"message": {"content": "no json here"}}]}
        unavailable = {"error": {"code": 503}, "choices": []}
        answer = {"choices": [{"message": {"content": '{"analysis": {"signal": "HOLD"}}'}}]}
        client, _calls = _scripted_api_client(
            [prose, unavailable, answer], max_retries=3, initial_delay=0.01,
            backoff_factor=2, max_delay=1, retry_on_empty=True,
        )

        assert await client.fetch("deepseek-flash", [{"role": "user", "content": "hi"}], {}) == answer

        lines = [_rendered(record) for record in client.logger.warning.call_args_list]
        retry_lines = [line for line in lines if line.startswith("Retrying model")]
        assert "JSON payload" in retry_lines[0]
        assert "provider error (503)" in retry_lines[1]
        assert "JSON payload" not in retry_lines[1]

    async def test_recovered_reply_is_logged_after_a_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        _capture_sleeps(monkeypatch)
        empty = {"choices": [{"message": {"content": ""}}]}
        answer = {"choices": [{"message": {"content": '{"analysis": {"signal": "HOLD"}}'}}]}
        client, _calls = _scripted_api_client(
            [empty, answer], max_retries=3, initial_delay=0.01, backoff_factor=2,
            max_delay=1, retry_on_empty=True,
        )

        assert await client.fetch("deepseek-flash", [{"role": "user", "content": "hi"}], {}) == answer

        info_lines = [_rendered(record) for record in client.logger.info.call_args_list]
        assert any("accepted on attempt 2 of 4 after 1 retry" in line for line in info_lines)
        assert any("empty reply" in line for line in info_lines)

    async def test_first_attempt_success_is_not_announced(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        _capture_sleeps(monkeypatch)
        answer = {"choices": [{"message": {"content": '{"analysis": {"signal": "HOLD"}}'}}]}
        client, _calls = _scripted_api_client(
            [answer], max_retries=3, initial_delay=0.01, backoff_factor=2,
            max_delay=1, retry_on_empty=True,
        )

        assert await client.fetch("deepseek-flash", [{"role": "user", "content": "hi"}], {}) == answer

        client.logger.info.assert_not_called()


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
            (lambda: asyncio.TimeoutError("slow"), 2),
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
    @pytest.mark.parametrize(
        "payload",
        [
            _TRUNCATED_JSON,
            _BINARY_NOISE,
            _CONCATENATED_JSON,
            _INJECTED_HTML,
            _OVERSIZED_REASONING,
        ],
        ids=[
            "truncated-json",
            "binary-noise",
            "concatenated-objects",
            "injected-html",
            "100k-reasoning",
        ],
    )
    async def test_non_empty_corrupt_content_is_a_successful_reply(self, payload: str) -> None:

        client = _RecordingProvider([ChatResponseModel.from_content(payload)])
        orchestrator = _orchestrator(openrouter=client)

        result = await orchestrator.get_text_response("openrouter", [{"role": "user", "content": "analyze"}])

        assert result.success is True
        assert result.provider == "openrouter"
        assert result.model == _BASE_MODEL
        assert result.response.choices[0].message.content == payload
        assert result.error is None
        assert client.calls == [("text", _BASE_MODEL)]

    async def test_empty_choices_fail_without_a_second_model(self) -> None:

        client = _RecordingProvider([ChatResponseModel(choices=[])])
        orchestrator = _orchestrator(openrouter=client)

        result = await orchestrator.get_text_response("openrouter", [{"role": "user", "content": "analyze"}])

        assert result.success is False
        assert result.model == _BASE_MODEL
        assert result.error == "Empty or invalid response content from OpenRouter"
        assert result.response.error is None
        assert client.calls == [("text", _BASE_MODEL)]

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

    @pytest.mark.parametrize(
        "error",
        ["connection: Connection error.", "timeout: Request timed out.", "overloaded: 503", "rate_limit: 429"],
    )
    def test_transient_provider_errors_are_retryable(self, error: str) -> None:

        context = _api_retry_context(max_retries=5, initial_delay=1, backoff_factor=2, max_delay=30)

        assert context._is_retryable_response(ChatResponseModel.from_error(error)) is True
        assert context.transient is True

    def test_a_bad_key_is_not_retried(self) -> None:

        context = _api_retry_context(max_retries=5, initial_delay=1, backoff_factor=2, max_delay=30)

        assert context._is_retryable_response(ChatResponseModel.from_error("authentication: 401")) is False

    def test_a_context_length_error_is_not_retried(self) -> None:

        context = _api_retry_context(max_retries=5, initial_delay=1, backoff_factor=2, max_delay=30)

        assert context._is_retryable_response(
            ChatResponseModel.from_error("context_length: the prompt exceeds the model context")
        ) is False

    def test_offline_waits_grow_and_the_last_one_ends_at_the_deadline(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(decorators_module, "_add_jitter", lambda delay: delay)
        context = self._context(monkeypatch, now=0.0, deadline=13_500.0)

        waits = [context._wait_seconds(attempt) for attempt in range(5)]

        assert waits == [60.0, 240.0, 960.0, 3840.0, 13_500.0]

    def test_a_wait_never_passes_the_deadline(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(decorators_module, "_add_jitter", lambda delay: delay)
        context = self._context(monkeypatch, now=0.0, deadline=100.0)

        assert context._wait_seconds(1) == 100.0

    def test_no_retry_once_the_next_analysis_is_due(self, monkeypatch: pytest.MonkeyPatch) -> None:

        context = self._context(monkeypatch, now=1_000.0, deadline=999.0)

        assert context._should_retry(1) is False
        assert "the next analysis is due" in context.logger.error.call_args.args[0]

    def test_deadline_lands_fifteen_minutes_before_the_next_candle(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(decorators_module.time, "time", lambda: 1_700_000_000.0)
        next_candle = TimeframeValidator.calculate_next_candle_time(1_700_000_000_000, "4h") / 1000

        assert _ApiRetryContext._deadline("4h") == next_candle - 900
        assert _ApiRetryContext._deadline("5m") == TimeframeValidator.calculate_next_candle_time(1_700_000_000_000, "5m") / 1000 - 75
        assert _ApiRetryContext._deadline(None) is None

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

    def test_boundary_values_are_accepted_and_coerced(self) -> None:

        floor = TradingAnalysisModel(signal="HOLD", confidence=0)
        ceiling = TradingAnalysisModel(signal="HOLD", confidence=100, reasoning="top")
        full = TradingAnalysisModel(**{**_FULL_BUY, "position_size": 1})
        empty = TradingAnalysisModel(**{**_FULL_BUY, "position_size": 0})

        assert (floor.confidence, floor.reasoning) == (0, "")
        assert ceiling.confidence == 100
        assert full.position_size == 1.0
        assert empty.position_size == 0.0
        assert type(full.entry_price) is float
        assert full.entry_price == 50000.0
        assert full.signal is TradingSignal.BUY

    def test_nested_and_extra_fields_follow_the_allow_policy(self) -> None:

        model = TradingAnalysisModel(
            signal="HOLD",
            confidence=50,
            reasoning="x",
            trend={"direction": "BULLISH", "strength_primary": 60},
            key_levels={"support": [100.0], "resistance": [200]},
            unknown_key=1,
        )

        assert model.trend.direction is TrendDirection.BULLISH
        assert model.trend.strength_primary == 60
        assert model.trend.strength_daily is None
        assert model.key_levels.support == [100.0]
        assert model.key_levels.resistance == [200.0]
        assert model.model_extra == {"unknown_key": 1}

        legacy = TradingAnalysisModel(
            signal="HOLD",
            confidence=50,
            reasoning="x",
            trend={"direction": "BULLISH", "strength_4h": 70},
        )
        assert legacy.trend.strength_primary == 70
        assert "strength_4h" not in legacy.trend.model_extra

        with pytest.raises(ValidationError, match=_TREND_MESSAGE):
            TradingAnalysisModel(
                signal="HOLD", confidence=50, reasoning="x", trend={"direction": "SIDEWAYS"}
            )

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
    @pytest.mark.parametrize(
        "text",
        [
            '```json\n{"analysis": {"signal": "HO',
            '```json\n{"analysis": {"signal": "HOLD"}}',
            _BINARY_NOISE,
            '{"analysis": {"signal": "HOLD", "confidence": 50}}',
            "",
        ],
        ids=["truncated-body", "unterminated-fence", "binary-noise", "unfenced-json", "empty"],
    )
    def test_payloads_without_a_parseable_fenced_block_yield_nothing(self, text: str) -> None:
        assert UnifiedParser.extract_json_block(text) is None
        assert UnifiedParser.extract_json_block(text, unwrap_key="analysis") is None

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

    def test_empty_system_message_is_treated_as_absent(self) -> None:

        manager, counter = _model_manager()

        messages = manager._prepare_messages("prompt only", system_message="")

        assert messages == [{"role": "user", "content": "prompt only"}]
        assert counter.count_tokens.call_args_list == [call("prompt only")]


def test_the_full_prompt_dump_truncates_the_ohlcv_section_for_display():

    config = make_config()
    config.get_model_config = lambda model: {"max_tokens": 128}
    logger = MagicMock()
    orchestrator = ProviderOrchestrator(logger, config, ProviderClients())
    prompt = "## Market Data\n4h: +1%\n\n## Raw OHLCV\n\n### 4h OHLCV\ntime,open\n1,2\n\n## Technical (4h)\nRSI 55"

    orchestrator.prepare_request_messages(
        "deepseek", [{"role": "user", "content": prompt}], "deepseek-flash"
    )

    assert logger.info.call_args.args[1] == f"User query: {prompt}"
    assert logger.info.call_args.kwargs["extra"] == {
        "display_message": (
            "Full prompt content: User query: ## Market Data\n4h: +1%\n\n"
            "## Raw OHLCV\n<truncated>\n## Technical (4h)\nRSI 55"
        ),
        "stream_message": "Full prompt content: <truncated>",
    }


async def test_the_full_response_dump_is_tagged_skip_live_stream():

    manager, _ = _model_manager()
    manager._track_cost = AsyncMock()
    response = ChatResponseModel(choices=[ChoiceModel(message=MessageModel(content="answer"))])
    result = SimpleNamespace(
        success=True, response=response, provider="deepseek", model="deepseek-flash"
    )

    assert await manager._process_result(result) == "answer"
    manager.logger.info.assert_called_with(
        "Full response content: %s", "answer", extra={"skip_live_stream": True}
    )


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

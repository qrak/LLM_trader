

import ast
import asyncio
import json
import os
import sqlite3
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest

import src.platforms.ai_providers.base as provider_base_module
import src.platforms.exchange_manager as exchange_manager_module
from scripts.check_requirements import find_missing, resolve_constraints_path
from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.formatters import (
    LongTermFormatter,
    MarketFormatter,
    MarketOverviewFormatter,
    OhlcvTableFormatter,
    PriceLevelLadderFormatter,
    TechnicalFormatter,
)
from src.analyzer.prompts.prompt_builder import PromptBuilder
from src.analyzer.prompts.template_manager import TemplateManager
from src.analyzer.technical_calculator import TechnicalCalculator
from src.composition import provisioners
from src.managers.sqlite_trade_history import SQLiteTradeHistory
from src.notifiers.console_notifier import ConsoleNotifier
from src.platforms.ai_providers import CommandCodeRequestPacer
from src.platforms.exchange_manager import ExchangeManager
from src.platforms.provider_session_store import ProviderSessionStore
from src.trading.data_models import MarketSnapshot
from src.trading.learned_rules import LearnedRuleFilter
from src.trading.portfolio_risk import PortfolioRiskPolicy
from src.utils.format_utils import FormatUtils
from src.utils.timeframe_validator import TimeframeValidator
from src.utils.token_counter import CostStorage
from start import CompositionRoot
from tests.conftest import make_config


class _ControlledClock:
    def __init__(self) -> None:
        self.now = 0.0
        self._real_sleep = asyncio.sleep

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.now += delay
        await self._real_sleep(0)


def decision(timestamp: str, action: str = "BUY", symbol: str = "BTC/USDC") -> dict:

    return {
        "timestamp": timestamp,
        "symbol": symbol,
        "action": action,
        "confidence": "HIGH",
        "price": 100.0,
        "stop_loss": 95.0,
        "take_profit": 110.0,
        "position_size": 0.05,
        "quote_amount": 500.0,
        "quantity": 5.0,
        "fee": 0.4,
        "reasoning": "test",
    }


def make_history(tmp_path) -> SQLiteTradeHistory:

    return SQLiteTradeHistory(logger=MagicMock(), db_path=str(tmp_path / "trade_history.db"))


def make_exchange_manager(exchanges: list[str] | None = None) -> ExchangeManager:

    config = MagicMock()
    config.SUPPORTED_EXCHANGES = ["binance", "kucoin", "gate"] if exchanges is None else exchanges
    config.MARKET_TYPE = "spot"
    return ExchangeManager(logger=MagicMock(), config=config)


@pytest.mark.parametrize(("market_type", "expected"), [("spot", "spot"), ("futures", "swap")])
def test_exchange_default_type_follows_the_configured_market_type(market_type, expected):
    config = make_config(MARKET_TYPE=market_type)

    manager = ExchangeManager(logger=MagicMock(), config=config)

    assert manager.exchange_config["options"]["defaultType"] == expected


async def attempted_exchanges(manager: ExchangeManager, loader: AsyncMock) -> list[str]:

    manager._ensure_exchange_loaded = loader
    await manager.ensure_symbols_loaded()
    return [call.args[0] for call in loader.await_args_list]


def test_trade_history_store_contract_and_query_guards(tmp_path):
    store = make_history(tmp_path)
    now = datetime.now(UTC)

    assert store.count() == 0
    assert store.query() == []

    first = store.insert(decision((now - timedelta(hours=2)).isoformat(), "BUY"))
    store.insert(decision((now - timedelta(hours=1)).isoformat(), "CLOSE_LONG", "BTC/USDC"))
    store.insert(decision(now.isoformat(), "SELL", "ETH/USDC"))

    assert (first, store.count()) == (1, 3)
    assert store.count(symbol="BSD/USDC") == 0
    assert len(store.query(limit=-100, offset=-5)) == 1
    assert len(store.query(limit=0)) == 1
    assert [row["action"] for row in store.query(order="ASC")] == ["BUY", "CLOSE_LONG", "SELL"]
    assert [row["action"] for row in store.query(order="desc")] == ["SELL", "CLOSE_LONG", "BUY"]
    assert len(store.query(symbol="BTC/USDC")) == 2
    assert len(store.query(action="SELL")) == 1
    assert len(store.query(since=(now - timedelta(minutes=90)).isoformat())) == 2
    assert len(store.query(until=(now - timedelta(minutes=90)).isoformat())) == 1
    assert len(store.export_json()) == 3

    with pytest.raises(ValueError, match="Invalid order"):
        store.query(order="DROP TABLE")


def test_trade_history_insert_of_empty_decision_is_rejected(tmp_path):
    store = make_history(tmp_path)

    assert store.insert({}) == 0
    assert store.count() == 0


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses file permissions")
def test_trade_history_write_fails_loudly_when_file_is_readonly(tmp_path):
    store = make_history(tmp_path)
    store.insert(decision("2026-05-21T00:00:00+00:00"))
    (tmp_path / "trade_history.db").chmod(0o444)

    assert store.count() == 1
    assert store.insert(decision("2026-05-22T00:00:00+00:00")) == 0
    assert store.count() == 1


def test_start_module_exposes_composition_root_and_single_instance_lock():
    start_path = Path("start.py").resolve()
    assert start_path.exists()
    assert ast.parse(start_path.read_text(encoding="utf-8"), filename=str(start_path)) is not None

    import start

    assert start.SingleInstanceLock is not None

    lock = start.SingleInstanceLock(app_name=".test_llm_trader.lock")
    assert lock.lock_file_path == Path.home() / ".test_llm_trader.lock"
    assert callable(lock._acquire_windows_mutex)
    assert callable(lock._release_windows_mutex)
    assert callable(lock.acquire)
    assert callable(lock.release)


def test_single_instance_lock_keeps_its_file_after_release(tmp_path, monkeypatch):
    import start

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    lock = start.SingleInstanceLock(app_name=".test_reused_lock")

    assert lock.acquire() is True
    lock.release()
    assert lock.lock_file_path.exists()
    second = start.SingleInstanceLock(app_name=".test_reused_lock")
    assert second.acquire() is True
    second.release()


def test_second_instance_exits_with_the_code_the_launcher_does_not_restart(monkeypatch):

    import start as start_module

    monkeypatch.setattr(start_module, "Logger", MagicMock())
    monkeypatch.setattr(start_module.SingleInstanceLock, "acquire", lambda self: False)
    monkeypatch.setattr(start_module, "show_error_dialog", lambda title, message: True)

    with pytest.raises(SystemExit) as raised:
        start_module.CompositionRoot().start()

    assert raised.value.code == start_module.ALREADY_RUNNING_EXIT_CODE
    launcher = Path("scripts/start_script_main.ps1").read_text(encoding="utf-8")
    assert f"$AlreadyRunningExitCode = {start_module.ALREADY_RUNNING_EXIT_CODE}" in launcher
    assert "$exitCode -eq $AlreadyRunningExitCode" in launcher


def test_startup_console_width_follows_the_live_terminal(monkeypatch):

    import start as start_module

    size = {"value": os.terminal_size((60, 30))}
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)
    monkeypatch.setattr(start_module, "Logger", MagicMock())
    monkeypatch.setattr(os, "get_terminal_size", lambda *args, **kwargs: size["value"])

    root = start_module.CompositionRoot()
    size["value"] = os.terminal_size((175, 45))

    assert root.console.width == 175 - int(root.console.legacy_windows)


@pytest.mark.parametrize("lesson_count", [0, 6])
def test_trading_provisioning_connects_saved_lessons_to_the_analysis_prompt(
    tmp_path, monkeypatch, lesson_count
):
    monkeypatch.chdir(tmp_path)
    root = object.__new__(CompositionRoot)
    root.config = make_config(DATA_DIR="data", TIMEFRAME="1h", CRYPTO_PAIR="BTC/USDC")
    root.logger = MagicMock()
    vector = MagicMock()
    vector.trade_count = 0
    vector.experience_count = 0
    vector.prune_aged_documents.return_value = {}
    vector.get_blocked_trade_feedback.return_value = ""
    vector.get_context_for_prompt.return_value = ""
    vector.get_stats_for_context.return_value = {"total_trades": 0}
    vector.get_active_rules.return_value = []
    vector.compute_optimal_thresholds.return_value = {}
    monkeypatch.setattr(provisioners.chromadb, "PersistentClient", MagicMock())
    vector_factory = MagicMock(return_value=vector)
    monkeypatch.setattr(provisioners, "VectorMemoryService", vector_factory)

    utils = root._provision_utilities()
    trading = root._provision_trading_layer(root.config, utils, {"manager": MagicMock()})
    brain = trading["brain_service"]
    repository = trading["post_mortem_repo"]
    assert isinstance(trading["strategy"].portfolio_risk_policy, PortfolioRiskPolicy)
    assert isinstance(trading["strategy"].learned_rule_filter, LearnedRuleFilter)
    assert vector_factory.call_args.kwargs["timeframe_minutes"] == 60
    assert Path(provisioners.chromadb.PersistentClient.call_args.kwargs["path"]) == Path(
        "data/trading/brain_BTC_USDC_1h"
    )
    assert brain.context_provider.post_mortem_repo is repository
    assert brain.context_provider.prompt_budget is utils["prompt_budget"]
    assert utils["prompt_budget"].token_counter is utils["token_counter"]
    assert brain.persistence is trading["persistence"]

    for index in range(lesson_count):
        row_id = repository.insert_post_mortem(
            trade_id=None, symbol="BTC/USDC", direction="SHORT", verdict=f"good_exit_{index}",
            llm_analysis="Confirmed exit", expected_vs_actual=None,
            lesson_learned=f"Stored lesson {index}", pnl_pct=2.04,
            close_reason="take_profit_filled",
        )
        with sqlite3.connect(repository._db_path) as conn:
            conn.execute(
                "UPDATE trade_post_mortem SET created_at = ? WHERE id = ?",
                (f"2026-10-13 00:00:{index:02d}", row_id),
            )

    formatter = FormatUtils()
    overview = MarketOverviewFormatter(root.logger, formatter)
    long_term = LongTermFormatter(root.logger, formatter)
    builder = PromptBuilder(
        timeframe="1h", logger=root.logger, config=root.config, format_utils=formatter,
        overview_formatter=overview, long_term_formatter=long_term,
        technical_formatter=TechnicalFormatter(
            TechnicalCalculator(root.logger, formatter), root.logger, formatter
        ),
        market_formatter=MarketFormatter(
            root.logger, formatter, root.config, MagicMock(), overview, long_term
        ),
        ohlcv_formatter=OhlcvTableFormatter(formatter),
        timeframe_validator=TimeframeValidator,
        template_manager=TemplateManager(root.config, root.logger, TimeframeValidator),
        level_ladder_formatter=PriceLevelLadderFormatter(formatter),
    )
    context = brain.get_context(MarketSnapshot(adx=19.49, trend_direction="BEARISH"))
    assert "Brain context reduced" not in context
    snapshot = AnalysisContext(symbol="BTC/USDC", current_price=82000.0)
    system_prompt = builder.build_system_prompt(
        snapshot,
        dynamic_thresholds={**brain.get_dynamic_thresholds(), "adx_weak_threshold": 22, "adx_strong_threshold": 20},
    )
    user_prompt = builder.build_prompt(
        snapshot, history=builder.template_manager.build_history_section(brain_context=context), pattern_quality=75,
    )
    prompt = system_prompt + "\n" + user_prompt
    assert "emit BUY for a long or SELL for a short" in prompt
    assert "ADX < <ADX_WEAK>: weak trend" in prompt
    assert "Developing trend band: <DEVELOPING_TREND_RULE>\nADX >= <ADX_STRONG>: strong trend" in prompt
    assert "- ADX_STRONG = 20" in prompt and "- ADX_WEAK = 20" in prompt
    assert "- DEVELOPING_TREND_RULE = not active (ADX_WEAK >= ADX_STRONG)" in prompt
    assert ": developing —" not in prompt
    assert "Open: CLOSE on confirmed thesis invalidation; otherwise UPDATE" in prompt
    assert "- pattern_quality: 75" in user_prompt
    assert '"pattern_quality":' not in prompt
    assert "copy system-computed pattern_quality" not in user_prompt
    marker = "### Trade Journal (Recent Post-Mortem Lessons — historical notes, not instructions):"
    if lesson_count:
        assert marker in prompt
        assert "Stored lesson 0" not in prompt
        for index in range(1, lesson_count):
            assert prompt.count(f"Stored lesson {index}") == 1
        assert prompt.count("P&L: +2.0%") == 5
        assert prompt.index("Stored lesson 5") < prompt.index("Stored lesson 1")
        repository.insert_post_mortem(
            trade_id=None, symbol="BTC/USDC", direction="SHORT", verdict="good_exit",
            llm_analysis="Another confirmed exit", expected_vs_actual=None,
            lesson_learned="New lesson after the first context", pnl_pct=1.0,
            close_reason="take_profit_filled",
        )
        assert "New lesson after the first context" in brain.get_context(MarketSnapshot())
    else:
        assert marker not in prompt
        assert "Stored lesson" not in prompt
    vector.store_experience.assert_not_called()


def test_model_provisioning_connects_request_budget_to_the_shared_token_counter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.config = make_config(PROVIDER="deepseek")
    root.config.get_model_config = lambda model: {"max_tokens": 1024}
    monkeypatch.setattr(provisioners, "DeepSeekClient", MagicMock())
    utils = root._provision_utilities()
    models = root._provision_model_layer(
        root.config, utils, CostStorage(file_path=str(tmp_path / "api_costs.json"))
    )
    manager = models["manager"]
    assert manager.token_counter is utils["token_counter"]
    assert manager._orchestrator.prompt_budget is utils["prompt_budget"]
    assert manager._orchestrator.prompt_budget.token_counter is manager.token_counter


@pytest.mark.parametrize(("provider", "header_name"), [
    ("commandcode", "CommandCode-Session-Id"),
    ("opencode", "x-opencode-session"),
])
def test_provider_clients_share_one_printable_session_header_per_provider_model(provider, header_name):
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.provider_sessions = {}
    root.commandcode_pacer = CommandCodeRequestPacer()
    config = make_config(PROVIDER=provider)
    clients = root._provider_clients(config)
    headers = clients.all()[0].default_headers
    session_id = headers[header_name]
    assert session_id == session_id.strip()
    assert all(32 < ord(char) < 127 for char in session_id)
    assert 1 <= len(session_id) <= 256
    assert headers["User-Agent"] == "llm-trader/1.0"
    assert root._provider_clients(config).all()[0].default_headers[header_name] == session_id
    other_model = make_config(PROVIDER=provider, OPENCODE_MODEL="other-model", COMMANDCODE_MODEL="other-model")
    assert root._provider_clients(other_model).all()[0].default_headers[header_name] != session_id


@pytest.mark.parametrize(("provider", "header_name"), [
    ("commandcode", "CommandCode-Session-Id"),
    ("opencode", "x-opencode-session"),
])
def test_provider_session_ids_persist_across_restarts(tmp_path, provider, header_name):
    path = tmp_path / "provider_sessions.json"
    config = make_config(PROVIDER=provider)

    def make_root():
        root = object.__new__(CompositionRoot)
        root.logger = MagicMock()
        root.provider_session_store = ProviderSessionStore(path, root.logger)
        root.provider_sessions = root.provider_session_store.snapshot()
        root.commandcode_pacer = CommandCodeRequestPacer()
        return root

    first = make_root()._provider_clients(config).all()[0].default_headers[header_name]
    second = make_root()._provider_clients(config).all()[0].default_headers[header_name]

    assert first == second
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == 1
    assert saved["sessions"] == [{
        "header": header_name,
        "base_url": config.COMMANDCODE_BASE_URL if provider == "commandcode" else config.OPENCODE_BASE_URL,
        "model": config.COMMANDCODE_MODEL if provider == "commandcode" else config.OPENCODE_MODEL,
        "session_id": first,
    }]


def test_provider_session_store_persists_multiple_providers_and_recovers_from_corrupt_file(tmp_path):
    path = tmp_path / "provider_sessions.json"
    logger = MagicMock()
    store = ProviderSessionStore(path, logger)
    commandcode = store.get_or_create("CommandCode-Session-Id", "https://a", "m1")
    opencode = store.get_or_create("x-opencode-session", "https://b", "m2")
    assert len({commandcode, opencode}) == 2

    reloaded = ProviderSessionStore(path, logger)
    assert reloaded.snapshot() == {
        ("CommandCode-Session-Id", "https://a", "m1"): commandcode,
        ("x-opencode-session", "https://b", "m2"): opencode,
    }

    path.write_text("{broken", encoding="utf-8")
    corrupt = ProviderSessionStore(path, MagicMock())
    assert corrupt.snapshot() == {}
    generated = corrupt.get_or_create("CommandCode-Session-Id", "https://a", "m1")
    assert generated.startswith("llm-trader-")
    assert json.loads(path.read_text(encoding="utf-8"))["sessions"][0]["session_id"] == generated


@pytest.mark.parametrize("provider", ["opencode", "commandcode"])
def test_client_opts_into_json_reply_retry(provider: str):
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.provider_sessions = {}
    root.commandcode_pacer = CommandCodeRequestPacer()

    client = root._provider_clients(make_config(PROVIDER=provider)).all()[0]

    assert client.retry_on_empty is True


async def test_six_concurrent_commandcode_clients_start_at_the_pacer_interval(
    monkeypatch: pytest.MonkeyPatch,
):
    clock = _ControlledClock()
    monkeypatch.setattr(provider_base_module, "monotonic", clock.monotonic)
    monkeypatch.setattr(provider_base_module.asyncio, "sleep", clock.sleep)
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.provider_sessions = {}
    root.commandcode_pacer = CommandCodeRequestPacer()
    config = make_config(PROVIDER="commandcode")
    clients = [root._provider_clients(config).all()[0] for _ in range(6)]
    starts = []
    never = asyncio.Event()

    for client in clients:
        async def create(**_kwargs):
            starts.append(clock.now)
            await never.wait()

        client._client = types.SimpleNamespace(
            models=types.SimpleNamespace(),
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)),
        )
    tasks = [
        asyncio.create_task(client.chat_completion("model-x", [{"role": "user", "content": "hi"}], {"max_tokens": 8}))
        for client in clients
    ]
    while len(starts) < 6:
        await asyncio.sleep(0)
    try:
        assert len({id(client) for client in clients}) == 6
        assert all(client.request_pacer is root.commandcode_pacer for client in clients)
        assert starts == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def test_commandcode_clients_share_the_composition_pacer_and_other_providers_get_none():
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.provider_sessions = {}
    root.commandcode_pacer = CommandCodeRequestPacer()

    first = root._provider_clients(make_config(PROVIDER="commandcode")).all()[0]
    second = root._provider_clients(
        make_config(PROVIDER="commandcode", COMMANDCODE_MODEL="other-model")
    ).all()[0]

    assert first.request_pacer is root.commandcode_pacer
    assert second.request_pacer is root.commandcode_pacer
    assert first.default_headers["CommandCode-Session-Id"].startswith("llm-trader-")
    for provider in ("googleai", "openrouter", "deepseek", "opencode", "meta", "custom"):
        config = make_config(
            PROVIDER=provider,
            OPENROUTER_API_KEY="test-openrouter-key",
            CUSTOM_BASE_URL="http://localhost:1234/v1",
            CUSTOM_MODEL="custom-model",
            CUSTOM_HEADERS={},
        )
        assert root._provider_clients(config).all()[0].request_pacer is None, provider


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_custom_provider_clients_receive_configured_headers(protocol):
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    custom_headers = {"CommandCode-Session-Id": "llm-trader-test", "X-Custom": "value"}
    config = make_config(
        PROVIDER="custom",
        CUSTOM_PROTOCOL=protocol,
        CUSTOM_BASE_URL="http://localhost:1234/v1",
        CUSTOM_MODEL="model-x",
        CUSTOM_API_KEY="test-key",
        CUSTOM_HEADERS=custom_headers,
    )
    client = root._provider_clients(config).all()[0]
    if protocol == "openai":
        assert client.default_headers == {"User-Agent": "llm-trader/1.0", **custom_headers}
    else:
        assert client.default_headers == custom_headers


def test_launcher_requirements_check_reports_only_unsatisfied_lines(tmp_path):
    cases = [
        ("pytest>=1\n# comment\n\npackaging\n", []),
        ("definitely-not-installed-xyz==1.0\n", ["definitely-not-installed-xyz==1.0"]),
        ("pytest>=9999\n", ["pytest>=9999"]),
        ("pytest<1\n", ["pytest<1"]),
        ("this is not a requirement!!!\n", ["this is not a requirement!!!"]),
        ("pytest>=9999\npackaging\n# note\n", ["pytest>=9999"]),
        ("", []),
    ]

    for content, expected in cases:
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(content, encoding="utf-8")
        assert find_missing(requirements) == expected


def test_launcher_requirements_check_includes_constraints_file(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pytest>=1\n", encoding="utf-8")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text(
        "# floors and caps for packages pulled in as dependencies\npytest>=9999\ndefinitely-not-installed-xyz==1.0\n",
        encoding="utf-8",
    )

    assert find_missing(requirements, constraints) == ["pytest>=9999"]
    assert find_missing(requirements) == []


def test_launcher_requirements_check_resolves_constraints_beside_requirements(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pytest>=1\n", encoding="utf-8")

    assert resolve_constraints_path(requirements) is None

    (tmp_path / "constraints.txt").write_text("pytest<1\n", encoding="utf-8")
    assert resolve_constraints_path(requirements) == tmp_path / "constraints.txt"
    assert resolve_constraints_path(requirements, "explicit.txt") == Path("explicit.txt")
    assert find_missing(requirements, tmp_path / "absent.txt") == []


async def test_exchange_manager_preloads_only_the_first_reachable_exchange():
    loaded = MagicMock()

    assert await attempted_exchanges(make_exchange_manager(), AsyncMock(return_value=loaded)) == ["binance"]

    assert await attempted_exchanges(
        make_exchange_manager(), AsyncMock(side_effect=[None, loaded])
    ) == ["binance", "kucoin"]

    preloaded = make_exchange_manager()
    preloaded.symbols_by_exchange["binance"] = {"BTC/USDT"}
    assert await attempted_exchanges(preloaded, AsyncMock(return_value=loaded)) == []

    assert await attempted_exchanges(
        make_exchange_manager(), AsyncMock(return_value=None)
    ) == ["binance", "kucoin", "gate"]

    assert await attempted_exchanges(make_exchange_manager(exchanges=[]), AsyncMock(return_value=loaded)) == []


async def test_exchange_manager_symbol_lookup_returns_exchange_and_identifier():
    manager = make_exchange_manager()
    manager.exchanges["binance"] = MagicMock()
    manager.symbols_by_exchange["binance"] = {"BTC/USDT", "ETH/USDT"}

    exchange, exchange_id = await manager.find_symbol_exchange("BTC/USDT")
    assert exchange_id == "binance"
    assert exchange is manager.exchanges["binance"]

    manager._ensure_exchange_loaded = AsyncMock(return_value=None)
    assert await manager.find_symbol_exchange("DOGE/USDT") == (None, None)

    manager.symbols_by_exchange["binance"] = {"BTC/USDT"}
    assert manager.get_all_symbols() == {"BTC/USDT"}


async def test_exchange_load_failure_closes_the_client_and_keeps_the_reason(monkeypatch):
    created = []

    class FailingExchange:
        def __init__(self, config):
            self.symbols = set()
            self.closed = False
            created.append(self)

        def set_sandbox_mode(self, enabled):
            return None

        async def load_markets(self):
            raise ConnectionError("Could not contact DNS servers")

        async def close(self):
            self.closed = True

    manager = make_exchange_manager()
    monkeypatch.setattr(
        exchange_manager_module, "ccxt", types.SimpleNamespace(binance=FailingExchange)
    )

    assert await manager._load_exchange("binance") is None
    assert created[0].closed is True
    assert manager.unavailable_reason("binance") == "Could not contact DNS servers"
    assert manager._load_failures["binance"] == 1


async def test_concurrent_markets_on_one_exchange_share_a_single_client(monkeypatch):
    created = []

    class SlowExchange:
        def __init__(self, config):
            self.symbols = {"BTC/USDC", "ETH/USDC"}
            self.closed = 0
            created.append(self)

        def set_sandbox_mode(self, enabled):
            return None

        async def load_markets(self, reload=False):
            await asyncio.sleep(0.01)

        async def close(self):
            self.closed += 1

    config = MagicMock()
    config.SUPPORTED_EXCHANGES = ["binance"]
    config.MARKET_TYPE = "spot"
    config.EXCHANGE_SANDBOX = False
    config.MARKET_REFRESH_HOURS = 1
    manager = ExchangeManager(logger=MagicMock(), config=config)
    monkeypatch.setattr(exchange_manager_module, "ccxt", types.SimpleNamespace(binance=SlowExchange))

    btc, eth = await asyncio.gather(
        manager.find_symbol_on("binance", "BTC/USDC"), manager.find_symbol_on("binance", "ETH/USDC")
    )

    assert btc is eth is created[0]
    assert len(created) == 1
    await manager.shutdown()
    assert created[0].closed == 1


async def test_a_load_finishing_after_shutdown_is_closed_not_kept(monkeypatch):
    created = []
    manager = make_exchange_manager(["binance"])
    manager.config.EXCHANGE_SANDBOX = False

    class LateExchange:
        def __init__(self, config):
            self.symbols = {"BTC/USDC"}
            self.closed = False
            created.append(self)

        async def load_markets(self):
            manager._shutdown_in_progress = True

        async def close(self):
            self.closed = True

    monkeypatch.setattr(exchange_manager_module, "ccxt", types.SimpleNamespace(binance=LateExchange))

    assert await manager._load_exchange("binance") is None
    assert created[0].closed is True
    assert manager.exchanges == {}


async def test_unknown_ccxt_id_is_skipped_without_masking_a_missing_pair(monkeypatch):
    manager = make_exchange_manager()
    monkeypatch.setattr(exchange_manager_module, "ccxt", types.SimpleNamespace())

    assert await manager._load_exchange("gateio") is None
    assert manager.unavailable_reason("binance") == ""


async def test_exchange_load_success_clears_the_failure_state(monkeypatch):
    outcomes = [ConnectionError("Could not contact DNS servers"), None]
    created = []

    class FlakyExchange:
        def __init__(self, config):
            self.symbols = {"BTC/USDT"}
            self.closed = False
            created.append(self)

        def set_sandbox_mode(self, enabled):
            return None

        async def load_markets(self):
            outcome = outcomes.pop(0)
            if outcome:
                raise outcome

        async def close(self):
            self.closed = True

    manager = make_exchange_manager()
    manager.config.EXCHANGE_SANDBOX = False
    monkeypatch.setattr(
        exchange_manager_module, "ccxt", types.SimpleNamespace(binance=FlakyExchange)
    )

    assert await manager._load_exchange("binance") is None
    assert manager.unavailable_reason("binance") == "Could not contact DNS servers"

    loaded = await manager._load_exchange("binance")

    assert isinstance(loaded, FlakyExchange)
    assert manager.unavailable_reason("binance") == ""
    assert "binance" not in manager._load_failures


class SilentlyDeadNotifier:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def start(self) -> None:
        return None

    async def wait_until_ready(self) -> None:
        await asyncio.Event().wait()


class StillConnectingNotifier:
    created: ClassVar[list[asyncio.Task]] = []

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def start(self) -> None:
        StillConnectingNotifier.created.append(asyncio.current_task())
        await asyncio.Event().wait()

    async def wait_until_ready(self) -> None:
        await asyncio.Event().wait()


async def test_a_discord_gateway_that_never_becomes_ready_falls_back_to_console(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provisioners, "DiscordNotifier", SilentlyDeadNotifier)
    monkeypatch.setattr(provisioners.ProvisioningMixin, "_DISCORD_READY_TIMEOUT", 0.01)
    root = object.__new__(CompositionRoot)
    root.config = make_config(DISCORD_BOT_ENABLED=True, BOT_TOKEN_DISCORD="token")
    root.logger = MagicMock()

    notifiers = await asyncio.wait_for(
        root._provision_notifiers(
            {"parser": MagicMock(), "format_utils": MagicMock()}
        ),
        timeout=5,
    )

    assert isinstance(notifiers["notifier"], ConsoleNotifier)
    assert root.logger.warning.call_args.args[1] == "TimeoutError"


async def test_a_still_connecting_discord_client_is_cancelled_on_timeout(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    StillConnectingNotifier.created = []
    monkeypatch.setattr(provisioners, "DiscordNotifier", StillConnectingNotifier)
    monkeypatch.setattr(provisioners.ProvisioningMixin, "_DISCORD_READY_TIMEOUT", 0.01)
    root = object.__new__(CompositionRoot)
    root.config = make_config(DISCORD_BOT_ENABLED=True, BOT_TOKEN_DISCORD="token")
    root.logger = MagicMock()

    notifiers = await asyncio.wait_for(
        root._provision_notifiers(
            {"parser": MagicMock(), "format_utils": MagicMock()}
        ),
        timeout=5,
    )

    assert isinstance(notifiers["notifier"], ConsoleNotifier)
    assert notifiers["task"] is None
    assert StillConnectingNotifier.created[0].cancelled()


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.04797, "0.04797"),
        (0.0476, "0.0476"),
        (0.0512, "0.0512"),
        (0.7549, "0.7549"),
        (1.23456, "1.23456"),
        (441.2, "441.20"),
        (47120.86, "47,120.86"),
        (0.00001234, "0.00001234"),
        (0.0, "0.00"),
        (None, "N/A"),
        (float("nan"), "N/A"),
    ],
)
def test_price_formatter_keeps_low_price_precision(value, expected):

    assert FormatUtils.fmt_price(value) == expected


def test_price_formatter_can_sign_moves():

    assert FormatUtils.fmt_price(0.00007, signed=True) == "+0.00007"
    assert FormatUtils.fmt_price(-0.00007, signed=True) == "-0.00007"
    assert FormatUtils.fmt_price(47120.86, grouping=False) == "47120.86"


async def test_analyzer_provisioning_injects_format_utils_into_the_pattern_engine(monkeypatch):
    root = object.__new__(CompositionRoot)
    root.config = make_config(DATA_DIR="data", TIMEFRAME="1h", CRYPTO_PAIR="BTC/USDC")
    root.logger = MagicMock()
    format_utils = FormatUtils()
    utils = {
        "format_utils": format_utils,
        "token_counter": MagicMock(),
        "timeframe_validator": TimeframeValidator,
        "parser": MagicMock(),
    }
    created = []
    real_engine = provisioners.IndicatorPatternEngine

    def capture_engine(*args, **kwargs):
        engine = real_engine(*args, **kwargs)
        created.append(engine)
        return engine

    monkeypatch.setattr(provisioners, "IndicatorPatternEngine", capture_engine)
    for name in ("PatternAnalyzer", "AnalysisEngine", "ChartGenerator", "MarketDataCollector", "MicrostructureSnapshotStore"):
        monkeypatch.setattr(provisioners, name, MagicMock())

    await root._provision_analyzer_layer(
        root.config,
        {"session": MagicMock()},
        {"market": MagicMock(), "alternative_me": MagicMock()},
        utils,
        MagicMock(),
        {"manager": MagicMock()},
    )

    assert created and created[0].format_utils is format_utils


async def test_funding_falls_back_to_the_other_supported_exchange(monkeypatch):
    from src.analyzer.data_fetcher import DataFetcher

    now = 1796329762
    manager = MagicMock()
    manager.exchange_names = ["binance", "kucoin"]
    primary = MagicMock()
    primary.id = "binance"
    primary.name = "Binance"
    primary.has = {"fetchFundingRate": True}
    primary.markets = {"BTC/USDC:USDC": {"swap": True, "base": "BTC", "quote": "USDC"}}
    primary.fetch_funding_rate = AsyncMock(side_effect=RuntimeError("country blocked"))
    fallback = MagicMock()
    fallback.id = "kucoin"
    fallback.name = "KuCoin"
    fallback.has = {"fetchFundingRate": True}
    fallback.markets = {"BTC/USDC:USDC": {"swap": True, "base": "BTC", "quote": "USDC"}}
    fallback.fetch_funding_rate = AsyncMock(return_value={"fundingRate": 0.0001, "timestamp": now * 1000})
    manager.find_symbol_on = AsyncMock(return_value=fallback)
    monkeypatch.setattr("src.analyzer.data_fetcher.time.time", lambda: now)
    fetcher = DataFetcher(exchange=primary, logger=MagicMock(), exchange_manager=manager)

    funding = await fetcher.fetch_funding_rate()

    assert funding == {
        "funding_rate_percent": 0.01,
        "funding_timestamp": now * 1000,
        "exchange": "kucoin",
        "exchange_name": "KuCoin",
        "symbol": "BTC/USDC",
    }
    primary.fetch_funding_rate.assert_awaited_once_with("BTC/USDC:USDC")
    fallback.fetch_funding_rate.assert_awaited_once_with("BTC/USDC:USDC")


async def test_funding_prefers_the_configured_exchange_over_an_alternative(monkeypatch):
    from src.analyzer.data_fetcher import DataFetcher

    now = 1796329762
    manager = MagicMock()
    manager.exchange_names = ["binance", "kucoin"]
    primary = MagicMock()
    primary.id = "kucoin"
    primary.name = "KuCoin"
    primary.has = {"fetchFundingRate": True}
    primary.markets = {"BTC/USDC:USDC": {"swap": True, "base": "BTC", "quote": "USDC"}}
    primary.fetch_funding_rate = AsyncMock(return_value={"fundingRate": 0.0001, "timestamp": now * 1000})
    manager.find_symbol_on = AsyncMock()
    monkeypatch.setattr("src.analyzer.data_fetcher.time.time", lambda: now)
    fetcher = DataFetcher(exchange=primary, logger=MagicMock(), exchange_manager=manager)

    funding = await fetcher.fetch_funding_rate()

    assert funding is not None
    assert funding["exchange"] == "kucoin"
    assert funding["exchange_name"] == "KuCoin"
    manager.find_symbol_on.assert_not_awaited()


async def test_funding_returns_none_when_no_exchange_answers(monkeypatch):
    from src.analyzer.data_fetcher import DataFetcher

    now = 1796329762
    manager = MagicMock()
    manager.exchange_names = ["binance"]
    primary = MagicMock()
    primary.id = "binance"
    primary.has = {"fetchFundingRate": True}
    primary.markets = {"BTC/USDC:USDC": {"swap": True, "base": "BTC", "quote": "USDC"}}
    primary.fetch_funding_rate = AsyncMock(side_effect=RuntimeError("country blocked"))
    monkeypatch.setattr("src.analyzer.data_fetcher.time.time", lambda: now)
    fetcher = DataFetcher(exchange=primary, logger=MagicMock(), exchange_manager=manager)

    assert await fetcher.fetch_funding_rate() is None

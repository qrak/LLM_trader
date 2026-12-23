from __future__ import annotations

import argparse
import configparser
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import installer.__main__ as cli
from installer.detect import detect_environment
from src.config.markets import MarketSpec, MarketTable
from src.config.provider_catalog import PROVIDER_KEYS, PROVIDERS

DEFAULT_TRADING = (
    "[general]\n"
    "crypto_pairs = BTC/USDC\n"
    "timeframes = 4h\n"
    "pair_exchanges = auto\n"
    "pair_providers = default\n"
    "timezone = UTC\n"
    "\n"
    "[exchanges]\n"
    "supported = binance, kucoin\n"
    "\n"
    "[executor_api]\n"
    "# paper comment\n"
    "enabled = true\n"
)


def _write_templates(root: Path, *, live: bool = False, trading: str | None = None) -> None:
    config = root / "config"
    config.mkdir()
    templates = {
        "models.ini": (
            "[ai_providers]\n"
            "provider = googleai\n"
            "google_studio_model = old-ai\n"
            "deepseek_model = deepseek-model\n"
            "openrouter_base_model = router-model\n"
            "custom_model = \n"
            "custom_base_url = \n"
            "# keep this note\n"
        ),
        "trading.ini": trading or DEFAULT_TRADING,
        "app.ini": "[dashboard]\nhost = 0.0.0.0\n",
        "research.ini": "[research_team]\nenabled = false\n",
    }
    for name, body in templates.items():
        (config / f"{name}.example").write_text(body, encoding="utf-8")
        if live:
            (config / name).write_text(body, encoding="utf-8")


@pytest.fixture(autouse=True)
def supported_environment(monkeypatch):
    environment = replace(detect_environment(), supported=True, profile="linux", reason="test", is_root=False)
    monkeypatch.setattr(cli, "detect_environment", lambda: environment)


def _args(**overrides):
    values = {
        "check": False, "configure": False, "provider": None,
        "ai_model": None, "custom_base_url": None,
        "crypto_pairs": None, "timeframes": None, "pair_exchanges": None, "pair_providers": None,
        "timezone": None, "yes": True, "no_browser": True,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _stub_runtime(monkeypatch):
    called = {}

    def fake_prepare(root, python, log, **kwargs):
        called["venv"] = True
        return SimpleNamespace(python=Path("/fake/python"), staging=None, target=Path("/fake/venv"))

    monkeypatch.setattr(cli, "bot_is_running", lambda: False)
    monkeypatch.setattr(cli, "prepare_venv", fake_prepare)
    monkeypatch.setattr(cli, "commit_venv", lambda root, plan, log: called.setdefault("commit", True))
    monkeypatch.setattr(cli, "dependencies_are_satisfied", lambda root, python: True)
    monkeypatch.setattr(cli, "install_dependencies", lambda root, python, log: called.setdefault("install", True))
    return called


def _clear_provider_env(monkeypatch) -> None:
    for spec in PROVIDERS:
        if spec.api_key_env:
            monkeypatch.delenv(spec.api_key_env, raising=False)


def _general(path: Path) -> dict[str, str]:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(path, encoding="utf-8")
    return dict(parser["general"])


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_fresh_wizard_writes_safe_memory_defaults_without_touching_templates(tmp_path, monkeypatch):
    _write_templates(tmp_path)
    _clear_provider_env(monkeypatch)
    called = {}
    monkeypatch.setattr(cli, "bot_is_running", lambda: False)

    def fake_prepare(root, python, log, **kwargs):
        called["venv"] = True
        return SimpleNamespace(python=Path("/fake/python"), staging=None, target=Path("/fake/venv"))

    monkeypatch.setattr(cli, "prepare_venv", fake_prepare)
    monkeypatch.setattr(cli, "commit_venv", lambda root, plan, log: called.setdefault("commit", True))
    monkeypatch.setattr(cli, "dependencies_are_satisfied", lambda root, python: False)
    monkeypatch.setattr(cli, "install_dependencies", lambda root, python, log: called.setdefault("install", True))
    args = _args(provider="custom", ai_model="local-model", custom_base_url="http://127.0.0.1:8000/v1")
    assert cli._run_wizard(tmp_path, args) == 0
    assert called == {"venv": True, "install": True, "commit": True}
    models = (tmp_path / "config" / "models.ini").read_text(encoding="utf-8")
    trading = (tmp_path / "config" / "trading.ini").read_text(encoding="utf-8")
    app = (tmp_path / "config" / "app.ini").read_text(encoding="utf-8")
    assert "provider = custom" in models and "custom_model = local-model" in models and "# keep this note" in models
    assert "custom_base_url" in models and "http://127.0.0.1:8000/v1" in models
    assert "enabled = false" in trading and "[executor_api]" in trading
    assert "host = 127.0.0.1" in app


def test_flags_with_two_rows_same_exchange_different_providers_write_four_keys(tmp_path, monkeypatch, capsys):
    _write_templates(tmp_path)
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    args = _args(
        provider="deepseek",
        ai_model="deepseek-model",
        crypto_pairs="BTC/USDC, ETH/USDC",
        timeframes="4h, 1h",
        pair_exchanges="binance, binance",
        pair_providers="deepseek, openrouter",
    )
    assert cli._run_wizard(tmp_path, args) == 0
    general = _general(tmp_path / "config" / "trading.ini")
    assert general["crypto_pairs"] == "BTC/USDC, ETH/USDC"
    assert general["timeframes"] == "4h, 1h"
    assert general["pair_exchanges"] == "binance, binance"
    assert general["pair_providers"] == "deepseek, openrouter"
    raw = {key: general[key] for key in ("crypto_pairs", "timeframes", "pair_exchanges", "pair_providers")}
    assert MarketTable.parse(raw, ("binance", "kucoin"), PROVIDER_KEYS) == (
        MarketSpec("BTC/USDC", "4h", "binance", "deepseek"),
        MarketSpec("ETH/USDC", "1h", "binance", "openrouter"),
    )
    assert general["timezone"] == "UTC"
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(tmp_path / "config" / "trading.ini", encoding="utf-8")
    assert parser.get("executor_api", "enabled") == "false"
    models = (tmp_path / "config" / "models.ini").read_text(encoding="utf-8")
    assert "provider = deepseek" in models
    assert "deepseek_model = deepseek-model" in models
    assert "openrouter_base_model = router-model" in models
    output = capsys.readouterr().out
    assert "Total analyses/day: 30" in output


def test_config_parser_rejects_removed_pair_and_timeframe_flags():
    parser = cli.build_parser()
    for flag in ("--pair", "--timeframe"):
        with pytest.raises(SystemExit):
            parser.parse_args([flag, "BTC/USDC"])
    parsed = parser.parse_args([
        "--crypto-pairs", "BTC/USDC, ETH/USDC",
        "--timeframes", "4h, 1h",
        "--pair-exchanges", "binance, binance",
        "--pair-providers", "deepseek, openrouter",
    ])
    assert parsed.crypto_pairs == "BTC/USDC, ETH/USDC"
    assert parsed.timeframes == "4h, 1h"
    assert parsed.pair_exchanges == "binance, binance"
    assert parsed.pair_providers == "deepseek, openrouter"


@pytest.mark.parametrize(
    "flags",
    [
        {"crypto_pairs": "BTC/USDC, ETH/USDC", "timeframes": "4h"},
        {"crypto_pairs": "BTC/USDC, ETH/USDC"},
        {"crypto_pairs": "BTC/USDC, ETH/USDC", "timeframes": "4h, 1h", "pair_exchanges": "binance"},
    ],
)
def test_mismatched_or_partial_market_flags_fail_without_writing(tmp_path, monkeypatch, flags):
    _write_templates(tmp_path)
    before = _snapshot(tmp_path)
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    args = _args(yes=True, **flags)
    with pytest.raises(ValueError, match="\\[general\\]"):
        cli._run_wizard(tmp_path, args)
    assert _snapshot(tmp_path) == before
    assert not (tmp_path / ".installer").exists()


def test_check_prints_market_mapping_and_missing_keys_without_writing(tmp_path, monkeypatch, capsys):
    trading = (
        "[general]\n"
        "crypto_pairs = BTC/USDC, ETH/USDC\n"
        "timeframes = 4h, 1h\n"
        "pair_exchanges = binance, binance\n"
        "pair_providers = deepseek, openrouter\n"
        "timezone = UTC\n"
        "\n"
        "[exchanges]\n"
        "supported = binance, kucoin\n"
        "\n"
        "[executor_api]\n"
        "enabled = false\n"
    )
    _write_templates(tmp_path, live=True, trading=trading)
    _clear_provider_env(monkeypatch)
    before = _snapshot(tmp_path)
    result = cli._check(tmp_path)
    output = capsys.readouterr().out
    assert result in (0, 2)
    pair_lines = [line for line in output.splitlines() if "BTC/USDC" in line or "ETH/USDC" in line]
    assert any(line.split()[-1] == "6" for line in pair_lines if "BTC/USDC" in line)
    assert any(line.split()[-1] == "24" for line in pair_lines if "ETH/USDC" in line)
    assert "Total analyses/day: 30" in output
    assert "DEEPSEEK_API_KEY missing" in output
    assert "OPENROUTER_API_KEY missing" in output
    assert "GOOGLE_STUDIO_API_KEY" not in output
    assert _snapshot(tmp_path) == before
    assert not (tmp_path / ".installer").exists()


def test_only_the_providers_the_rows_resolve_to_are_used():
    rows = (
        MarketSpec("BTC/USDC", "4h", "binance", "deepseek"),
        MarketSpec("ETH/USDC", "1h", "binance", "openrouter"),
        MarketSpec("SOL/USDC", "1h", "binance", "deepseek"),
    )
    assert cli._used_providers(rows, "googleai") == ("deepseek", "openrouter")
    assert cli._used_providers((MarketSpec("BTC/USDC", "4h", "binance", "default"),), "googleai") == ("googleai",)


def test_an_empty_environment_variable_hides_the_key_file_like_the_loader(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    assert cli._key_state("deepseek", "DEEPSEEK_API_KEY=file-value\n", {}).startswith("missing")
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert cli._key_state("deepseek", "DEEPSEEK_API_KEY=file-value\n", {}) == "available"


def test_reconfigure_interactive_keeps_rows_and_asks_once_per_used_provider(tmp_path, monkeypatch, capsys):
    trading = (
        "[general]\n"
        "crypto_pairs = BTC/USDC, ETH/USDC\n"
        "timeframes = 4h, 1h\n"
        "pair_exchanges = binance, binance\n"
        "pair_providers = deepseek, openrouter\n"
        "timezone = UTC\n"
        "\n"
        "[exchanges]\n"
        "supported = binance, kucoin\n"
        "\n"
        "[executor_api]\n"
        "enabled = true\n"
    )
    _write_templates(tmp_path, live=True, trading=trading)
    models_path = tmp_path / "config" / "models.ini"
    models_path.write_text(
        models_path.read_text(encoding="utf-8").replace("provider = googleai", "provider = deepseek"),
        encoding="utf-8",
    )
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    secrets = {"DEEPSEEK_API_KEY": "secret-deepseek-value", "OPENROUTER_API_KEY": "secret-openrouter-value"}
    key_prompts: list[str] = []

    def fake_getpass(prompt):
        key_env = next(name for name in secrets if name in prompt)
        key_prompts.append(key_env)
        return secrets[key_env]

    monkeypatch.setattr(cli.getpass, "getpass", fake_getpass)
    answers = iter([
        "",
        "", "", "", "",
        "", "", "", "",
        "",
        "",
        "",
        "",
        "yes",
    ])
    monkeypatch.setattr("builtins.input", lambda *args, **kwargs: next(answers))
    args = _args(configure=True, yes=False, provider=None, ai_model=None)
    assert cli._run_wizard(tmp_path, args) == 0
    general = _general(tmp_path / "config" / "trading.ini")
    assert general["crypto_pairs"] == "BTC/USDC, ETH/USDC"
    assert general["timeframes"] == "4h, 1h"
    assert general["pair_exchanges"] == "binance, binance"
    assert general["pair_providers"] == "deepseek, openrouter"
    assert key_prompts == ["DEEPSEEK_API_KEY", "OPENROUTER_API_KEY"]
    keys_env = (tmp_path / "keys.env").read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY=secret-deepseek-value" in keys_env
    assert "OPENROUTER_API_KEY=secret-openrouter-value" in keys_env
    output = capsys.readouterr().out
    assert "secret-deepseek-value" not in output
    assert "secret-openrouter-value" not in output
    assert "Total analyses/day: 30" in output
    backup_files = list((tmp_path / ".installer" / "backups").rglob("trading.ini"))
    assert backup_files


def test_reconfigure_flags_change_one_column_and_keep_other_rows(tmp_path, monkeypatch):
    trading = (
        "[general]\n"
        "crypto_pairs = BTC/USDC, ETH/USDC\n"
        "timeframes = 4h, 1h\n"
        "pair_exchanges = binance, binance\n"
        "pair_providers = deepseek, openrouter\n"
        "timezone = UTC\n"
        "\n"
        "[exchanges]\n"
        "supported = binance, kucoin\n"
        "\n"
        "[executor_api]\n"
        "enabled = false\n"
    )
    _write_templates(tmp_path, live=True, trading=trading)
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    args = _args(configure=True, pair_exchanges="kucoin, kucoin")
    assert cli._run_wizard(tmp_path, args) == 0
    general = _general(tmp_path / "config" / "trading.ini")
    assert general["crypto_pairs"] == "BTC/USDC, ETH/USDC"
    assert general["timeframes"] == "4h, 1h"
    assert general["pair_exchanges"] == "kucoin, kucoin"
    assert general["pair_providers"] == "deepseek, openrouter"


def test_interactive_rows_can_be_added_and_deleted(tmp_path, monkeypatch):
    trading = (
        "[general]\n"
        "crypto_pairs = BTC/USDC, ETH/USDC\n"
        "timeframes = 4h, 1h\n"
        "pair_exchanges = binance, binance\n"
        "pair_providers = deepseek, openrouter\n"
        "timezone = UTC\n"
        "\n"
        "[exchanges]\n"
        "supported = binance, kucoin\n"
    )
    _write_templates(tmp_path, live=True, trading=trading)
    answers = iter(["", "", "", "", "-", "y", "SOL/USDC", "15m", "kucoin", "openrouter", "n"])
    monkeypatch.setattr("builtins.input", lambda *args, **kwargs: next(answers))
    markets = cli._prompt_markets(tmp_path, cli._current_markets_raw(tmp_path))
    assert markets == (
        MarketSpec("BTC/USDC", "4h", "binance", "deepseek"),
        MarketSpec("SOL/USDC", "15m", "kucoin", "openrouter"),
    )


def test_interactive_fresh_wizard_adds_rows_and_asks_model_and_key_once_per_provider(tmp_path, monkeypatch, capsys):
    _write_templates(tmp_path)
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    secrets = {"GOOGLE_STUDIO_API_KEY": "secret-google-value", "DEEPSEEK_API_KEY": "secret-deepseek-value"}
    key_prompts: list[str] = []
    model_prompts: list[str] = []

    def fake_getpass(prompt):
        key_env = next(name for name in secrets if name in prompt)
        key_prompts.append(key_env)
        return secrets[key_env]

    def fake_input(prompt):
        model_prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr(cli.getpass, "getpass", fake_getpass)
    answers = iter([
        "", "", "", "",
        "y",
        "ETH/USDC", "1h", "", "deepseek",
        "n",
        "",
        "",
        "",
        "yes",
    ])
    monkeypatch.setattr("builtins.input", fake_input)
    args = _args(provider="googleai", ai_model=None, yes=False)
    assert cli._run_wizard(tmp_path, args) == 0
    general = _general(tmp_path / "config" / "trading.ini")
    assert general["crypto_pairs"] == "BTC/USDC, ETH/USDC"
    assert general["timeframes"] == "4h, 1h"
    assert general["pair_exchanges"] == "auto, auto"
    assert general["pair_providers"] == "default, deepseek"
    models = (tmp_path / "config" / "models.ini").read_text(encoding="utf-8")
    assert "provider = googleai" in models
    assert "google_studio_model = old-ai" in models
    assert "deepseek_model = deepseek-model" in models
    assert sum("AI model name" in prompt for prompt in model_prompts) == 2
    assert any("AI model name (deepseek)" in prompt for prompt in model_prompts)
    assert key_prompts == ["GOOGLE_STUDIO_API_KEY", "DEEPSEEK_API_KEY"]
    output = capsys.readouterr().out
    assert "secret-google-value" not in output
    assert "secret-deepseek-value" not in output
    assert "secret-google-value" in (tmp_path / "keys.env").read_text(encoding="utf-8")


def test_installer_import_does_not_load_config_loader():
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import installer; "
        "import installer.__main__; "
        "import installer.config_ops; "
        "raise SystemExit(1 if 'src.config.loader' in sys.modules else 0)"
    )
    completed = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def test_existing_configuration_is_not_rewritten_without_configure(tmp_path, monkeypatch, capsys):
    _write_templates(tmp_path, live=True)
    _clear_provider_env(monkeypatch)
    before = {path.name: path.read_bytes() for path in (tmp_path / "config").iterdir()}
    monkeypatch.setattr(cli, "bot_is_running", lambda: False)
    monkeypatch.setattr(cli, "prepare_venv", lambda root, python, log, **kwargs: SimpleNamespace(python=Path("/fake/python"), staging=None, target=Path("/fake/venv")))
    monkeypatch.setattr(cli, "dependencies_are_satisfied", lambda root, python: True)
    monkeypatch.setattr(cli, "install_dependencies", lambda root, python, log: None)
    assert cli._run_wizard(tmp_path, _args()) == 0
    after = {path.name: path.read_bytes() for path in (tmp_path / "config").iterdir()}
    assert before == after
    output = capsys.readouterr().out
    assert "ChromaDB documents ranked by declared conditions" in output
    assert "Embeddings" not in output
    assert "No settings will be changed." in output


def test_existing_plan_reports_live_executor_and_runtime_host_without_configure(tmp_path, monkeypatch, capsys):
    _write_templates(tmp_path, live=True)
    (tmp_path / "config" / "app.ini").write_text("[dashboard]\nenabled = true\n", encoding="utf-8")
    (tmp_path / "config" / "app.ini.example").write_text("[dashboard]\nhost = 127.0.0.1\n", encoding="utf-8")
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    assert cli._run_wizard(tmp_path, _args()) == 0
    output = capsys.readouterr().out
    assert "Trading mode  : live orders forwarded (executor_api.enabled = true)" in output
    assert "Dashboard     : host 0.0.0.0" in output
    assert "paper trading" not in output
    assert "127.0.0.1" not in output


def test_running_bot_is_refused_before_any_question_or_file_change(tmp_path, monkeypatch):
    _write_templates(tmp_path, live=True)
    before = {path.name: path.read_bytes() for path in (tmp_path / "config").iterdir()}
    monkeypatch.setattr(cli, "bot_is_running", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must refuse first")))
    with pytest.raises(cli.InstallerError, match="LLM_trader is already running"):
        cli._run_wizard(tmp_path, _args(yes=False))
    assert before == {path.name: path.read_bytes() for path in (tmp_path / "config").iterdir()}


def test_custom_provider_requires_an_endpoint_url(tmp_path):
    _write_templates(tmp_path)
    args = _args(provider="custom", ai_model="local-model")
    with pytest.raises(cli.InstallerError, match="--custom-base-url"):
        cli._interactive_settings(tmp_path, args, fresh=True)


def test_invalid_timezone_fails_before_any_write(tmp_path, monkeypatch):
    _write_templates(tmp_path)
    before = _snapshot(tmp_path)
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    args = _args(
        provider="custom",
        ai_model="local-model",
        custom_base_url="http://127.0.0.1:8000/v1",
        timezone="Mars/Phobos",
    )
    with pytest.raises(cli.InstallerError, match="Invalid timezone"):
        cli._run_wizard(tmp_path, args)
    assert _snapshot(tmp_path) == before
    assert not (tmp_path / ".installer").exists()


def test_timezone_validation_waits_for_installed_tzdata(tmp_path, monkeypatch):
    _write_templates(tmp_path)
    _clear_provider_env(monkeypatch)
    _stub_runtime(monkeypatch)
    calls = []
    monkeypatch.setattr(cli, "_timezone_data_available", lambda: False)
    monkeypatch.setattr(cli, "venv_python", lambda root: Path("/fake/venv/python"))
    monkeypatch.setattr(
        cli,
        "_validated_timezone",
        lambda value, python=None: calls.append((value, python)) or value,
    )
    args = _args(
        provider="custom",
        ai_model="local-model",
        custom_base_url="http://127.0.0.1:8000/v1",
        timezone="Europe/Warsaw",
    )

    assert cli._run_wizard(tmp_path, args) == 0
    assert calls == [("Europe/Warsaw", Path("/fake/venv/python"))]

import ast
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.config import loader
from src.config.loader import ROOT_DIR, Config
from src.config.settings_editor import SettingsEditor, SettingsError
from src.utils.timeframe_validator import TimeframeValidator

CONFIG_TEXT = (
    "[general]\r\n"
    "# Markets comment\r\n"
    "crypto_pairs = BTC/USDC\r\n"
    "timeframes = 4h  # frame comment\r\n"
    "# Candle comment\r\n"
    "candle_limit = 999\r\n"
    "ai_chart_candle_limit = 125\r\n"
    "market_type = spot\r\n"
    "\r\n"
    "[ai_providers]\r\n"
    "# Provider comment\r\n"
    "provider = custom\r\ncustom_base_url = http://localhost:1234/v1\r\n"
    "deepseek_model = deepseek-flash\r\n"
    "\r\n"
    "[model_config]\r\n"
    "# Token comment\r\n"
    "max_tokens = 1024\r\n"
    "commandcode_reasoning_effort = high\r\n"
)

KEYS_EXAMPLE = (
    "# Provider keys\n"
    "DEEPSEEK_API_KEY=\n"
    "OPENCODE_API_KEY=\n"
    "# Discord\n"
    "BOT_TOKEN_DISCORD=\n"
)

KEYS_TEXT = (
    "# Provider keys\n"
    "DEEPSEEK_API_KEY=file-secret-value\n"
    "OPENCODE_API_KEY=other-secret-value\n"
    "\n"
    "# Discord\n"
    "BOT_TOKEN_DISCORD=\n"
)


def write(path, text):
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


@pytest.fixture
def desk(tmp_path, monkeypatch):
    for name in (
        "DEEPSEEK_API_KEY",
        "OPENCODE_API_KEY",
        "OPENROUTER_API_KEY",
        "BOT_TOKEN_DISCORD",
    ):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config.ini"
    keys = tmp_path / "keys.env"
    example = tmp_path / "keys.env.example"
    write(config, CONFIG_TEXT)
    write(keys, KEYS_TEXT)
    write(example, KEYS_EXAMPLE)
    logger = MagicMock()
    editor = SettingsEditor(
        config_paths=[config],
        keys_path=keys,
        keys_example_path=example,
        logger=logger,
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    return SimpleNamespace(
        editor=editor,
        config=config,
        keys=keys,
        example=example,
        logger=logger,
    )


def test_read_config_exposes_comments_types_and_required(desk):
    data = desk.editor.read_config()

    assert [section["name"] for section in data["sections"]] == [
        "general",
        "ai_providers",
        "model_config",
    ]
    general = data["sections"][0]
    assert [entry["key"] for entry in general["keys"]] == [
        "candle_limit",
        "ai_chart_candle_limit",
        "market_type",
    ]
    candle = general["keys"][0]
    market_type = general["keys"][2]
    provider = data["sections"][1]["keys"][0]

    assert candle["help"] == "Candle comment"
    assert candle["type"] == "int"
    assert market_type["type"] == "enum"
    assert "spot" in market_type["options"]
    assert provider["help"] == "Provider comment"
    assert provider["type"] == "enum"
    assert "meta" in provider["options"]
    assert "custom" in provider["options"]
    assert "local" not in provider["options"]
    assert data["markets"] == [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "auto", "provider": "default"}
    ]
    options = data["market_options"]
    assert options["timeframes"] == list(TimeframeValidator.SUPPORTED_TIMEFRAMES)
    assert options["exchanges"] == ["auto", "binance", "kucoin"]
    providers = {item["name"]: item for item in options["providers"]}
    assert options["providers"][0]["name"] == "default"
    assert providers["default"]["ready"] is True
    assert providers["default"]["label"].startswith("Default (")
    assert providers["deepseek"]["model"] == "deepseek-flash"
    assert providers["deepseek"]["ready"] is True
    assert providers["opencode"]["ready"] is True
    assert providers["openrouter"]["ready"] is False
    serialized = json.dumps(data)
    assert "file-secret-value" not in serialized
    assert "other-secret-value" not in serialized
    assert "http://localhost:1234/v1" not in json.dumps(data["market_options"])


def test_market_options_readiness_uses_the_environment_without_leaking_values(desk, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-secret-value")

    data = desk.editor.read_config()

    providers = {item["name"]: item for item in data["market_options"]["providers"]}
    assert providers["openrouter"]["ready"] is True
    assert "environment-secret-value" not in json.dumps(data)


def test_an_empty_environment_variable_overrides_a_key_in_the_file(desk, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")

    providers = {item["name"]: item for item in desk.editor.read_config()["market_options"]["providers"]}

    assert providers["deepseek"]["ready"] is False


def test_config_update_preserves_comments_inline_comments_and_crlf(desk):
    snapshot = desk.editor.read_config()
    result = desk.editor.update_config(
        snapshot["etag"],
        [],
        markets=[
            {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "auto", "provider": "default"}
        ],
    )

    text = desk.config.read_bytes().decode("utf-8")
    assert result["restart_required"] is True
    assert result["etag"] != snapshot["etag"]
    assert result["markets"] == [
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "auto", "provider": "default"}
    ]
    assert "\r\n" in text
    assert "# Markets comment\r\n" in text
    assert "# Candle comment\r\n" in text
    assert "crypto_pairs = ETH/USDC\r\n" in text
    assert "timeframes = 1h  # frame comment\r\n" in text
    assert "pair_exchanges = auto\r\n" in text
    assert "pair_providers = default\r\n" in text
    assert "max_tokens = 1024\r\n" in text


def test_config_update_rejects_unknown_key(desk):
    snapshot = desk.editor.read_config()

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(
            snapshot["etag"],
            [{"section": "general", "key": "no_such_key", "value": "x"}],
        )

    assert info.value.status == 400
    assert info.value.key == "no_such_key"


def test_config_update_rejects_bad_provider_without_touching_the_file(desk):
    before = desk.config.read_bytes()
    snapshot = desk.editor.read_config()

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(
            snapshot["etag"],
            [{"section": "ai_providers", "key": "provider", "value": "nope"}],
        )

    assert info.value.status == 400
    assert desk.config.read_bytes() == before


def test_config_update_rejects_a_stale_etag(desk):
    snapshot = desk.editor.read_config()
    with desk.config.open("a", encoding="utf-8", newline="") as handle:
        handle.write("# manual edit\r\n")

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(
            snapshot["etag"],
            [{"section": "general", "key": "candle_limit", "value": "500"}],
        )

    assert info.value.status == 409
    assert "# manual edit" in desk.config.read_text(encoding="utf-8")
    assert "crypto_pairs = BTC/USDC" in desk.config.read_text(encoding="utf-8")


def test_config_update_rejects_a_value_that_configparser_would_truncate(desk):
    before = desk.config.read_bytes()
    snapshot = desk.editor.read_config()

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(
            snapshot["etag"],
            [{"section": "model_config", "key": "commandcode_reasoning_effort", "value": "high # x"}],
        )

    assert info.value.status == 400
    assert desk.config.read_bytes() == before


def test_read_config_rejects_duplicate_options(desk):
    write(
        desk.config,
        CONFIG_TEXT.replace(
            "crypto_pairs = BTC/USDC\r\n",
            "crypto_pairs = BTC/USDC\r\ncrypto_pairs = ETH/USDC\r\n",
        ),
    )

    with pytest.raises(SettingsError) as info:
        desk.editor.read_config()

    assert "Duplicate option" in str(info.value)


def test_read_keys_never_returns_values(desk):
    payload = desk.editor.read_keys()
    serialized = json.dumps(payload)

    assert "file-secret-value" not in serialized
    assert "other-secret-value" not in serialized
    row = next(item for item in payload["keys"] if item["key"] == "DEEPSEEK_API_KEY")
    assert row["set"] is True
    assert row["source"] == "file"


def test_update_key_writes_only_the_value_and_keeps_comments(desk):
    snapshot = desk.editor.read_keys()
    result = desk.editor.update_key(
        snapshot["etag"],
        "DEEPSEEK_API_KEY",
        "brand-new-secret",
    )

    text = desk.keys.read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY=brand-new-secret" in text
    assert "OPENCODE_API_KEY=other-secret-value" in text
    assert "# Provider keys" in text
    assert "file-secret-value" not in text
    assert result["etag"] != snapshot["etag"]
    assert result["set"] is True
    for call in desk.logger.method_calls:
        assert "brand-new-secret" not in str(call)


def test_keys_environment_wins_and_stays_out_of_the_response(desk, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "environment-secret")
    monkeypatch.setenv("BOT_TOKEN_DISCORD", "environment-only-secret")

    payload = desk.editor.read_keys()
    serialized = json.dumps(payload)
    deepseek = next(item for item in payload["keys"] if item["key"] == "DEEPSEEK_API_KEY")
    discord = next(item for item in payload["keys"] if item["key"] == "BOT_TOKEN_DISCORD")

    assert "environment-secret" not in serialized
    assert "environment-only-secret" not in serialized
    assert deepseek["source"] == "both"
    assert discord["source"] == "environment"
    result = desk.editor.update_key(
        payload["etag"],
        "DEEPSEEK_API_KEY",
        "file-now",
    )
    assert result["source"] == "both"
    assert "file-now" not in json.dumps(result)


def test_create_keys_file_is_exclusive_and_copies_the_template(desk):
    desk.keys.unlink()

    first = desk.editor.create_keys_file()
    second = desk.editor.create_keys_file()

    assert first == {"created": True}
    assert second == {"created": False}
    assert desk.keys.read_bytes() == desk.example.read_bytes()


def test_update_key_rejects_unknown_and_duplicate_keys(desk):
    snapshot = desk.editor.read_keys()
    with pytest.raises(SettingsError) as unknown:
        desk.editor.update_key(snapshot["etag"], "NOT_IN_TEMPLATE", "x")
    assert unknown.value.key == "NOT_IN_TEMPLATE"

    write(desk.keys, "DEEPSEEK_API_KEY=one\nDEEPSEEK_API_KEY=two\n")
    duplicate = desk.editor.read_keys()
    with pytest.raises(SettingsError) as duplicated:
        desk.editor.update_key(duplicate["etag"], "DEEPSEEK_API_KEY", "three")
    assert "more than once" in str(duplicated.value)


def test_the_reasoning_effort_stays_a_string_while_a_real_flag_stays_a_bool(tmp_path, monkeypatch):
    for name in ("DEEPSEEK_API_KEY", "OPENCODE_API_KEY", "OPENROUTER_API_KEY", "BOT_TOKEN_DISCORD"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config.ini"
    write(
        config,
        "[general]\r\n"
        "crypto_pairs = BTC/USDC\r\n"
        "timeframes = 4h\r\n"
        "candle_limit = 999\r\n"
        "ai_chart_candle_limit = 125\r\n"
        "market_type = spot\r\n"
        "\r\n"
        "[ai_providers]\r\n"
        "provider = custom\r\ncustom_base_url = http://localhost:1234/v1\r\n"
        "\r\n"
        "[model_config]\r\n"
        "max_tokens = 1024\r\n"
        "temperature = 1\r\n"
        "frequency_penalty = 0\r\n"
        "commandcode_reasoning_effort = off\r\n"
        "opencode_temperature = 0.3\r\n"
        "opencode_top_k = \r\n"
        "\r\n"
        "[dashboard]\r\n"
        "enable_cors = off\r\n"
        "\r\n"
        "[executor_api]\r\n"
        "max_position_usdc = 0\r\n",
    )
    editor = SettingsEditor(
        config_paths=[config],
        keys_path=tmp_path / "keys.env",
        keys_example_path=tmp_path / "keys.env.example",
        logger=MagicMock(),
    )

    def entry(key):
        return next(
            item
            for section in editor.read_config()["sections"]
            for item in section["keys"]
            if item["key"] == key
        )

    assert entry("commandcode_reasoning_effort")["type"] == "string"
    assert entry("enable_cors")["type"] == "bool"
    assert entry("temperature")["type"] == "float"
    assert entry("frequency_penalty")["type"] == "int"
    assert entry("opencode_temperature")["type"] == "float"
    assert entry("opencode_temperature")["value"] == "0.3"
    assert entry("opencode_temperature")["default_when_empty"] is True
    assert entry("opencode_top_k")["type"] == "float"
    assert entry("opencode_top_k")["value"] == ""
    assert entry("opencode_top_k")["default_when_empty"] is True
    assert entry("temperature")["default_when_empty"] is False

    for value in ("high", "off", ""):
        snapshot = editor.read_config()
        editor.update_config(
            snapshot["etag"],
            [{"section": "model_config", "key": "commandcode_reasoning_effort", "value": value}],
        )
        assert entry("commandcode_reasoning_effort")["value"] == value

    assert entry("max_position_usdc")["type"] == "float"
    snapshot = editor.read_config()
    editor.update_config(
        snapshot["etag"], [{"section": "executor_api", "key": "max_position_usdc", "value": "250"}],
    )
    assert entry("max_position_usdc")["value"] == "250.0"


@pytest.mark.parametrize(
    ("section", "key", "value", "prop", "expected"),
    [
        ("demo_trading", "demo_quote_capital", "12500.50", "DEMO_QUOTE_CAPITAL", 12500.5),
        ("risk_management", "reference_exit_check_seconds", "7.5", "REFERENCE_EXIT_CHECK_SECONDS", 7.5),
        ("risk_management", "min_rr_entry", "1.25", "MIN_RR_ENTRY", 1.25),
        ("rag", "market_overview_max_age_hours", "0.5", "RAG_MARKET_OVERVIEW_MAX_AGE_HOURS", 0.5),
        ("rag", "market_overview_read_max_age_hours", "0.25", "RAG_MARKET_OVERVIEW_READ_MAX_AGE_HOURS", 0.25),
        ("risk_management", "stop_loss_confirm_seconds", "2.5", "STOP_LOSS_CONFIRM_SECONDS", 2.5),
        ("risk_management", "take_profit_confirm_seconds", "7.5", "TAKE_PROFIT_CONFIRM_SECONDS", 7.5),
    ],
)
def test_the_template_accepts_every_float_the_loader_reads(tmp_path, monkeypatch, section, key, value, prop, expected):
    paths = []
    for name in loader.CONFIG_FILES:
        target = tmp_path / name
        target.write_bytes((ROOT_DIR / "config" / (name + ".example")).read_bytes())
        paths.append(target)
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    editor = SettingsEditor(config_paths=paths, keys_path=tmp_path / "keys.env",
                            keys_example_path=ROOT_DIR / "keys.env.example", logger=MagicMock())

    editor.update_config(editor.read_config()["etag"], [{"section": section, "key": key, "value": value}])

    assert getattr(Config(config_paths=paths), prop) == expected


def test_every_float_the_loader_reads_is_a_decimal_field():

    tree = ast.parse((ROOT_DIR / "src" / "config" / "loader.py").read_text(encoding="utf-8"))
    reads: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "float" or not node.args:
            continue
        inner = node.args[0]
        if not (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "get_config"
            and len(inner.args) >= 2
        ):
            continue
        section, key = inner.args[0], inner.args[1]
        if isinstance(section, ast.Constant) and isinstance(key, ast.Constant):
            reads.add((str(section.value), str(key.value).lower()))

    assert reads, "the loader reads no float setting; the guard would pass vacuously"
    assert reads - SettingsEditor.NUMBERS == set()


SECOND_FILE_TEXT = (
    "[robot_owned]\r\n"
    "# Second pair comment\r\n"
    "pair = BTC/USDC\r\n"
    "\r\n"
    "[dashboard]\r\n"
    "port = 8000\r\n"
)


def write_multi_desk(tmp_path):
    first = tmp_path / "first.ini"
    second = tmp_path / "second.ini"
    write(first, CONFIG_TEXT)
    write(second, SECOND_FILE_TEXT)
    editor = SettingsEditor(
        config_paths=[first, second],
        keys_path=tmp_path / "keys.env",
        keys_example_path=tmp_path / "keys.env.example",
        logger=MagicMock(),
    )
    return SimpleNamespace(editor=editor, first=first, second=second)


def test_read_config_names_the_owner_file_and_one_combined_etag(tmp_path):
    desk = write_multi_desk(tmp_path)

    data = desk.editor.read_config()

    owners = {section["name"]: section["file"] for section in data["sections"]}
    assert owners["general"] == "first.ini"
    assert owners["robot_owned"] == "second.ini"
    assert owners["dashboard"] == "second.ini"
    with desk.second.open("a", encoding="utf-8", newline="") as handle:
        handle.write("# changed\r\n")
    changed = desk.editor.read_config()
    assert changed["etag"] != data["etag"]


def test_update_writes_only_the_owner_file_and_keeps_the_other_bytes(tmp_path):
    desk = write_multi_desk(tmp_path)
    before_second = desk.second.read_bytes()

    result = desk.editor.update_config(
        desk.editor.read_config()["etag"],
        [],
        markets=[
            {"pair": "ETH/USDC", "timeframe": "4h", "exchange": "auto", "provider": "default"}
        ],
    )

    assert desk.second.read_bytes() == before_second
    assert "crypto_pairs = ETH/USDC\r\n" in desk.first.read_bytes().decode("utf-8")
    assert result["etag"] == desk.editor.read_config()["etag"]
    assert Config(config_paths=[desk.first, desk.second]).CRYPTO_PAIR == "ETH/USDC"


def test_update_rejects_a_stale_etag_from_the_other_file(tmp_path):
    desk = write_multi_desk(tmp_path)
    snapshot = desk.editor.read_config()
    with desk.second.open("a", encoding="utf-8", newline="") as handle:
        handle.write("# manual edit\r\n")

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(
            snapshot["etag"],
            [{"section": "model_config", "key": "max_tokens", "value": "2048"}],
        )

    assert info.value.status == 409
    assert "crypto_pairs = BTC/USDC" in desk.first.read_text(encoding="utf-8", newline="")


def test_an_invalid_candidate_leaves_every_file_untouched(tmp_path):
    desk = write_multi_desk(tmp_path)
    before_first = desk.first.read_bytes()
    before_second = desk.second.read_bytes()

    with pytest.raises(SettingsError):
        desk.editor.update_config(
            desk.editor.read_config()["etag"],
            [
                {"section": "general", "key": "candle_limit", "value": "500"},
                {"section": "ai_providers", "key": "provider", "value": "nope"},
            ],
        )

    assert desk.first.read_bytes() == before_first
    assert desk.second.read_bytes() == before_second


def test_validation_spans_the_whole_set(tmp_path):
    first = tmp_path / "first.ini"
    second = tmp_path / "second.ini"
    write(
        first,
        "[general]\r\ncrypto_pairs = BTC/USDC\r\ntimeframes = 4h\r\n"
        "candle_limit = 999\r\nai_chart_candle_limit = 125\r\nmarket_type = spot\r\n",
    )
    write(second, "[model_config]\r\nmax_tokens = 1024\r\n")
    editor = SettingsEditor(
        config_paths=[first, second],
        keys_path=tmp_path / "keys.env",
        keys_example_path=tmp_path / "keys.env.example",
        logger=MagicMock(),
    )
    before_first = first.read_bytes()
    before_second = second.read_bytes()

    with pytest.raises(SettingsError) as info:
        editor.update_config(
            editor.read_config()["etag"],
            [{"section": "model_config", "key": "max_tokens", "value": "bad"}],
        )

    assert info.value.status == 400
    assert first.read_bytes() == before_first
    assert second.read_bytes() == before_second


def test_duplicate_section_across_files_is_rejected(tmp_path):
    desk = write_multi_desk(tmp_path)
    write(desk.second, SECOND_FILE_TEXT + "\r\n[general]\r\ncrypto_pairs = ETH/USDC\r\n")

    with pytest.raises(SettingsError) as info:
        desk.editor.read_config()

    assert "Duplicate section [general]" in str(info.value)
    assert "first.ini" in str(info.value) and "second.ini" in str(info.value)

def test_embedding_section_is_not_exposed_in_the_settings_desk():
    root = ROOT_DIR
    editor = SettingsEditor(
        config_paths=[
            root / "config" / name
            for name in (
                "trading.ini.example",
                "models.ini.example",
                "research.ini.example",
                "app.ini.example",
            )
        ],
        keys_path=root / "config" / "keys.env.example",
    )

    sections = {section["name"]: section for section in editor.read_config()["sections"]}
    assert "embedding" not in sections


def test_markets_save_writes_all_four_keys_with_two_providers(desk, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-test-secret")
    snapshot = desk.editor.read_config()
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "deepseek"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "binance", "provider": "openrouter"},
    ]

    result = desk.editor.update_config(snapshot["etag"], [], markets=rows)

    assert result["restart_required"] is True
    assert result["updated"] == []
    assert result["markets"] == rows
    assert "env-test-secret" not in json.dumps(result)
    text = desk.config.read_bytes().decode("utf-8")
    assert "crypto_pairs = BTC/USDC, ETH/USDC\r\n" in text
    assert "timeframes = 4h, 1h  # frame comment\r\n" in text
    assert text.count("pair_exchanges = binance, binance\r\n") == 1
    assert text.count("pair_providers = deepseek, openrouter\r\n") == 1
    assert "# Markets comment\r\n" in text
    assert "# Candle comment\r\n" in text
    again = desk.editor.read_config()
    assert again["markets"] == rows
    assert again["etag"] == result["etag"]


def test_markets_and_regular_updates_save_together(desk, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-test-secret")
    snapshot = desk.editor.read_config()
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "auto", "provider": "deepseek"}
    ]

    result = desk.editor.update_config(
        snapshot["etag"],
        [{"section": "general", "key": "candle_limit", "value": "500"}],
        markets=rows,
    )

    assert result["updated"] == [{"section": "general", "key": "candle_limit", "value": "500"}]
    assert result["markets"] == rows
    text = desk.config.read_bytes().decode("utf-8")
    assert "candle_limit = 500\r\n" in text
    assert "pair_providers = deepseek\r\n" in text
    assert desk.editor.read_config()["markets"] == rows


def test_market_row_error_reports_row_and_field_without_writing(desk):
    before = desk.config.read_bytes()
    snapshot = desk.editor.read_config()
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "default"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "nope", "provider": "default"},
    ]

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(snapshot["etag"], [], markets=rows)

    assert info.value.status == 422
    assert info.value.row == 2
    assert info.value.field == "exchange"
    assert desk.config.read_bytes() == before


def test_empty_markets_or_empty_request_are_rejected(desk):
    before = desk.config.read_bytes()
    snapshot = desk.editor.read_config()

    with pytest.raises(SettingsError) as empty_markets:
        desk.editor.update_config(snapshot["etag"], [], markets=[])
    with pytest.raises(SettingsError) as empty_request:
        desk.editor.update_config(snapshot["etag"], [])

    assert empty_markets.value.status == 422
    assert empty_request.value.status == 422
    assert desk.config.read_bytes() == before


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("crypto_pairs", "ETH/USDC"),
        ("timeframes", "1h"),
        ("pair_exchanges", "binance"),
        ("pair_providers", "default"),
    ],
)
def test_regular_updates_cannot_change_market_keys(desk, key, value):
    before = desk.config.read_bytes()
    snapshot = desk.editor.read_config()

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(
            snapshot["etag"], [{"section": "general", "key": key, "value": value}]
        )

    assert info.value.status == 422
    assert info.value.key == key
    assert desk.config.read_bytes() == before


def test_executor_enabled_with_two_markets_is_rejected(desk):
    write(desk.config, CONFIG_TEXT + "\r\n[executor_api]\r\nenabled = true\r\n")
    before = desk.config.read_bytes()
    snapshot = desk.editor.read_config()
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "auto", "provider": "default"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "auto", "provider": "default"},
    ]

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(snapshot["etag"], [], markets=rows)

    assert info.value.status == 422
    assert "paper mode only" in str(info.value)
    assert desk.config.read_bytes() == before


def test_short_timeframe_conflicting_with_exit_interval_is_rejected(desk):
    write(
        desk.config,
        CONFIG_TEXT + "\r\n[risk_management]\r\nstop_loss_check_interval = 15m\r\n",
    )
    before = desk.config.read_bytes()
    snapshot = desk.editor.read_config()
    rows = [
        {"pair": "BTC/USDC", "timeframe": "5m", "exchange": "auto", "provider": "default"}
    ]

    with pytest.raises(SettingsError) as info:
        desk.editor.update_config(snapshot["etag"], [], markets=rows)

    assert info.value.status == 422
    assert "stop loss check interval" in str(info.value)
    assert desk.config.read_bytes() == before

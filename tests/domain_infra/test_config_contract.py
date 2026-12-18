

from __future__ import annotations

import configparser
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.check_config_contract import ConfigContractChecker
from scripts.check_hardcoded_timeframes import TIMEFRAMES, HardcodedTimeframeChecker
from src.config import loader
from src.config.loader import Config
from src.utils.timeframe_validator import TimeframeValidator
from tests.conftest import make_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ACTIVE_CONFIGS = [PROJECT_ROOT / "config" / name for name in loader.CONFIG_FILES]

FAKE_LOADER = '''
CONFIG_FILES = ("first.ini", "second.ini")

class Config:
    REQUIRED_CONFIG_KEYS = {"general": ("timeframe",)}

    def TIMEFRAME(self):
        return self.get_config("general", "timeframe", "1h")
'''

CLEAN_EXAMPLE = "[general]\ntimeframe = 4h\n"
SECOND_EXAMPLE = "[dashboard]\nport = 8000\n"


def write_contract_tree(root: Path, example: str, loader_source: str = FAKE_LOADER) -> None:
    (root / "src" / "config").mkdir(parents=True)
    (root / "src" / "config" / "loader.py").write_text(loader_source, encoding="utf-8")
    (root / "config").mkdir(parents=True)
    (root / "config" / "first.ini.example").write_text(example, encoding="utf-8")
    (root / "config" / "second.ini.example").write_text(SECOND_EXAMPLE, encoding="utf-8")


def test_the_repository_config_contract_is_clean():
    assert ConfigContractChecker().check() == []


def test_the_repository_has_no_hardcoded_timeframes():
    assert HardcodedTimeframeChecker().check() == []


def test_the_literal_gate_knows_every_supported_frame():

    assert TIMEFRAMES == tuple(TimeframeValidator.SUPPORTED_TIMEFRAMES)


def test_a_loader_key_missing_from_the_template_is_reported(tmp_path):
    loader_source = FAKE_LOADER.replace(
        'return self.get_config("general", "timeframe", "1h")',
        'return self.get_config("general", "timeframe", "1h") + str(self.get_config("general", "future_key"))',
    )
    write_contract_tree(tmp_path, CLEAN_EXAMPLE, loader_source)

    violations = ConfigContractChecker(tmp_path).check()

    assert any("future_key" in line and "config templates" in line for line in violations)


def test_a_typo_in_the_active_config_is_reported(tmp_path):
    write_contract_tree(tmp_path, CLEAN_EXAMPLE)
    (tmp_path / "config" / "first.ini").write_text(
        "[general]\ntimefrmae = 6h\n", encoding="utf-8"
    )

    violations = ConfigContractChecker(tmp_path).check()

    assert any("timefrmae" in line and "silently ignored" in line for line in violations)


def test_a_duplicate_section_across_templates_is_reported(tmp_path):
    write_contract_tree(tmp_path, CLEAN_EXAMPLE)
    (tmp_path / "config" / "second.ini.example").write_text(
        "[dashboard]\nport = 8000\n\n[general]\ntimeframe = 1h\n", encoding="utf-8"
    )

    violations = ConfigContractChecker(tmp_path).check()

    assert any("[general]" in line and "also appears" in line for line in violations)


def test_an_unlisted_template_is_reported(tmp_path):
    write_contract_tree(tmp_path, CLEAN_EXAMPLE)
    (tmp_path / "config" / "extra.ini.example").write_text("[debug]\nnote = x\n", encoding="utf-8")

    violations = ConfigContractChecker(tmp_path).check()

    assert any("extra.ini.example" in line and "not listed" in line for line in violations)


def test_a_missing_template_for_a_listed_file_is_reported(tmp_path):
    write_contract_tree(tmp_path, CLEAN_EXAMPLE)
    (tmp_path / "config" / "second.ini.example").unlink()

    violations = ConfigContractChecker(tmp_path).check()

    assert any("second.ini.example" in line and "missing" in line for line in violations)


def test_a_duplicate_section_across_active_files_is_reported(tmp_path):
    write_contract_tree(tmp_path, CLEAN_EXAMPLE)
    (tmp_path / "config" / "first.ini").write_text("[general]\ntimeframe = 4h\n", encoding="utf-8")
    (tmp_path / "config" / "second.ini").write_text("[general]\ntimeframe = 1h\n", encoding="utf-8")

    violations = ConfigContractChecker(tmp_path).check()

    assert any(
        "second.ini" in line and "[general]" in line and "owned by" in line for line in violations
    )


def test_a_required_key_missing_from_the_template_is_reported(tmp_path):
    write_contract_tree(tmp_path, "[general]\ncandle_limit = 999\n")

    violations = ConfigContractChecker(tmp_path).check()

    assert any(line.startswith("REQUIRED_CONFIG_KEYS") and "timeframe" in line for line in violations)


def test_a_documented_key_absent_from_the_template_is_reported(tmp_path):
    write_contract_tree(tmp_path, CLEAN_EXAMPLE)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "CONFIGURATION.md").write_text(
        "## Core settings\n\n| Setting | Default | Description |\n|---|---|---|\n"
        "| `ghost_key` | 1 | documented but not shipped |\n",
        encoding="utf-8",
    )

    violations = ConfigContractChecker(tmp_path).check()

    assert any("ghost_key" in line for line in violations)


def test_a_literal_timeframe_in_src_is_reported(tmp_path):
    module = tmp_path / "src" / "pkg" / "analysis.py"
    module.parent.mkdir(parents=True)
    module.write_text('FALLBACK_TIMEFRAME = "4h"\n', encoding="utf-8")

    violations = HardcodedTimeframeChecker(tmp_path).check()

    assert violations
    assert "analysis.py:1" in violations[0]
    assert "'4h'" in violations[0]


def test_the_allowlisted_definition_module_is_exempt(tmp_path):
    module = tmp_path / "src" / "utils" / "timeframe_validator.py"
    module.parent.mkdir(parents=True)
    module.write_text('SUPPORTED_TIMEFRAMES = ["5m", "4h", "1d"]\n', encoding="utf-8")

    assert HardcodedTimeframeChecker(tmp_path).check() == []


def test_a_timeframe_inside_a_docstring_is_not_reported(tmp_path):
    module = tmp_path / "src" / "pkg" / "notes.py"
    module.parent.mkdir(parents=True)
    module.write_text(
        '"""The bot was designed for 4h candles, never for 1h ones."""\n\nVALUE = 1\n',
        encoding="utf-8",
    )

    assert HardcodedTimeframeChecker(tmp_path).check() == []


def test_missing_timeframe_key_fails_startup_by_name(tmp_path, monkeypatch):
    ini = tmp_path / "config.ini"
    ini.write_text(
        "[general]\ncrypto_pairs = BTC/USDC\ncandle_limit = 999\n"
        "ai_chart_candle_limit = 125\nmarket_type = spot\n"
        "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n[model_config]\nmax_tokens = 1024\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True), pytest.raises(RuntimeError, match="timeframe"):
        Config()


def test_a_missing_general_section_is_named_key_by_key(tmp_path, monkeypatch):
    ini = tmp_path / "config.ini"
    ini.write_text(
        "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n[model_config]\nmax_tokens = 1024\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True), pytest.raises(RuntimeError, match=r"\[general\] crypto_pairs"):
        Config()


@pytest.mark.skipif(
    not all(path.exists() for path in ACTIVE_CONFIGS),
    reason="split live configs are local and gitignored",
)
def test_the_shipped_configuration_is_internally_consistent():
    parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
    parser.optionxform = lambda option: option
    for path in ACTIVE_CONFIGS:
        parser.read(path, encoding="utf-8")
    timeframe_minutes = min(
        TimeframeValidator.to_minutes(TimeframeValidator.validate_and_normalize(frame.strip()))
        for frame in parser.get("general", "timeframes").split(",")
    )

    assert int(parser.get("general", "ai_chart_candle_limit")) <= int(parser.get("general", "candle_limit"))
    for key in ("stop_loss_check_interval", "take_profit_check_interval"):
        if parser.has_option("risk_management", key):
            assert TimeframeValidator.parse_period_to_minutes(parser.get("risk_management", key)) <= timeframe_minutes


def test_the_test_config_double_keeps_frame_and_minutes_in_step():
    config = make_config()

    assert TimeframeValidator.validate(config.TIMEFRAME)
    assert config.TIMEFRAME_MINUTES == TimeframeValidator.to_minutes(config.TIMEFRAME)
    assert config.AI_CHART_CANDLE_LIMIT <= config.CANDLE_LIMIT

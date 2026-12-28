import configparser
import hashlib
import io
import math
import os
import re
import shutil
import stat
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from src.config.loader import (
    KEYS_ENV_PATH,
    ROOT_DIR,
    VALID_CUSTOM_PROTOCOLS,
    VALID_EXIT_TYPES,
    VALID_MODEL_VERBOSITIES,
    VALID_PROVIDERS,
    Config,
)
from src.config.markets import (
    AUTO_EXCHANGE,
    DEFAULT_PROVIDER,
    MARKET_KEYS,
    STRATEGY_PROFILES,
    MarketSpec,
    MarketTable,
    MarketTableError,
)
from src.config.provider_catalog import PROVIDERS
from src.utils.timeframe_validator import TimeframeValidator

ASSIGNMENT = re.compile(r"^(\s*[^=\r\n#;]+?=\s*)(.*)$")
SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*$")
ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
TRUE_VALUES = {"true", "yes", "on", "1"}
FALSE_VALUES = {"false", "no", "off", "0"}


class SettingsError(Exception):
    def __init__(
        self,
        message: str,
        section: str | None = None,
        key: str | None = None,
        status: int = 400,
        row: int | None = None,
        field: str | None = None,
    ):
        super().__init__(message)
        self.section = section
        self.key = key
        self.status = status
        self.row = row
        self.field = field


class SettingsEditor:
    SECTION_TITLES = {  # noqa: RUF012
        "general": "General",
        "ai_providers": "AI providers",
        "model_config": "Model configuration",
        "risk_management": "Risk management",
        "executor_api": "Executor API",
        "demo_trading": "Paper trading",
        "dashboard": "Dashboard",
        "exchanges": "Exchanges",
        "research_team": "Research team",
        "rag": "News and RAG",
        "prompt_budget": "Prompt budget",
        "model_context_windows": "Model context windows",
        "directories": "Directories",
        "debug": "Debug",
        "cooldowns": "Cooldowns",
        "decisions_gate": "Decisions gate",
    }

    ENUMS = {  # noqa: RUF012
        "ai_providers": {
            "provider": tuple(sorted(VALID_PROVIDERS)),
            "custom_protocol": tuple(sorted(VALID_CUSTOM_PROTOCOLS)),
        },
        "general": {
            "timeframe": tuple(TimeframeValidator.SUPPORTED_TIMEFRAMES),
            "market_type": ("spot", "futures"),
            "entry_order_type": ("market", "limit"),
        },
        "risk_management": {
            "stop_loss_type": tuple(sorted(VALID_EXIT_TYPES)),
            "take_profit_type": tuple(sorted(VALID_EXIT_TYPES)),
            "learned_rule_enforcement": ("off", "shadow", "active"),
        },
        "model_config": {
            "model_verbosity": tuple(sorted(VALID_MODEL_VERBOSITIES)),
            "google_thinking_level": ("low", "medium", "high"),
        },
        "decisions_gate": {
            "mode": ("off", "shadow", "size"),
        },
    }

    REQUIRED = Config.REQUIRED_CONFIG_KEYS

    STRINGS = frozenset({
        ("model_config", "commandcode_reasoning_effort"),
        ("model_config", "meta_reasoning_effort"),
    })
    SAMPLING = frozenset({
        ("model_config", f"{provider}_{key}")
        for provider in ("deepseek", "opencode", "commandcode")
        for key in ("temperature", "top_p", "top_k")
    })
    DEFAULT_WHEN_EMPTY = SAMPLING | {
        ("model_config", "opencode_reasoning_effort"),
        ("model_config", "commandcode_reasoning_effort"),
        ("model_config", "meta_reasoning_effort"),
        ("model_config", "custom_reasoning_effort"),
    }
    NUMBERS = SAMPLING | frozenset({
        ("model_config", "temperature"),
        ("model_config", "top_p"),
        ("executor_api", "max_position_usdc"),
        ("demo_trading", "demo_quote_capital"),
        ("demo_trading", "transaction_fee_percent"),
        ("risk_management", "max_position_size"),
        ("risk_management", "min_rr_entry"),
        ("risk_management", "max_daily_loss_pct"),
        ("risk_management", "max_portfolio_exposure_pct"),
        ("risk_management", "loss_streak_cooldown_hours"),
        ("risk_management", "position_size_fallback_low"),
        ("risk_management", "position_size_fallback_medium"),
        ("risk_management", "position_size_fallback_high"),
        ("risk_management", "sl_tightening_scalping"),
        ("risk_management", "sl_tightening_intraday"),
        ("risk_management", "sl_tightening_swing"),
        ("risk_management", "sl_tightening_position"),
        ("risk_management", "sl_tightening_floor"),
        ("risk_management", "sl_tightening_ceiling"),
        ("risk_management", "sl_breakeven_progress"),
        ("demo_trading", "slippage_percent"),
        ("risk_management", "reference_exit_check_seconds"),
        ("risk_management", "stop_loss_confirm_seconds"),
        ("risk_management", "take_profit_confirm_seconds"),
        ("rag", "defillama_update_interval_hours"),
        ("rag", "market_overview_max_age_hours"),
        ("rag", "market_overview_read_max_age_hours"),
        ("rag", "density_penalty_multiplier"),
        ("rag", "density_boost_multiplier"),
        ("decisions_gate", "min_confidence_pct"),
        ("decisions_gate", "timeout_seconds"),
    })
    NON_NEGATIVE_INTEGERS = frozenset({
        ("risk_management", "max_open_positions"),
        ("risk_management", "max_same_direction_positions"),
        ("risk_management", "loss_streak_limit"),
    })

    def __init__(
        self,
        config_paths: str | Path | Sequence[str | Path] | None = None,
        keys_path: str | Path | None = None,
        keys_example_path: str | Path | None = None,
        logger: Any = None,
    ):
        self.config_paths = Config.resolve_config_paths(config_paths)
        self.keys_path = Path(keys_path) if keys_path is not None else KEYS_ENV_PATH
        self.keys_example_path = (
            Path(keys_example_path)
            if keys_example_path is not None
            else ROOT_DIR / "keys.env.example"
        )
        self.logger = logger
        self._write_lock = threading.Lock()

    def read_config(self) -> dict[str, Any]:
        texts = {
            path: self._read_text(path, f"config/{path.name}")
            for path in self.config_paths
        }
        sections: list[dict[str, Any]] = []
        owners: dict[str, Path] = {}
        for path, text in texts.items():
            for section in self._parse_config(text):
                name = section["name"]
                if name in owners:
                    raise SettingsError(
                        f"Duplicate section [{name}] in config/{owners[name].name} and config/{path.name}."
                    )
                owners[name] = path
                section["file"] = path.name
                sections.append(section)
        markets = self._read_markets(sections)
        market_options = self._market_options(sections)
        visible = [
            {
                **section,
                "keys": [
                    entry
                    for entry in section["keys"]
                    if not (section["name"] == "general" and entry["key"] in MARKET_KEYS)
                ],
            }
            for section in sections
        ]
        return {
            "exists": True,
            "etag": self._combined_etag(texts),
            "sections": visible,
            "markets": [self._market_row(spec) for spec in markets],
            "market_options": market_options,
        }

    def disk_config(self) -> Config:
        try:
            return Config(config_paths=self.config_paths)
        except Exception as exc:
            raise SettingsError(str(exc) or "The configuration is invalid.", status=409) from exc

    def update_config(
        self,
        etag: str,
        updates: list[dict[str, str]],
        markets: list[dict[str, object]] | None = None,
        guard: Callable[[Config], str | None] | None = None,
    ) -> dict[str, Any]:
        if markets is None and not updates:
            raise SettingsError(
                "Provide at least one setting update or a markets table.", status=422
            )
        if markets is not None and not markets:
            raise SettingsError("At least one market is required.", status=422, field="crypto_pairs")
        with self._write_lock:
            texts = {
                path: self._read_text(path, f"config/{path.name}")
                for path in self.config_paths
            }
            if self._combined_etag(texts) != etag:
                raise SettingsError(
                    "The configuration changed on disk; reload before saving.",
                    status=409,
                )
            index: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
            parsed: dict[Path, list[dict[str, Any]]] = {}
            section_owners: dict[str, Path] = {}
            for path, text in texts.items():
                parsed[path] = self._parse_config(text)
                for item in parsed[path]:
                    section_owners.setdefault(item["name"], path)
                    for entry in item["keys"]:
                        index[(item["name"], entry["key"])] = (path, entry)
            normalized: list[tuple[str, str, str, dict[str, Any]]] = []
            owners: dict[tuple[str, str], Path] = {}
            for update in updates:
                section = update["section"]
                key = update["key"]
                if section == "general" and key in MARKET_KEYS:
                    raise SettingsError(
                        f"[{section}] {key} is edited through the markets table.",
                        section,
                        key,
                        status=422,
                        field=key,
                    )
                found = index.get((section, key))
                if found is None:
                    raise SettingsError(f"Unknown config key: [{section}] {key}", section, key)
                path, entry = found
                value = self._normalize_value(section, entry, update["value"])
                normalized.append((section, key, value, entry))
                owners[(section, key)] = path
            working = dict(texts)
            for path in self.config_paths:
                changes = [
                    item for item in normalized
                    if owners[(item[0], item[1])] == path
                ]
                if changes:
                    working[path] = self._replace_values(working[path], changes)
            markets_result: list[dict[str, str]] | None = None
            if markets is not None:
                supported = self._supported_exchanges(
                    [item for path in self.config_paths for item in self._parse_config(working[path])]
                )
                try:
                    specs = MarketTable.validate_rows(markets, supported, VALID_PROVIDERS)
                except MarketTableError as exc:
                    raise SettingsError(
                        str(exc), status=422, row=exc.row, field=exc.field
                    ) from exc
                serialized = MarketTable.serialize(specs)
                general_owner = section_owners.get("general")
                if general_owner is None:
                    raise SettingsError("The [general] section is missing.", "general", status=422)
                existing_changes: dict[Path, list[tuple[str, str, str, dict[str, Any]]]] = {}
                insertions: dict[str, str] = {}
                for key, raw_value in serialized.items():
                    found = index.get(("general", key))
                    if found is None:
                        insertions[key] = raw_value
                        normalized.append(("general", key, raw_value, {"key": key, "type": "list"}))
                        owners[("general", key)] = general_owner
                    else:
                        path, entry = found
                        value = self._normalize_value("general", entry, raw_value)
                        normalized.append(("general", key, value, entry))
                        owners[("general", key)] = path
                        existing_changes.setdefault(path, []).append(("general", key, value, entry))
                for path, changes in existing_changes.items():
                    working[path] = self._replace_values(working[path], changes)
                if insertions:
                    working[general_owner] = self._insert_section_keys(
                        working[general_owner], "general", list(insertions.items()), MARKET_KEYS
                    )
                paper_rows = [
                    (index, spec) for index, spec in enumerate(specs, start=1) if spec.is_paper_only
                ]
                if paper_rows and self._executor_enabled(working):
                    row, spec = paper_rows[0]
                    raise SettingsError(
                        f"{spec.label()}: strategy_profiles {', '.join(sorted(STRATEGY_PROFILES[1:]))} "
                        "are paper mode only; set [executor_api] enabled = false or use strategy_profile = default",
                        status=422,
                        row=row,
                        field="strategy_profile",
                    )
                markets_result = [self._market_row(spec) for spec in specs]
            candidates = {
                path: working[path]
                for path in self.config_paths
                if working[path] != texts[path]
            }
            self._validate(texts, candidates, normalized, 422 if markets is not None else 400, guard)
            self._commit(candidates)
            if self.logger:
                self.logger.info(
                    "Settings desk: configuration updated (%d keys)", len(normalized)
                )
            result: dict[str, Any] = {
                "etag": self._combined_etag({**texts, **candidates}),
                "updated": [
                    {"section": section, "key": key, "value": value}
                    for section, key, value, _entry in normalized
                    if markets_result is None or not (
                        section == "general" and key in MARKET_KEYS
                    )
                ],
                "restart_required": True,
            }
            if markets_result is not None:
                result["markets"] = markets_result
            return result

    @classmethod
    def _read_markets(cls, sections: list[dict[str, Any]]) -> tuple[MarketSpec, ...]:
        general = next((section for section in sections if section["name"] == "general"), None)
        raw = {entry["key"]: entry["value"] for entry in general["keys"]} if general else {}
        try:
            return MarketTable.parse(
                {key: raw.get(key) for key in MARKET_KEYS},
                cls._supported_exchanges(sections),
                VALID_PROVIDERS,
            )
        except MarketTableError as exc:
            raise SettingsError(str(exc), status=400, row=exc.row, field=exc.field) from exc

    @staticmethod
    def _market_row(spec: MarketSpec) -> dict[str, str]:
        return {
            "pair": spec.pair,
            "timeframe": spec.timeframe,
            "exchange": spec.exchange,
            "provider": spec.provider,
            "strategy_profile": spec.strategy_profile,
        }

    def _executor_enabled(self, texts: dict[Path, str]) -> bool:
        for path in self.config_paths:
            for section in self._parse_config(texts[path]):
                if section["name"] != "executor_api":
                    continue
                for entry in section["keys"]:
                    if entry["key"] == "enabled":
                        return str(entry["value"]).strip().lower() in TRUE_VALUES
        return False

    @staticmethod
    def _supported_exchanges(sections: list[dict[str, Any]]) -> list[str]:
        for section in sections:
            if section["name"] != "exchanges":
                continue
            for entry in section["keys"]:
                if entry["key"] == "supported":
                    return [
                        item.strip().lower()
                        for item in str(entry["value"]).split(",")
                        if item.strip()
                    ]
        return ["binance", "kucoin"]

    def _market_options(self, sections: list[dict[str, Any]]) -> dict[str, Any]:
        ai = next((section for section in sections if section["name"] == "ai_providers"), None)
        values = {entry["key"]: entry["value"] for entry in ai["keys"]} if ai else {}
        file_values = (
            self._dotenv(self._read_text(self.keys_path, "keys.env"))
            if self.keys_path.exists()
            else {}
        )
        default_name = str(values.get("provider", "googleai")).strip().lower()
        custom_base_url = str(values.get("custom_base_url", "") or "").strip()
        entries: list[dict[str, Any]] = []
        for spec in PROVIDERS:
            model = str(values.get(spec.model_key, "") or "").strip()
            if spec.name == "custom":
                ready = bool(custom_base_url)
            else:
                env_key = spec.api_key_env or ""
                ready = bool(os.environ[env_key]) if env_key in os.environ else bool(file_values.get(env_key))
            entries.append({
                "name": spec.name,
                "label": spec.label,
                "model": model,
                "ready": ready,
            })
        default_entry = next((item for item in entries if item["name"] == default_name), None)
        default_label = (
            f"Default ({default_entry['label']})" if default_entry else f"Default ({default_name})"
        )
        supported = [
            item for item in self._supported_exchanges(sections) if item != AUTO_EXCHANGE
        ]
        return {
            "timeframes": list(TimeframeValidator.SUPPORTED_TIMEFRAMES),
            "exchanges": [AUTO_EXCHANGE, *supported],
            "strategy_profiles": list(STRATEGY_PROFILES),
            "providers": [
                {
                    "name": DEFAULT_PROVIDER,
                    "label": default_label,
                    "model": default_entry["model"] if default_entry else "",
                    "ready": default_entry["ready"] if default_entry else False,
                },
                *entries,
            ],
        }

    @staticmethod
    def _insert_section_keys(
        text: str,
        section: str,
        entries: list[tuple[str, str]],
        after_keys: tuple[str, ...],
    ) -> str:
        newline = "\r\n" if "\r\n" in text else "\n"
        lines = text.splitlines(keepends=True)
        start: int | None = None
        end = len(lines)
        for index, line in enumerate(lines):
            match = SECTION.match(line.rstrip("\r\n"))
            if not match:
                continue
            name = match.group(1).strip()
            if start is None and name == section:
                start = index
            elif start is not None:
                end = index
                break
        if start is None:
            raise SettingsError(f"[{section}] section not found.", section, status=409)
        anchor = start
        indent = ""
        anchor_found = False
        for wanted in (after_keys, ()):
            for index in range(start + 1, end):
                body = lines[index].rstrip("\r\n")
                assignment = ASSIGNMENT.match(body)
                if not assignment:
                    continue
                left = assignment.group(1)
                key = left.split("=", 1)[0].strip()
                if wanted and key not in wanted:
                    continue
                anchor = index
                indent = left[: len(left) - len(left.lstrip())]
                anchor_found = True
            if anchor_found:
                break
        anchor_line = lines[anchor]
        if not anchor_line.endswith(("\n", "\r")):
            lines[anchor] = anchor_line + newline
        inserted = [f"{indent}{key} = {value}{newline}" for key, value in entries]
        lines[anchor + 1 : anchor + 1] = inserted
        return "".join(lines)

    def read_keys(self) -> dict[str, Any]:
        exists = self.keys_path.exists()
        text = self._read_text(self.keys_path, "keys.env") if exists else ""
        file_values = self._dotenv(text)
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in self._template_entries():
            rows.append(
                self._key_row(entry["key"], entry["help"], entry["inline_help"], file_values)
            )
            seen.add(entry["key"])
        for entry in self._env_entries(text):
            if entry["key"] in seen:
                continue
            rows.append(
                self._key_row(entry["key"], entry["help"], entry["inline_help"], file_values)
            )
            seen.add(entry["key"])
        return {
            "exists": exists,
            "etag": self._etag(text) if exists else None,
            "template_exists": self.keys_example_path.exists(),
            "keys": rows,
        }

    def update_key(self, etag: str | None, key: str, value: str) -> dict[str, Any]:
        with self._write_lock:
            if not self.keys_path.exists():
                raise SettingsError(
                    "keys.env does not exist; create it from the template first.",
                    key=key,
                    status=409,
                )
            text = self._read_text(self.keys_path, "keys.env")
            if etag is None or self._etag(text) != etag:
                raise SettingsError(
                    "keys.env changed on disk; reload before saving.",
                    key=key,
                    status=409,
                )
            allowed = {entry["key"] for entry in self._template_entries()}
            allowed.update(entry["key"] for entry in self._env_entries(text))
            if key not in allowed:
                raise SettingsError(
                    f"Unknown key {key}; add it to keys.env.example first.",
                    key=key,
                )
            normalized = self._normalize_secret(key, value)
            new_text = self._replace_env_value(text, key, normalized)
            self._write_atomic(self.keys_path, new_text, "keys.env")
            row = self._key_row(key, "", "", self._dotenv(new_text))
            if self.logger:
                self.logger.info("Settings desk: %s updated", key)
            return {
                "etag": self._etag(new_text),
                "key": key,
                "set": row["set"],
                "source": row["source"],
            }

    def create_keys_file(self) -> dict[str, bool]:
        if self.keys_path.exists():
            return {"created": False}
        if not self.keys_example_path.exists():
            raise SettingsError("keys.env.example is missing.", status=409)
        try:
            data = self.keys_example_path.read_bytes()
        except OSError as exc:
            raise SettingsError(f"Could not read keys.env.example: {exc}", status=500) from exc
        try:
            with self.keys_path.open("xb") as handle:
                handle.write(data)
        except FileExistsError:
            return {"created": False}
        except OSError as exc:
            raise SettingsError(f"Could not create keys.env: {exc}", status=500) from exc
        try:
            os.chmod(self.keys_path, 0o600)
        except OSError:
            pass
        if self.logger:
            self.logger.info("Settings desk: keys.env created from the template")
        return {"created": True}

    def _parse_config(self, text: str) -> list[dict[str, Any]]:
        sections: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        help_lines: list[str] = []
        seen: set[tuple[str, str]] = set()
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                help_lines = []
                continue
            if stripped.startswith(("#", ";")):
                help_lines.append(stripped[1:].strip())
                continue
            section_match = SECTION.match(line)
            if section_match:
                name = section_match.group(1).strip()
                current = {
                    "name": name,
                    "title": self.SECTION_TITLES.get(
                        name, name.replace("_", " ").title()
                    ),
                    "keys": [],
                }
                sections.append(current)
                help_lines = []
                continue
            assignment = ASSIGNMENT.match(line)
            if assignment and current is not None:
                left = assignment.group(1)
                key = left.split("=", 1)[0].strip()
                value, inline_help = self._split_inline(assignment.group(2))
                marker = (current["name"], key)
                if marker in seen:
                    raise SettingsError(
                        f"Duplicate option [{current['name']}] {key}",
                        current["name"],
                        key,
                    )
                seen.add(marker)
                current["keys"].append(
                    self._entry(current["name"], key, value, inline_help, help_lines)
                )
                help_lines = []
                continue
            help_lines = []
        return sections

    def _entry(
        self,
        section: str,
        key: str,
        value: str,
        inline_help: str,
        help_lines: list[str],
    ) -> dict[str, Any]:
        options = self.ENUMS.get(section, {}).get(key)
        if options is not None:
            kind = "enum"
        elif (section, key) in self.STRINGS:
            kind = "string"
        elif (section, key) in self.NON_NEGATIVE_INTEGERS:
            kind = "int"
        elif (section, key) in self.NUMBERS:
            kind = "float"
        else:
            kind = self._value_type(value)
        return {
            "key": key,
            "value": value,
            "type": kind,
            "options": list(options) if options is not None else None,
            "required": key in self.REQUIRED.get(section, ()),
            "default_when_empty": (section, key) in self.DEFAULT_WHEN_EMPTY,
            "help": "\n".join(help_lines).strip(),
            "inline_help": inline_help,
        }

    @staticmethod
    def _value_type(value: str) -> str:
        if re.fullmatch(r"[+-]?\d+", value):
            return "int"
        lowered = value.lower()
        if lowered in TRUE_VALUES or lowered in FALSE_VALUES:
            return "bool"
        try:
            number = float(value)
        except ValueError:
            number = None
        if number is not None and math.isfinite(number):
            return "float"
        if "," in value:
            return "list"
        return "string"

    @staticmethod
    def _split_inline(raw: str) -> tuple[str, str]:
        for index, character in enumerate(raw):
            if character in "#;" and (index == 0 or raw[index - 1].isspace()):
                return raw[:index].strip(), raw[index:].strip()
        return raw.strip(), ""

    @staticmethod
    def _split_raw(raw: str) -> tuple[str, str]:
        for index, character in enumerate(raw):
            if character in "#;" and (index == 0 or raw[index - 1].isspace()):
                return raw[:index], raw[index:]
        return raw, ""

    def _normalize_value(self, section: str, entry: dict[str, Any], raw: str) -> str:
        key = entry["key"]
        value = str(raw).strip()
        if "\n" in value or "\r" in value:
            raise SettingsError("A value cannot contain a newline.", section, key)
        if any(ord(character) < 32 for character in value):
            raise SettingsError("A value cannot contain control characters.", section, key)
        if len(value) > 4000:
            raise SettingsError("A value cannot exceed 4000 characters.", section, key)
        if not value and entry.get("default_when_empty"):
            return ""
        kind = entry["type"]
        if (section, key) in self.NON_NEGATIVE_INTEGERS:
            if not re.fullmatch(r"\d+", value):
                raise SettingsError("Expected a non-negative integer.", section, key)
            return str(int(value))
        if kind == "bool":
            lowered = value.lower()
            if lowered in TRUE_VALUES:
                return "true"
            if lowered in FALSE_VALUES:
                return "false"
            raise SettingsError("Expected true or false.", section, key)
        if kind == "int":
            try:
                return str(int(value))
            except ValueError as exc:
                raise SettingsError("Expected an integer.", section, key) from exc
        if kind == "float":
            try:
                number = float(value)
            except ValueError as exc:
                raise SettingsError("Expected a number.", section, key) from exc
            if not math.isfinite(number):
                raise SettingsError("Expected a finite number.", section, key)
            return str(number)
        if kind == "enum":
            lowered = value.lower()
            options = entry.get("options") or ()
            if lowered not in options:
                raise SettingsError(
                    f"Expected one of: {', '.join(options)}.",
                    section,
                    key,
                )
            return lowered
        if entry.get("required") and not value:
            raise SettingsError("This setting is required.", section, key)
        return value

    def _validate(
        self,
        texts: dict[Path, str],
        candidates: dict[Path, str],
        normalized: list[tuple[str, str, str, dict[str, Any]]],
        error_status: int = 400,
        guard: Callable[[Config], str | None] | None = None,
    ) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="llm_trader_config_"))
        try:
            staged: dict[Path, Path] = {}
            for path in self.config_paths:
                text = candidates.get(path, texts[path])
                temp_path = temp_dir / path.name
                with temp_path.open("w", encoding="utf-8", newline="") as handle:
                    handle.write(text)
                staged[path] = temp_path
            parsers: dict[Path, configparser.ConfigParser] = {}
            for section, key, value, _entry in normalized:
                owner_path = None
                for path in self.config_paths:
                    if path not in parsers:
                        parser = configparser.ConfigParser(
                            interpolation=None,
                            inline_comment_prefixes=("#", ";"),
                        )
                        parser.optionxform = lambda optionstr: optionstr
                        parser.read(staged[path], encoding="utf-8")
                        parsers[path] = parser
                    if parsers[path].has_option(section, key):
                        owner_path = path
                        break
                if owner_path is None:
                    raise SettingsError(
                        f"Unknown config key: [{section}] {key}", section, key
                    )
                if parsers[owner_path].get(section, key).strip() != value:
                    raise SettingsError(
                        "The value contains characters configparser reads as a comment.",
                        section,
                        key,
                    )
            candidate = Config(config_paths=[staged[path] for path in self.config_paths])
            reason = guard(candidate) if guard is not None else None
            if reason is not None:
                raise SettingsError(reason, status=409)
        except SettingsError:
            raise
        except Exception as exc:
            message = str(exc)
            for path in self.config_paths:
                message = message.replace(str(temp_dir / path.name), f"config/{path.name}")
            raise SettingsError(
                message or "The configuration is invalid.", status=error_status
            ) from exc
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def _commit(self, candidates: dict[Path, str]) -> None:
        saved: list[Path] = []
        for path in self.config_paths:
            if path not in candidates:
                continue
            try:
                self._write_atomic(path, candidates[path], f"config/{path.name}")
            except SettingsError as exc:
                done = ", ".join(f"config/{item.name}" for item in saved)
                prefix = f"Saved {done}; " if done else ""
                raise SettingsError(
                    f"{prefix}config/{path.name} failed: {exc}. Reload the page.",
                    status=500,
                ) from exc
            saved.append(path)

    def _replace_values(
        self,
        text: str,
        normalized: list[tuple[str, str, str, dict[str, Any]]],
    ) -> str:
        changes = {(section, key): value for section, key, value, _entry in normalized}
        applied: set[tuple[str, str]] = set()
        output: list[str] = []
        current: str | None = None
        for line in text.splitlines(keepends=True):
            section_match = SECTION.match(line.rstrip("\r\n"))
            if section_match:
                current = section_match.group(1).strip()
                output.append(line)
                continue
            body = line
            ending = ""
            if body.endswith("\r\n"):
                body, ending = body[:-2], "\r\n"
            elif body.endswith("\n"):
                body, ending = body[:-1], "\n"
            assignment = ASSIGNMENT.match(body)
            if assignment and current is not None:
                left = assignment.group(1)
                key = left.split("=", 1)[0].strip()
                change = changes.get((current, key))
                if change is not None:
                    raw_value, suffix = self._split_raw(assignment.group(2))
                    trailing = raw_value[len(raw_value.rstrip()) :]
                    output.append(left + change + trailing + suffix + ending)
                    applied.add((current, key))
                    continue
            output.append(line)
        missing = set(changes) - applied
        if missing:
            section, key = min(missing)
            raise SettingsError(f"Unknown config key: [{section}] {key}", section, key)
        return "".join(output)

    @staticmethod
    def _read_text(path: Path, label: str) -> str:
        if not path.exists():
            raise SettingsError(f"{label} not found.", status=409)
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                return handle.read()
        except UnicodeDecodeError as exc:
            raise SettingsError(f"{label} is not valid UTF-8.", status=409) from exc
        except OSError as exc:
            raise SettingsError(f"Could not read {label}: {exc}", status=500) from exc

    @staticmethod
    def _etag(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def _combined_etag(cls, texts: dict[Path, str]) -> str:
        digest = hashlib.sha256()
        for path, text in texts.items():
            digest.update(str(path).encode("utf-8"))
            digest.update(b"\0")
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()

    @staticmethod
    def _dotenv(text: str) -> dict[str, str]:
        if not text:
            return {}
        try:
            values = dotenv_values(stream=io.StringIO(text))
        except Exception:  # noqa: BLE001
            return {}
        return {key: value for key, value in values.items() if value is not None}

    def _template_entries(self) -> list[dict[str, str]]:
        if not self.keys_example_path.exists():
            return []
        return self._env_entries(self._read_text(self.keys_example_path, "keys.env.example"))

    def _env_entries(self, text: str) -> list[dict[str, str]]:
        entries: list[dict[str, str]] = []
        help_lines: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                help_lines = []
                continue
            if stripped.startswith(("#", ";")):
                help_lines.append(stripped[1:].strip())
                continue
            match = ENV_LINE.match(line)
            if match:
                value, inline_help = self._split_inline(match.group(2))
                entries.append(
                    {
                        "key": match.group(1),
                        "value": value,
                        "help": "\n".join(help_lines).strip(),
                        "inline_help": inline_help,
                    }
                )
                help_lines = []
                continue
            help_lines = []
        return entries

    @staticmethod
    def _key_row(
        key: str,
        help_text: str,
        inline_help: str,
        file_values: dict[str, str],
    ) -> dict[str, Any]:
        environment = key in os.environ
        env_value = os.environ.get(key, "")
        file_value = file_values.get(key, "")
        file_set = bool(file_value)
        env_set = bool(env_value)
        if environment and file_set:
            source = "both"
        elif environment:
            source = "environment"
        elif file_set:
            source = "file"
        else:
            source = None
        return {
            "key": key,
            "help": help_text,
            "inline_help": inline_help,
            "set": file_set or env_set,
            "source": source,
            "empty_override": environment and not env_value,
        }

    @staticmethod
    def _normalize_secret(key: str, raw: str) -> str:
        value = str(raw).strip()
        if "\n" in value or "\r" in value:
            raise SettingsError("A key cannot contain a newline.", key=key)
        if any(ord(character) < 32 for character in value):
            raise SettingsError("A key cannot contain control characters.", key=key)
        if len(value) > 4096:
            raise SettingsError("A key cannot exceed 4096 characters.", key=key)
        return value

    @staticmethod
    def _replace_env_value(text: str, key: str, value: str) -> str:
        pattern = re.compile(
            rf"^(\s*(?:export\s+)?{re.escape(key)}\s*=\s*)(.*)$",
            re.MULTILINE,
        )
        if len(pattern.findall(text)) > 1:
            raise SettingsError(
                f"{key} appears more than once in keys.env; fix it by hand.",
                key=key,
            )
        output: list[str] = []
        applied = False
        for line in text.splitlines(keepends=True):
            body = line
            ending = ""
            if body.endswith("\r\n"):
                body, ending = body[:-2], "\r\n"
            elif body.endswith("\n"):
                body, ending = body[:-1], "\n"
            match = pattern.match(body)
            if match and not applied:
                raw_value, suffix = SettingsEditor._split_raw(match.group(2))
                trailing = raw_value[len(raw_value.rstrip()) :]
                output.append(match.group(1) + value + trailing + suffix + ending)
                applied = True
                continue
            output.append(line)
        if applied:
            return "".join(output)
        newline = "\r\n" if "\r\n" in text else "\n"
        prefix = "" if not text or text.endswith(("\n", "\r")) else newline
        return f"{text}{prefix}{key}={value}{newline}"

    def _write_atomic(self, target: Path, text: str, label: str) -> None:
        descriptor, temp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.name}_",
            suffix=".tmp",
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
            mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else 0o600
            try:
                os.chmod(temp_path, mode)
            except OSError:
                pass
            os.replace(temp_path, target)
        except OSError as exc:
            temp_path.unlink(missing_ok=True)
            raise SettingsError(f"Could not write {label}: {exc}", status=500) from exc

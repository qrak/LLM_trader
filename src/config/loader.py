

import configparser
import copy
import ipaddress
import json
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import dotenv_values

from src.config.markets import (
    MARKET_KEYS,
    PAPER_ONLY_STRATEGY_PROFILES,
    MarketSpec,
    MarketTable,
)
from src.config.provider_catalog import PROVIDER_KEYS
from src.utils.prompt_budget import PromptBudgetPolicy
from src.utils.time_utils import resolve_timezone
from src.utils.timeframe_validator import TimeframeValidator

ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
CONFIG_DIR = ROOT_DIR / "config"
KEYS_ENV_PATH = ROOT_DIR / "keys.env"
CONFIG_FILES: tuple[str, ...] = ("trading.ini", "models.ini", "research.ini", "app.ini")

VALID_PROVIDERS = set(PROVIDER_KEYS)
VALID_CUSTOM_PROTOCOLS = {"openai", "anthropic"}
VALID_EXIT_TYPES = {"soft", "hard"}
VALID_MODEL_VERBOSITIES = {"low", "medium", "high", "full"}
JEV_PROVIDERS: dict[str, tuple[str, str, float, str]] = {
    "commandcode": (
        "https://api.commandcode.ai/provider/v1/systemone",
        "typesafe/jev-1.14.0",
        0.04,
        "COMMANDCODE_API_KEY",
    ),
    "opencode": (
        "https://opencode.ai/inference/go/systemone/v1/systemone",
        "jev-1.14",
        0.042,
        "OPENCODE_API_KEY",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1/decisions",
        "typesafe/jev-1.14",
        0.042,
        "OPENROUTER_API_KEY",
    ),
}
MIN_REFERENCE_EXIT_CHECK_SECONDS = 2.0
MAX_REFERENCE_EXIT_CHECK_SECONDS = 120.0
MIN_HARD_EXIT_INTERVAL_SECONDS = 5
MAX_EXIT_CONFIRM_SECONDS = 3600.0
DEFAULT_NEWS_SOURCE_WEIGHTS = "coindesk:1.0,cointelegraph:1.0,decrypt:0.9,cryptoslate:0.8"
_HEADER_NAME_PATTERN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
MAX_CUSTOM_HEADER_VALUE_LENGTH = 4096
_QUOTE_PATTERN = re.compile(r"^[A-Z0-9]{1,20}$")

class Config:
    _markets: tuple[MarketSpec, ...] = ()
    _market: MarketSpec | None = None
    _market_data_dir: str | None = None
    REQUIRED_CONFIG_KEYS: dict[str, tuple[str, ...]] = {  # noqa: RUF012
        "general": ("crypto_pairs", "timeframes", "candle_limit", "ai_chart_candle_limit", "market_type"),
        "ai_providers": ("provider",),
        "model_config": ("max_tokens",),
    }

    def __init__(self, config_paths: str | Path | Sequence[str | Path] | None = None):
        self._env_vars = {}
        self._config_data = {}
        self._config_paths = self.resolve_config_paths(config_paths)
        self._load_environment()
        self._load_ini_config()
        self._validate_required_keys()
        self._markets = self._parse_markets()
        self._validate_provider()
        self._validate_timezone()
        self._validate_exit_monitoring()
        self._build_model_configs()
        self._validate_model_verbosity()
        self._validate_prompt_budget()
        self._validate_jev()
        self._validate_runtime_limits()

    @staticmethod
    def resolve_config_paths(config_paths: str | Path | Sequence[str | Path] | None = None) -> list[Path]:
        if config_paths is None:
            return [CONFIG_DIR / name for name in CONFIG_FILES]
        if isinstance(config_paths, (str, Path)):
            return [Path(config_paths)]
        return [Path(path) for path in config_paths]

    def _load_environment(self):

        env_vars = dotenv_values(KEYS_ENV_PATH) if KEYS_ENV_PATH.exists() else {}
        env_vars.update(os.environ)
        for key, value in env_vars.items():
            if value is None:
                continue
            if key == "ADMIN_USER_IDS":
                try:
                    self._env_vars[key] = [int(uid.strip()) for uid in value.split(",") if uid.strip()]
                except ValueError as exc:
                    raise ValueError("Invalid ADMIN_USER_IDS format. Expected comma-separated integers.") from exc
            elif key == "MAIN_CHANNEL_ID" and value.isdigit():
                self._env_vars[key] = int(value)
            else:
                self._env_vars[key] = value

    def _load_ini_config(self):
        owners: dict[str, Path] = {}
        for path in self._config_paths:
            if not path.exists():
                raise FileNotFoundError(
                    f"Configuration file not found: {path}. "
                    f"Copy {path.name}.example from {path.parent} and restart."
                )
            try:
                config = configparser.ConfigParser(
                    interpolation=None,
                    inline_comment_prefixes=("#", ";"),
                )
                config.optionxform = lambda optionstr: optionstr
                config.read(path, encoding="utf-8")

                for section_name in config.sections():
                    if section_name in owners:
                        raise ValueError(
                            f"Duplicate section [{section_name}] in {owners[section_name].name} and {path.name}"
                        )
                    owners[section_name] = path
                    section_data = {}
                    for key, value in config.items(section_name):
                        if section_name != "model_context_windows":
                            key = key.lower()
                        if key in section_data:
                            raise ValueError(f"Duplicate option {key} in [{section_name}]")
                        converted_value = self._convert_value(value)
                        if section_name == "general" and key in MARKET_KEYS:
                            converted_value = value.strip()
                        elif section_name == "dashboard" and key == "cors_origins":
                            converted_value = (
                                ["*"] if value.strip() == "*"
                                else [origin.strip() for origin in value.split(",") if origin.strip()]
                            )
                        elif section_name == "dashboard" and key == "trusted_networks":
                            converted_value = self._parse_trusted_networks(value)
                        elif section_name == "ai_providers" and key == "custom_headers":
                            converted_value = self._parse_custom_headers(value)
                        elif section_name == "rag" and key == "news_sources":
                            converted_value = [source.strip() for source in value.split(",") if source.strip()]
                        elif section_name == "rag" and key == "news_source_weights":
                            converted_value = self._parse_source_weights(value)
                        elif section_name == "risk_management" and key in (
                            "sl_breakeven_progress", "max_daily_loss_pct", "max_portfolio_exposure_pct"
                        ):
                            converted_value = self._parse_fraction(value, key)
                        elif section_name == "risk_management" and key in (
                            "max_open_positions", "max_same_direction_positions", "loss_streak_limit"
                        ):
                            converted_value = self._parse_non_negative_int(value, key)
                        elif section_name == "risk_management" and key == "loss_streak_cooldown_hours":
                            if value.strip() in ("0", "1"):
                                converted_value = float(value.strip())
                        elif section_name == "demo_trading" and key == "slippage_percent":
                            converted_value = self._parse_fraction(value, key, "demo_trading")
                        elif section_name == "model_config" and key in ("commandcode_reasoning_effort", "meta_reasoning_effort"):
                            converted_value = value.strip()
                        section_data[key] = converted_value
                    self._config_data[section_name] = section_data
            except Exception as e:
                raise RuntimeError(f"Error loading configuration file {path}: {e}") from e

    def _validate_required_keys(self) -> None:

        missing = [
            f"[{section}] {key}"
            for section, keys in self.REQUIRED_CONFIG_KEYS.items()
            for key in keys
            if key not in self._config_data.get(section, {})
        ]
        if missing:
            files = ", ".join(str(path) for path in self._config_paths)
            raise RuntimeError(
                f"Missing required configuration keys in {files}: {', '.join(missing)}"
            )

    def _prompt_budget_int(self, key: str, default: int) -> int:
        value = self.get_config("prompt_budget", key, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"[prompt_budget] {key} must be a positive integer")
        return value

    @property
    def BRAIN_MAX_TOKENS(self) -> int:
        return self._prompt_budget_int("brain_max_tokens", 50000)

    @property
    def PROMPT_MAX_TOKENS(self) -> int:
        return self._prompt_budget_int("request_max_tokens", 100000)

    @property
    def PROMPT_SAFETY_MARGIN_PERCENT(self) -> int:
        value = self._prompt_budget_int("safety_margin_percent", 10)
        if value > 50:
            raise ValueError("[prompt_budget] safety_margin_percent must not exceed 50")
        return value

    @property
    def MODEL_CONTEXT_WINDOWS(self) -> dict[str, int]:
        windows = dict(PromptBudgetPolicy.DEFAULT_CONTEXT_WINDOWS)
        for key, value in self._config_data.get("model_context_windows", {}).items():
            provider, _, model = key.partition("/")
            if provider not in VALID_PROVIDERS or not model or model != model.strip():
                raise ValueError(f"Invalid model context key: {key}")
            if type(value) is not int or value <= 0:
                raise ValueError(f"Context window for {key} must be a positive integer")
            windows[key] = value
        return windows

    def _validate_prompt_budget(self) -> None:
        _ = (self.BRAIN_MAX_TOKENS, self.PROMPT_MAX_TOKENS, self.PROMPT_SAFETY_MARGIN_PERCENT,
             self.MODEL_CONTEXT_WINDOWS)

    def _validate_jev(self) -> None:
        _ = (
            self.JEV_ENABLED,
            self.JEV_PROVIDER,
            self.JEV_URL,
            self.JEV_MODEL,
            self.JEV_TIMEOUT_SECONDS,
            self.JEV_INPUT_COST_PER_MILLION,
        )

    def _validate_runtime_limits(self) -> None:
        _ = (
            self.RECONCILE_INTERVAL_SECONDS,
            self.STREAM_PRICE_MAX_AGE_SECONDS,
            self.REFERENCE_PRICE_MAX_AGE_SECONDS,
            self.RAG_NEWS_RETENTION_HOURS,
            self.RAG_NEWS_FETCH_MAX_AGE_HOURS,
            self.RAG_MARKET_OVERVIEW_QUOTE,
            self.RAG_COINGECKO_API_BASE_URL,
            self.RAG_DEFILLAMA_BASE_URL,
            self.RAG_DEFILLAMA_STABLECOINS_URL,
            self.RAG_DEFILLAMA_FETCH_TIMEOUT_SECONDS,
            self.RAG_DEFILLAMA_MAX_STALE_HOURS,
            self.RAG_ALTERNATIVE_ME_BASE_URL,
            self.RAG_ALTERNATIVE_ME_UPDATE_INTERVAL_HOURS,
            self.DASHBOARD_STORY_URL,
            self.DASHBOARD_CONSOLE_RETENTION_DAYS,
            self.DASHBOARD_CONSOLE_LINES_PER_DAY,
        )

    def _parse_markets(self) -> tuple[MarketSpec, ...]:

        general = self._config_data.get("general", {})
        markets = MarketTable.parse(
            {key: general.get(key) for key in MARKET_KEYS},
            self.SUPPORTED_EXCHANGES,
            VALID_PROVIDERS,
        )
        paper_only = [spec for spec in markets if spec.is_paper_only]
        if paper_only and self.EXECUTOR_API_ENABLED:
            names = ", ".join(spec.label() for spec in paper_only)
            raise RuntimeError(
                f"{names}: strategy_profiles {', '.join(sorted(PAPER_ONLY_STRATEGY_PROFILES))} are paper mode only; "
                "set [executor_api] enabled = false or use strategy_profile = default"
            )
        if len(markets) > 1 and self.EXECUTOR_API_ENABLED:
            raise RuntimeError(
                f"{len(markets)} markets are configured while [executor_api] enabled = true; "
                "several markets run in paper mode only — disable the executor or keep one market"
            )
        if len(markets) > 1 and self.get_config("executor_api", "intent_journal_path", None) is not None:
            raise RuntimeError(
                f"{len(markets)} markets are configured with an explicit [executor_api] intent_journal_path; "
                "every market would share one intent journal. Remove the override so each market uses its own "
                "data/markets/<market_id>/trading/bot_position_intents.jsonl, and review the existing file by hand"
            )
        return markets

    @property
    def MARKETS(self) -> tuple[MarketSpec, ...]:
        return self._markets

    @property
    def USED_PROVIDERS(self) -> tuple[str, ...]:
        default = self.DEFAULT_PROVIDER
        return tuple(sorted({spec.resolved_provider(default) for spec in self._markets}))

    @property
    def MARKET(self) -> MarketSpec:
        if self._market is not None:
            return self._market
        if len(self._markets) == 1:
            return self._markets[0]
        raise RuntimeError(
            f"{len(self._markets)} markets are configured and this Config is not bound to one; "
            "use Config.for_market(spec) in the composition root"
        )

    def for_market(self, spec: MarketSpec, data_dir: str | None = None) -> "Config":
        bound = copy.copy(self)
        bound._market = spec
        bound._market_data_dir = data_dir
        return bound

    def _validate_provider(self):

        self._validate_one_provider(self.DEFAULT_PROVIDER, used=False)
        for provider in self.USED_PROVIDERS:
            self._validate_one_provider(provider, used=True)
        if self.CUSTOM_PROTOCOL not in VALID_CUSTOM_PROTOCOLS:
            raise ValueError(
                f"Invalid custom_protocol '{self.CUSTOM_PROTOCOL}' in the configuration. "
                f"Supported values are: {', '.join(sorted(VALID_CUSTOM_PROTOCOLS))}."
            )

    def _validate_one_provider(self, provider: str, *, used: bool) -> None:

        if provider not in VALID_PROVIDERS:
            valid_options = ", ".join(f'"{p}"' for p in sorted(VALID_PROVIDERS))
            error_msg = (
                f"Invalid AI provider '{provider}' in the configuration.\n"
                f"Supported values are: {valid_options}.\n"
                f"Please update the [ai_providers] -> provider setting."
            )
            raise ValueError(error_msg)
        if used and provider == "custom" and not self.CUSTOM_BASE_URL:
            raise RuntimeError("`custom_base_url` is required in [ai_providers] when using the custom provider")

    def _validate_timezone(self) -> None:

        resolve_timezone(self.TIMEZONE or None)

    def _validate_exit_monitoring(self):

        for index, spec in enumerate(self._markets, start=1):
            timeframe = spec.timeframe
            timeframe_seconds = spec.timeframe_minutes * 60
            for label, type_key, interval_key in (
                ("stop loss", "stop_loss_type", "stop_loss_check_interval"),
                ("take profit", "take_profit_type", "take_profit_check_interval"),
            ):
                self._normalize_exit_type(self.get_config("risk_management", type_key, "soft"), type_key)
                interval = self.get_config("risk_management", interval_key, timeframe)
                interval_seconds = self._parse_exit_interval_seconds(interval, interval_key)
                if interval_seconds > timeframe_seconds:
                    error_msg = (
                        f"Invalid {label} check interval '{interval}' in the configuration. "
                        f"It must not be greater than timeframe '{timeframe}' of market row {index} ({spec.pair})."
                    )
                    raise ValueError(error_msg)

        _ = (self.STOP_LOSS_CONFIRM_SECONDS, self.TAKE_PROFIT_CONFIRM_SECONDS)

    @staticmethod
    def _normalize_exit_type(value: Any, key: str) -> str:

        normalized = str(value).strip().lower()
        if normalized not in VALID_EXIT_TYPES:
            valid_options = ", ".join(f'"{item}"' for item in sorted(VALID_EXIT_TYPES))
            raise ValueError(f"Invalid {key} '{value}' in the configuration. Supported values are: {valid_options}.")
        return normalized

    @staticmethod
    def _normalize_model_verbosity(value: Any, key: str) -> str:

        normalized = str(value).strip().lower()
        if normalized not in VALID_MODEL_VERBOSITIES:
            valid_options = ", ".join(f'"{item}"' for item in sorted(VALID_MODEL_VERBOSITIES))
            raise ValueError(f"Invalid {key} '{value}' in the configuration. Supported values are: {valid_options}.")
        return normalized

    def _validate_model_verbosity(self) -> None:

        self._normalize_model_verbosity(
            self.get_config("model_config", "model_verbosity", "full"),
            "model_verbosity",
        )

    @staticmethod
    def _parse_exit_interval_seconds(value: Any, key: str) -> int:

        try:
            seconds = TimeframeValidator.parse_period_to_seconds(str(value).strip().lower())
        except ValueError as exc:
            raise ValueError(f"Invalid {key} '{value}' in the configuration: {exc}") from exc
        if seconds < MIN_HARD_EXIT_INTERVAL_SECONDS:
            raise ValueError(
                f"Invalid {key} '{value}' in the configuration. The shortest allowed interval is "
                f"{MIN_HARD_EXIT_INTERVAL_SECONDS}s — a faster poll only burns the public "
                f"ticker rate limit."
            )
        return seconds

    def _parse_confirm_seconds(self, key: str) -> float:

        raw = self.get_config("risk_management", key, 0)
        if isinstance(raw, bool):
            raw = float(raw)
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{key} must be a number of seconds") from exc
        if not math.isfinite(value) or value < 0 or value > MAX_EXIT_CONFIRM_SECONDS:
            raise ValueError(
                f"{key} must be 0 (off) or between 0 and {MAX_EXIT_CONFIRM_SECONDS:g} seconds"
            )
        return value

    @staticmethod
    def _convert_value(value: str) -> Any:

        value = value.strip()
        lowered = value.lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0"):
            return False
        if value.isdigit():
            return int(value)
        try:
            return float(value)
        except ValueError:
            pass
        if "," in value:
            return [item.strip() for item in value.split(",")]
        return value

    @staticmethod
    def _parse_custom_headers(value: Any) -> dict[str, str]:
        raw = str(value).strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw, object_pairs_hook=list)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "[ai_providers] custom_headers must be a one-line JSON object such as "
                '{"CommandCode-Session-Id": "llm-trader-bot"}'
            ) from exc
        if not raw.startswith("{") or not isinstance(parsed, list):
            invalid = ValueError("[ai_providers] custom_headers must be a JSON object of header names to values")
            raise invalid
        headers: dict[str, str] = {}
        seen: set[str] = set()
        for name, header_value in parsed:
            if not isinstance(name, str) or not _HEADER_NAME_PATTERN.fullmatch(name):
                raise ValueError(f"[ai_providers] custom_headers has an invalid header name {name!r}")
            if name.lower() in seen:
                raise ValueError(f"[ai_providers] custom_headers repeats header {name!r} ignoring case")
            if not isinstance(header_value, str) or not header_value.strip():
                raise ValueError(f"[ai_providers] custom_headers[{name!r}] must be a non-empty string")
            cleaned = header_value.strip()
            if len(cleaned) > MAX_CUSTOM_HEADER_VALUE_LENGTH or any(
                ord(char) < 32 or ord(char) > 126 for char in cleaned
            ):
                raise ValueError(
                    f"[ai_providers] custom_headers[{name!r}] must be 1-{MAX_CUSTOM_HEADER_VALUE_LENGTH} "
                    "printable ASCII characters"
                )
            seen.add(name.lower())
            headers[name] = cleaned
        return headers

    @staticmethod
    def _parse_source_weights(value: str) -> dict[str, float]:

        weights: dict[str, float] = {}
        for entry in value.split(","):
            if not entry.strip():
                continue
            name, _, weight = entry.partition(":")
            if not name.strip() or not weight.strip():
                raise ValueError(f"[rag] news_source_weights entry {entry.strip()!r} must be name:weight")
            weights[name.strip().lower()] = float(weight)
        return weights

    @staticmethod
    def _parse_trusted_networks(value: str) -> list[str]:

        networks = [entry.strip() for entry in value.split(",") if entry.strip()]
        for network in networks:
            try:
                ipaddress.ip_network(network, strict=False)
            except ValueError as exc:
                raise ValueError(
                    f"[dashboard] trusted_networks entry {network!r} must be a CIDR such as 192.0.2.0/24"
                ) from exc
        return networks

    @staticmethod
    def _parse_fraction(value: Any, key: str, section: str = "risk_management") -> float:

        if isinstance(value, bool):
            raise ValueError(f"[{section}] {key} must be a fraction between 0 and 1")  # noqa: TRY004
        try:
            fraction = float(value.strip() if isinstance(value, str) else value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"[{section}] {key} must be a fraction between 0 and 1") from exc
        if not math.isfinite(fraction) or fraction < 0 or fraction > 1:
            raise ValueError(
                f"[{section}] {key} must be 0 (disabled) or between 0 and 1"
            )
        return fraction

    @staticmethod
    def _parse_non_negative_int(value: Any, key: str) -> int:

        if isinstance(value, bool):
            raise ValueError(f"[risk_management] {key} must be a non-negative integer")  # noqa: TRY004
        if isinstance(value, int):
            parsed = value
        elif isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
            parsed = int(value.strip())
        else:
            raise ValueError(f"[risk_management] {key} must be a non-negative integer")
        if parsed < 0:
            raise ValueError(f"[risk_management] {key} must be a non-negative integer")
        return parsed

    @staticmethod
    def _parse_positive_number(value: Any, key: str, section: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"[{section}] {key} must be a positive number")  # noqa: TRY004
        try:
            number = float(value.strip() if isinstance(value, str) else value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"[{section}] {key} must be a positive number") from exc
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"[{section}] {key} must be a positive number")
        return number

    @staticmethod
    def _parse_positive_int(value: Any, key: str, section: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"[{section}] {key} must be a positive integer")  # noqa: TRY004
        if isinstance(value, int):
            parsed = value
        elif isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
            parsed = int(value.strip())
        else:
            raise ValueError(f"[{section}] {key} must be a positive integer")
        if parsed <= 0:
            raise ValueError(f"[{section}] {key} must be a positive integer")
        return parsed

    @staticmethod
    def _parse_https_url(value: Any, key: str, section: str) -> str:
        raw = str(value).strip()
        parsed = urlparse(raw)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
            raise ValueError(f"[{section}] {key} must be an https URL without credentials")
        return raw

    def _sampling_config(self, prefix: str) -> dict[str, Any]:

        values: dict[str, Any] = {}
        for key in ("temperature", "top_p", "top_k"):
            raw = self.get_config("model_config", f"{prefix}_{key}")
            if raw is None or raw == "":
                continue
            number = float(raw)
            values[key] = int(number) if key == "top_k" else number
        return values

    def _build_model_configs(self):

        default_max_tokens = self.get_config("model_config", "max_tokens", None)
        if default_max_tokens is None:
            raise RuntimeError("`max_tokens` is required in [model_config] of the configuration")

        self._default_model_config = {
            "temperature": self.get_config("model_config", "temperature", None),
            "top_p": self.get_config("model_config", "top_p", None),
            "top_k": self.get_config("model_config", "top_k", None),
            "frequency_penalty": self.get_config("model_config", "frequency_penalty", self.get_config("model_config", "freq_penalty", None)),
            "presence_penalty": self.get_config("model_config", "presence_penalty", self.get_config("model_config", "pres_penalty", None)),
            "max_tokens": default_max_tokens,
            "openrouter_reasoning_effort": self.get_config("model_config", "openrouter_reasoning_effort", "max"),
        }

        google_max_tokens = self.get_config("model_config", "google_max_tokens", None)

        if google_max_tokens is None and "googleai" in self.USED_PROVIDERS:
            raise RuntimeError("`google_max_tokens` is required in [model_config] of the configuration when using Google models")

        self._google_model_config = {
            "max_tokens": google_max_tokens,
            "thinking_level": self.get_config("model_config", "google_thinking_level", "high"),
        }

        if "deepseek" in self.USED_PROVIDERS and not self.DEEPSEEK_API_KEY:
            raise RuntimeError("`DEEPSEEK_API_KEY` is required in the process environment or keys.env when using the DeepSeek provider")

        deepseek_max_tokens = self.get_config("model_config", "deepseek_max_tokens", default_max_tokens)
        self._deepseek_model_config = {
            "max_tokens": deepseek_max_tokens,
            "reasoning_effort": self.get_config("model_config", "deepseek_reasoning_effort", "high"),
            "response_format": {"type": "json_object"},
            **self._sampling_config("deepseek"),
        }

        if "opencode" in self.USED_PROVIDERS and not self.OPENCODE_API_KEY:
            raise RuntimeError("`OPENCODE_API_KEY` is required in the process environment or keys.env when using the OpenCode provider")

        self._opencode_model_config = {
            "max_tokens": self.get_config("model_config", "opencode_max_tokens", default_max_tokens),
            "reasoning_effort": self.get_config("model_config", "opencode_reasoning_effort", "") or None,
            **self._sampling_config("opencode"),
        }

        if "commandcode" in self.USED_PROVIDERS and not self.COMMANDCODE_API_KEY:
            raise RuntimeError("`COMMANDCODE_API_KEY` is required in the process environment or keys.env when using the Command Code provider")

        self._commandcode_model_config = {
            "max_tokens": self.get_config("model_config", "commandcode_max_tokens", default_max_tokens),
            "reasoning_effort": self.get_config("model_config", "commandcode_reasoning_effort", "") or None,
            **self._sampling_config("commandcode"),
        }

        if "meta" in self.USED_PROVIDERS and not self.META_AI_API_KEY:
            raise RuntimeError("`META_AI_API_KEY` is required in the process environment or keys.env when using the Meta provider")

        self._meta_model_config = {
            "max_tokens": self.get_config("model_config", "meta_max_tokens", default_max_tokens),
            "reasoning_effort": self.get_config("model_config", "meta_reasoning_effort", "") or None,
        }

        self._custom_model_config = {
            "max_tokens": self.get_config("model_config", "custom_max_tokens", default_max_tokens),
            "reasoning_effort": self.get_config("model_config", "custom_reasoning_effort", "") or None,
        }

    def get_env(self, key: str, default: Any = None) -> Any:

        return self._env_vars.get(key, default)

    def get_config(self, section: str, key: str, default: Any = None) -> Any:

        return self._config_data.get(section, {}).get(key, default)

    @property
    def BOT_TOKEN_DISCORD(self):
        return self.get_env("BOT_TOKEN_DISCORD")

    @property
    def MAIN_CHANNEL_ID(self):
        return self.get_env("MAIN_CHANNEL_ID")

    @property
    def OPENROUTER_API_KEY(self):
        return self.get_env("OPENROUTER_API_KEY")

    @property
    def GOOGLE_STUDIO_API_KEY(self):
        return self.get_env("GOOGLE_STUDIO_API_KEY")

    @property
    def COINGECKO_API_KEY(self):
        return self.get_env("COINGECKO_API_KEY")

    @property
    def DEFAULT_PROVIDER(self) -> str:
        return str(self.get_config("ai_providers", "provider", "googleai")).strip().lower()

    @property
    def PROVIDER(self) -> str:
        return self.MARKET.resolved_provider(self.DEFAULT_PROVIDER)

    @property
    def CUSTOM_PROTOCOL(self) -> str:
        return str(self.get_config("ai_providers", "custom_protocol", "openai")).strip().lower()

    @property
    def CUSTOM_HEADERS(self) -> dict[str, str]:
        raw = self.get_config("ai_providers", "custom_headers", None)
        if not raw:
            return {}
        if isinstance(raw, dict):
            return dict(raw)
        return self._parse_custom_headers(raw)

    @property
    def CUSTOM_BASE_URL(self) -> str:
        return str(self.get_config("ai_providers", "custom_base_url", "") or "").strip()

    @property
    def CUSTOM_MODEL(self) -> str:
        return str(self.get_config("ai_providers", "custom_model", "") or "").strip()

    @property
    def CUSTOM_API_KEY(self):
        return self.get_env("CUSTOM_API_KEY")

    @property
    def OPENROUTER_BASE_URL(self):
        return self.get_config("ai_providers", "openrouter_base_url", "https://openrouter.ai/api/v1")

    @property
    def OPENROUTER_BASE_MODEL(self):
        return self.get_config("ai_providers", "openrouter_base_model", "google/gemini-3-flash-preview")

    @property
    def DEEPSEEK_API_KEY(self):
        return self.get_env("DEEPSEEK_API_KEY")

    @property
    def DEEPSEEK_BASE_URL(self):
        return self.get_config("ai_providers", "deepseek_base_url", "https://api.deepseek.com")

    @property
    def DEEPSEEK_MODEL(self):
        return self.get_config("ai_providers", "deepseek_model", "deepseek-flash")

    @property
    def GOOGLE_STUDIO_MODEL(self):
        return self.get_config("ai_providers", "google_studio_model", "gemini-3.8-flash")

    @property
    def OPENCODE_API_KEY(self):
        return self.get_env("OPENCODE_API_KEY")

    @property
    def OPENCODE_BASE_URL(self):
        return self.get_config(
            "ai_providers", "opencode_base_url", "https://opencode.ai/inference/go/openai/v1"
        )

    @property
    def OPENCODE_MODEL(self):
        return self.get_config("ai_providers", "opencode_model", "deepseek-v4.1-flash")

    @property
    def COMMANDCODE_API_KEY(self):
        return self.get_env("COMMANDCODE_API_KEY")

    @property
    def COMMANDCODE_BASE_URL(self):
        return self.get_config(
            "ai_providers", "commandcode_base_url", "https://api.commandcode.ai/provider/v1"
        )

    @property
    def COMMANDCODE_MODEL(self):
        return self.get_config("ai_providers", "commandcode_model", "deepseek/deepseek-v4.1-flash")

    @property
    def META_AI_API_KEY(self):
        return self.get_env("META_AI_API_KEY")

    @property
    def META_BASE_URL(self):
        return self.get_config("ai_providers", "meta_base_url", "https://api.meta.ai/v1")

    @property
    def META_MODEL(self):
        return self.get_config("ai_providers", "meta_model", "muse-ember-1.1")

    @property
    def MODEL_VERBOSITY(self) -> str:
        return self._normalize_model_verbosity(
            self.get_config("model_config", "model_verbosity", "full"),
            "model_verbosity",
        )

    @property
    def LOGGER_DEBUG(self):
        return self.get_config("debug", "logger_debug", False)


    @property
    def CRYPTO_PAIR(self) -> str:
        return self.MARKET.pair

    @property
    def STRATEGY_PROFILE(self) -> str:
        return self.MARKET.strategy_profile

    @property
    def DISCORD_BOT_ENABLED(self):
        return self.get_config("general", "discord_bot", False)

    @property
    def TIMEFRAME(self) -> str:

        return self.MARKET.timeframe

    @property
    def TIMEFRAME_MINUTES(self) -> int:

        return TimeframeValidator.to_minutes(self.TIMEFRAME)

    @property
    def CANDLE_LIMIT(self):
        return self.get_config("general", "candle_limit", 999)

    @property
    def AI_CHART_CANDLE_LIMIT(self):

        return int(self.get_config("general", "ai_chart_candle_limit", 200))

    @property
    def MARKET_TYPE(self) -> str:

        return self.get_config("general", "market_type", "spot").lower().strip()

    @property
    def ENTRY_ORDER_TYPE(self) -> str:

        return self.get_config("general", "entry_order_type", "market").lower().strip()

    @property
    def INCLUDE_COIN_DESCRIPTION(self) -> bool:

        return self.get_config("general", "include_coin_description", False)

    @property
    def DEBUG_SAVE_CHARTS(self):
        return self.get_config("debug", "save_chart_images", False)

    @property
    def DEBUG_CHART_SAVE_PATH(self):
        return self.get_config("debug", "chart_save_path", "chart_images")

    @property
    def TIMEZONE(self) -> str:

        return str(self.get_config("general", "timezone", "") or "").strip()

    @property
    def LOG_DIR(self):
        return self.get_config("directories", "log_dir", "logs")

    @property
    def DATA_DIR(self) -> str:
        return self._market_data_dir or self.ROOT_DATA_DIR

    @property
    def ROOT_DATA_DIR(self) -> str:
        return str(self.get_config("directories", "data_dir", "data"))

    @property
    def DASHBOARD_ENABLED(self):
        return self.get_config("dashboard", "enabled", True)

    @property
    def DASHBOARD_HOST(self):
        return self.get_config("dashboard", "host", "127.0.0.1")

    @property
    def DASHBOARD_PORT(self):
        return int(self.get_config("dashboard", "port", 8000))

    @property
    def DASHBOARD_ENABLE_CORS(self):
        return self.get_config("dashboard", "enable_cors", False)

    @property
    def DASHBOARD_CORS_ORIGINS(self):
        origins = self.get_config("dashboard", "cors_origins", [])
        if not origins:
            return []
        if isinstance(origins, str):
            origins = [origin.strip() for origin in origins.split(",") if origin.strip()]
        return [str(origin).strip() for origin in origins if str(origin).strip()]

    @property
    def DASHBOARD_TRUSTED_NETWORKS(self):
        return self.get_config("dashboard", "trusted_networks", [])

    @property
    def DASHBOARD_STORY_URL(self) -> str:
        raw = str(self.get_config("dashboard", "story_url", "https://qrak.org/story/") or "").strip()
        if not raw:
            return ""
        return self._parse_https_url(raw, "story_url", "dashboard")

    @property
    def DASHBOARD_CONSOLE_RETENTION_DAYS(self) -> int:
        return self._parse_positive_int(
            self.get_config("dashboard", "console_retention_days", 7),
            "console_retention_days",
            "dashboard",
        )

    @property
    def DASHBOARD_CONSOLE_LINES_PER_DAY(self) -> int:
        return self._parse_positive_int(
            self.get_config("dashboard", "console_lines_per_day", 10000),
            "console_lines_per_day",
            "dashboard",
        )

    @property
    def FILE_MESSAGE_EXPIRY(self):

        hours = self.get_config("cooldowns", "file_message_expiry", 168)
        return hours * 3600

    @property
    def RESEARCH_TEAM_ENABLED(self) -> bool:

        return bool(self.get_config("research_team", "enabled", False))

    @property
    def JEV_ENABLED(self) -> bool:
        raw = self.get_config("jev", "enabled", False)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in ("true", "yes", "on", "1"):
                return True
            if lowered in ("false", "no", "off", "0", ""):
                return False
        raise ValueError("[jev] enabled must be a boolean")

    @property
    def JEV_PROVIDER(self) -> str:
        raw = self.get_config("jev", "provider")
        provider = str(raw if raw not in (None, "") else "commandcode").strip().lower()
        if provider not in JEV_PROVIDERS:
            raise ValueError(
                f"[jev] provider must be one of {', '.join(JEV_PROVIDERS)}, got {provider!r}"
            )
        return provider

    @property
    def JEV_URL(self) -> str:
        raw = str(self.get_config("jev", "url", "") or "").strip()
        provider = self.JEV_PROVIDER
        if not raw:
            return JEV_PROVIDERS[provider][0]
        parsed = urlparse(raw)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
            raise ValueError("[jev] url must be an https URL without credentials")
        host = parsed.hostname.rstrip(".")
        for name, defaults in JEV_PROVIDERS.items():
            if name != provider and host == urlparse(defaults[0]).hostname:
                raise ValueError(f"[jev] url uses the {name} host but provider is {provider}")
        return raw

    @property
    def JEV_MODEL(self) -> str:
        raw = str(self.get_config("jev", "model", "") or "").strip()
        provider = self.JEV_PROVIDER
        if not raw:
            return JEV_PROVIDERS[provider][1]
        for name, defaults in JEV_PROVIDERS.items():
            if name != provider and raw == defaults[1]:
                raise ValueError(
                    f"[jev] model is the {name} default but provider is {provider}; "
                    f"remove model or set the {provider} model"
                )
        return raw

    @property
    def JEV_TIMEOUT_SECONDS(self) -> float:
        raw = self.get_config("jev", "timeout_seconds", 20)
        if isinstance(raw, bool):
            raise ValueError("[jev] timeout_seconds must be a positive number")  # noqa: TRY004
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("[jev] timeout_seconds must be a positive number") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError("[jev] timeout_seconds must be a positive number")
        return max(1.0, value)

    @property
    def JEV_INPUT_COST_PER_MILLION(self) -> float:
        raw = self.get_config("jev", "input_cost_per_million", None)
        if raw in (None, ""):
            value = JEV_PROVIDERS[self.JEV_PROVIDER][2]
        else:
            if isinstance(raw, bool):
                raise ValueError(
                    "[jev] input_cost_per_million must be a non-negative number"
                )
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "[jev] input_cost_per_million must be a non-negative number"
                ) from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("[jev] input_cost_per_million must be a non-negative number")
        return value

    @property
    def JEV_API_KEY_ENV(self) -> str:
        return JEV_PROVIDERS[self.JEV_PROVIDER][3]

    @property
    def JEV_API_KEY(self):
        return self.get_env(self.JEV_API_KEY_ENV)

    @property
    def RAG_UPDATE_INTERVAL_HOURS(self):
        return self.get_config("rag", "update_interval_hours", 4)

    @property
    def RAG_COINGECKO_UPDATE_INTERVAL_HOURS(self):
        return self.get_config("rag", "coingecko_update_interval_hours", 24)

    @property
    def RAG_DEFILLAMA_UPDATE_INTERVAL_HOURS(self):
        return float(self.get_config("rag", "defillama_update_interval_hours", 0.25))

    @property
    def RAG_MARKET_OVERVIEW_MAX_AGE_HOURS(self) -> float:
        return float(self.get_config("rag", "market_overview_max_age_hours", 24))

    @property
    def RAG_MARKET_OVERVIEW_READ_MAX_AGE_HOURS(self) -> float:
        return float(self.get_config("rag", "market_overview_read_max_age_hours", 1))

    @property
    def RAG_COINGECKO_GLOBAL_API_URL(self):
        return self.get_config("rag", "coingecko_global_api_url", "https://api.coingecko.com/api/v3/global")

    @property
    def RAG_NEWS_RETENTION_HOURS(self) -> float:
        return self._parse_positive_number(
            self.get_config("rag", "news_retention_hours", 24),
            "news_retention_hours",
            "rag",
        )

    @property
    def RAG_NEWS_FETCH_MAX_AGE_HOURS(self) -> float:
        return self._parse_positive_number(
            self.get_config("rag", "news_fetch_max_age_hours", 72),
            "news_fetch_max_age_hours",
            "rag",
        )

    @property
    def RAG_MARKET_OVERVIEW_QUOTE(self) -> str:
        raw = str(self.get_config("rag", "market_overview_quote", "USDT") or "").strip()
        if not _QUOTE_PATTERN.fullmatch(raw):
            raise ValueError("[rag] market_overview_quote must be a non-empty uppercase quote currency")
        return raw

    @property
    def RAG_COINGECKO_API_BASE_URL(self) -> str:
        return self._parse_https_url(
            self.get_config("rag", "coingecko_api_base_url", "https://api.coingecko.com/api/v3"),
            "coingecko_api_base_url",
            "rag",
        )

    @property
    def RAG_DEFILLAMA_BASE_URL(self) -> str:
        return self._parse_https_url(
            self.get_config("rag", "defillama_base_url", "https://api.llama.fi"),
            "defillama_base_url",
            "rag",
        )

    @property
    def RAG_DEFILLAMA_STABLECOINS_URL(self) -> str:
        return self._parse_https_url(
            self.get_config("rag", "defillama_stablecoins_url", "https://stablecoins.llama.fi"),
            "defillama_stablecoins_url",
            "rag",
        )

    @property
    def RAG_DEFILLAMA_FETCH_TIMEOUT_SECONDS(self) -> float:
        return self._parse_positive_number(
            self.get_config("rag", "defillama_fetch_timeout_seconds", 20),
            "defillama_fetch_timeout_seconds",
            "rag",
        )

    @property
    def RAG_DEFILLAMA_MAX_STALE_HOURS(self) -> float:
        return self._parse_positive_number(
            self.get_config("rag", "defillama_max_stale_hours", 6),
            "defillama_max_stale_hours",
            "rag",
        )

    @property
    def RAG_ALTERNATIVE_ME_BASE_URL(self) -> str:
        return self._parse_https_url(
            self.get_config("rag", "alternative_me_base_url", "https://api.alternative.me"),
            "alternative_me_base_url",
            "rag",
        )

    @property
    def RAG_ALTERNATIVE_ME_UPDATE_INTERVAL_HOURS(self) -> float:
        return self._parse_positive_number(
            self.get_config("rag", "alternative_me_update_interval_hours", 12),
            "alternative_me_update_interval_hours",
            "rag",
        )

    @property
    def RAG_NEWS_LIMIT(self):

        return int(self.get_config("rag", "news_limit", 5))

    @property
    def RAG_ARTICLE_MAX_TOKENS(self):

        return int(self.get_config("rag", "article_max_tokens", 1000))

    @property
    def RAG_NEWS_MAX_CHARS(self) -> int:

        return int(self.get_config("rag", "news_max_chars", 24000))

    @property
    def RAG_DENSITY_PENALTY_THRESHOLD(self):

        return int(self.get_config("rag", "density_penalty_threshold", 300))

    @property
    def RAG_DENSITY_BOOST_THRESHOLD(self):

        return int(self.get_config("rag", "density_boost_threshold", 1000))

    @property
    def RAG_DENSITY_PENALTY_MULTIPLIER(self):

        return float(self.get_config("rag", "density_penalty_multiplier", 0.5))

    @property
    def RAG_DENSITY_BOOST_MULTIPLIER(self):

        return float(self.get_config("rag", "density_boost_multiplier", 1.2))

    @property
    def RAG_NEWS_SOURCE_WEIGHTS(self) -> dict[str, float]:

        return self.get_config("rag", "news_source_weights", None) or self._parse_source_weights(
            DEFAULT_NEWS_SOURCE_WEIGHTS
        )

    @property
    def RAG_NEWS_SOURCES(self):

        raw_sources = self.get_config("rag", "news_sources", None)
        if not raw_sources:
            return None
        return [source.strip() for source in raw_sources if source.strip()]

    @property
    def RAG_NEWS_SOURCE_URLS(self) -> dict[str, str]:

        return {
            "coindesk": self.get_config("rag", "news_source_coindesk_url", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
            "cointelegraph": self.get_config("rag", "news_source_cointelegraph_url", "https://cointelegraph.com/rss"),
            "decrypt": self.get_config("rag", "news_source_decrypt_url", "https://decrypt.co/feed"),
            "cryptoslate": self.get_config("rag", "news_source_cryptoslate_url", "https://cryptoslate.com/feed/"),
        }

    @property
    def RAG_NEWS_PAGE_ENRICHMENT(self) -> bool:

        val = self.get_config("rag", "news_page_enrichment", True)
        return bool(val)

    @property
    def RAG_NEWS_ENRICH_MIN_CHARS(self) -> int:

        return int(self.get_config("rag", "news_min_body_chars", 400))

    @property
    def RAG_NEWS_FETCH_TIMEOUT(self) -> int:

        return int(self.get_config("rag", "news_timeout_seconds", 20))

    @property
    def RAG_UPDATE_TIMEOUT(self) -> int:

        return int(self.get_config("rag", "rag_update_timeout_seconds", 180))

    @property
    def RAG_NEWS_FETCH_TOTAL_TIMEOUT(self) -> int:

        return int(self.get_config("rag", "news_fetch_total_timeout_seconds", 45))

    @property
    def RAG_NEWS_ENRICH_TIMEOUT(self) -> int:

        return int(self.get_config("rag", "news_enrichment_timeout_seconds", 120))

    @property
    def RAG_NEWS_PAGE_CONCURRENCY(self) -> int:

        return int(self.get_config("rag", "news_max_concurrency", 6))

    @property
    def RAG_NEWS_MAX_ITEMS_PER_SOURCE(self) -> int:

        return int(self.get_config("rag", "news_max_items_per_source", 50))

    @property
    def SUPPORTED_EXCHANGES(self):

        value = self.get_config("exchanges", "supported", ["binance", "kucoin", "mexc", "hyperliquid"])
        items = value if isinstance(value, list) else [value]
        return [str(item).strip().lower() for item in items if str(item).strip()]

    @property
    def MARKET_REFRESH_HOURS(self):
        raw = self.get_config("exchanges", "market_refresh_hours", 24)
        if isinstance(raw, bool):
            raise ValueError("[exchanges] market_refresh_hours must be a positive number")  # noqa: TRY004
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "[exchanges] market_refresh_hours must be a positive number"
            ) from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError("[exchanges] market_refresh_hours must be a positive number")
        return value

    @property
    def EXCHANGE_SANDBOX(self) -> bool:

        val = self.get_config("exchanges", "sandbox", False)
        return bool(val)

    @property
    def TRANSACTION_FEE_PERCENT(self):

        return float(self.get_config("demo_trading", "transaction_fee_percent", 0.00075))

    @property
    def SLIPPAGE_PERCENT(self) -> float:

        return self._parse_fraction(
            self.get_config("demo_trading", "slippage_percent", 0.0005),
            "slippage_percent",
            "demo_trading",
        )

    @property
    def DEMO_QUOTE_CAPITAL(self):

        return float(self.get_config("demo_trading", "demo_quote_capital", 10000.0))

    @property
    def MAX_POSITION_SIZE(self):

        return float(self.get_config("risk_management", "max_position_size", 0.10))

    @property
    def MIN_RR_ENTRY(self) -> float:

        return float(self.get_config("risk_management", "min_rr_entry", 1.0))

    def _risk_fraction(self, key: str, default: float) -> float:
        return self._parse_fraction(
            self.get_config("risk_management", key, default), key,
        )

    def _risk_non_negative_int(self, key: str, default: int) -> int:
        return self._parse_non_negative_int(self.get_config("risk_management", key, default), key)

    @property
    def MAX_DAILY_LOSS_PCT(self) -> float:
        return self._risk_fraction("max_daily_loss_pct", 0.02)

    @property
    def MAX_PORTFOLIO_EXPOSURE_PCT(self) -> float:
        return self._risk_fraction("max_portfolio_exposure_pct", 0.25)

    @property
    def MAX_OPEN_POSITIONS(self) -> int:
        return self._risk_non_negative_int("max_open_positions", 3)

    @property
    def MAX_SAME_DIRECTION_POSITIONS(self) -> int:
        return self._risk_non_negative_int("max_same_direction_positions", 2)

    @property
    def LOSS_STREAK_LIMIT(self) -> int:
        return self._risk_non_negative_int("loss_streak_limit", 3)

    @property
    def LOSS_STREAK_COOLDOWN_HOURS(self) -> float:
        raw = self.get_config("risk_management", "loss_streak_cooldown_hours", 4)
        if isinstance(raw, bool):
            raise ValueError(  # noqa: TRY004
                "[risk_management] loss_streak_cooldown_hours must be a non-negative number"
            )
        try:
            value = float(raw.strip() if isinstance(raw, str) else raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "[risk_management] loss_streak_cooldown_hours must be a non-negative number"
            ) from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                "[risk_management] loss_streak_cooldown_hours must be a non-negative number"
            )
        return value

    @property
    def LEARNED_RULE_ENFORCEMENT(self) -> str:
        value = str(self.get_config("risk_management", "learned_rule_enforcement", "shadow")).strip().lower()
        if value not in ("off", "shadow", "active"):
            raise ValueError(
                "[risk_management] learned_rule_enforcement must be off, shadow or active"
            )
        return value

    @property
    def POSITION_SIZE_FALLBACK_LOW(self) -> float:

        return float(self.get_config("risk_management", "position_size_fallback_low", 0.01))

    @property
    def POSITION_SIZE_FALLBACK_MEDIUM(self) -> float:

        return float(self.get_config("risk_management", "position_size_fallback_medium", 0.02))

    @property
    def POSITION_SIZE_FALLBACK_HIGH(self) -> float:

        return float(self.get_config("risk_management", "position_size_fallback_high", 0.03))

    @property
    def SL_TIGHTENING_SCALPING(self) -> float:

        return float(self.get_config("risk_management", "sl_tightening_scalping", 0.25))

    @property
    def SL_TIGHTENING_INTRADAY(self) -> float:

        return float(self.get_config("risk_management", "sl_tightening_intraday", 0.20))

    @property
    def SL_TIGHTENING_SWING(self) -> float:

        return float(self.get_config("risk_management", "sl_tightening_swing", 0.15))

    @property
    def SL_TIGHTENING_POSITION(self) -> float:

        return float(self.get_config("risk_management", "sl_tightening_position", 0.10))

    @property
    def SL_TIGHTENING_FLOOR(self) -> float:

        return float(self.get_config("risk_management", "sl_tightening_floor", 0.05))

    @property
    def SL_TIGHTENING_CEILING(self) -> float:

        return float(self.get_config("risk_management", "sl_tightening_ceiling", 0.40))

    @property
    def SL_TIGHTENING_MIN_SAMPLES(self) -> int:

        return int(self.get_config("risk_management", "sl_tightening_min_samples", 10))

    @property
    def SL_BREAKEVEN_PROGRESS(self) -> float:

        return self._parse_fraction(
            self.get_config("risk_management", "sl_breakeven_progress", 0.5),
            "sl_breakeven_progress",
        )

    @property
    def SL_PROFIT_LOCK_ENABLED(self) -> bool:
        raw = self.get_config("risk_management", "sl_profit_lock_enabled", True)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in ("true", "yes", "on", "1"):
                return True
            if lowered in ("false", "no", "off", "0"):
                return False
        raise ValueError("[risk_management] sl_profit_lock_enabled must be a boolean")

    @property
    def STOP_LOSS_TYPE(self) -> str:

        return self._normalize_exit_type(self.get_config("risk_management", "stop_loss_type", "soft"), "stop_loss_type")

    @property
    def STOP_LOSS_CHECK_INTERVAL(self) -> str:

        return str(self.get_config("risk_management", "stop_loss_check_interval", self.TIMEFRAME)).strip().lower()

    @property
    def STOP_LOSS_CHECK_INTERVAL_SECONDS(self) -> int:

        return self._parse_exit_interval_seconds(self.STOP_LOSS_CHECK_INTERVAL, "stop_loss_check_interval")

    @property
    def TAKE_PROFIT_TYPE(self) -> str:

        return self._normalize_exit_type(self.get_config("risk_management", "take_profit_type", "soft"), "take_profit_type")

    @property
    def TAKE_PROFIT_CHECK_INTERVAL(self) -> str:

        return str(self.get_config("risk_management", "take_profit_check_interval", self.TIMEFRAME)).strip().lower()

    @property
    def TAKE_PROFIT_CHECK_INTERVAL_SECONDS(self) -> int:

        return self._parse_exit_interval_seconds(self.TAKE_PROFIT_CHECK_INTERVAL, "take_profit_check_interval")

    @property
    def STOP_LOSS_CONFIRM_SECONDS(self) -> float:

        return self._parse_confirm_seconds("stop_loss_confirm_seconds")

    @property
    def TAKE_PROFIT_CONFIRM_SECONDS(self) -> float:

        return self._parse_confirm_seconds("take_profit_confirm_seconds")

    @property
    def PAPER_MODE(self) -> bool:

        return not self.EXECUTOR_API_ENABLED

    @property
    def REFERENCE_EXIT_CHECK_SECONDS(self) -> float:

        raw = self.get_config("risk_management", "reference_exit_check_seconds", 10)
        if isinstance(raw, bool):
            raise ValueError("reference_exit_check_seconds must be a number of seconds")  # noqa: TRY004
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("reference_exit_check_seconds must be a number of seconds") from exc
        if not math.isfinite(value) or value < 0 or value > MAX_REFERENCE_EXIT_CHECK_SECONDS:
            raise ValueError(
                "reference_exit_check_seconds must be 0 (disabled) or between "
                f"{MIN_REFERENCE_EXIT_CHECK_SECONDS:g} and "
                f"{MAX_REFERENCE_EXIT_CHECK_SECONDS:g}"
            )
        if 0 < value < MIN_REFERENCE_EXIT_CHECK_SECONDS:
            raise ValueError(
                "reference_exit_check_seconds must be 0 (disabled) or at least "
                f"{MIN_REFERENCE_EXIT_CHECK_SECONDS:g} — a faster poll only burns "
                f"the exchange's public rate limit"
            )
        return value

    @property
    def RECONCILE_INTERVAL_SECONDS(self) -> float:
        return self._parse_positive_number(
            self.get_config("risk_management", "reconcile_interval_seconds", 120),
            "reconcile_interval_seconds",
            "risk_management",
        )

    @property
    def STREAM_PRICE_MAX_AGE_SECONDS(self) -> float:
        return self._parse_positive_number(
            self.get_config("risk_management", "stream_price_max_age_seconds", 15),
            "stream_price_max_age_seconds",
            "risk_management",
        )

    @property
    def REFERENCE_PRICE_MAX_AGE_SECONDS(self) -> float:
        return self._parse_positive_number(
            self.get_config("risk_management", "reference_price_max_age_seconds", 60),
            "reference_price_max_age_seconds",
            "risk_management",
        )


    @property
    def EXECUTOR_API_ENABLED(self) -> bool:

        return self.get_config("executor_api", "enabled", False)

    @property
    def EXECUTOR_API_URL(self) -> str:

        return self.get_config("executor_api", "url", "http://127.0.0.1:9199/decision")

    @property
    def EXECUTOR_VERDICT_PATH(self) -> str:

        return self.get_config(
            "executor_api", "verdict_path", "data/trading/executor_verdicts.jsonl"
        )

    @property
    def BOT_INTENT_JOURNAL_PATH(self) -> str:

        default = os.path.join(str(self.DATA_DIR), "trading", "bot_position_intents.jsonl")
        return str(self.get_config("executor_api", "intent_journal_path", default))

    @property
    def EXECUTOR_EXIT_PATH(self) -> str:

        return self.get_config(
            "executor_api", "exit_path", "data/trading/executor_exits.jsonl"
        )

    @property
    def EXECUTOR_MAX_POSITION_USDC(self) -> float:

        try:
            return float(self.get_config("executor_api", "max_position_usdc", 0.0))
        except (TypeError, ValueError):
            return 0.0

    @property
    def QUOTE_CURRENCY(self) -> str:

        return self.MARKET.quote_currency


    def get_model_config(self, model_name: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:

        if self._is_google_model(model_name):
            base = self._google_model_config.copy()
        elif self._is_deepseek_model(model_name):
            base = self._deepseek_model_config.copy()
        elif self._is_opencode_model(model_name):
            base = self._opencode_model_config.copy()
        elif self._is_commandcode_model(model_name):
            base = self._commandcode_model_config.copy()
        elif self._is_meta_model(model_name):
            base = self._meta_model_config.copy()
        elif self._is_custom_model(model_name):
            base = self._custom_model_config.copy()
        else:
            base = self._default_model_config.copy()

        if overrides:
            base.update(overrides)

        cleaned = {k: v for k, v in base.items() if v is not None}
        return cleaned

    def _is_google_model(self, model_name: str) -> bool:

        return model_name == self.GOOGLE_STUDIO_MODEL

    def _is_deepseek_model(self, model_name: str) -> bool:

        return model_name == self.DEEPSEEK_MODEL

    def _is_opencode_model(self, model_name: str) -> bool:

        return bool(self.OPENCODE_MODEL) and model_name == self.OPENCODE_MODEL

    def _is_commandcode_model(self, model_name: str) -> bool:

        return bool(self.COMMANDCODE_MODEL) and model_name == self.COMMANDCODE_MODEL

    def _is_meta_model(self, model_name: str) -> bool:

        return bool(self.META_MODEL) and model_name == self.META_MODEL

    def _is_custom_model(self, model_name: str) -> bool:

        return bool(self.CUSTOM_MODEL) and model_name == self.CUSTOM_MODEL


config = Config()

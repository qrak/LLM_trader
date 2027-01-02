from __future__ import annotations

import argparse
import configparser
import getpass
import os
import subprocess
import sys
from pathlib import Path
from typing import cast
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.config.markets import (
    AUTO_EXCHANGE,
    DEFAULT_PROVIDER,
    DEFAULT_STRATEGY_PROFILE,
    MARKET_KEYS,
    STRATEGY_PROFILES,
    MarketSpec,
    MarketTable,
)
from src.config.provider_catalog import PROVIDERS, PROVIDERS_BY_NAME, ProviderSpec

from .config_ops import (
    CONFIG_NAMES,
    ConfigWriteError,
    ensure_gitignore,
    env_value,
    seed_configs,
    set_env_value,
    write_ini_value,
)
from .detect import chromium_recommended, detect_environment, format_environment
from .runtime import (
    RuntimeInstallError,
    commit_venv,
    dependencies_are_satisfied,
    install_browser,
    install_dependencies,
    prepare_venv,
    venv_python,
)
from .safety import bot_is_running


class InstallerError(RuntimeError):
    pass


def _ini_optional(path: Path, section: str, key: str) -> str | None:
    if not path.is_file():
        return None
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(path, encoding="utf-8")
    if not parser.has_option(section, key):
        return None
    return parser.get(section, key).strip()


def _ini_value(root: Path, filename: str, section: str, key: str, fallback: str = "") -> str:
    for candidate in (root / "config" / filename, root / "config" / f"{filename}.example"):
        value = _ini_optional(candidate, section, key)
        if value is not None:
            return value
    return fallback


def _existing_ini_value(root: Path, filename: str, section: str, key: str, fallback: str = "") -> str:
    value = _ini_optional(root / "config" / filename, section, key)
    return fallback if value is None else value


def _timezone_data_available() -> bool:

    try:
        ZoneInfo("Europe/London")
    except (ZoneInfoNotFoundError, ValueError):
        return False
    return True


def _validated_timezone(name: str, python: Path | None = None) -> str:
    value = name.strip()
    if not value or value == "UTC":
        return value
    if python is not None:
        completed = subprocess.run(
            [str(python), "-c", "import sys; from zoneinfo import ZoneInfo; ZoneInfo(sys.argv[1])", value],
            capture_output=True, text=True, check=False,
        )
        if completed.returncode != 0:
            raise InstallerError(
                f"Invalid timezone {value!r} or missing timezone data; use UTC or install tzdata."
            )
        return value
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise InstallerError(
            f"Invalid timezone {value!r} or missing timezone data; use UTC or install tzdata."
        ) from exc
    return value


def _ask(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    answer = input(f"{label}{suffix}: ").strip()
    return answer or default


def _provider_spec(name: str) -> ProviderSpec:
    spec = PROVIDERS_BY_NAME.get(name)
    if spec is None:
        raise InstallerError(f"Unknown provider: {name}")
    return spec


def _supported_exchanges(root: Path) -> list[str]:
    raw = _ini_value(root, "trading.ini", "exchanges", "supported", "binance,kucoin")
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def _current_markets_raw(root: Path) -> dict[str, str]:
    live = root / "config" / "trading.ini"
    source = live if live.is_file() else root / "config" / "trading.ini.example"
    raw: dict[str, str] = {}
    for key in MARKET_KEYS:
        value = _ini_optional(source, "general", key)
        if value is not None:
            raw[key] = value
    return raw


def _parse_markets(root: Path, raw: dict[str, str]) -> tuple[MarketSpec, ...]:
    return MarketTable.parse(raw, _supported_exchanges(root), PROVIDERS_BY_NAME)


def _market_flags_given(args: argparse.Namespace) -> bool:
    return any(getattr(args, key, None) is not None for key in MARKET_KEYS)


def _args_markets_raw(root: Path, args: argparse.Namespace) -> dict[str, str]:
    raw: dict[str, str] = {}
    current = _current_markets_raw(root)
    for key in MARKET_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            raw[key] = value
        elif key in current:
            raw[key] = current[key]
    return raw


def _used_providers(markets: tuple[MarketSpec, ...], default_provider: str) -> tuple[str, ...]:
    ordered: list[str] = []
    for spec in markets:
        name = spec.resolved_provider(default_provider)
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def _existing_keys(root: Path) -> str:
    path = root / "keys.env"
    if not path.is_file() or path.is_symlink():
        return ""
    return path.read_text(encoding="utf-8")


def _key_state(name: str, existing_keys: str, new_keys: dict[str, str]) -> str:
    key_env = _provider_spec(name).api_key_env
    if not key_env:
        return "not needed"
    if key_env in os.environ and not os.environ[key_env]:
        return "missing (an empty environment variable overrides keys.env)"
    if os.environ.get(key_env) or env_value(existing_keys, key_env):
        return "available"
    if key_env in new_keys:
        return "save the new key to keys.env"
    return "missing"


def _key_status_text(used: tuple[str, ...], existing_keys: str, new_keys: dict[str, str]) -> str:
    parts = []
    for name in used:
        key_env = _provider_spec(name).api_key_env
        if key_env:
            parts.append(f"{name}: {key_env} {_key_state(name, existing_keys, new_keys)}")
    return "; ".join(parts) if parts else "not needed"


def _print_market_table(markets: tuple[MarketSpec, ...], default_provider: str, indent: str = "") -> None:
    headers = ("Row", "Pair", "Timeframe", "Exchange", "Provider", "Profile", "Analyses/day")
    rows = []
    for index, spec in enumerate(markets, start=1):
        per_day = MarketTable.analyses_per_day(spec)
        rows.append((
            str(index),
            spec.pair,
            spec.timeframe,
            spec.exchange,
            spec.resolved_provider(default_provider),
            spec.strategy_profile,
            f"{per_day:g}",
        ))
    widths = [max(len(row[column]) for row in [headers, *rows]) for column in range(len(headers))]
    for row in [headers, *rows]:
        print(indent + "  ".join(cell.ljust(widths[column]) for column, cell in enumerate(row)).rstrip())
    total = sum(MarketTable.analyses_per_day(spec) for spec in markets)
    print(f"{indent}Total analyses/day: {total:g}")


def _prompt_markets(root: Path, raw: dict[str, str]) -> tuple[MarketSpec, ...]:
    supported = _supported_exchanges(root)
    providers = list(PROVIDERS_BY_NAME)
    exchange_choices = ", ".join([AUTO_EXCHANGE, *supported])
    provider_choices = ", ".join([DEFAULT_PROVIDER, *providers])
    profile_choices = ", ".join(STRATEGY_PROFILES)
    existing = MarketTable.parse(raw, supported, providers) if raw else ()
    print(
        "\nMarkets: one row = pair + timeframe + exchange + provider + profile, "
        "paired by index (never a cross product)."
    )
    if existing:
        print("Current rows:")
        for index, spec in enumerate(existing, start=1):
            print(
                f"  {index}. {spec.pair} | {spec.timeframe} | {spec.exchange} | "
                f"{spec.provider} | {spec.strategy_profile}"
            )
    rows: list[dict[str, str]] = []
    for index, spec in enumerate(existing, start=1):
        pair = _ask(f"Row {index}: pair ('-' removes the row)", spec.pair)
        if pair == "-":
            continue
        timeframe = _ask(f"Row {index}: timeframe", spec.timeframe)
        exchange = _ask(f"Row {index}: exchange ({exchange_choices})", spec.exchange)
        provider = _ask(f"Row {index}: provider ({provider_choices})", spec.provider)
        profile = _ask(f"Row {index}: strategy profile ({profile_choices})", spec.strategy_profile)
        rows.append({
            "pair": pair,
            "timeframe": timeframe,
            "exchange": exchange,
            "provider": provider,
            "strategy_profile": profile,
        })
    while True:
        more = _ask("Add another row? [y/N]", "")
        if more.lower() not in ("y", "yes"):
            break
        index = len(rows) + 1
        pair = _ask(f"Row {index}: pair", "")
        while not pair:
            print(f"Row {index}: pair is required.")
            pair = _ask(f"Row {index}: pair", "")
        timeframe = _ask(f"Row {index}: timeframe", "4h")
        exchange = _ask(f"Row {index}: exchange ({exchange_choices})", AUTO_EXCHANGE)
        provider = _ask(f"Row {index}: provider ({provider_choices})", DEFAULT_PROVIDER)
        profile = _ask(
            f"Row {index}: strategy profile ({profile_choices})", DEFAULT_STRATEGY_PROFILE
        )
        rows.append({
            "pair": pair,
            "timeframe": timeframe,
            "exchange": exchange,
            "provider": provider,
            "strategy_profile": profile,
        })
    table = {
        "crypto_pairs": ", ".join(row["pair"] for row in rows),
        "timeframes": ", ".join(row["timeframe"] for row in rows),
        "pair_exchanges": ", ".join(row["exchange"] for row in rows),
        "pair_providers": ", ".join(row["provider"] for row in rows),
        "strategy_profiles": ", ".join(row["strategy_profile"] for row in rows),
    }
    return MarketTable.parse(table, supported, providers)


def _check(root: Path) -> int:
    env = detect_environment()
    print(format_environment(env))
    statuses = ", ".join(f"{name}={'yes' if (root / 'config' / name).is_file() else 'no'}" for name in CONFIG_NAMES)
    print("Configuration: " + statuses)
    python = venv_python(root)
    print(f"Virtual environment: {'.venv ready' if python.is_file() else 'no .venv'}")
    default_provider = _ini_value(root, "models.ini", "ai_providers", "provider", "opencode")
    _provider_spec(default_provider)
    markets = _parse_markets(root, _current_markets_raw(root))
    used = _used_providers(markets, default_provider)
    print(f"Default AI provider: {default_provider}")
    print("Markets:")
    _print_market_table(markets, default_provider, "  ")
    print("API keys: " + _key_status_text(used, _existing_keys(root), {}))
    return 0 if env.supported else 2


def _sync_runtime(root: Path, args: argparse.Namespace) -> int:
    python = venv_python(root)
    if not python.is_file():
        raise InstallerError("Missing .venv. Run the installer first (sh install.sh or install.cmd).")
    if not args.skip_deps:
        if dependencies_are_satisfied(root, python):
            print("Virtual environment dependencies already match; skipping package installation.")
        else:
            plan = prepare_venv(root, sys.executable, print, force_rebuild=True)
            install_dependencies(root, plan.python, print)
            commit_venv(root, plan, print)
    if not args.no_browser:
        env = detect_environment()
        if env.is_proot:
            print("proot/Termux profile: skipping Chromium; the bot runs without charts.")
        else:
            install_browser(root, python, print)
    return 0


def _interactive_settings(root: Path, args: argparse.Namespace, *, fresh: bool) -> dict[str, object]:
    settings: dict[str, object] = {}
    current_provider = _ini_value(root, "models.ini", "ai_providers", "provider", "opencode")
    if args.provider:
        provider = args.provider
    elif (fresh or args.configure) and not args.yes:
        print("\nAI model provider:")
        for index, spec in enumerate(PROVIDERS, start=1):
            key_hint = f" (key: {spec.api_key_env})" if spec.api_key_env else ""
            print(f"  {index}. {spec.name} — {spec.label}{key_hint}")
        default_provider = current_provider if current_provider in PROVIDERS_BY_NAME else "opencode"
        choice = _ask("Choose a provider", default_provider)
        numbered = choice.isdigit() and 1 <= int(choice) <= len(PROVIDERS)
        provider = PROVIDERS[int(choice) - 1].name if numbered else choice
        if provider not in PROVIDERS_BY_NAME:
            raise InstallerError(f"Unknown provider: {provider}")
    else:
        provider = current_provider
    _provider_spec(provider)
    settings["provider"] = provider
    if _market_flags_given(args):
        markets = _parse_markets(root, _args_markets_raw(root, args))
    elif (fresh or args.configure) and not args.yes:
        markets = _prompt_markets(root, _current_markets_raw(root))
    else:
        markets = _parse_markets(root, _current_markets_raw(root))
    settings["markets"] = markets
    used = _used_providers(markets, provider)
    models: dict[str, str] = {}
    for name in used:
        spec = _provider_spec(name)
        default_model = _ini_value(root, "models.ini", "ai_providers", spec.model_key, "")
        if name == provider and args.ai_model:
            model = args.ai_model
        elif (fresh or args.configure) and not args.yes:
            label = "AI model name" if name == provider else f"AI model name ({name})"
            model = _ask(label, default_model)
        else:
            model = default_model
        models[name] = model
    if args.ai_model and provider not in models:
        models[provider] = args.ai_model
    settings["models"] = models
    if "custom" in used:
        current_url = _ini_value(root, "models.ini", "ai_providers", "custom_base_url", "")
        if args.custom_base_url:
            base_url = args.custom_base_url.strip()
        elif (fresh or args.configure) and not args.yes:
            base_url = _ask("Custom endpoint URL (base URL, e.g. http://127.0.0.1:8000/v1)", current_url).strip()
        else:
            base_url = current_url
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise InstallerError("The custom provider requires a full URL: --custom-base-url http(s)://host/...")
        settings["custom_base_url"] = base_url
    current_timezone = _ini_value(root, "trading.ini", "general", "timezone", "UTC")
    if args.timezone:
        timezone = args.timezone
    elif (fresh or args.configure) and not args.yes:
        timezone = _ask("IANA timezone", current_timezone)
    else:
        timezone = current_timezone
    settings["timezone"] = _validated_timezone(timezone) if _timezone_data_available() else timezone.strip()
    return settings


def _run_wizard(root: Path, args: argparse.Namespace) -> int:
    env = detect_environment()
    print(format_environment(env) + "\n")
    if not env.supported:
        return 2
    if bot_is_running():
        raise InstallerError(
            "LLM_trader is already running. Stop the bot first, then run the installer again. No files were changed."
        )
    fresh = not (root / "config" / "models.ini").is_file()
    settings = _interactive_settings(root, args, fresh=fresh)
    provider = cast(str, settings["provider"])
    markets = cast(tuple[MarketSpec, ...], settings["markets"])
    models = cast(dict[str, str], settings["models"])
    timezone = cast(str, settings["timezone"])
    custom_base_url = cast(str, settings.get("custom_base_url", ""))
    used = _used_providers(markets, provider)
    existing_keys = _existing_keys(root)
    new_keys: dict[str, str] = {}
    if (fresh or args.configure) and not args.yes:
        for name in used:
            key_env = _provider_spec(name).api_key_env
            if not key_env or key_env in os.environ or env_value(existing_keys, key_env):
                continue
            entered = getpass.getpass(f"{key_env} key (Enter skips saving; environment takes precedence): ").strip()
            if entered:
                new_keys[key_env] = entered
    print("\nInstallation plan")
    print("-----------------")
    if args.configure:
        print("  Configuration : update the settings below; changed files are backed up")
    elif fresh:
        print("  Configuration : create new files from config/*.ini.example")
    else:
        print("  Configuration : existing files are kept unchanged")
    print("  Memory        : ChromaDB documents ranked by declared conditions (no embedding model)")
    print(f"  AI provider   : {provider}")
    print(f"  AI model      : {models.get(provider) or 'provider default from the configuration'}")
    for name in used:
        if name != provider:
            print(f"  AI model ({name}) : {models.get(name) or 'provider default from the configuration'}")
    if "custom" in used:
        print("  Custom API    : the endpoint URL shown in the wizard")
    print("  Markets:")
    _print_market_table(markets, provider, "    ")
    print(f"  Timezone      : {timezone}")
    if fresh or args.configure:
        trading_mode = "paper trading (no real orders; executor_api.enabled = false)"
        dashboard = "this computer only (127.0.0.1)"
    else:
        enabled = _existing_ini_value(root, "trading.ini", "executor_api", "enabled", "false")
        if enabled.strip().lower() in ("", "false", "no", "off", "0"):
            trading_mode = "paper trading (no real orders; executor_api.enabled = false)"
        else:
            trading_mode = f"live orders forwarded (executor_api.enabled = {enabled})"
        host = _existing_ini_value(root, "app.ini", "dashboard", "host", "0.0.0.0")
        dashboard = (
            f"this computer only ({host})"
            if host.strip() in ("127.0.0.1", "localhost", "::1")
            else f"host {host}"
        )
    print(f"  Trading mode  : {trading_mode}")
    print(f"  Dashboard     : {dashboard}")
    print(f"  API keys      : {_key_status_text(used, existing_keys, new_keys)}")
    if not fresh and not args.configure:
        print("\nNo settings will be changed. The installer will only check the existing runtime and dependencies.")
    if not args.yes and input("\nApply this plan? Type yes to continue: ").strip().lower() not in ("yes", "y"):
        print("Cancelled without changes.")
        return 130
    plan = prepare_venv(root, sys.executable, print)
    if plan.staging is None and dependencies_are_satisfied(root, plan.python):
        print("Virtual environment dependencies already match; not rebuilding the environment.")
    else:
        if plan.staging is None:
            plan = prepare_venv(root, sys.executable, print, force_rebuild=True)
        install_dependencies(root, plan.python, print)
        commit_venv(root, plan, print)
    python = venv_python(root)
    if not _timezone_data_available():
        timezone = _validated_timezone(timezone, python=python)
    backup = args.configure
    changed: list[str] = []
    if fresh or args.configure:
        seed_configs(root)
        def setv(filename: str, section: str, key: str, value: str) -> None:
            before = (root / "config" / filename).read_text(encoding="utf-8")
            write_ini_value(root, filename, section, key, value, backup=backup)
            if (root / "config" / filename).read_text(encoding="utf-8") != before:
                changed.append(f"{filename}: [{section}] {key}")
        setv("models.ini", "ai_providers", "provider", provider)
        for name, model in models.items():
            if model:
                setv("models.ini", "ai_providers", _provider_spec(name).model_key, model)
        if "custom" in used:
            setv("models.ini", "ai_providers", "custom_base_url", custom_base_url)
        for key, value in MarketTable.serialize(markets).items():
            setv("trading.ini", "general", key, value)
        setv("trading.ini", "general", "timezone", timezone)
        setv("trading.ini", "executor_api", "enabled", "false")
        setv("app.ini", "dashboard", "host", "127.0.0.1")
        for env_key, env_secret in new_keys.items():
            set_env_value(root, env_key, env_secret)
            changed.append(f"keys.env: {env_key} (value hidden)")
        ensure_gitignore(root)
    else:
        print("Existing configuration left unchanged; use --configure to change it deliberately.")
    if changed:
        print("Saved changes: " + "; ".join(changed))
    else:
        print("Configuration unchanged.")
    browser_ok = True
    if chromium_recommended(env) and not args.no_browser:
        browser_ok = install_browser(root, python, print)
    elif env.is_proot:
        print("proot/Termux profile: skipping Chromium; the bot runs without charts.")
    start_script = "scripts\\start_script_main.ps1" if os.name == "nt" else "scripts/start_script_main_linux.sh"
    print("\nInstallation complete. Start the bot: " + start_script)
    if not browser_ok:
        print(
            "Partial installation: Chromium is missing — charts will be unavailable until the libraries are repaired."
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM_trader installer: private Python 3.13, paper trading defaults.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--check", action="store_true", help="show environment, markets, key status and state without writing"
    )
    parser.add_argument("--sync-runtime", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--skip-deps", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--configure", action="store_true", help="deliberate reconfiguration with backups of changed files"
    )
    parser.add_argument("--provider", choices=list(PROVIDERS_BY_NAME))
    parser.add_argument("--ai-model")
    parser.add_argument("--custom-base-url", help="endpoint URL required when the custom provider is used")
    parser.add_argument("--crypto-pairs", help="comma-separated trading pairs, one per market row")
    parser.add_argument("--timeframes", help="comma-separated timeframes, one per market row")
    parser.add_argument("--pair-exchanges", help="comma-separated exchange ids or auto, one per market row")
    parser.add_argument("--pair-providers", help="comma-separated provider names or default, one per market row")
    parser.add_argument(
        "--strategy-profiles",
        help="comma-separated strategy profiles (default, classic, current, minimal+, minimal), one per market row",
    )
    parser.add_argument("--timezone")
    parser.add_argument(
        "--yes", action="store_true", help="do not ask for confirmation; a missing secret is not an error"
    )
    parser.add_argument("--no-browser", action="store_true", help="do not install Chromium")
    return parser


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    args = build_parser().parse_args(argv)
    try:
        if args.sync_runtime:
            return _sync_runtime(root, args)
        if args.check:
            return _check(root)
        return _run_wizard(root, args)
    except (InstallerError, ConfigWriteError, RuntimeInstallError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled. Installation will not continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())

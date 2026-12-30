

from __future__ import annotations

import ast
import configparser
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MARKET_TYPES = ("spot", "futures")
PAIR_LITERAL = re.compile(r"^[A-Z0-9]{2,20}/[A-Z0-9]{2,20}(?::[A-Z0-9]{2,20})?$")
TIMEFRAMES = ("5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "1w")
FILE_ALLOWLIST: dict[str, str] = {
    "src/config/loader.py": "owns the fallback and enum values consumers read through Config",
    "src/config/settings_editor.py": "enumerates the allowed values the settings desk writes",
}
TIMEFRAME_ALLOWLIST: dict[str, str] = {
    "src/utils/timeframe_validator.py": "defines the supported frames and their minute values",
    "src/analyzer/data_fetcher.py": "TREND_TIMEFRAME and WEEK_TIMEFRAME name the macro frames the fetcher requests",
    "src/analyzer/prompts/prompt_builder.py": "multi-timeframe summary labels are periods, not the analysis frame",
    "src/analyzer/formatters/ohlcv_formatter.py": "the table labels name the macro frames it renders, not the analysis frame",
    "src/dashboard/routers/performance.py": "PRICE_CHART_DAYS names the candle frames the dashboard price chart offers, not the analysis frame",
}
VALUE_ALLOWLIST: dict[tuple[str, str], str] = {
    ("src/analyzer/data_fetcher.py", "BTC/USDC:USDC"): "BTC perpetual funding is market context across venues",
    ("src/analyzer/data_fetcher.py", "BTC/USDT:USDT"): "BTC perpetual funding is market context across venues",
    ("src/analyzer/prompts/template_manager.py", "futures"): "compares Config.MARKET_TYPE after reading it",
    ("src/platforms/binance_trade_stream.py", "binance"): "the Binance venue adapter names its own ccxt id",
    ("src/platforms/exchange_manager.py", "spot"): "maps Config.MARKET_TYPE to the ccxt option name",
    ("src/platforms/exchange_manager.py", "futures"): "maps Config.MARKET_TYPE to the ccxt option name",
}


class HardcodedValueChecker:
    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = root
        self.src_dir = root / "src"

    @staticmethod
    def _items(raw: str) -> list[str]:
        return [item.strip() for item in raw.split(",") if item.strip()]

    def _configured_values(self) -> tuple[set[str], set[str], set[str]]:
        exchanges: set[str] = set()
        pairs: set[str] = set()
        market_types: set[str] = set(MARKET_TYPES)
        for path in sorted((self.root / "config").glob("*.ini.example")):
            parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
            parser.read(path, encoding="utf-8")
            exchanges.update(item.lower() for item in self._items(parser.get("exchanges", "supported", fallback="")))
            exchanges.update(item.lower() for item in self._items(parser.get("general", "pair_exchanges", fallback="")))
            pairs.update(item.upper() for item in self._items(parser.get("general", "crypto_pairs", fallback="")))
            market_type = parser.get("general", "market_type", fallback="").strip().lower()
            if market_type:
                market_types.add(market_type)
        return exchanges, pairs, market_types

    @staticmethod
    def _pair_quote(pair: str) -> str:
        return pair.split("/", 1)[1].split(":", 1)[0] if "/" in pair else ""

    def _configured_quotes(self, pairs: set[str]) -> set[str]:
        quotes = {self._pair_quote(pair) for pair in pairs} - {""}
        for path in sorted((self.root / "config").glob("*.ini.example")):
            parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))
            parser.read(path, encoding="utf-8")
            quote = parser.get("rag", "market_overview_quote", fallback="").strip().upper()
            if quote:
                quotes.add(quote)
        return quotes

    @staticmethod
    def _quote_fragment_patterns(quotes: set[str]) -> list[re.Pattern[str]]:
        patterns: list[re.Pattern[str]] = []
        for quote in sorted(quotes, key=len, reverse=True):
            escaped = re.escape(quote)
            patterns.append(re.compile(rf"(?<![A-Za-z0-9])/{escaped}(?![A-Za-z0-9])"))
            patterns.append(re.compile(rf"(?<![A-Za-z0-9]){escaped}/(?![A-Za-z0-9])"))
        return patterns

    @staticmethod
    def _kind(
        value: str,
        exchanges: set[str],
        pairs: set[str],
        compact_pairs: set[str],
        market_types: set[str],
    ) -> str | None:
        lowered = value.lower()
        if lowered in exchanges:
            return "exchange"
        if value in pairs or value.replace("/", "") in compact_pairs or PAIR_LITERAL.match(value):
            return "pair"
        if lowered in market_types:
            return "market type"
        return None

    @staticmethod
    def _docstring_ids(tree: ast.Module) -> set[int]:
        docstrings: set[int] = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                docstrings.add(id(node.body[0].value))
        return docstrings

    def check(self) -> list[str]:
        exchanges, pairs, market_types = self._configured_values()
        compact_pairs = {pair.replace("/", "") for pair in pairs}
        quote_patterns = self._quote_fragment_patterns(self._configured_quotes(pairs))
        paths = [*sorted(self.src_dir.rglob("*.py")), self.root / "start.py"]
        violations: list[str] = []
        for path in paths:
            if not path.exists():
                continue
            relative = path.relative_to(self.root).as_posix()
            values_exempt = relative in FILE_ALLOWLIST
            timeframe_exempt = relative in TIMEFRAME_ALLOWLIST
            if values_exempt and timeframe_exempt:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            docstrings = self._docstring_ids(tree)
            fragments = {
                id(fragment)
                for joined in ast.walk(tree)
                if isinstance(joined, ast.JoinedStr)
                for fragment in joined.values
                if isinstance(fragment, ast.Constant) and isinstance(fragment.value, str)
            }
            for node in ast.walk(tree):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                if id(node) in docstrings:
                    continue
                value = node.value
                if not values_exempt:
                    kind = self._kind(value, exchanges, pairs, compact_pairs, market_types)
                    if kind is not None and (relative, value) not in VALUE_ALLOWLIST:
                        violations.append(
                            f"{relative}:{node.lineno}: hardcoded {kind} {value!r} "
                            "must come from the configured value"
                        )
                        continue
                    if (
                        id(node) in fragments
                        and kind is None
                        and (relative, value) not in VALUE_ALLOWLIST
                        and any(pattern.search(value) for pattern in quote_patterns)
                    ):
                        violations.append(
                            f"{relative}:{node.lineno}: hardcoded quote fragment {value!r} "
                            "must come from the configured quote"
                        )
                        continue
                if not timeframe_exempt and value in TIMEFRAMES:
                    violations.append(
                        f"{relative}:{node.lineno}: timeframe literal {value!r} "
                        "must come from Config.TIMEFRAME"
                    )
        return violations


def main() -> int:
    violations = HardcodedValueChecker().check()
    if not violations:
        print(
            "no hardcoded exchange, pair, market-type, timeframe or quote-fragment "
            "values outside the allowlist"
        )
        return 0
    for violation in violations:
        print(violation)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

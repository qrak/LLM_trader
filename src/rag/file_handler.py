
import json
import os
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from src.logger.logger import Logger
from src.utils.data_utils import atomic_update_json, atomic_write_json

if TYPE_CHECKING:
    from src.config.loader import Config


class RagFileHandler:
    NEWS_FILE = "crypto_news.json"
    MARKET_DATA_DIR = "market_data"

    def __init__(
        self,
        logger: Logger,
        config: "Config",
        unified_parser=None,
        coin_names: Callable[[str], str | None] | None = None,
    ):


        self.logger = logger
        self.config = config
        self.coin_names = coin_names
        self.base_dir = self._resolve_base_dir()
        self.data_dir = os.path.join(self.base_dir, config.DATA_DIR)
        self.market_data_dir = os.path.join(self.data_dir, self.MARKET_DATA_DIR)
        self.news_file_path = os.path.join(self.data_dir, self.NEWS_FILE)
        self.tickers_file = os.path.join(self.data_dir, "known_tickers.json")

        config_dir = os.path.join(self.base_dir, "config")
        self.rag_priorities_file = os.path.join(config_dir, "rag_priorities.json")
        self._last_news_save_time = 0
        self.unified_parser = unified_parser

        self.setup_directories()

    def setup_directories(self):
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.market_data_dir, exist_ok=True)
        self.logger.debug("Initialized RAG file directories")

    def _resolve_base_dir(self) -> str:
        if getattr(sys, "frozen", False):
            return os.path.dirname(sys.executable)
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def load_json_file(self, file_path: str) -> dict | None:
        try:
            abs_path = os.path.realpath(file_path)
            abs_base_dir = os.path.realpath(self.base_dir)
            if os.path.commonpath([abs_path, abs_base_dir]) != abs_base_dir:
                self.logger.error("Path traversal attempt detected: %s", file_path)
                return None

            if os.path.exists(abs_path):
                with open(abs_path, encoding="utf-8") as f:
                    return json.load(f)
            return None
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading JSON file %s: %s", file_path, e)
            return None

    def save_json_file(self, file_path: str, data: dict):
        try:
            abs_path = os.path.realpath(file_path)
            abs_base_dir = os.path.realpath(self.base_dir)
            if os.path.commonpath([abs_path, abs_base_dir]) != abs_base_dir:
                self.logger.error("Path traversal attempt detected: %s", file_path)
                return

            atomic_write_json(abs_path, data, ensure_ascii=False)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving JSON file %s: %s", file_path, e)

    def filter_articles_by_age(self, articles: list[dict], max_age_seconds: float) -> list[dict]:

        current_timestamp = datetime.now(UTC).timestamp()
        cutoff_time = current_timestamp - max_age_seconds

        filtered_articles = []
        for art in articles:
            article_timestamp = self.unified_parser.format_utils.parse_timestamp(art.get("published_on", 0))  # type: ignore
            if article_timestamp > cutoff_time:
                filtered_articles.append(art)

        return filtered_articles

    def save_news_articles(self, articles: list[dict], force: bool = False):
        if not articles:
            return

        current_time = time.time()
        if not force and current_time - self._last_news_save_time < 1:
            self.logger.debug("Skipping news save, too soon after previous save")
            return

        self._last_news_save_time = current_time

        recent_articles = self.filter_articles_by_age(
            articles, max_age_seconds=int(self.config.RAG_NEWS_RETENTION_HOURS * 3600)
        )

        if not recent_articles:
            self.logger.debug("No recent articles to save")
            return

        try:
            recent_articles.sort(
                key=lambda x: self.unified_parser.format_utils.parse_timestamp(x.get("published_on", 0)),  # type: ignore
                reverse=True,
            )

            news_data = {
                "last_updated": datetime.now(UTC).isoformat(),
                "count": len(recent_articles),
                "articles": recent_articles
            }

            self.save_json_file(self.news_file_path, news_data)
            self.logger.debug("Saved %s recent news articles", len(recent_articles))

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving news articles: %s", e)

    def load_news_articles(self) -> list[dict]:
        try:
            data = self.load_json_file(self.news_file_path)

            if not data or "articles" not in data:
                self.logger.debug("No news articles found in file or empty file")
                return []

            articles = data.get("articles", [])
            retention_hours = self.config.RAG_NEWS_RETENTION_HOURS
            recent_articles = self.filter_articles_by_age(
                articles, max_age_seconds=int(retention_hours * 3600)
            )

            if len(recent_articles) < len(articles):
                self.logger.debug(
                    "Filtered out %s articles older than %s hours",
                    len(articles) - len(recent_articles),
                    retention_hours,
                )

            return recent_articles

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading news articles: %s", e)
            return []

    def load_fallback_articles(self, max_age_hours: float) -> list[dict]:

        try:
            data = self.load_json_file(self.news_file_path)

            if not data or "articles" not in data:
                return []

            articles = data.get("articles", [])
            fallback_articles = self.filter_articles_by_age(
                articles, max_age_seconds=max_age_hours * 3600
            )

            if fallback_articles:
                self.logger.debug("Using %s cached articles as fallback", len(fallback_articles))

            return fallback_articles

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading fallback news articles: %s", e)
            return []

    def load_known_tickers(self) -> list[str] | None:

        try:
            data = self.load_json_file(self.tickers_file) or {}
            mapping = data.get("symbol_name_map", {})
            return sorted({str(symbol).upper() for symbol in mapping if symbol})
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading known tickers: %s", e)
            return None

    def save_known_tickers(self, tickers: list[str]) -> None:

        requested = {
            str(ticker).upper()
            for ticker in tickers
            if ticker
        }

        def merge(current: dict | None) -> dict:
            data = current if isinstance(current, dict) else {}
            mapping = data.get("symbol_name_map", {}) if isinstance(data.get("symbol_name_map", {}), dict) else {}

            def stored_name(raw: object) -> str:
                return raw.strip().lower() if isinstance(raw, str) and raw.strip() else ""

            remaining = {
                str(symbol).upper(): stored_name(name)
                for symbol, name in mapping.items()
                if symbol and stored_name(name)
            }
            merged = dict(remaining)
            for ticker in requested:
                stored = remaining.get(ticker, "")
                placeholder = not stored or stored == ticker.lower()
                catalog = self.coin_names(ticker) if placeholder and self.coin_names else None
                if catalog:
                    merged[ticker] = catalog.strip().lower()
                elif stored:
                    merged[ticker] = stored
                else:
                    merged[ticker] = ticker.lower()
            data["symbol_name_map"] = {symbol: merged[symbol] for symbol in sorted(merged)}
            data.pop("tickers", None)
            return data

        abs_path = os.path.realpath(self.tickers_file)
        abs_base_dir = os.path.realpath(self.base_dir)
        if os.path.commonpath([abs_path, abs_base_dir]) != abs_base_dir:
            self.logger.error("Path traversal attempt detected: %s", self.tickers_file)
            return
        try:
            atomic_update_json(abs_path, merge, ensure_ascii=False)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving known tickers: %s", e)

    def load_symbol_name_map(self) -> dict[str, str]:

        try:
            data = self.load_json_file(self.tickers_file) or {}
            mapping = data.get("symbol_name_map", {})
            return {
                str(symbol).upper(): str(name).lower().strip()
                for symbol, name in mapping.items()
                if symbol and name
            }
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading symbol name map: %s", e)
            return {}

    def load_rag_priorities(self) -> dict | None:

        try:
            self.logger.debug("Loading RAG priorities from: %s", self.rag_priorities_file)
            self.logger.debug("File exists: %s", os.path.exists(self.rag_priorities_file))
            data = self.load_json_file(self.rag_priorities_file)
            if data:
                self.logger.debug("Loaded RAG priorities configuration")
                return data
            self.logger.warning("load_json_file returned None for %s", self.rag_priorities_file)
            return None
        except Exception as e:
            self.logger.error("Error loading RAG priorities: %s", e, exc_info=True)  # noqa: G201
            return None


import asyncio
from typing import Any

from src.logger.logger import Logger

from .article_processor import ArticleProcessor
from .file_handler import RagFileHandler
from .news_archive import NewsArchive
from .news_ingestion.schema_mapper import has_news_boilerplate, strip_news_boilerplate


class NewsManager:
    def __init__(
        self,
        logger: Logger,
        file_handler: RagFileHandler,
        article_processor: ArticleProcessor,
        news_client=None,
        session=None,
        news_archive: NewsArchive | None = None,
        *,
        min_body_chars: int,
    ):
        self.logger = logger
        self.file_handler = file_handler
        self.news_client = news_client
        self.session = session
        self.article_processor = article_processor
        self.news_archive = news_archive
        self.min_body_chars = int(min_body_chars)

        self.news_database: list[dict[str, Any]] = []


    async def load_cached_news(self) -> None:

        try:
            self.news_database = await asyncio.to_thread(self.file_handler.load_news_articles)
            self.logger.debug("Loaded %s cached news articles", len(self.news_database))
        except Exception:
            self.logger.exception("Error loading cached news")
            self.news_database = []

    async def fetch_fresh_news(self, known_crypto_tickers: set[str]) -> list[dict[str, Any]]:

        if self.news_client is None:
            self.logger.error("News client not initialized")
            return []

        try:
            raw = await self.news_client.fetch_news(
                session=self.session,
            )

            if not raw:
                self.logger.warning("No articles returned from news provider")
                return self._fallback()

            articles = self.news_client.filter_by_age(
                raw, max_age_hours=self.file_handler.config.RAG_NEWS_FETCH_MAX_AGE_HOURS
            )

            for article in articles:
                coins = self.article_processor.detect_coins_in_article(article, known_crypto_tickers)
                if coins:
                    article["detected_coins"] = list(coins)
                    article["detected_coins_str"] = "|".join(coins)

            self.logger.debug("Fetched %s recent news articles", len(articles))
            return articles

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching news: %s", e)
            return self._fallback()

    def update_news_database(self, new_articles: list[dict[str, Any]]) -> bool:

        if not new_articles:
            self.logger.debug("No new articles to process")
            return False

        retention_seconds = int(self.file_handler.config.RAG_NEWS_RETENTION_HOURS * 3600)
        recent = self.file_handler.filter_articles_by_age(new_articles, max_age_seconds=retention_seconds)
        min_body = self.min_body_chars
        url_to_existing: dict[str, dict[str, Any]] = {}
        existing_ids: set[str] = set()
        for article_item in self.news_database:
            url_val = article_item.get("url")
            if url_val:
                url_to_existing[url_val] = article_item
            aid = article_item.get("id")
            if aid:
                existing_ids.add(aid)

        unique: list = []
        body_updated = False
        for a in recent:
            url = a.get("url")
            if url:
                if url not in url_to_existing:
                    unique.append(a)
                else:
                    existing = url_to_existing[url]
                    new_body = strip_news_boilerplate(a.get("body", ""))
                    old_body = existing.get("body", "")
                    improves_short_body = len(old_body) < min_body and len(new_body) > len(old_body)
                    replaces_boilerplate = has_news_boilerplate(old_body) and len(new_body) >= min_body
                    if improves_short_body or replaces_boilerplate:
                        article_id = existing.get("id")
                        existing.update(a)
                        existing["body"] = new_body
                        existing.pop("jev", None)
                        if article_id:
                            existing["id"] = article_id
                        self._normalize(existing)
                        body_updated = True
            elif a.get("id") and a["id"] not in existing_ids:
                unique.append(a)

        if not unique and not body_updated:
            self.logger.debug("No new articles to add or only duplicates found")
            return False

        for article in unique:
            self._normalize(article)

        combined = self.news_database + unique
        combined.sort(key=self.article_processor.get_article_timestamp, reverse=True)
        self.news_database = self.file_handler.filter_articles_by_age(
            combined, max_age_seconds=retention_seconds
        )
        self.file_handler.save_news_articles(self.news_database, True)
        if self.news_archive is not None:
            self.news_archive.append(self.news_database)

        self.logger.debug("Updated news database with %s recent articles", len(self.news_database))
        return True

    def get_database_size(self) -> int:
        return len(self.news_database)


    def _fallback(self) -> list[dict[str, Any]]:
        articles = self.file_handler.load_fallback_articles(
            max_age_hours=self.file_handler.config.RAG_NEWS_FETCH_MAX_AGE_HOURS
        )
        if articles:
            self.logger.info("Using %s cached articles as fallback", len(articles))
        return articles

    def _normalize(self, article: dict[str, Any]) -> None:

        source_info = article.get("source_info")
        if source_info and source_info.get("name"):
            source_info["name"] = str(source_info["name"]).strip().lower()


from __future__ import annotations

import asyncio
import json
import re
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from src.logger.logger import Logger
from src.rag.scoring_policy import ArticleScore
from src.utils.profiler import profile_performance

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.platforms.coingecko import CoinGeckoAPI


@dataclass(frozen=True)
class RankingTrace:
    symbol: str
    query: str
    k: int
    max_tokens: int
    database: int
    ranked: list[tuple[int, float]]
    breakdowns: dict[int, ArticleScore]
    deduped: list[int]
    pool: list[int]
    shortlist: list[int]
    rendered: list[int]


class RagEngine:
    def __init__(
        self,
        logger: Logger,
        config: Config,
        coingecko_api: CoinGeckoAPI | None = None,
        news_manager=None,
        market_data_manager=None,
        index_manager=None,
        category_fetcher=None,
        category_processor=None,
        ticker_manager=None,
        context_builder=None,
        jev_news_classifier=None,
    ):



        self.logger = logger
        self.config = config

        self.news_manager = news_manager
        self.market_data_manager = market_data_manager
        self.index_manager = index_manager
        self.category_fetcher = category_fetcher
        self.category_processor = category_processor
        self.ticker_manager = ticker_manager
        self.context_builder = context_builder
        self.jev_news_classifier = jev_news_classifier

        self.coingecko_api = coingecko_api

        self.last_update: datetime | None = None

        self.update_interval = timedelta(hours=config.RAG_UPDATE_INTERVAL_HOURS)

        self._periodic_update_task: asyncio.Task[None] | None = None
        self._news_classification_task: asyncio.Task[None] | None = None
        self._news_classification_pending = False
        self._news_lock = threading.Lock()

        self._update_lock = asyncio.Lock()

        self._last_update_attempt: datetime | None = None
        self._minimum_retry_interval = timedelta(minutes=5)
        self._force_refresh_cooldown = timedelta(minutes=5)

        self._is_closed = False

        self._latest_article_urls: dict[str, str] = {}

    async def initialize(self) -> None:

        try:
            await self.ticker_manager.load_known_tickers()  # type: ignore[reportOptionalMemberAccess]

            await self._ensure_categories_updated()

            await self.news_manager.load_cached_news()  # type: ignore[reportOptionalMemberAccess]

            if self.news_manager.get_database_size() > 0:  # type: ignore[reportOptionalMemberAccess]
                self.last_update = datetime.now(UTC)
                self._build_indices()
                self.logger.debug("Loaded %s recent news articles", self.news_manager.get_database_size())  # type: ignore[reportOptionalMemberAccess]

            await self.ticker_manager.update_known_tickers(self.news_manager.news_database)  # type: ignore[reportOptionalMemberAccess]

            if self.news_manager.get_database_size() < 10:  # type: ignore[reportOptionalMemberAccess]
                await self.refresh_market_data()
                self.last_update = datetime.now(UTC)
            else:
                self._schedule_news_classification()
        except Exception:
            self.logger.exception("Error initializing RAG engine")

    def _build_indices(self) -> None:

        self.index_manager.build_indices(  # type: ignore[reportOptionalMemberAccess]
            self.news_manager.news_database,  # type: ignore[reportOptionalMemberAccess]
            self.ticker_manager.get_known_tickers(),  # type: ignore[reportOptionalMemberAccess]
        )

    async def _refresh_market_knowledge(self) -> bool:

        try:
            await self.refresh_market_data()
            self.last_update = datetime.now(UTC)
            return True
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to update market knowledge: %s", e)
            return False

    async def update_if_needed(self, force_update: bool = False) -> bool:

        self._last_update_attempt = datetime.now(UTC)
        async with self._update_lock:
            if not self.last_update:
                self.logger.debug("No previous update, refreshing market knowledge base")
                return await self._refresh_market_knowledge()

            time_since_update = datetime.now(UTC) - self.last_update
            if force_update and time_since_update < self._force_refresh_cooldown:
                self.logger.debug(
                    "Skipping forced market knowledge refresh: another market refreshed %.1fs ago",
                    time_since_update.total_seconds(),
                )
                return False
            if force_update or time_since_update > self.update_interval:
                reason = "forced update" if force_update else f"{time_since_update.total_seconds()/60:.1f} minutes since last update"
                self.logger.debug("Refreshing market knowledge: %s", reason)
                return await self._refresh_market_knowledge()

            try:
                categories_updated = await self._ensure_categories_updated()
                if categories_updated:
                    self._build_indices()
            except Exception as e:  # noqa: BLE001
                self.logger.error("Failed to update categories: %s", e)

            return False

    async def refresh_market_data(self) -> None:

        _, articles, _ = await asyncio.gather(
            self._ensure_categories_updated(),
            self._safe_fetch_news(),
            self._safe_update_market_overview(),
            return_exceptions=True
        )

        if isinstance(articles, list) and articles:
            updated = await asyncio.to_thread(self._update_news_database, articles)
            if updated:
                self._build_indices()
                self.logger.debug("News database updated; rebuilt indices")
        self._schedule_news_classification()

    def _update_news_database(self, articles: list) -> bool:
        with self._news_lock:
            return self.news_manager.update_news_database(articles)  # type: ignore[reportOptionalMemberAccess]

    def _schedule_news_classification(self) -> None:
        if self._is_closed or not self.jev_news_classifier or not self.news_manager:
            return
        if self._news_classification_task and not self._news_classification_task.done():
            self._news_classification_pending = True
            return
        self._news_classification_pending = False
        self._news_classification_task = asyncio.create_task(self._classify_news())

    async def _classify_news(self) -> None:
        if not self.jev_news_classifier or not self.news_manager:
            return
        retries = 0
        try:
            while True:
                with self._news_lock:
                    live = list(self.news_manager.news_database)
                    snapshot = [dict(article) for article in live]
                try:
                    remaining = sum(not isinstance(a.get("jev"), dict) for a in snapshot)
                    limit = min(remaining, self.jev_news_classifier.batch_limit)
                    if limit <= 0:
                        break
                    labelled = await self.jev_news_classifier.classify(snapshot)
                except asyncio.CancelledError:
                    self._merge_classified_news(live, snapshot)
                    raise
                except Exception as e:  # noqa: BLE001
                    self.logger.warning("Jev news classification failed: %s", e)
                else:
                    await asyncio.to_thread(self._merge_classified_news, live, snapshot)
                    if labelled == limit:
                        retries = 0
                        if remaining > limit:
                            continue
                    elif retries < 2:
                        await asyncio.sleep(2 ** retries)
                        retries += 1
                        continue
                if self._is_closed or not self._news_classification_pending:
                    break
                self._news_classification_pending = False
        finally:
            self._news_classification_task = None
            if self._news_classification_pending and not self._is_closed:
                self._news_classification_pending = False
                self._schedule_news_classification()

    def _merge_classified_news(
        self, live: list[dict[str, Any]], snapshot: list[dict[str, Any]]
    ) -> None:
        with self._news_lock:
            changed = False
            for article, labelled in zip(live, snapshot, strict=True):
                if not isinstance(labelled.get("jev"), dict):
                    continue
                if article.get("body") != labelled.get("body"):
                    continue
                article["jev"] = labelled["jev"]
                changed = True
            if changed:
                self._save_classified_news_locked()

    def _save_classified_news_locked(self) -> None:
        if not self.news_manager or not hasattr(self.news_manager, "file_handler"):
            return
        if not any(isinstance(article.get("jev"), dict) for article in self.news_manager.news_database):
            return
        try:
            self.news_manager.file_handler.save_news_articles(self.news_manager.news_database, True)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Saving Jev news labels failed: %s", e)

    async def _safe_fetch_news(self) -> list:

        try:
            return await self.news_manager.fetch_fresh_news(  # type: ignore[reportOptionalMemberAccess]
                self.ticker_manager.get_known_tickers()  # type: ignore[reportOptionalMemberAccess]
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching crypto news: %s", e)
            return []

    async def _safe_update_market_overview(self) -> None:

        try:
            await self.market_data_manager.update_market_overview_if_needed(  # type: ignore[reportOptionalMemberAccess]
                max_age_hours=self.config.RAG_MARKET_OVERVIEW_MAX_AGE_HOURS
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error updating market overview: %s", e)

    def _resolve_retrieval_limits(self, k: int | None, max_tokens: int | None) -> tuple[int, int]:

        resolved_k = k
        if resolved_k is None:
            resolved_k = self.config.RAG_NEWS_LIMIT

        resolved_max_tokens = max_tokens
        if resolved_max_tokens is None:
            resolved_max_tokens = self.config.RAG_ARTICLE_MAX_TOKENS * resolved_k

        return resolved_k, resolved_max_tokens

    def _dedupe_by_story(
        self, ranked: list[tuple[int, float]], database: list[dict[str, Any]]
    ) -> list[int]:

        kept: list[int] = []
        kept_stories: list[tuple[float, set[str]]] = []
        for idx, _score in ranked:
            article = database[idx]
            published = float(article.get("published_on") or 0.0)
            tokens = self._title_tokens(article.get("title", ""))
            if any(
                abs(published - other_published) <= 7200
                and len(tokens & other_tokens) >= 4
                and self._jaccard(tokens, other_tokens) >= 0.4
                for other_published, other_tokens in kept_stories
            ):
                continue
            kept.append(idx)
            kept_stories.append((published, tokens))
        return kept

    @staticmethod
    def _title_tokens(title: Any) -> set[str]:

        return {word for word in re.findall(r"[a-z0-9]+", str(title).lower()) if len(word) >= 3}

    @staticmethod
    def _jaccard(left: set[str], right: set[str]) -> float:

        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)

    def _expand_candidate_indices_for_symbol(
        self,
        symbol: str,
        k: int,
        relevant_indices: list[int],
        scored: set[int],
    ) -> list[int]:

        if not symbol or len(relevant_indices) >= k:
            return relevant_indices

        coin = self.category_processor.extract_base_coin(symbol)  # type: ignore[reportOptionalMemberAccess]
        coin_indices = self.index_manager.search_by_coin(coin)  # type: ignore[reportOptionalMemberAccess]
        for idx in coin_indices:
            if (
                idx not in relevant_indices
                and idx not in scored
                and self._is_fresh(self.news_manager.news_database[idx])  # type: ignore[reportOptionalMemberAccess]
            ):
                relevant_indices.append(idx)
                if len(relevant_indices) >= k * 10:
                    break

        return relevant_indices

    def _is_fresh(self, article: dict[str, Any]) -> bool:

        age = datetime.now(UTC).timestamp() - float(article.get("published_on") or 0.0)
        return -300 <= age < self.config.RAG_NEWS_RETENTION_HOURS * 3600

    def build_context_query(self, symbol: str, ticker: dict[str, Any] | None = None) -> str:

        base_coin = symbol
        if self.category_processor:
            base_coin = self.category_processor.extract_base_coin(symbol).upper()
        elif "/" in symbol:
            base_coin = symbol.split("/")[0].upper()
        else:
            base_coin = symbol.upper()

        coin_name = base_coin.lower()
        if self.context_builder:
            coin_name = self.context_builder.symbol_name_map.get(base_coin, coin_name)

        return f"{coin_name} price {self._market_state_phrase(ticker)}"

    @staticmethod
    def _market_state_phrase(ticker: dict[str, Any] | None) -> str:

        change = float((ticker or {}).get("percentage") or 0.0)
        if change <= -3.0:
            return "selloff liquidation crash"
        if change <= -1.0:
            return "decline pullback"
        if change >= 3.0:
            return "rally breakout"
        if change >= 1.0:
            return "rebound gains"
        return "range consolidation"

    @profile_performance
    async def retrieve_context(self, query: str, symbol: str, k: int | None = None,
                               max_tokens: int | None = None) -> str:

        k, max_tokens = self._resolve_retrieval_limits(k, max_tokens)

        if self.news_manager.get_database_size() == 0:  # type: ignore[reportOptionalMemberAccess]
            self.logger.warning("News database is empty")
            return ""

        try:
            rebuild_indices = await self._ensure_categories_updated()
            if rebuild_indices:
                self._build_indices()

            if not self.last_update or datetime.now(UTC) - self.last_update > timedelta(minutes=30):
                if (not self._last_update_attempt
                        or datetime.now(UTC) - self._last_update_attempt > self._minimum_retry_interval):
                    await self.update_if_needed()
                else:
                    self.logger.debug("Skipping redundant retrieve-path update — last attempt was within backoff window")

            scores, breakdowns = await self.context_builder.keyword_search(  # type: ignore[reportOptionalMemberAccess]
                query, self.news_manager.news_database, symbol,  # type: ignore[reportOptionalMemberAccess]
                self.category_processor.category_word_map,  # type: ignore[reportOptionalMemberAccess]
                self.category_processor.important_categories  # type: ignore[reportOptionalMemberAccess]
            )
            deduped = self._dedupe_by_story(scores, self.news_manager.news_database)  # type: ignore[reportOptionalMemberAccess]
            relevant_indices = deduped[:k*10]
            scores_dict = {idx: score for idx, score in scores}

            relevant_indices = self._expand_candidate_indices_for_symbol(symbol, k, relevant_indices, set(scores_dict))

            context_text, total_tokens = self.context_builder.add_articles_to_context(  # type: ignore[reportOptionalMemberAccess]
                relevant_indices, self.news_manager.news_database, max_tokens, k, scores_dict  # type: ignore[reportOptionalMemberAccess]
            )
            self._latest_article_urls = self.context_builder.get_latest_article_urls()  # type: ignore[reportOptionalMemberAccess]
            self.logger.debug("Retrieved context with %s tokens", total_tokens)

            if breakdowns:
                shortlist, rendered = self.context_builder.get_last_selection()  # type: ignore[reportOptionalMemberAccess]
                self._log_ranking(RankingTrace(
                    symbol=symbol,
                    query=query,
                    k=k,
                    max_tokens=max_tokens,
                    database=self.news_manager.get_database_size(),  # type: ignore[reportOptionalMemberAccess]
                    ranked=scores,
                    breakdowns=breakdowns,
                    deduped=deduped,
                    pool=relevant_indices,
                    shortlist=shortlist,
                    rendered=rendered,
                ))

            return context_text
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error retrieving context: %s", e)
            self._latest_article_urls = {}
            return ""

    def _log_ranking(self, trace: RankingTrace) -> None:

        database = self.news_manager.news_database  # type: ignore[reportOptionalMemberAccess]
        scores = dict(trace.ranked)
        rendered_set = set(trace.rendered)
        shortlist_set = set(trace.shortlist)
        pool_set = set(trace.pool)
        deduped_set = set(trace.deduped)
        ranks = {index: position + 1 for position, (index, _score) in enumerate(trace.ranked)}

        statuses: dict[int, str] = {}
        for index in sorted(set(trace.breakdowns) | pool_set):
            if index in rendered_set:
                statuses[index] = "rendered"
            elif index in scores:
                if index in shortlist_set:
                    statuses[index] = "shortlisted_not_rendered"
                elif index in pool_set:
                    statuses[index] = "not_shortlisted"
                elif index in deduped_set:
                    statuses[index] = "outside_pool"
                else:
                    statuses[index] = "story_duplicate"
            else:
                statuses[index] = "backfill" if index in pool_set else "nonpositive"

        entries = [
            {
                "index": index,
                "id": database[index].get("id"),
                "title": " ".join(str(database[index].get("title") or "").split())[:120],
                "published": database[index].get("published_on"),
                "rank": ranks.get(index),
                "status": statuses[index],
                "score": asdict(trace.breakdowns[index]) if index in trace.breakdowns else None,
            }
            for index in sorted(statuses)
        ]
        rendered = [entry for entry in entries if entry["status"] == "rendered"][:10]
        ranked = sorted(
            (entry for entry in entries if entry["rank"] is not None and entry["status"] != "rendered"),
            key=lambda entry: entry["rank"],
        )[:10]
        cold = [entry for entry in entries if entry["rank"] is None][:5]

        self.logger.debug(
            "RAG ranking %s",
            json.dumps(
                {
                    "symbol": trace.symbol,
                    "query": trace.query,
                    "k": trace.k,
                    "max_tokens": trace.max_tokens,
                    "database": trace.database,
                    "ranked": len(trace.ranked),
                    "stages": {
                        "deduped": len(trace.deduped),
                        "pool": len(trace.pool),
                        "shortlist": len(trace.shortlist),
                        "rendered": len(trace.rendered),
                    },
                    "articles": rendered + ranked + cold,
                },
                ensure_ascii=False,
                default=str,
            ),
            extra={"skip_live_stream": True},
        )

    def get_news_cache_snapshot(self, limit: int | None = None) -> list[dict[str, Any]]:

        if not self.news_manager:
            return []

        articles = self.news_manager.news_database
        if limit is not None and limit > 0:
            articles = articles[:limit]

        return [dict(article) for article in articles]

    def get_latest_article_urls_snapshot(self) -> dict[str, str]:

        return dict(self._latest_article_urls)

    async def get_market_overview(self) -> dict[str, Any] | None:

        try:
            if self.market_data_manager:
                 await self.market_data_manager.update_market_overview_if_needed(
                     max_age_hours=self.config.RAG_MARKET_OVERVIEW_READ_MAX_AGE_HOURS
                 )
                 return self.market_data_manager.get_current_overview()

            return None
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error getting market overview: %s", e)
            return None

    async def close(self) -> None:

        if self._is_closed:
            return

        self._is_closed = True

        if self._periodic_update_task and not self._periodic_update_task.done():
            self.logger.debug("Cancelling periodic update task")
            self._periodic_update_task.cancel()
            try:
                await self._periodic_update_task
            except asyncio.CancelledError:
                pass

        if self._news_classification_task and not self._news_classification_task.done():
            self._news_classification_task.cancel()
            try:
                await self._news_classification_task
            except asyncio.CancelledError:
                pass

        if self.coingecko_api:
            try:
                await self.coingecko_api.close()
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error closing CoinGecko API client: %s", e)

        self.logger.info("RAG Engine resources released")

    async def _ensure_categories_updated(self, force_refresh: bool = False) -> bool:

        try:
            categories = await self.category_fetcher.fetch_categories(force_refresh)  # type: ignore[reportOptionalMemberAccess]
            if categories:
                self.category_processor.process_api_categories(categories)  # type: ignore[reportOptionalMemberAccess]
                return True
            return False
        except Exception:
            self.logger.exception("Error ensuring categories updated")
            return False


import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from src.analyzer.formatters.ohlcv_formatter import truncate_ohlcv_section
from src.utils.token_counter import CostStorage

NEWS_FILES = ("crypto_news.json", "news_cache/recent_news.json")
NEWS_CACHE_TTL_SECONDS = 3600.0
NEWS_ERROR_CACHE_TTL_SECONDS = 10.0

class MonitorRouter:
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(self, config, logger, dashboard_state, analysis_engine, rag_engine, cost_storage: CostStorage | None):
        self.router = APIRouter(prefix="/api/monitor", tags=["monitor"])
        self.config = config
        self.logger = logger
        self.dashboard_state = dashboard_state
        self.analysis_engine = analysis_engine
        self.rag_engine = rag_engine
        self.cost_storage = cost_storage
        self._news_tasks: dict[str, asyncio.Task[list[dict[str, Any]]]] = {}

        self.router.add_api_route("/last_prompt", self.get_last_prompt, methods=["GET"])
        self.router.add_api_route("/last_response", self.get_last_response, methods=["GET"])
        self.router.add_api_route("/costs", self.get_api_costs, methods=["GET"])
        self.router.add_api_route("/news", self.get_news, methods=["GET"])
        self.router.add_api_route("/health", self.get_health, methods=["GET"])

    def _load_prev_response_sync(self) -> dict[str, Any]:

        data_dir = self.config.DATA_DIR
        path = Path(data_dir) / "trading" / "previous_response.json"
        if path.exists():
            try:
                with open(path, encoding="utf-8") as file:
                    return json.load(file)
            except Exception:
                self.logger.error("Error loading previous response", exc_info=True)  # noqa: G201
        return {}

    def _load_system_prompt_sync(self) -> str | None:

        path = Path(self.config.DATA_DIR) / "trading" / "system_prompt.json"
        if path.exists():
            try:
                with open(path, encoding="utf-8") as file:
                    return json.load(file).get("system_prompt") or None
            except Exception:
                self.logger.error("Error loading the system prompt", exc_info=True)  # noqa: G201
        return None

    async def get_last_prompt(self) -> dict[str, Any]:

        if self.analysis_engine and self.analysis_engine.last_generated_prompt:
            system_prompt = self.analysis_engine.last_generated_system_prompt
            return {
                "prompt": truncate_ohlcv_section(self.analysis_engine.last_generated_prompt),
                "system_prompt": system_prompt if isinstance(system_prompt, str) else None,
                "source": "memory",
                "timestamp": self.analysis_engine.last_prompt_timestamp,
                "metadata": self.analysis_engine.last_prompt_metadata,
                "lint": self.analysis_engine.last_prompt_lint,
            }
        data = await asyncio.to_thread(self._load_prev_response_sync)
        prompt = data.get("prompt")
        if prompt:
            return {
                "prompt": truncate_ohlcv_section(prompt),
                "system_prompt": await asyncio.to_thread(self._load_system_prompt_sync),
                "source": "disk",
                "timestamp": data.get("timestamp", "unknown")
            }
        return {"prompt": "No prompt generated yet.", "source": None}

    async def get_last_response(self) -> dict[str, Any]:

        if self.analysis_engine and self.analysis_engine.last_llm_response:
            return {
                "response": self.analysis_engine.last_llm_response,
                "source": "memory",
                "timestamp": self.analysis_engine.last_response_timestamp,
                "validation": self.analysis_engine.last_response_validation,
            }
        data = await asyncio.to_thread(self._load_prev_response_sync)
        if data:
            response = data.get("response", {})
            text_analysis = response.get("text_analysis", "No analysis available")
            return {
                "response": text_analysis,
                "source": "disk",
                "timestamp": data.get("timestamp"),
                "indicators": {k: v for k, v in response.items() if k != "text_analysis"}
            }
        return {"response": "No response received yet."}

    async def get_api_costs(self) -> dict[str, Any]:

        cached = self.dashboard_state.get_cached("costs", ttl_seconds=30.0)
        if cached:
            return cached
        storage = self.cost_storage
        costs_by_provider = {
            provider: storage.get_provider_costs(provider).total_cost if storage is not None else 0.0
            for provider in CostStorage.PROVIDERS
        }
        total = sum(costs_by_provider.values())
        result = {
            "costs_by_provider": costs_by_provider,
            "total_session_cost": total,
            "last_request_cost": None,
            "formatted_total": f"${total:.6f}" if total > 0 else "Free"
        }
        self.dashboard_state.set_cached("costs", result)
        return result


    def _read_news_file_sync(self, file_path: Path) -> list:

        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
            return data.get("articles", data)

    async def get_news(self, preview: bool = False) -> dict[str, Any]:
        cached = self.dashboard_state.get_cached("news", ttl_seconds=NEWS_CACHE_TTL_SECONDS)
        if cached is not None and (
            cached or self.dashboard_state.get_cached("news", ttl_seconds=NEWS_ERROR_CACHE_TTL_SECONDS) is not None
        ):
            return self._news_payload(cached, preview)
        task = self._news_tasks.get("news")
        if task is None or task.done():
            task = asyncio.create_task(self._load_news())
            self._news_tasks["news"] = task
        articles = await asyncio.shield(task)
        return self._news_payload(articles, preview)

    async def _load_news(self) -> list[dict[str, Any]]:
        articles = []
        try:
            if self.rag_engine:
                articles = self.rag_engine.get_news_cache_snapshot()
        except Exception:
            self.logger.exception("Failed to load news from RAG")
        if not articles:
            data_dir = self.config.DATA_DIR
            for news_path in NEWS_FILES:
                news_file = Path(data_dir) / news_path
                if news_file.exists():
                    try:
                        parsed_articles = await asyncio.to_thread(self._read_news_file_sync, news_file)
                        articles = parsed_articles
                        if articles:
                            break
                    except Exception:
                        self.logger.error("Failed to load news from %s", news_path, exc_info=True)  # noqa: G201
        self.dashboard_state.set_cached("news", articles)
        return articles

    @staticmethod
    def _news_payload(articles: list[dict[str, Any]], preview: bool) -> dict[str, Any]:
        if not preview:
            return {"articles": articles, "count": len(articles)}
        fields = (
            "title", "url", "guid", "published_on", "publishedOn", "source_info",
            "source", "detected_coins", "categories", "tags",
        )
        previews = []
        for article in articles[:30]:
            item = {key: article[key] for key in fields if key in article}
            item["body"] = (article.get("body") or article.get("summary") or "")[:301]
            previews.append(item)
        return {"articles": previews, "count": len(articles)}

    async def get_health(self) -> dict[str, Any]:

        return {
            "status": "ok",
            "timestamp": datetime.now(UTC).isoformat(),
        }

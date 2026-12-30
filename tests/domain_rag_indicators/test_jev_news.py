from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.rag.jev_news_classifier import JevNewsClassifier
from src.rag.rag_engine import RagEngine
from src.rag.scoring_policy import ArticleScoringPolicy

Content = namedtuple("Content", ["title", "body", "categories", "tags", "detected_coins"])


class FakeJevResponse:
    def __init__(self, answers: dict[str, Any], model: str = "typesafe/jev-1.14"):
        self.answers = answers
        self.model = model
        self.input_tokens = 120
        self.output_tokens = 20
        self.cost_usd = 0.001
        self.latency_ms = 42

    def noul(self, name: str) -> float | None:
        return self.answers.get(name)

    def choice(self, name: str) -> str | None:
        value = self.answers.get(name)
        return value if isinstance(value, str) else None

    def choice_confidence(self, name: str) -> float | None:
        return 0.9 if name in self.answers else None

    def choice_probabilities(self, name: str) -> dict[str, float]:
        value = self.choice(name)
        return {value: 0.9} if value else {}

    def score(self, name: str) -> float | None:
        value = self.answers.get(name)
        return float(value) if value is not None else None

    def score_confidence(self, name: str) -> float | None:
        return 0.8 if name in self.answers else None


class FakeJevClient:
    def __init__(self, error_at: int | None = None):
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self.error_at = error_at

    async def ask(self, state: Any, questions: dict[str, Any]) -> FakeJevResponse:
        self.calls.append((state, questions))
        if self.error_at is not None and len(self.calls) - 1 == self.error_at:
            raise RuntimeError("jev down")
        return FakeJevResponse({
            "relevant": 0.8,
            "event_type": "regulation",
            "sentiment": "bearish",
            "materiality": 2.0,
            "novelty": 0.6,
        })


def make_article(index: int, body: str = "body " * 1000) -> dict[str, Any]:
    return {
        "id": f"article-{index}",
        "url": f"https://example.com/{index}",
        "title": f"Article {index}",
        "body": body,
        "categories": "regulation",
        "published_on": 1700000000.0,
        "source_info": {"name": "coindesk"},
        "detected_coins_str": "BTC",
    }


@pytest.mark.asyncio
async def test_classify_stores_jev_and_appends_journal(tmp_path: Path):
    client = FakeJevClient()
    journal = tmp_path / "logs" / "jev_news.jsonl"
    classifier = JevNewsClassifier(
        MagicMock(), client, journal, "typesafe/jev-1.14", max_body_chars=50
    )
    articles = [make_article(1), make_article(2)]

    classified = await classifier.classify(articles)

    assert classified == 2
    state, questions = client.calls[0]
    assert state["article_id"] == "article-1"
    assert state["source"] == "coindesk"
    assert state["detected_coins"] == "BTC"
    assert len(state["body"]) == 50
    assert set(questions) == {"relevant", "event_type", "sentiment", "materiality", "novelty"}
    assert set(questions["event_type"]["criteria"]) == {
        "regulation", "security_exploit", "listing_delisting", "fundamental",
        "macro", "price_commentary", "rumor", "other",
    }
    assert set(questions["sentiment"]["criteria"]) == {"bullish", "bearish", "neutral", "mixed"}
    assert questions["materiality"]["type"] == "score"
    assert len(questions["materiality"]["criteria"]) == 4

    jev = articles[0]["jev"]
    assert jev == {
        "model": "typesafe/jev-1.14",
        "relevant": 0.8,
        "event_type": "regulation",
        "event_type_confidence": 0.9,
        "event_type_probabilities": {"regulation": 0.9},
        "sentiment": "bearish",
        "sentiment_confidence": 0.9,
        "sentiment_probabilities": {"bearish": 0.9},
        "materiality": 2.0,
        "materiality_confidence": 0.8,
        "novelty": 0.6,
        "input_tokens": 120,
        "cost_usd": 0.001,
        "latency_ms": 42,
    }

    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(records) == 2
    record = records[0]
    assert record["article_id"] == "article-1"
    assert record["url"] == "https://example.com/1"
    assert record["title"] == "Article 1"
    assert record["model"] == "typesafe/jev-1.14"
    assert record["answers"]["event_type"] == "regulation"
    assert record["input_tokens"] == 120
    assert record["cost_usd"] == 0.001
    assert record["latency_ms"] == 42
    assert record["error"] is None
    assert record["ts"]


@pytest.mark.asyncio
async def test_classify_respects_limit_batch_and_skips_classified(tmp_path: Path):
    client = FakeJevClient()
    classifier = JevNewsClassifier(MagicMock(), client, tmp_path / "j.jsonl", "m", batch_limit=2)
    articles = [make_article(i) for i in range(5)]

    assert await classifier.classify(articles, limit=0) == 0
    assert await classifier.classify(articles, limit=10) == 2
    assert [a.get("jev") is not None for a in articles] == [True, True, False, False, False]
    assert await classifier.classify(articles) == 2
    assert [a.get("jev") is not None for a in articles] == [True, True, True, True, False]
    assert len(client.calls) == 4


@pytest.mark.asyncio
async def test_first_error_stops_batch_and_leaves_rest_unclassified(tmp_path: Path):
    logger = MagicMock()
    journal = tmp_path / "j.jsonl"
    classifier = JevNewsClassifier(logger, FakeJevClient(error_at=1), journal, "m")
    articles = [make_article(1), make_article(2), make_article(3)]

    classified = await classifier.classify(articles)

    assert classified == 1
    assert articles[0]["jev"]["relevant"] == 0.8
    assert "jev" not in articles[1]
    assert "jev" not in articles[2]
    logger.warning.assert_called_once()
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(records) == 2
    assert records[1]["error"] == "jev down"
    assert records[1]["answers"] is None


@pytest.mark.asyncio
async def test_none_client_is_noop(tmp_path: Path):
    journal = tmp_path / "j.jsonl"
    classifier = JevNewsClassifier(MagicMock(), None, journal, "m")
    articles = [make_article(1)]

    assert await classifier.classify(articles) == 0
    assert "jev" not in articles[0]
    assert not journal.exists()


@pytest.mark.parametrize(
    ("jev", "expected"),
    [
        (None, 1.0),
        (
            {"relevant": 0.5, "novelty": 0.5, "materiality": 0.0, "event_type": "rumor", "event_type_confidence": 0.9},
            0.5625,
        ),
        (
            {"relevant": 1.0, "novelty": 1.0, "materiality": 3.0, "event_type": "regulation", "event_type_confidence": 0.6},
            2.0,
        ),
        (
            {"relevant": 0.0, "novelty": 0.0, "materiality": 0.0, "event_type": "price_commentary", "event_type_confidence": 0.9},
            0.25,
        ),
        (
            {"relevant": 0.5, "novelty": 0.5, "materiality": 1.5, "event_type": "regulation", "event_type_confidence": 0.59},
            0.875,
        ),
    ],
)
def test_jev_multiplier_formula_and_clamps(jev: dict[str, Any] | None, expected: float):
    article = {} if jev is None else {"jev": jev}
    assert ArticleScoringPolicy.calculate_jev_multiplier(article) == pytest.approx(expected)


def test_scoring_policy_folds_jev_multiplier_into_score():
    config = SimpleNamespace(
        RAG_NEWS_SOURCE_WEIGHTS={"coindesk": 1.0},
        RAG_DENSITY_PENALTY_THRESHOLD=10,
        RAG_DENSITY_PENALTY_MULTIPLIER=0.5,
        RAG_DENSITY_BOOST_THRESHOLD=10000,
        RAG_DENSITY_BOOST_MULTIPLIER=1.0,
        RAG_NEWS_RETENTION_HOURS=24,
    )
    policy = ArticleScoringPolicy(config)
    content = Content("bitcoin regulation", "bitcoin news body", "regulation", "", "btc")
    base_article = {"body": "bitcoin news body", "source_info": {"name": "coindesk"}}
    jev_article = {
        **base_article,
        "jev": {"relevant": 1.0, "novelty": 1.0, "materiality": 3.0, "event_type": "macro", "event_type_confidence": 0.8},
    }
    kwargs = {
        "content": content,
        "keywords": {"bitcoin"},
        "coin": None,
        "current_time": 2000000000.0,
        "relevant_categories": [],
        "important_categories": set(),
        "pub_time": 2000000000.0,
    }

    baseline = policy.calculate_article_relevance(article=base_article, **kwargs)
    boosted = policy.calculate_article_relevance(article=jev_article, **kwargs)

    assert baseline.jev_multiplier == 1.0
    assert boosted.jev_multiplier == 2.0
    assert boosted.score == pytest.approx(baseline.score * boosted.jev_multiplier)


class FakeNewsManager:
    def __init__(self, articles: list[dict[str, Any]], fresh: list[dict[str, Any]] | None = None):
        self.news_database = articles
        self.fresh = fresh or []
        self.saved: list[tuple[int, bool]] = []
        self.file_handler = SimpleNamespace(
            save_news_articles=lambda items, force=False: self.saved.append((len(items), force))
        )

    async def load_cached_news(self) -> None:
        return None

    def get_database_size(self) -> int:
        return len(self.news_database)

    def update_news_database(self, articles: list[dict[str, Any]]) -> bool:
        self.news_database.extend(articles)
        return bool(articles)

    async def fetch_fresh_news(self, tickers: dict[str, Any]) -> list[dict[str, Any]]:
        return self.fresh


def make_engine(news_manager: FakeNewsManager, classifier: JevNewsClassifier) -> RagEngine:
    ticker_manager = MagicMock()
    ticker_manager.load_known_tickers = AsyncMock()
    ticker_manager.update_known_tickers = AsyncMock()
    ticker_manager.get_known_tickers = MagicMock(return_value={})
    category_fetcher = MagicMock()
    category_fetcher.fetch_categories = AsyncMock(return_value=None)
    market_data_manager = MagicMock()
    market_data_manager.update_market_overview_if_needed = AsyncMock()
    return RagEngine(
        logger=MagicMock(),
        config=SimpleNamespace(
            RAG_UPDATE_INTERVAL_HOURS=4,
            RAG_MARKET_OVERVIEW_MAX_AGE_HOURS=24,
            RAG_NEWS_RETENTION_HOURS=24,
        ),
        news_manager=news_manager,
        market_data_manager=market_data_manager,
        index_manager=MagicMock(),
        category_fetcher=category_fetcher,
        category_processor=MagicMock(),
        ticker_manager=ticker_manager,
        jev_news_classifier=classifier,
    )


@pytest.mark.asyncio
async def test_rag_engine_classifies_cached_news_on_initialize(tmp_path: Path):
    client = FakeJevClient()
    articles = [make_article(i) for i in range(10)]
    news_manager = FakeNewsManager(articles)
    classifier = JevNewsClassifier(MagicMock(), client, tmp_path / "j.jsonl", "m")
    engine = make_engine(news_manager, classifier)

    await engine.initialize()
    await engine._news_classification_task

    assert len(client.calls) == 10
    assert all("jev" in article for article in articles)
    assert news_manager.saved == [(10, True)]


@pytest.mark.asyncio
async def test_rag_engine_classifies_refreshed_news(tmp_path: Path):
    client = FakeJevClient()
    fresh = [make_article(99)]
    news_manager = FakeNewsManager([], fresh=fresh)
    classifier = JevNewsClassifier(MagicMock(), client, tmp_path / "j.jsonl", "m")
    engine = make_engine(news_manager, classifier)

    await engine.refresh_market_data()
    await engine._news_classification_task

    assert len(client.calls) == 1
    assert "jev" in news_manager.news_database[0]
    assert news_manager.saved == [(1, True)]


@pytest.mark.asyncio
async def test_rag_engine_drops_label_when_body_changes_during_classification(tmp_path: Path):
    articles = [make_article(1)]

    class BodyChangingClient(FakeJevClient):
        async def ask(self, state: Any, questions: dict[str, Any]) -> FakeJevResponse:
            articles[0]["body"] = "changed during classification"
            return await super().ask(state, questions)

    classifier = JevNewsClassifier(
        MagicMock(), BodyChangingClient(), tmp_path / "j.jsonl", "m"
    )
    engine = make_engine(FakeNewsManager(articles), classifier)

    await engine.initialize()
    await engine._news_classification_task

    assert "jev" not in articles[0]


@pytest.mark.asyncio
async def test_news_backlog_drains_after_transient_error(tmp_path, monkeypatch):
    client = FakeJevClient(error_at=1)
    articles = [make_article(i) for i in range(60)]
    classifier = JevNewsClassifier(MagicMock(), client, tmp_path / "j.jsonl", "m")
    engine = make_engine(FakeNewsManager(articles), classifier)
    delay = AsyncMock()
    monkeypatch.setattr("src.rag.rag_engine.asyncio.sleep", delay)
    await engine.initialize()
    await engine._news_classification_task
    assert all("jev" in item for item in articles)
    assert len(client.calls) == 61
    delay.assert_awaited_once()


def test_news_update_persists_immediately_after_label_save(tmp_path, monkeypatch):
    from src.rag.file_handler import RagFileHandler
    from src.rag.news_manager import NewsManager

    monkeypatch.setattr(RagFileHandler, "_resolve_base_dir", lambda *args: str(tmp_path))
    parser = MagicMock()
    parser.format_utils.parse_timestamp.return_value = 4102444800.0
    files = RagFileHandler(
        MagicMock(),
        MagicMock(DATA_DIR="data", RAG_NEWS_RETENTION_HOURS=24, RAG_NEWS_FETCH_MAX_AGE_HOURS=72),
        parser,
    )
    processor = MagicMock()
    processor.get_article_timestamp.return_value = 4102444800.0
    manager = NewsManager(MagicMock(), files, processor, min_body_chars=50)
    manager.news_database = [dict(make_article(1), jev={"relevant": 0.9})]
    files.save_news_articles(manager.news_database, True)
    assert len(files.load_news_articles()) == 1
    assert manager.update_news_database([make_article(2)])
    assert {item["id"] for item in files.load_news_articles()} == {"article-1", "article-2"}


def test_news_manager_clears_jev_when_body_is_replaced():
    from src.rag.news_manager import NewsManager

    file_handler = MagicMock()
    file_handler.filter_articles_by_age.side_effect = lambda articles, max_age_seconds: articles
    processor = MagicMock()
    processor.get_article_timestamp.return_value = 1700000000.0
    manager = NewsManager(MagicMock(), file_handler, processor, min_body_chars=50)
    existing = {
        "id": "a", "url": "https://example.com/a", "title": "A",
        "body": "short", "jev": {"relevant": 0.9},
    }
    manager.news_database = [existing]
    refreshed = {
        "id": "a", "url": "https://example.com/a", "title": "A",
        "body": "long " * 20, "jev": {"relevant": 0.1},
    }

    assert manager.update_news_database([refreshed]) is True
    assert "jev" not in existing
    assert existing["body"].startswith("long")

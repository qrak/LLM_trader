from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.logger.logger import Logger
    from src.utils.jev_client import JevClient

EVENT_TYPES: dict[str, str] = {
    "regulation": "Regulatory, legal or policy action affecting the market or an asset",
    "security_exploit": "Hack, exploit, breach, bridge drain or security incident",
    "listing_delisting": "Exchange listing, delisting, trading pair or custody change",
    "fundamental": "Company, protocol, tokenomics or adoption news",
    "macro": "Macroeconomic, rates, inflation, geopolitics or broad market event",
    "price_commentary": "Price move recap, prediction or technical analysis with no new event",
    "rumor": "Unconfirmed report or speculation",
    "other": "Anything that does not fit another event type",
}

SENTIMENTS: dict[str, str] = {
    "bullish": "Positive for the affected assets",
    "bearish": "Negative for the affected assets",
    "neutral": "No clear direction",
    "mixed": "Both positive and negative aspects",
}

QUESTIONS: dict[str, Any] = {
    "relevant": {
        "type": "noul",
        "instructions": "Is this news article relevant to crypto market trading decisions?",
    },
    "event_type": {
        "type": "choice",
        "instructions": "What is the primary event type of this article?",
        "criteria": EVENT_TYPES,
    },
    "sentiment": {
        "type": "choice",
        "instructions": "What is the article's sentiment for the affected crypto assets?",
        "criteria": SENTIMENTS,
    },
    "materiality": {
        "type": "score",
        "instructions": "How material is this news for crypto trading decisions?",
        "criteria": [
            "Noise, no trading impact",
            "Minor relevance, low impact",
            "Significant, likely to move prices or sentiment",
            "Urgent, major immediate market impact",
        ],
    },
    "novelty": {
        "type": "noul",
        "instructions": "Does this article report something new rather than repeating known news?",
    },
}


class JevNewsClassifier:
    def __init__(
        self,
        logger: Logger,
        client: JevClient | None,
        journal_path: Path,
        model: str,
        max_body_chars: int = 3000,
        batch_limit: int = 25,
    ) -> None:
        self.logger = logger
        self.client = client
        self.journal_path = Path(journal_path)
        self.model = model
        self.max_body_chars = max_body_chars
        self.batch_limit = batch_limit

    async def classify(self, articles: list[dict[str, Any]], limit: int | None = None) -> int:
        if self.client is None or not articles:
            return 0
        cap = self.batch_limit if limit is None else min(limit, self.batch_limit)
        if cap <= 0:
            return 0

        pending = [article for article in articles if not isinstance(article.get("jev"), dict)][:cap]
        classified = 0
        for article in pending:
            state = self._build_state(article)
            try:
                response = await self.client.ask(state, QUESTIONS)
                jev = self._build_result(response)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "Jev news classification failed; leaving remaining articles unclassified: %s",
                    exc,
                )
                self._append_journal(article, answers=None, input_tokens=0, cost_usd=None, latency_ms=0, error=str(exc))
                break

            article["jev"] = jev
            self._append_journal(
                article,
                answers=response.answers,
                input_tokens=response.input_tokens,
                cost_usd=response.cost_usd,
                latency_ms=response.latency_ms,
                error=None,
            )
            classified += 1
        return classified

    def _build_state(self, article: dict[str, Any]) -> dict[str, Any]:
        source_info = article.get("source_info")
        source = source_info.get("name") if isinstance(source_info, dict) else article.get("source")
        return {
            "article_id": self._article_id(article),
            "title": article.get("title", ""),
            "source": source or "",
            "published_at": article.get("published_on", article.get("published_at")),
            "detected_coins": article.get("detected_coins", article.get("detected_coins_str", "")),
            "categories": article.get("categories", ""),
            "body": str(article.get("body") or "")[: self.max_body_chars],
        }

    def _build_result(self, response: Any) -> dict[str, Any]:
        return {
            "model": response.model,
            "relevant": response.noul("relevant"),
            "event_type": response.choice("event_type"),
            "event_type_confidence": response.choice_confidence("event_type"),
            "event_type_probabilities": response.choice_probabilities("event_type"),
            "sentiment": response.choice("sentiment"),
            "sentiment_confidence": response.choice_confidence("sentiment"),
            "sentiment_probabilities": response.choice_probabilities("sentiment"),
            "materiality": response.score("materiality"),
            "materiality_confidence": response.score_confidence("materiality"),
            "novelty": response.noul("novelty"),
            "input_tokens": response.input_tokens,
            "cost_usd": response.cost_usd,
            "latency_ms": response.latency_ms,
        }

    @staticmethod
    def _article_id(article: dict[str, Any]) -> str:
        return str(article.get("id") or article.get("article_id") or "")

    def _append_journal(
        self,
        article: dict[str, Any],
        *,
        answers: dict[str, Any] | None,
        input_tokens: int,
        cost_usd: float | None,
        latency_ms: int,
        error: str | None,
    ) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "article_id": self._article_id(article),
            "url": article.get("url", ""),
            "title": article.get("title", ""),
            "model": self.model,
            "answers": answers,
            "input_tokens": input_tokens,
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
            "error": error,
        }
        try:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            with self.journal_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            self.logger.warning("Failed to append Jev news journal: %s", exc)

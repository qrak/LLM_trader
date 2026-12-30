
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.config.loader import Config

FIELD_WEIGHTS = {"title": 10, "body": 3, "categories": 5, "tags": 4}

JEV_PENALIZED_EVENT_TYPES = {"price_commentary", "rumor", "other"}
JEV_BOOSTED_EVENT_TYPES = {"regulation", "security_exploit", "listing_delisting", "fundamental", "macro"}


@dataclass(frozen=True)
class ArticleScore:
    score: float
    keyword_score: float
    category_score: float
    coin_score: float
    importance_score: float
    density_mult: float
    coin_relevance_mult: float
    recency: float
    source_mult: float
    jev_multiplier: float = 1.0


class ArticleScoringPolicy:
    def __init__(self, config: Config):
        self.config = config

    def calculate_article_relevance(
        self,
        article: dict[str, Any],
        content: Any,
        keywords: set[str],
        coin: str | None,
        current_time: float,
        relevant_categories: list[str],
        important_categories: set[str],
        pub_time: float,
        coin_patterns: dict[str, Any] | None = None,
    ) -> ArticleScore:

        keyword_score = self.calculate_keyword_score(keywords, content)
        category_score = self.calculate_category_score(relevant_categories, content.categories)
        importance_score = self.calculate_importance_score(content.categories, important_categories)

        if coin and coin_patterns:
            coin_score = self.calculate_coin_score(coin, content, coin_patterns)
            coin_relevance_mult = self._calculate_coin_relevance_multiplier(coin_score, content, coin_patterns)
        else:
            coin_score = 0.0
            coin_relevance_mult = 1.0

        recency = self.calculate_recency_factor(current_time, pub_time)
        base_score = keyword_score + category_score + coin_score + importance_score

        density_mult = self.calculate_density_modifier(article)
        source_mult = self._source_weight(article)
        jev_multiplier = self.calculate_jev_multiplier(article)

        final_score = base_score * density_mult * coin_relevance_mult * recency * source_mult * jev_multiplier

        return ArticleScore(
            score=final_score,
            keyword_score=keyword_score,
            category_score=category_score,
            coin_score=coin_score,
            importance_score=importance_score,
            density_mult=density_mult,
            coin_relevance_mult=coin_relevance_mult,
            recency=recency,
            source_mult=source_mult,
            jev_multiplier=jev_multiplier,
        )

    @staticmethod
    def calculate_jev_multiplier(article: dict[str, Any]) -> float:
        jev = article.get("jev")
        if not isinstance(jev, dict):
            return 1.0

        multiplier = 1.0
        relevant = ArticleScoringPolicy._as_float(jev.get("relevant"))
        if relevant is not None:
            multiplier *= 0.5 + relevant
        novelty = ArticleScoringPolicy._as_float(jev.get("novelty"))
        if novelty is not None:
            multiplier *= 0.75 + 0.5 * novelty
        materiality = ArticleScoringPolicy._as_float(jev.get("materiality"))
        if materiality is not None:
            multiplier *= 0.75 + 0.25 * (materiality / 3.0)

        event_type = jev.get("event_type")
        confidence = ArticleScoringPolicy._as_float(jev.get("event_type_confidence"))
        if confidence is not None and confidence >= 0.6:
            if event_type in JEV_PENALIZED_EVENT_TYPES:
                multiplier *= 0.75
            elif event_type in JEV_BOOSTED_EVENT_TYPES:
                multiplier *= 1.15

        return min(2.0, max(0.25, multiplier))

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def _source_weight(self, article: dict[str, Any]) -> float:

        name = str((article.get("source_info") or {}).get("name", "")).lower()
        return self.config.RAG_NEWS_SOURCE_WEIGHTS.get(name, 1.0)

    def calculate_keyword_score(self, keywords: set[str], content: Any) -> float:

        score = 0.0
        content_dict = content._asdict()
        for keyword in keywords:
            for field, weight in FIELD_WEIGHTS.items():
                count = content_dict.get(field, "").count(keyword)
                if count > 0:
                    score += weight * (1 + math.log(1 + count))
        return score * self._length_scale(content.body)

    @staticmethod
    def _length_scale(body: str) -> float:

        return min(1.0, math.sqrt(1000 / max(len(body), 1)))

    @staticmethod
    def calculate_category_score(relevant_categories: list[str], article_categories: str) -> float:

        score = 0.0
        for category in relevant_categories:
            if category in article_categories:
                score += 5
        return score

    @staticmethod
    def calculate_coin_score(coin: str, content: Any, coin_patterns: dict[str, Any]) -> float:

        coin_lower = coin.lower()
        score = 0.0

        if coin_lower in content.categories:
            score += 15

        if coin_patterns["coin_pattern"].search(content.title):
            score += 15
        if coin_patterns["coin_pattern"].search(content.body):
            score += 5
        name_pat = coin_patterns.get("coin_name_pattern")
        if name_pat:
            if name_pat.search(content.title):
                score += 15
            if name_pat.search(content.body):
                score += 5

        if coin_lower in content.detected_coins:
            score += 8

        if coin_patterns["title_start_pattern"].search(content.title) or coin_patterns["price_pattern"].search(content.title):
            score += 20

        return score

    @staticmethod
    def calculate_importance_score(categories: str, important_categories: set[str]) -> float:

        score = 0.0
        for category in important_categories:
            if category.lower() in categories:
                score += 3
        return score

    def calculate_density_modifier(self, article: dict[str, Any]) -> float:

        body_len = len(article.get("body", ""))
        if body_len < self.config.RAG_DENSITY_PENALTY_THRESHOLD:
            return self.config.RAG_DENSITY_PENALTY_MULTIPLIER
        if body_len > self.config.RAG_DENSITY_BOOST_THRESHOLD:
            return self.config.RAG_DENSITY_BOOST_MULTIPLIER
        return 1.0

    def calculate_recency_factor(self, current_time: float, pub_time: float) -> float:

        time_diff = current_time - pub_time
        window_seconds = self.config.RAG_NEWS_RETENTION_HOURS * 3600
        return min(1.0, max(0.0, 1.0 - (time_diff / window_seconds)))

    @staticmethod
    def _calculate_coin_relevance_multiplier(
        coin_score: float,
        content: Any,
        coin_patterns: dict[str, Any],
    ) -> float:

        if coin_score == 0:
            return 0.1

        name_pat = coin_patterns.get("coin_name_pattern")
        coin_in_title = bool(
            coin_patterns["coin_pattern"].search(content.title)
            or coin_patterns["title_start_pattern"].search(content.title)
            or (name_pat and name_pat.search(content.title))
        )
        if not coin_in_title:
            return 0.35
        return 1.0

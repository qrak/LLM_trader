

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

WEIGHT_PATTERN_QUANTITY = 0.30
WEIGHT_PATTERN_CONFIRMATION = 0.30
WEIGHT_PATTERN_RECENCY = 0.20
WEIGHT_INDICATOR_ALIGNMENT = 0.20

QUALITY_DISCREPANCY_THRESHOLD: float = 25.0


@dataclass(slots=True)
class QualityScore:
    overall: float = 0.0
    quantity_score: float = 0.0
    confirmation_score: float = 0.0
    recency_score: float = 0.0
    indicator_score: float = 0.0
    discrepancies: list[str] = field(default_factory=list)
    passed: bool = True

    @property
    def label(self) -> str:
        if self.overall >= 75:
            return "strong"
        if self.overall >= 50:
            return "moderate"
        if self.overall >= 25:
            return "weak"
        return "negligible"

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": round(self.overall),
            "quantity_score": round(self.quantity_score, 1),
            "confirmation_score": round(self.confirmation_score, 1),
            "recency_score": round(self.recency_score, 1),
            "indicator_score": round(self.indicator_score, 1),
            "label": self.label,
            "discrepancies": self.discrepancies,
            "passed": self.passed,
        }


class PatternQualityScorer:

    BULLISH_PATTERNS = frozenset({
        "rsi_oversold", "rsi_w_bottom",
        "macd_bullish_crossover", "macd_bullish_zero_cross", "macd_histogram_increasing",
        "rsi_bullish_divergence", "macd_bullish_divergence",
        "stoch_oversold", "stoch_bullish_crossover",
        "golden_cross", "golden_cross_active", "ma_bullish_alignment",
        "ma_short_term_bull_crossover",
        "volume_price_divergence_bullish", "volume_accumulation",
        "structure_uptrend", "break_of_structure_bullish", "double_bottom",
    })

    BEARISH_PATTERNS = frozenset({
        "rsi_overbought", "rsi_m_top",
        "macd_bearish_crossover", "macd_bearish_zero_cross", "macd_histogram_decreasing",
        "rsi_bearish_divergence", "macd_bearish_divergence",
        "stoch_overbought", "stoch_bearish_crossover",
        "death_cross", "death_cross_active", "ma_bearish_alignment",
        "ma_short_term_bear_crossover",
        "volume_price_divergence_bearish", "volume_distribution",
        "structure_downtrend", "break_of_structure_bearish", "double_top",
    })

    NEUTRAL_PATTERNS = frozenset({
        "atr_spike", "volatility_increasing", "volatility_decreasing",
        "bb_squeeze", "ttm_squeeze", "ttm_squeeze_fired",
        "volume_spike", "volume_dryup", "climax_volume", "structure_range",
    })

    @classmethod
    def _classify_direction(cls, pattern_name: str) -> str:

        name = pattern_name.lower().replace(" ", "_")
        name = name.removesuffix("_pattern")
        if name in cls.BULLISH_PATTERNS:
            return "bullish"
        if name in cls.BEARISH_PATTERNS:
            return "bearish"
        return "neutral"

    @classmethod
    def _extract_pattern_names(cls, patterns: dict[str, Any] | None) -> list[str]:

        if patterns is None:
            return []
        names: list[str] = []
        for pattern_list in patterns.values():
            for p in pattern_list:
                name = p.get("name") or p.get("pattern") or p.get("type", "")
                if name:
                    names.append(str(name))
        return names


    @staticmethod
    def _score_quantity(pattern_count: int) -> float:

        if pattern_count <= 0:
            return 0.0
        if pattern_count == 1:
            return 35.0
        if pattern_count == 2:
            return 55.0
        if pattern_count == 3:
            return 70.0
        if pattern_count == 4:
            return 85.0
        return 100.0

    @staticmethod
    def _score_confirmation(bullish_count: int, bearish_count: int) -> float:

        total_dir = bullish_count + bearish_count
        if total_dir == 0:
            return 0.0

        majority = max(bullish_count, bearish_count)
        ratio = majority / total_dir

        if ratio >= 0.9:
            return 100.0
        if ratio >= 0.75:
            return 80.0
        if ratio >= 0.6:
            return 50.0
        if ratio >= 0.5:
            return 30.0
        return 0.0

    @staticmethod
    def _score_recency(patterns: dict[str, Any]) -> float:

        bar_indices: list[int] = []
        for pattern_list in patterns.values():
            for p in pattern_list:
                idx = p.get("bar_index") or p.get("index") or p.get("candle")
                if idx is not None:
                    try:
                        bar_indices.append(int(idx))
                    except (TypeError, ValueError):
                        pass

        if not bar_indices:
            return 50.0

        max_idx = max(bar_indices)
        if max_idx <= 0:
            return 50.0

        avg_idx = sum(bar_indices) / len(bar_indices)
        recency_ratio = avg_idx / max_idx

        if recency_ratio <= 0.3:
            return 0.0
        return min(100.0, (recency_ratio - 0.3) / 0.7 * 100.0)

    @staticmethod
    def _finite_or(value: Any, default: float) -> float:

        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return number if math.isfinite(number) else default

    @staticmethod
    def _score_indicator_alignment(
        tech_data: dict[str, Any],
        direction: str,
    ) -> float:

        if direction == "neutral":
            return 25.0

        adx = PatternQualityScorer._finite_or(tech_data.get("adx", 0), 0.0)
        rsi = PatternQualityScorer._finite_or(tech_data.get("rsi", 50), 50.0)

        score = 0.0

        if adx >= 40:
            score += 50
        elif adx >= 30:
            score += 35
        elif adx >= 25:
            score += 25
        elif adx >= 20:
            score += 10

        if direction == "bullish" and 40 <= rsi <= 70:
            score += 50
        elif direction == "bullish" and rsi < 30:
            score += 35
        elif direction == "bearish" and 30 <= rsi <= 60:
            score += 50
        elif direction == "bearish" and rsi > 70:
            score += 35
        else:
            score += 15

        return min(100.0, score)


    def score(
        self,
        patterns: dict[str, Any] | None = None,
        tech_data: dict[str, Any] | None = None,
        llm_quality: float | None = None,
    ) -> QualityScore:

        result = QualityScore()
        patterns = patterns or {}
        tech_data = tech_data or {}

        pattern_names = self._extract_pattern_names(patterns)
        n_total = len(pattern_names)

        bullish_count = 0
        bearish_count = 0
        for name in pattern_names:
            d = self._classify_direction(name)
            if d == "bullish":
                bullish_count += 1
            elif d == "bearish":
                bearish_count += 1

        if bullish_count > bearish_count:
            dominant_dir = "bullish"
        elif bearish_count > bullish_count:
            dominant_dir = "bearish"
        else:
            dominant_dir = "neutral"

        result.quantity_score = self._score_quantity(n_total)
        result.confirmation_score = self._score_confirmation(bullish_count, bearish_count)
        result.recency_score = self._score_recency(patterns)
        result.indicator_score = self._score_indicator_alignment(tech_data, dominant_dir)

        result.overall = (
            result.quantity_score * WEIGHT_PATTERN_QUANTITY
            + result.confirmation_score * WEIGHT_PATTERN_CONFIRMATION
            + result.recency_score * WEIGHT_PATTERN_RECENCY
            + result.indicator_score * WEIGHT_INDICATOR_ALIGNMENT
        )

        if llm_quality is not None:
            try:
                llm_q: float | None = float(llm_quality)
            except (TypeError, ValueError):
                llm_q = None
            if llm_q is not None and 0 <= llm_q <= 100:
                reported = round(llm_q)
                computed = round(result.overall)
                delta = abs(reported - computed)
                if delta > QUALITY_DISCREPANCY_THRESHOLD:
                    result.passed = False
                    result.discrepancies.append(
                        f"Pattern quality: LLM reported {reported}, "
                        f"computed {computed} ({result.label}). "
                        f"Delta={delta} > {QUALITY_DISCREPANCY_THRESHOLD:.0f}."
                    )

        return result

    def overwrite_llm_quality(
        self,
        analysis: dict[str, Any],
        quality: QualityScore,
    ) -> dict[str, Any]:

        computed = round(quality.overall)
        analysis["pattern_quality"] = computed

        confluence_factors = analysis.get("confluence_factors")
        if not isinstance(confluence_factors, dict):
            confluence_factors = {}
            analysis["confluence_factors"] = confluence_factors
        confluence_factors["pattern_quality"] = float(computed)

        analysis["_pattern_validation"] = quality.to_dict()

        return analysis

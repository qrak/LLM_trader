

import math
import re
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from src.utils.indicator_classifier import (
    build_exit_execution_context,
    classify_rsi_label,
    format_exit_execution_context,
)

from .data_models import ExitExecutionContext, VectorSearchResult


class VectorMemoryContextMixin:
    if TYPE_CHECKING:
        logger: Any
        _collection: Any
        _embedding_model: Any
        _decay_half_life_days: int
        _max_age_days: int
        RETRIEVAL_OVERFETCH_MULTIPLIER: int
        MIN_EVIDENCE_TRADES: int

        @property
        def trade_count(self) -> int: ...

        def _ensure_initialized(self) -> bool: ...

        def _encode_embedding(self, text: str) -> list[float]: ...

        def get_anti_patterns_for_prompt(self, k: int = 3) -> str: ...

    CONDITION_PATTERNS = (
        ("adx", r"ADX=([\d.]+)"),
        ("rsi", r"RSI=([\d.]+)"),
        ("volatility", r"Vol=(\w+)"),
        ("macd", r"MACD=(\w+)"),
        ("bb", r"BB=(\w+)"),
        ("volume_state", r"VolState=(\w+)"),
        ("supertrend", r"STrend=(\w+)"),
        ("choppiness", r"Chop=([\d.]+)"),
        ("mfi", r"MFI=([\d.]+)"),
        ("cmf", r"CMF=([+-]?[\d.]+)"),
        ("trend_strength", r"TrendStr=([\d.]+)"),
        ("sentiment", r"Sentiment=(\w+)"),
        ("order_book", r"OB=(\w+)"),
    )
    MIN_CONDITION_MATCH_PCT = 50.0
    MIN_COMPARABLE_CONDITIONS = 4
    STATS_COHORT_CANDIDATES = 200
    ADX_MATCH_TOLERANCE = 5.0
    RSI_MATCH_TOLERANCE = 7.0
    CHOP_MATCH_TOLERANCE = 10.0
    MFI_MATCH_TOLERANCE = 10.0
    CMF_MATCH_TOLERANCE = 0.10
    TREND_STRENGTH_MATCH_TOLERANCE = 10.0

    @staticmethod
    def _sanitize_prompt_text(text: str) -> str:

        if not text:
            return ""
        clean = text.replace("---", "-").replace("###", "").replace("##", "").replace("#", "")
        for keyword in ("System:", "User:", "Assistant:", "<USER_REQUEST>", "</USER_REQUEST>"):
            clean = clean.replace(keyword, "")
        clean = "".join(ch for ch in clean if ch in ("\n", "\r", "\t") or (ord(ch) >= 32 and ord(ch) != 127))
        return clean.strip()

    @staticmethod
    def _parse_trade_timestamp(timestamp: str) -> datetime:

        try:
            parsed = datetime.fromisoformat(timestamp)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except (TypeError, ValueError):
            return datetime.min.replace(tzinfo=timezone.utc)

    @staticmethod
    def _build_experience_document(
        direction: str,
        symbol: str,
        outcome: str,
        pnl_pct: float,
        confidence: str,
        reasoning: str,
        close_reason: str,
        market_context: str,
        adx: float | None,
        rsi: float | None,
        atr_pct: float | None,
        volatility: str,
        macd_signal: str,
        bb_position: str,
        rr_ratio: float | None,
        sl_pct: float | None,
        tp_pct: float | None,
        market_sentiment: str,
        order_book_bias: str,
        max_profit_pct: float | None,
        max_drawdown_pct: float | None,
        factor_scores: dict[str, float],
        exit_execution_context: ExitExecutionContext | None = None,
        atr_percentage: float | None = None,
        choppiness: float | None = None,
        volume_state: str = "",
        trend_strength: float | None = None,
        rsi_level: str = "",
        bb_percent_b: float | None = None,
        pfe: float | None = None,
        vwap_distance: float | None = None,
        chandelier_distance: float | None = None,
        mfi: float | None = None,
        cmf: float | None = None,
        supertrend_signal: str = "",
        social_sentiment: str = "",
        portfolio_pnl_pct: float | None = None,
    ) -> str:

        symbol_str = f" [{symbol}]" if symbol else ""
        header = f"{direction} trade{symbol_str}. {market_context}."

        indicator_parts: list[str] = []
        if adx is not None:
            indicator_parts.append(f"ADX={adx:.1f} ({VectorMemoryContextMixin._adx_label(adx)})")
        if rsi is not None:
            indicator_parts.append(f"RSI={rsi:.1f} ({classify_rsi_label(rsi)})")
        if atr_pct is not None:
            indicator_parts.append(f"ATR=${atr_pct:.0f}")
        if atr_percentage is not None and atr_percentage > 0:
            indicator_parts.append(f"ATR%={atr_percentage:.1f}%")
        if volatility:
            indicator_parts.append(f"Vol={volatility}")
        if macd_signal:
            indicator_parts.append(f"MACD={macd_signal}")
        if bb_position:
            indicator_parts.append(f"BB={bb_position}")
        if bb_percent_b is not None:
            indicator_parts.append(f"BB%B={bb_percent_b:.2f}")
        if choppiness is not None and choppiness > 0:
            chop_label = "Trending" if choppiness < 38 else "Choppy" if choppiness > 62 else "Transitional"
            indicator_parts.append(f"Chop={choppiness:.0f} ({chop_label})")
        if volume_state and volume_state != "NORMAL":
            indicator_parts.append(f"VolState={volume_state}")
        if trend_strength is not None and trend_strength > 0:
            indicator_parts.append(f"TrendStr={trend_strength:.0f}")
        if rsi_level and rsi_level != "NEUTRAL":
            indicator_parts.append(f"RSI={rsi_level}")
        if supertrend_signal and supertrend_signal != "NEUTRAL":
            indicator_parts.append(f"STrend={supertrend_signal}")
        if pfe is not None:
            indicator_parts.append(f"PFE={pfe:+.2f}")
        indicators_str = " | ".join(indicator_parts)

        structure_parts: list[str] = []
        if rr_ratio is not None:
            structure_parts.append(f"RR={rr_ratio:.1f}")
        if sl_pct is not None:
            structure_parts.append(f"SL={sl_pct * 100:.2f}%")
        if tp_pct is not None:
            structure_parts.append(f"TP={tp_pct * 100:.2f}%")
        if market_sentiment:
            structure_parts.append(f"Sentiment={market_sentiment}")
        if order_book_bias:
            structure_parts.append(f"OB={order_book_bias}")
        exit_execution_text = format_exit_execution_context(exit_execution_context)
        if exit_execution_text:
            structure_parts.append(exit_execution_text)
        if vwap_distance is not None:
            structure_parts.append(f"VWAPDist={vwap_distance * 100:+.2f}%")
        if chandelier_distance is not None:
            structure_parts.append(f"ChandDist={chandelier_distance * 100:+.2f}%")
        if mfi is not None:
            structure_parts.append(f"MFI={mfi:.1f}")
        if cmf is not None:
            structure_parts.append(f"CMF={cmf:+.3f}")
        if social_sentiment in ("BULLISH", "BEARISH", "MIXED"):
            structure_parts.append(f"Social={social_sentiment}")
        if portfolio_pnl_pct is not None:
            structure_parts.append(f"PortfolioPnL={portfolio_pnl_pct:+.1f}%")
        structure_str = " | ".join(structure_parts)

        factor_parts: list[str] = []
        for key, score in sorted(factor_scores.items()):
            name = key.replace("_score", "")
            bucket = "HIGH" if score > 69 else "MED" if score > 30 else "LOW"
            factor_parts.append(f"{name}={score:.0f} ({bucket})")
        factors_str = ", ".join(factor_parts)

        result_str = f"{outcome} ({pnl_pct:+.2f}%)"
        if close_reason:
            result_str += f" via {close_reason}"

        post_parts: list[str] = []
        if max_profit_pct is not None and max_profit_pct > 0:
            post_parts.append(f"MFE=+{max_profit_pct:.1f}%")
        if max_drawdown_pct is not None and max_drawdown_pct > 0:
            post_parts.append(f"MAE=-{max_drawdown_pct:.1f}%")
        post_str = " | ".join(post_parts)

        lines = [header]
        if indicators_str:
            lines.append(f"Indicators: {indicators_str}")
        if structure_str:
            lines.append(f"Structure: {structure_str}")
        if factors_str:
            lines.append(f"Confluences: {factors_str}")
        if reasoning and reasoning not in ("N/A", ""):
            lines.append(f"Reasoning: {reasoning}")
        lines.append(f"Result: {result_str}. Confidence: {confidence}.")
        if post_str:
            lines.append(f"Post-trade: {post_str}")

        return " ".join(lines)

    @staticmethod
    def _adx_label(adx: float) -> str:

        if adx >= 25:
            return "High ADX"
        if adx >= 20:
            return "Medium ADX"
        return "Low ADX"

    def _calculate_recency_score(
        self,
        trade_timestamp: str,
        half_life_days: int = 30,
    ) -> float:

        try:
            trade_dt = datetime.fromisoformat(trade_timestamp)
            if trade_dt.tzinfo is None:
                trade_dt = trade_dt.replace(tzinfo=timezone.utc)

            age_days = (datetime.now(timezone.utc) - trade_dt).days
            decay_rate = math.log(2) / half_life_days
            return math.exp(-decay_rate * age_days)
        except (ValueError, TypeError):
            return 0.5

    def retrieve_similar_experiences(
        self,
        current_context: str,
        k: int = 5,
        use_decay: bool = True,
        decay_half_life_days: int | None = None,
        max_age_days: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:

        if not self._ensure_initialized():
            return []

        try:
            if self._collection.count() == 0:
                return []

            query_embedding = self._encode_embedding(current_context)
            effective_half_life_days = (
                decay_half_life_days
                if decay_half_life_days is not None else self._decay_half_life_days
            )
            effective_max_age_days = (
                max_age_days
                if max_age_days is not None else self._max_age_days
            )
            overfetch_k = max(1, k * self.RETRIEVAL_OVERFETCH_MULTIPLIER)

            query_kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": min(overfetch_k, self._collection.count()),
            }
            if where:
                query_kwargs["where"] = where
            results = self._collection.query(**query_kwargs)

            experiences: list[VectorSearchResult] = []
            if results and results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    similarity = 1 - results["distances"][0][i] if results["distances"] else 0
                    meta = results["metadatas"][0][i] if results["metadatas"] else {}

                    if use_decay:
                        timestamp = meta.get("timestamp", "")
                        recency = self._calculate_recency_score(timestamp, effective_half_life_days)
                        hybrid_score = similarity * 0.7 + recency * 0.3
                    else:
                        recency = 1.0
                        hybrid_score = similarity

                    experiences.append(VectorSearchResult(
                        id=doc_id,
                        document=results["documents"][0][i] if results["documents"] else "",
                        similarity=round(similarity * 100, 1),
                        recency=round(recency * 100, 1),
                        hybrid_score=round(hybrid_score * 100, 1),
                        metadata=meta,
                    ))

            if use_decay:
                cutoff_dt = datetime.now(timezone.utc) - timedelta(days=effective_max_age_days)
                experiences = [
                    item for item in experiences
                    if self._parse_trade_timestamp(item.metadata.get("timestamp", "")) >= cutoff_dt
                ]
                experiences.sort(key=lambda item: item.hybrid_score, reverse=True)
                experiences = experiences[:k]

            return experiences

        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to retrieve experiences: %s", e)
            return []

    def _rank_by_condition_match(
        self,
        candidates: list[VectorSearchResult],
        current_context: str,
        current_atr_percentage: float | None,
        k: int,
    ) -> list[tuple[VectorSearchResult, float | None]]:

        scored = [
            (candidate, self.condition_match_score(candidate.metadata, current_context, current_atr_percentage))
            for candidate in candidates
        ]
        return sorted(
            scored,
            key=lambda pair: (
                pair[1] is not None,
                pair[1] if pair[1] is not None else pair[0].hybrid_score,
                pair[0].hybrid_score,
            ),
            reverse=True,
        )[:k]

    def get_context_for_prompt(
        self,
        current_context: str,
        k: int = 5,
        display_context: str = "",
        current_atr_percentage: float | None = None,
        include_rules: bool = True,
    ) -> str:

        display = display_context or current_context
        candidates = self.retrieve_similar_experiences(
            current_context,
            k * self.RETRIEVAL_OVERFETCH_MULTIPLIER,
            where={"outcome": {"$ne": "UPDATE"}},
        )

        if not candidates:
            return ""

        ranked = self._rank_by_condition_match(candidates, current_context, current_atr_percentage, k)
        experiences = [experience for experience, _ in ranked]
        scores = [score for _, score in ranked]
        max_match = scores[0] if scores[0] is not None else max(exp.similarity for exp in experiences)
        shown = len(experiences)
        brain_trades = self.trade_count
        context_header = (
            f"RELEVANT PAST EXPERIENCES (Context: {display}, active window: last {self._max_age_days} days):"
        )
        thin_sample = shown <= 2 and (
            max_match < self.MIN_CONDITION_MATCH_PCT
            or brain_trades < self.MIN_EVIDENCE_TRADES
        )
        if thin_sample:
            reason = (
                f"only {brain_trades} trade(s) closed in total"
                if brain_trades < self.MIN_EVIDENCE_TRADES
                else f"below {self.MIN_CONDITION_MATCH_PCT:.0f}% condition match"
            )
            lines = [
                context_header,
                "",
                (
                    f"⚠️ LIMITED DATA: {shown} retrieved trade(s), {reason}. Treat these as ANECDOTES, "
                    "not as an established pattern — do NOT call an anti-pattern match on this basis. "
                    "Standard analysis recommended."
                ),
                "",
            ]
        else:
            lines = [
                context_header,
                "",
            ]

        for i, exp in enumerate(experiences, 1):
            meta = exp.metadata
            outcome = meta.get("outcome", "UNKNOWN")
            pnl = meta.get("pnl_pct", 0)
            direction = meta.get("direction", "?")
            raw_context = self._sanitize_prompt_text(meta.get("market_context", "N/A"))

            score = scores[i - 1]
            match_label = (
                f"[CONDITION MATCH {score:.0f}%] "
                if score is not None
                else f"[SIMILARITY {exp.similarity:.0f}%] "
            )
            lines.append(f"{i}. {match_label}{direction} trade")
            lines.append(f"   - Result: {outcome} ({pnl:+.2f}%)")
            lines.append(f"   - Context: {raw_context}")

            match_factors = self._build_match_factors(meta, display, current_atr_percentage)
            if match_factors:
                lines.append(f"   - Match Factors: {match_factors}")

            raw_reasoning = self._sanitize_prompt_text(meta.get("reasoning", ""))
            if raw_reasoning and raw_reasoning != "N/A":
                lines.append(f'   - Key Insight: "{raw_reasoning}"')
            else:
                lines.append(f'   - Key Insight: "{self._generate_synthetic_insight(meta)}"')
            lines.append("")

        anti_patterns = self.get_anti_patterns_for_prompt(k=2) if include_rules else ""
        if anti_patterns:
            lines.append("")
            lines.append(anti_patterns)

        return "\n".join(lines)

    def _append_exit_execution(self, parts: list[str], meta: dict[str, Any]) -> None:

        exit_execution_text = format_exit_execution_context(
            build_exit_execution_context(
                stop_loss_type=meta.get("stop_loss_type"),
                stop_loss_check_interval=meta.get("stop_loss_check_interval"),
                take_profit_type=meta.get("take_profit_type"),
                take_profit_check_interval=meta.get("take_profit_check_interval"),
            )
        )
        if exit_execution_text:
            parts.append(exit_execution_text)

    def _generate_synthetic_insight(self, meta: dict[str, Any]) -> str:

        parts: list[str] = []

        symbol = meta.get("symbol", "")
        if symbol:
            parts.append(f"Pair: {symbol}")

        context = meta.get("market_context", "")
        if context:
            parts.append(f"Entry: {context}")

        close_reason = meta.get("close_reason", "")
        if close_reason:
            parts.append(f"Exit: {close_reason}")

        sl_dist = meta.get("sl_distance_pct")
        tp_dist = meta.get("tp_distance_pct")
        if sl_dist is not None:
            parts.append(f"SL: {sl_dist * 100:.2f}%")
        if tp_dist is not None:
            parts.append(f"TP: {tp_dist * 100:.2f}%")

        rr = meta.get("rr_ratio")
        if rr is not None:
            parts.append(f"R/R: {rr:.1f}")

        self._append_exit_execution(parts, meta)

        max_profit = meta.get("max_profit_pct")
        max_dd = meta.get("max_drawdown_pct")
        if max_profit is not None and max_profit > 0:
            parts.append(f"MaxProfit: +{max_profit:.1f}%")
        if max_dd is not None and max_dd > 0:
            parts.append(f"MaxDD: -{max_dd:.1f}%")

        chop = meta.get("choppiness_at_entry")
        if chop is not None and chop > 0:
            chop_label = "Trending" if chop < 38 else "Choppy" if chop > 62 else "Transitional"
            parts.append(f"Chop: {chop:.0f}({chop_label})")

        vol_state = meta.get("volume_state", "")
        if vol_state and vol_state != "NORMAL":
            parts.append(f"Vol: {vol_state}")

        mfi_val = meta.get("mfi_at_entry")
        cmf_val = meta.get("cmf_at_entry")
        if mfi_val is not None:
            parts.append(f"MFI: {mfi_val:.0f}")
        if cmf_val is not None:
            parts.append(f"CMF: {cmf_val:+.2f}")

        st_signal = meta.get("supertrend_signal", "")
        if st_signal and st_signal != "NEUTRAL":
            parts.append(f"ST: {st_signal}")

        return " | ".join(parts) if parts else "No additional data"

    def _build_match_factors(
        self,
        meta: dict[str, Any],
        current_context: str,
        current_atr_percentage: float | None = None,
    ) -> str:

        parts: list[str] = []
        ctx_upper = current_context.upper()

        adx = meta.get("adx_at_entry")
        if adx is not None:
            stored_label = self._adx_label(adx)
            stored_upper = stored_label.upper()
            current_adx_mismatch = (
                ("LOW ADX" in stored_upper) != ("LOW ADX" in ctx_upper)
                or ("HIGH ADX" in stored_upper) != ("HIGH ADX" in ctx_upper)
                or ("MEDIUM ADX" in stored_upper) != ("MEDIUM ADX" in ctx_upper)
            )
            flag = " ⚠️" if current_adx_mismatch else ""
            parts.append(f"ADX={adx:.0f} ({stored_label}){flag}")

        rsi = meta.get("rsi_at_entry")
        if rsi is not None:
            stored_rsi_label = classify_rsi_label(rsi).upper()
            rsi_mismatch = (
                (stored_rsi_label in ("OVERBOUGHT", "STRONG") and f"RSI {stored_rsi_label}" not in ctx_upper)
                or (stored_rsi_label in ("OVERSOLD", "WEAK") and f"RSI {stored_rsi_label}" not in ctx_upper)
            ) if stored_rsi_label != "NEUTRAL" else False
            flag = " ⚠️" if rsi_mismatch else ""
            parts.append(f"RSI={rsi:.0f} ({classify_rsi_label(rsi)}){flag}")

        vol = meta.get("volatility_level", "")
        if vol:
            vol_mismatch = vol.upper() not in ctx_upper
            flag = " ⚠️" if vol_mismatch else ""
            parts.append(f"Vol={vol}{flag}")

        macd = meta.get("macd_signal", "")
        if macd:
            macd_mismatch = (
                (macd == "BULLISH" and "MACD BULLISH" not in ctx_upper)
                or (macd == "BEARISH" and "MACD BEARISH" not in ctx_upper)
            ) if macd != "NEUTRAL" else False
            flag = " ⚠️" if macd_mismatch else ""
            parts.append(f"MACD={macd}{flag}")

        bb = meta.get("bb_pos", "")
        if bb and bb != "MIDDLE":
            bb_mismatch = f"BB {bb.upper()}" not in ctx_upper
            flag = " ⚠️" if bb_mismatch else ""
            parts.append(f"BB={bb}{flag}")

        bb_pct_b = meta.get("bb_percent_b")
        if bb_pct_b is not None:
            parts.append(f"BB%B={bb_pct_b:.2f}")

        ob = meta.get("order_book_bias", "")
        if ob and ob not in ("BALANCED", ""):
            ob_mismatch = f"ORDERBOOK {ob.upper()}" not in ctx_upper
            flag = " ⚠️" if ob_mismatch else ""
            parts.append(f"OB={ob}{flag}")

        fgi = meta.get("fear_greed_index")
        if fgi is not None:
            parts.append(f"F&G={fgi:.0f}")

        atr = meta.get("atr_at_entry")
        if atr is not None:
            parts.append(f"ATR=${atr:.0f}")

        atr_pct_val = meta.get("atr_percentage_at_entry")
        if atr_pct_val is not None and atr_pct_val > 0:
            atr_scale_mismatch = (
                current_atr_percentage is not None
                and current_atr_percentage > 0
                and (
                    atr_pct_val > current_atr_percentage * 1.5
                    or atr_pct_val < current_atr_percentage / 1.5
                )
            )
            if atr_scale_mismatch:
                parts.append(
                    f"ATR%={atr_pct_val:.1f}% ⚠️ vs current {current_atr_percentage:.1f}% "
                    "(different volatility scale)"
                )
            else:
                parts.append(f"ATR%={atr_pct_val:.1f}%")

        chop = meta.get("choppiness_at_entry")
        if chop is not None and chop > 0:
            chop_label = "Trending" if chop < 38 else "Choppy" if chop > 62 else "Transitional"
            ctx_has_trending = "Trending" in ctx_upper
            ctx_has_choppy = "Choppy" in ctx_upper
            chop_mismatch = (ctx_has_trending or ctx_has_choppy) and chop_label.upper() not in ctx_upper
            flag = " ⚠️" if chop_mismatch else ""
            parts.append(f"Chop={chop:.0f}({chop_label}){flag}")

        vol_state = meta.get("volume_state", "")
        if vol_state and vol_state != "NORMAL":
            vol_state_mismatch = f"VolState={vol_state}".upper() not in ctx_upper and f"VOLUME {vol_state}" not in ctx_upper
            flag = " ⚠️" if vol_state_mismatch else ""
            parts.append(f"VolState={vol_state}{flag}")

        trend_str = meta.get("trend_strength")
        if trend_str is not None and trend_str > 0:
            parts.append(f"TrendStr={trend_str:.0f}")

        st_signal = meta.get("supertrend_signal", "")
        if st_signal and st_signal != "NEUTRAL":
            parts.append(f"ST={st_signal}")

        pfe_val = meta.get("pfe_at_entry")
        if pfe_val is not None:
            parts.append(f"PFE={pfe_val:+.2f}")

        mfi_val = meta.get("mfi_at_entry")
        if mfi_val is not None:
            parts.append(f"MFI={mfi_val:.0f}")

        cmf_val = meta.get("cmf_at_entry")
        if cmf_val is not None:
            parts.append(f"CMF={cmf_val:+.2f}")

        vwap_dist = meta.get("vwap_distance_pct")
        if vwap_dist is not None:
            parts.append(f"VWAPDist={vwap_dist * 100:+.2f}%")

        chand_dist = meta.get("chandelier_distance_pct")
        if chand_dist is not None:
            parts.append(f"ChandDist={chand_dist * 100:+.2f}%")

        if meta.get("is_weekend", False):
            parts.append("Weekend ⚠️")

        self._append_exit_execution(parts, meta)

        social_sent = meta.get("social_sentiment", "")
        if social_sent and social_sent not in ("NEUTRAL", "NO_DATA"):
            social_mismatch = f"Social={social_sent}" not in ctx_upper and social_sent.upper() not in ctx_upper
            flag = " ⚠️" if social_mismatch else ""
            parts.append(f"Social={social_sent}{flag}")

        pf_pnl = meta.get("portfolio_pnl_pct")
        if pf_pnl is not None:
            parts.append(f"PortfolioPnL={pf_pnl:+.1f}%")

        return " | ".join(parts)

    @classmethod
    def _parse_current_conditions(cls, query_document: str) -> dict[str, Any]:

        text = query_document or ""
        parsed: dict[str, Any] = {}
        for key, pattern in cls.CONDITION_PATTERNS:
            match = re.search(pattern, text)
            if not match:
                parsed[key] = None
                continue
            raw = match.group(1)
            try:
                parsed[key] = float(raw)
            except ValueError:
                parsed[key] = raw.upper()
        parsed["trend"] = (text.split(" + ")[0].strip().upper() or None) if text else None
        return parsed

    @classmethod
    def condition_match_score(
        cls,
        meta: dict[str, Any],
        query_document: str,
        current_atr_percentage: float | None = None,
    ) -> float | None:

        return cls.condition_match_detail(meta, query_document, current_atr_percentage)[0]

    @classmethod
    def condition_match_detail(
        cls,
        meta: dict[str, Any],
        query_document: str,
        current_atr_percentage: float | None = None,
    ) -> tuple[float | None, int, int]:

        current = cls._parse_current_conditions(query_document)
        checks: list[bool] = []

        trend = meta.get("trend_direction_at_entry")
        if trend and current["trend"]:
            checks.append(str(trend).upper() == current["trend"])

        adx = meta.get("adx_at_entry")
        if adx is not None and current["adx"] is not None:
            checks.append(abs(float(adx) - current["adx"]) <= cls.ADX_MATCH_TOLERANCE)

        rsi = meta.get("rsi_at_entry")
        if rsi is not None and current["rsi"] is not None:
            checks.append(abs(float(rsi) - current["rsi"]) <= cls.RSI_MATCH_TOLERANCE)

        for current_key, meta_key in (
            ("volatility", "volatility_level"),
            ("macd", "macd_signal"),
            ("bb", "bb_pos"),
            ("volume_state", "volume_state"),
            ("supertrend", "supertrend_signal"),
        ):
            stored = meta.get(meta_key)
            if stored and current[current_key]:
                checks.append(str(stored).upper() == current[current_key])

        chop = meta.get("choppiness_at_entry")
        if chop is not None and current["choppiness"] is not None:
            checks.append(abs(float(chop) - current["choppiness"]) <= cls.CHOP_MATCH_TOLERANCE)

        mfi = meta.get("mfi_at_entry")
        if mfi is not None and current["mfi"] is not None:
            checks.append(abs(float(mfi) - current["mfi"]) <= cls.MFI_MATCH_TOLERANCE)

        cmf = meta.get("cmf_at_entry")
        if cmf is not None and current["cmf"] is not None:
            checks.append(abs(float(cmf) - current["cmf"]) <= cls.CMF_MATCH_TOLERANCE)

        trend_strength = meta.get("trend_strength")
        if trend_strength and current["trend_strength"]:
            checks.append(
                abs(float(trend_strength) - current["trend_strength"]) <= cls.TREND_STRENGTH_MATCH_TOLERANCE
            )

        for current_key, meta_key in (("sentiment", "market_sentiment"), ("order_book", "order_book_bias")):
            stored = meta.get(meta_key)
            if stored and current[current_key]:
                checks.append(str(stored).upper() == current[current_key])

        atr_pct = meta.get("atr_percentage_at_entry")
        if atr_pct and current_atr_percentage:
            checks.append(0.5 <= atr_pct / current_atr_percentage <= 1.5)

        matched = sum(checks)
        comparable = len(checks)
        if comparable < cls.MIN_COMPARABLE_CONDITIONS:
            return None, matched, comparable
        return round(100.0 * matched / comparable, 1), matched, comparable

    def get_stats_for_context(
        self,
        current_context: str,
        current_atr_percentage: float | None = None,
    ) -> dict[str, Any]:

        experiences = self.retrieve_similar_experiences(
            current_context,
            self.STATS_COHORT_CANDIDATES,
            where={"outcome": {"$ne": "UPDATE"}},
        )

        matched = []
        for experience in experiences:
            score = self.condition_match_score(
                experience.metadata, current_context, current_atr_percentage
            )
            if score is not None and score >= self.MIN_CONDITION_MATCH_PCT:
                matched.append(experience)

        if not matched:
            return {"win_rate": 0, "avg_pnl": 0, "total_trades": 0}

        wins = sum(1 for experience in matched if experience.metadata.get("outcome") == "WIN")
        pnls = [experience.metadata.get("pnl_pct", 0) for experience in matched]

        return {
            "win_rate": (wins / len(matched)) * 100,
            "avg_pnl": sum(pnls) / len(pnls) if pnls else 0,
            "total_trades": len(matched),
        }


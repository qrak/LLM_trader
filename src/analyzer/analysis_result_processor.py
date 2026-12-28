
from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Any, cast

from src.analyzer.decision_contract import validate_decision_payload
from src.analyzer.ev_diagnostics import EVScenarioExtractor
from src.analyzer.nearest_level_validator import NearestLevelValidator
from src.analyzer.pattern_quality_scorer import PatternQualityScorer
from src.analyzer.risk_reward_validator import RiskRewardValidator
from src.analyzer.trend_validator import TrendValidator
from src.logger.logger import Logger
from src.trading.strategy_profile import (
    normalize_strategy_profile,
    strategy_profile_policy,
)
from src.utils.data_utils import get_indicator_value
from src.utils.indicator_classifier import (
    classify_swing_structure,
    classify_timeframe_alignment,
    format_adx_readings,
)
from src.utils.timeframe_validator import TimeframeValidator

if TYPE_CHECKING:
    from src.analyzer.analysis_context import AnalysisContext
    from src.analyzer.decision_gate import DecisionGate
    from src.managers.model_manager import ModelManager


class AnalysisResultProcessor:
    def __init__(
        self,
        model_manager: ModelManager,
        logger: Logger,
        unified_parser,
        trend_validator: TrendValidator,
        quality_scorer: PatternQualityScorer,
        risk_reward_validator: RiskRewardValidator,
        *,
        decision_gate: DecisionGate | None = None,
        ev_scenario_extractor: EVScenarioExtractor | None = None,
        nearest_level_validator: NearestLevelValidator | None = None,
    ):

        self.model_manager = model_manager
        self.logger = logger
        self.unified_parser = unified_parser
        self.context: AnalysisContext | None = None
        self._trend_validator = trend_validator
        self._quality_scorer = quality_scorer
        self._risk_reward_validator = risk_reward_validator
        self._decision_gate = decision_gate
        self._ev_scenario_extractor = ev_scenario_extractor or EVScenarioExtractor()
        self._nearest_level_validator = nearest_level_validator

    def compute_pattern_quality(self, context: AnalysisContext) -> int:
        return round(self._quality_scorer.score(context.technical_patterns, context.technical_data).overall)

    @staticmethod
    def compute_timeframe_alignment(context: AnalysisContext) -> str | None:
        timeframe = context.timeframe
        if not timeframe or not TimeframeValidator.validate(timeframe):
            return None
        if TimeframeValidator.to_minutes(timeframe) >= TimeframeValidator.MINUTES_IN_DAY:
            return None
        return classify_timeframe_alignment(context.technical_data or {}, context.long_term_data)

    @staticmethod
    def alignment_is_model_judged(context: AnalysisContext) -> bool:
        timeframe = context.timeframe
        if not timeframe or not TimeframeValidator.validate(timeframe):
            return False
        return TimeframeValidator.to_minutes(timeframe) >= TimeframeValidator.MINUTES_IN_DAY

    async def process_analysis(self, system_prompt: str, prompt: str,
                              provider: str | None = None, model: str | None = None,
                              adx_strong_threshold: float | None = None) -> dict[str, Any]:
        # pylint: disable=too-many-arguments, too-many-positional-arguments

        complete_response = await self.model_manager.send_prompt(
            prompt=prompt,
            system_message=system_prompt,
            provider=provider,
            model=model
        )

        cleaned_response = self._clean_response(complete_response)

        parsed_response = self.unified_parser.parse_ai_response(cleaned_response)

        if not self.unified_parser.validate_ai_response(parsed_response):
            self.logger.warning("Invalid response format from AI model")
            return {
                "error": "Invalid response format",
                "raw_response": cleaned_response
            }
        parse_failed = bool(parsed_response.get("parse_error"))
        problems = (
            validate_decision_payload(parsed_response)
            if isinstance(parsed_response.get("analysis"), dict) and not parse_failed else []
        )
        if problems:
            self.logger.warning(
                "AI response contract violation: %s — asking once more with the violations",
                "; ".join(problems[:3]),
            )
            correction = (
                "\n\n## CONTRACT CORRECTION\n"
                "Your previous response failed these checks:\n- "
                + "\n- ".join(problems[:5])
                + "\nReturn the FULL response again, with one valid decision object and complete "
                "execution fields. Do not repeat the violation.\n"
            )
            complete_response = await self.model_manager.send_prompt(
                prompt=prompt + correction,
                system_message=system_prompt,
                provider=provider,
                model=model,
            )
            cleaned_response = self._clean_response(complete_response)
            parsed_response = self.unified_parser.parse_ai_response(cleaned_response)
            if not self.unified_parser.validate_ai_response(parsed_response):
                self.logger.error("Contract retry returned an invalid response shape")
                return {
                    "error": "Invalid response format after contract retry",
                    "raw_response": cleaned_response
                }
            remaining = validate_decision_payload(parsed_response)
            if remaining:
                self.logger.error(
                    "Contract still violated after one retry: %s", "; ".join(remaining[:3])
                )
        analysis = parsed_response.get("analysis")
        if isinstance(analysis, dict) and str(analysis.get("signal", "")).upper() == "HOLD":
            for field, value in {
                "entry_price": None, "stop_loss": None, "take_profit": None,
                "risk_reward_ratio": None, "order_type": None, "position_size": 0.0,
                "quantity": 0.0, "reduce_only": False,
            }.items():
                if field in analysis:
                    analysis[field] = value
        if "narrative" not in parsed_response and "```json" in cleaned_response.lower():
            parsed_response["narrative"] = self.unified_parser.extract_text_before_json(cleaned_response)
        self._validate_llm_claims(parsed_response)
        self._record_structure_check(parsed_response)
        rr_issues = self._risk_reward_validator.validate(parsed_response)
        if rr_issues and str((parsed_response.get("analysis") or {}).get("signal", "")).upper() in ("BUY", "SELL"):
            parsed_response["response_validation"] = self.unified_parser.validate_trading_response(parsed_response)
        self._log_response_validation(parsed_response.get("response_validation"))
        for issue in rr_issues:
            self.logger.warning("R/R validation: %s", issue)
        self._extract_ev_scenarios(parsed_response)
        self._validate_nearest_levels(parsed_response, adx_strong_threshold)
        self._log_analysis_result(parsed_response)
        if self._decision_gate is not None:
            await self._decision_gate.review(parsed_response, self.context)

        return self._format_analysis_response(parsed_response, cleaned_response)

    def _extract_ev_scenarios(self, parsed_response: dict[str, Any]) -> None:

        if parsed_response.setdefault("ev_scenarios", []) == []:
            return
        scenarios = self._ev_scenario_extractor.extract(parsed_response)
        live = getattr(self.context, "current_price", None)
        if isinstance(live, (int, float)) and math.isfinite(live) and live > 0:
            fresh = [s for s in scenarios if math.isclose(s.entry_price, live, rel_tol=1e-4)]
            if len(fresh) != len(scenarios):
                self.logger.warning("EV entry differs from live %s; discarded %d side(s)", live,
                                    len(scenarios) - len(fresh))
            scenarios = fresh
        parsed_response["ev_scenarios"] = [
            {
                "side": scenario.side,
                "entry_price": scenario.entry_price,
                "stop_loss": scenario.stop_loss,
                "take_profit": scenario.take_profit,
                "size_fraction": scenario.size_fraction,
                "p_win": scenario.p_win,
            }
            for scenario in scenarios
        ]
        if not scenarios:
            self.logger.warning("EV scenarios discarded: no complete, consistent side was supplied")

    def _validate_nearest_levels(
        self, parsed_response: dict[str, Any], adx_strong_threshold: float | None = None
    ) -> None:

        if self._nearest_level_validator is None:
            return
        check = self._nearest_level_validator.validate(
            parsed_response, self.context, adx_strong_threshold=adx_strong_threshold
        )
        if not check or not check.get("mismatches"):
            return
        for mismatch in check["mismatches"]:
            self.logger.debug(
                "Nearest level: %s TP %s skips %s (%s)",
                mismatch["side"],
                mismatch["claimed_tp"],
                mismatch["nearest"],
                ", ".join(mismatch["sources"]),
            )
        profile_value = getattr(self.context, "strategy_profile", None)
        profile = normalize_strategy_profile(
            profile_value if isinstance(profile_value, str) else None
        )
        if not strategy_profile_policy(profile).nearest_tp_enforcement:
            self.logger.info(
                "Nearest level mismatches recorded as diagnostics for profile %s; decision unchanged",
                profile,
            )
            return
        self._force_hold_for_skipped_nearest_level(parsed_response, check)

    def _force_hold_for_skipped_nearest_level(
        self, parsed_response: dict[str, Any], check: dict[str, Any]
    ) -> None:

        analysis = parsed_response.get("analysis")
        if not isinstance(analysis, dict):
            return
        if str(analysis.get("signal") or "").upper() not in ("BUY", "SELL"):
            return
        mismatches = [
            mismatch for mismatch in check.get("mismatches", [])
            if mismatch.get("origin") == "analysis"
        ]
        if not mismatches:
            return
        mismatch = mismatches[0]
        self.logger.warning(
            "Nearest level: %s TP %s skips %s (%s); forcing HOLD",
            mismatch["side"],
            mismatch["claimed_tp"],
            mismatch["nearest"],
            ", ".join(mismatch["sources"]),
        )
        analysis.update(
            signal="HOLD",
            entry_price=None,
            stop_loss=None,
            take_profit=None,
            risk_reward_ratio=None,
            order_type=None,
            position_size=0.0,
            quantity=0.0,
            reduce_only=False,
            reasoning=(
                "Entry blocked: take-profit skips the nearest qualifying ladder level "
                "without a valid TP exception."
            ),
        )

    def _log_analysis_result(self, parsed_response: dict[str, Any]) -> None:

        if "analysis" in parsed_response:
            analysis = parsed_response["analysis"]

            if "signal" in analysis:
                signal = analysis.get("signal", "UNKNOWN")
                confidence = analysis.get("confidence", 0)
                trend_info = analysis.get("trend", {})
                direction = trend_info.get("direction", "UNKNOWN")
                adx_readings = format_adx_readings(trend_info)

                confluence_factors = analysis.get("confluence_factors", {})
                if confluence_factors:
                    cf_str = ", ".join([f"{k}={v}" for k, v in confluence_factors.items()])
                    self.logger.debug("Trading analysis complete: Signal %s, Confidence %s, Trend %s (%s) | Confluence: %s", signal, confidence, direction, adx_readings, cf_str)
                else:
                    self.logger.debug("Trading analysis complete: Signal %s, Confidence %s, Trend %s (%s)", signal, confidence, direction, adx_readings)
            else:
                bias = analysis.get("technical_bias", "UNKNOWN")
                trend = analysis.get("observed_trend", "UNKNOWN")
                confidence = analysis.get("confidence_score", 0)
                self.logger.debug("Analysis complete: Technical bias %s with %s trend (%s%% confidence)", bias, trend, confidence)
        else:
            self.logger.warning("Analysis complete but response format may be incomplete")

    def _log_response_validation(self, validation: dict[str, Any] | None) -> None:

        if not validation:
            return
        status = validation.get("status")
        if status == "valid":
            self.logger.debug("AI response contract validation passed: %s", validation.get("schema"))
            return
        if status == "invalid":
            errors = validation.get("errors", [])
            self.logger.warning("AI response contract validation failed: %s", errors[:3])
            return
        self.logger.debug("AI response contract validation skipped: no trading signal found")

    def _format_analysis_response(self, parsed_response: dict[str, Any],
                                cleaned_response: str) -> dict[str, Any]:

        parsed_response["raw_response"] = self._render_response_text(parsed_response, cleaned_response)
        if self.context is not None:
            parsed_response["current_price"] = self.context.current_price
        return parsed_response

    @staticmethod
    def _render_response_text(parsed_response: dict[str, Any], cleaned_response: str) -> str:

        narrative = parsed_response.get("narrative")
        analysis = parsed_response.get("analysis")
        if not isinstance(narrative, str) or not isinstance(analysis, dict):
            return cleaned_response
        block = json.dumps({"analysis": analysis}, indent=4, ensure_ascii=False)
        return f"{narrative.strip()}\n\n```json\n{block}\n```"

    @staticmethod
    def _clean_response(text: str) -> str:

        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    def _validate_llm_claims(self, parsed_response: dict[str, Any]) -> None:

        if self.context is None:
            return

        analysis = parsed_response.get("analysis")
        if not analysis:
            return

        trend = analysis.get("trend")
        if not isinstance(trend, dict):
            trend = {}
            analysis["trend"] = trend
        tech_data = self.context.technical_data or {}
        long_term_data = self.context.long_term_data or {}
        timeframe = self.context.timeframe

        trend_result = self._trend_validator.validate(
            computed_adx=tech_data.get("adx"),
            computed_daily_adx=long_term_data.get("daily_adx") if long_term_data else None,
            timeframe=timeframe,
        )
        self._trend_validator.overwrite_llm_trend(analysis, trend_result)
        if trend_result.validated_primary is None or trend_result.validated_daily is None:
            self.logger.debug(
                "ADX reading unavailable: %s=%s daily=%s",
                timeframe or "primary", trend_result.validated_primary, trend_result.validated_daily,
            )

        computed_alignment = self.compute_timeframe_alignment(self.context)
        if computed_alignment is not None:
            reported_alignment = trend.get("timeframe_alignment")
            if reported_alignment != computed_alignment:
                self.logger.info(
                    "Timeframe alignment: model %s, computed %s (DI dominance); using computed",
                    reported_alignment, computed_alignment,
                )
            trend["timeframe_alignment"] = computed_alignment
        elif not self.alignment_is_model_judged(self.context):
            trend["timeframe_alignment"] = None

        confluence_factors = analysis.get("confluence_factors")
        llm_quality = confluence_factors.get("pattern_quality") if isinstance(confluence_factors, dict) else None
        quality = self._quality_scorer.score(
            patterns=self.context.technical_patterns,
            tech_data=tech_data,
            llm_quality=llm_quality,
        )
        self._quality_scorer.overwrite_llm_quality(analysis, quality)

        if not quality.passed:
            for d in quality.discrepancies:
                self.logger.warning("Pattern quality validation: %s", d)
        else:
            self.logger.debug(
                "Pattern quality: computed=%s (%s)",
                round(quality.overall), quality.label,
            )

        self._record_sl_atr_distance(analysis, tech_data)

    def _record_sl_atr_distance(self, analysis: dict[str, Any], tech_data: dict[str, Any]) -> None:

        if str(analysis.get("signal", "")).upper() not in ("BUY", "SELL"):
            return
        entry = analysis.get("entry_price")
        stop = analysis.get("stop_loss")
        atr = get_indicator_value(tech_data, "atr")
        values = (entry, stop, atr)
        if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in values):
            return
        entry, stop, atr = cast(tuple[float, float, float], values)
        distance = abs(entry - stop) / atr
        analysis["sl_atr_distance"] = round(distance, 2)
        if distance < 1.0:
            self.logger.warning("SL %.2f ATR from entry (below 1x ATR reference)", distance)
        else:
            self.logger.debug("SL %.2f ATR from entry", distance)

    def _swing_structure_basis(self) -> str | None:

        patterns = (self.context.technical_patterns or {}).get("structure") if self.context else None
        for pattern in patterns or []:
            if isinstance(pattern, dict) and str(pattern.get("type", "")).startswith("structure_"):
                details = pattern.get("details")
                return details.get("basis") if isinstance(details, dict) else None
        return None

    def _record_structure_check(self, parsed_response: dict[str, Any]) -> None:

        analysis = parsed_response.get("analysis")
        if not isinstance(analysis, dict) or self.context is None:
            return
        computed = classify_swing_structure(self.context.technical_patterns)
        reported = analysis.get("structure")
        reported_value = reported.strip().upper() if isinstance(reported, str) else None
        match = None if computed is None or reported_value is None else reported_value == computed
        analysis["structure_check"] = {
            "model": reported_value,
            "computed": computed,
            "match": match,
            "basis": self._swing_structure_basis(),
        }
        if match is False:
            self.logger.info(
                "Swing structure: model %s, supplied patterns %s (%s)",
                reported_value, computed, analysis["structure_check"]["basis"],
            )

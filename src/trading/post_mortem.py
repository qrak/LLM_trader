

import asyncio
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.managers.post_mortem_repository import PostMortemRepository
from src.parsing.unified_parser import UnifiedParser
from src.trading.data_models import Position, TradeDecision
from src.utils.format_utils import FormatUtils

VERDICT_PATTERN = r"^[a-z0-9]+(?:_[a-z0-9]+)*$"
MAX_VERDICT_LENGTH = 64
MAX_TEXT_FIELD_LENGTH = 4000
RESPONSE_PREVIEW_LENGTH = 200
UNSAFE_PROTECTION_DIRECTIVE = re.compile(
    r"\b(widen|move|loosen|remove|expand|increase|relax|ignore)\b[^.;!?]{0,60}?"
    r"\b(stop(?:[- ]loss)?|sl|risk)\b",
    re.IGNORECASE,
)
NEGATED_PROTECTION_DIRECTIVE = re.compile(
    r"\b(?:never|not|no|avoid|without|don't|doesn't|didn't|shouldn't|mustn't|cannot|can't|won't)\b"
    r"[\s,]+(?:(?:ever|again|further|also|simply|just|necessarily|really)[\s,]+)*$",
    re.IGNORECASE,
)
DIRECTIVE_COORDINATION = re.compile(r"^[\s,]*(?:or|nor)[\s,]*$", re.IGNORECASE)


class PostMortemResult(BaseModel):
    verdict: str = Field(
        ...,
        min_length=1,
        max_length=MAX_VERDICT_LENGTH,
        pattern=VERDICT_PATTERN,
        description="Short snake_case tag, e.g. overestimated_breakout",
    )
    llm_analysis: str = Field(
        ..., min_length=1, max_length=MAX_TEXT_FIELD_LENGTH, description="Full analysis of what happened"
    )
    expected_vs_actual: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_FIELD_LENGTH,
        description="What was expected vs what actually happened",
    )
    lesson_learned: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_FIELD_LENGTH,
        description="Concise actionable lesson for future trades",
    )

    @field_validator("verdict", "llm_analysis", "expected_vs_actual", "lesson_learned")
    @classmethod
    def _reject_blank(cls, value: str) -> str:

        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()

    @field_validator("lesson_learned")
    @classmethod
    def _reject_protection_directive(cls, value: str) -> str:
        if cls._has_unsafe_protection_directive(value):
            raise ValueError("lesson_learned must not direct changes to protection or risk")
        return value

    @staticmethod
    def _has_unsafe_protection_directive(value: str) -> bool:

        previous_end: int | None = None
        for match in UNSAFE_PROTECTION_DIRECTIVE.finditer(value):
            negated = bool(NEGATED_PROTECTION_DIRECTIVE.search(value[:match.start()]))
            if (
                not negated
                and previous_end is not None
                and DIRECTIVE_COORDINATION.match(value[previous_end:match.start()])
            ):
                negated = True
            if not negated:
                return True
            previous_end = match.end()
        return False



POST_MORTEM_SYSTEM_PROMPT = """\
You are a trading post-mortem analyst. You analyze closed trades to extract actionable lessons.

You will receive:
- The original entry reasoning (why the trade was opened)
- Entry indicators (ADX, RSI, trend, volatility, confidence, direction) and the SL/TP planned when the trade was opened
- The protection levels in force at exit (these may differ from the plan after stop-loss/take-profit updates)
- Exit data (exit reason, exit fill price, P&L %, hold duration)
- Market conditions at entry

Separate facts from claims:
- Entry Data, Protection Recorded at Close, Exit Data and Market Conditions at Entry are bot records. Original Entry Reasoning is the trader's claim at entry, not independently verified fact; treat it as the expectation you are reviewing.
- Never invent or infer a level, indicator value, candle, distance or relationship that the prompt does not state. Cite a level from the original reasoning only as what that reasoning claimed.
- If the original reasoning says a pattern existed (for example a lower-high rejection candle), do not call it absent. Distinguish a missing setup from a setup that failed to follow through.
- Do not repeat a percentage or price move from Original Entry Reasoning as an observed outcome. Only bot records are observed facts.

Produce a JSON object with EXACTLY these fields:
{
  "verdict": "snake_case_tag",           // e.g. overestimated_breakout, good_exit, plan_followed, premature_entry, held_too_long
  "llm_analysis": "2-4 sentence analysis of what happened",
  "expected_vs_actual": "what was expected vs what actually happened",
  "lesson_learned": "one concise actionable sentence for future trades"
}

Rules:
- Output ONLY the JSON object, no markdown, no explanation before or after.
- verdict must be snake_case, no spaces.
- lesson_learned must be phrased as guidance ("When X, do Y") about entry confirmation or exit evaluation.
- Do not treat a protection level moved by an update as part of the original entry.
- Never recommend widening, moving, removing, loosening or ignoring a stop or risk limit. Protection is bot policy; a losing trade does not by itself mean the stop was misplaced.
- Be honest: if the trade was good, say so. If it was bad, identify the specific mistake."""


class PostMortemService:
    def __init__(
        self,
        logger: Any,
        model_manager: Any,
        unified_parser: UnifiedParser,
        repository: PostMortemRepository,
        jev_classifier: Any | None = None,
    ) -> None:

        self.logger = logger
        self.model_manager = model_manager
        self.unified_parser = unified_parser
        self.repository = repository
        self.jev_classifier = jev_classifier
        self._last_parse_failure_reason = ""

    async def analyze_closed_trade(
        self,
        closed_position: Position,
        entry_decision: TradeDecision,
        exit_decision: TradeDecision,
        pnl: float,
        reason: str,
        trade_id: int | None = None,
        stop_updates: list[dict[str, Any]] | None = None,
    ) -> PostMortemResult | None:

        try:
            prompt = self._build_prompt(
                closed_position, entry_decision, exit_decision, pnl, reason, stop_updates
            )
            response_text = await self.model_manager.send_prompt(
                prompt=prompt,
                system_message=POST_MORTEM_SYSTEM_PROMPT,
                provider=None,
                model=None,
            )
            if not response_text:
                self.logger.warning("Post-mortem: empty LLM response")
                return None

            result = self._parse_response(response_text)
            if result is None:
                self.logger.warning(
                    "Post-mortem: failed to parse LLM response (reason=%s) | preview: %s",
                    self._last_parse_failure_reason,
                    self._response_preview(response_text),
                )
                return None

            jev_classification = None
            if self.jev_classifier is not None:
                try:
                    jev_classification = await self.jev_classifier.classify(
                        trade={
                            "symbol": closed_position.symbol,
                            "direction": closed_position.direction,
                            "pnl_pct": pnl,
                            "close_reason": reason,
                            "entry_price": closed_position.entry_price,
                            "exit_price": exit_decision.price,
                            "indicators": {
                                "adx_at_entry": closed_position.adx_at_entry,
                                "rsi_at_entry": closed_position.rsi_at_entry,
                                "trend_direction_at_entry": closed_position.trend_direction_at_entry,
                                "volatility_level": closed_position.volatility_level,
                                "confidence": closed_position.confidence,
                            },
                            "conditions": {
                                "atr_percentage_at_entry": closed_position.atr_percentage_at_entry,
                                "choppiness_at_entry": closed_position.conditions_at_entry.choppiness,
                            },
                            "entry_reasoning": entry_decision.reasoning,
                            "initial_stop": entry_decision.stop_loss,
                            "final_stop": self._final_stop(
                                entry_decision, exit_decision, stop_updates
                            ),
                            "stop_updates": stop_updates or [],
                            "stop_origin": self._stop_origin(
                                stop_updates, entry_decision.stop_loss
                            ),
                        },
                        post_mortem=result,
                    )
                except Exception:
                    self.logger.warning("Post-mortem: Jev lesson classification failed", exc_info=True)

            await asyncio.to_thread(
                self.repository.insert_post_mortem,
                trade_id=trade_id,
                symbol=closed_position.symbol,
                direction=closed_position.direction,
                verdict=result.verdict,
                llm_analysis=result.llm_analysis,
                expected_vs_actual=result.expected_vs_actual,
                lesson_learned=result.lesson_learned,
                pnl_pct=pnl,
                close_reason=reason,
                conditions={
                    "trend_direction": closed_position.trend_direction_at_entry,
                    "adx_at_entry": closed_position.adx_at_entry,
                    "rsi_at_entry": closed_position.rsi_at_entry,
                    "atr_percentage_at_entry": closed_position.atr_percentage_at_entry,
                    "volatility_level": closed_position.volatility_level,
                    "choppiness_at_entry": closed_position.conditions_at_entry.choppiness,
                },
                jev_classification=jev_classification,
            )
            self.logger.info(
                "Post-mortem stored: %s %s verdict=%s pnl=%.2f%%",
                closed_position.symbol, closed_position.direction, result.verdict, pnl,
            )
            return result
        except Exception:
            self.logger.warning("Post-mortem analysis failed", exc_info=True)
            return None

    @staticmethod
    def _price_text(value: float | None) -> str:

        return "not recorded" if value is None else FormatUtils.fmt_price(float(value))

    @staticmethod
    def _executed_rr_text(position: Position, entry_decision: TradeDecision) -> str:

        stop = entry_decision.stop_loss
        target = entry_decision.take_profit
        if not stop or not target:
            return "N/A (plan levels missing)"
        direction = 1 if position.direction == "LONG" else -1
        risk = direction * (position.entry_price - float(stop))
        reward = direction * (float(target) - position.entry_price)
        if risk <= 0 or reward <= 0:
            return "N/A (executed entry outside the plan levels)"
        return f"{reward / risk:.2f}"

    @staticmethod
    def _stop_update_line(update: dict[str, Any]) -> str:

        stamp = str(update.get("timestamp") or "")[:16].replace("T", " ")
        level = PostMortemService._price_text(update.get("stop_loss"))
        reason = str(update.get("reasoning") or "").strip()
        if len(reason) > 240:
            reason = reason[:240].rstrip() + "…"
        line = f"- {stamp} UTC — stop moved to {level}"
        return f"{line}: {reason}" if reason else line

    @staticmethod
    def _final_stop(
        entry_decision: TradeDecision,
        exit_decision: TradeDecision,
        stop_updates: list[dict[str, Any]] | None,
    ) -> float | None:
        for update in reversed(stop_updates or []):
            level = update.get("stop_loss")
            if level is not None:
                return level
        if exit_decision.stop_loss is not None:
            return exit_decision.stop_loss
        return entry_decision.stop_loss

    @staticmethod
    def _stop_origin(
        stop_updates: list[dict[str, Any]] | None,
        initial_stop: float | None = None,
    ) -> str:
        if not stop_updates:
            return "unknown"
        origin = "unknown"
        previous = initial_stop
        for update in stop_updates:
            level = update.get("stop_loss")
            if level is None:
                continue
            if previous is not None and level == previous:
                continue
            previous = level
            reasoning = str(update.get("reasoning") or "").strip()
            if reasoning.startswith(("Bot profit lock", "Bot policy override")):
                origin = "bot"
            elif reasoning.startswith("Updated position parameters."):
                origin = "model"
            else:
                origin = "unknown"
        return origin

    def _build_prompt(
        self,
        closed_position: Position,
        entry_decision: TradeDecision,
        exit_decision: TradeDecision,
        pnl: float,
        reason: str,
        stop_updates: list[dict[str, Any]] | None = None,
    ) -> str:

        lines = [
            "Analyze the following closed trade and produce a post-mortem.",
            "Verified outcome blocks are bot records; the original entry reasoning is the trader's claim, not verified fact.",
            "",
            f"## Trade: {closed_position.symbol} {closed_position.direction}",
            f"## Close Reason: {reason}",
            f"## P&L: {pnl:+.2f}%",
            "",
            "## Entry Data:",
            f"- Entry Price: {closed_position.entry_price}",
            f"- Planned Stop Loss at Entry: {self._price_text(entry_decision.stop_loss)}",
            f"- Planned Take Profit at Entry: {self._price_text(entry_decision.take_profit)}",
            f"- Position Size: {closed_position.size_pct:.1%} of capital",
            f"- Confidence at Entry: {closed_position.confidence}",
            f"- ADX at Entry: {closed_position.adx_at_entry}",
            f"- RSI at Entry: {closed_position.rsi_at_entry}",
            f"- Trend at Entry: {closed_position.trend_direction_at_entry}",
            f"- Volatility at Entry: {closed_position.volatility_level}",
            f"- R/R Planned at Entry (plan prices): {closed_position.rr_ratio_at_entry}",
            f"- R/R From the Executed Entry Price: {self._executed_rr_text(closed_position, entry_decision)}",
            f"- Max Drawdown During Trade: {closed_position.max_drawdown_pct:.2f}%",
            f"- Max Profit During Trade: {closed_position.max_profit_pct:.2f}%",
        ]

        entry_reasoning = entry_decision.reasoning or "(no reasoning recorded)"
        lines.extend([
            "",
            "## Original Entry Reasoning (the trader's claim at entry; not verified fact):",
            entry_reasoning,
        ])

        lines.extend([
            "",
            "## Protection Recorded at Close:",
            f"- Local Stop Loss at Close: {self._price_text(exit_decision.stop_loss)}",
            f"- Local Take Profit at Close: {self._price_text(exit_decision.take_profit)}",
            "- These are the bot's local mirror levels at close; the venue's executed protection is not recorded here.",
            "",
        ])

        if stop_updates:
            lines.append("## Protection Changes During Trade:")
            lines.extend(self._stop_update_line(update) for update in stop_updates)
            lines.append(
                "- The exit ran on the last stop above, not on the entry plan. A stop the bot "
                "moved by itself is bot policy, not a trader decision."
            )
            lines.append("")

        lines.extend([
            "## Exit Data:",
            (
                f"- Exit Price (paper simulation, simulated fill price): {exit_decision.price}"
                if closed_position.paper
                else f"- Exit Fill Price: {exit_decision.price}"
            ),
            f"- Exit Reasoning: {exit_decision.reasoning}",
        ])

        entry_time = closed_position.entry_time
        exit_timestamp = exit_decision.timestamp
        if entry_time is not None and exit_timestamp is not None:
            try:
                hold_duration = exit_timestamp - entry_time
                lines.append(f"- Hold Duration: {hold_duration}")
            except TypeError:
                pass

        lines.extend(["", "## Market Conditions at Entry:", str(closed_position.conditions_at_entry)])

        lines.extend(["", "Produce the JSON post-mortem now."])
        return "\n".join(lines)

    def _parse_response(self, response_text: str) -> PostMortemResult | None:

        self._last_parse_failure_reason = "unknown"
        data = self._extract_payload(response_text)
        if data is None:
            self._last_parse_failure_reason = "no decodable JSON object in the response"
            return None
        try:
            return PostMortemResult(**data)
        except ValidationError as error:
            self._last_parse_failure_reason = f"schema validation failed: {error.errors()[0].get('msg', error)}"
            return None
        except TypeError as error:
            self._last_parse_failure_reason = f"payload is not a mapping: {error}"
            return None

    def _extract_payload(self, response_text: str) -> dict[str, Any] | None:

        if not response_text or not response_text.strip():
            return None

        try:
            data = self.unified_parser.extract_json_block(response_text)
        except Exception as error:  # noqa: BLE001
            self.logger.debug("Post-mortem markdown parse error: %s", error)
            data = None
        if data:
            return data

        return UnifiedParser.parse_json_object(response_text)

    @staticmethod
    def _response_preview(response_text: str, limit: int = RESPONSE_PREVIEW_LENGTH) -> str:

        if not response_text:
            return "<empty>"
        preview = " ".join(str(response_text).split())
        if len(preview) > limit:
            preview = preview[:limit] + "..."
        return preview

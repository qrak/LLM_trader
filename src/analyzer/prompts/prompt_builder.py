
import math
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import numpy as np

from src.logger.logger import Logger
from src.utils.data_utils import last_or_scalar

from ..analysis_context import AnalysisContext
from ..ev_diagnostics import EVInputs
from ..formatters import (
    EVFrameworkFormatter,
    LongTermFormatter,
    MarketFormatter,
    MarketOverviewFormatter,
    OhlcvTableFormatter,
    PriceLevelLadderFormatter,
    TechnicalFormatter,
)
from ..market_metrics_calculator import MarketMetricsCalculator
from .template_manager import TemplateManager
from .untrusted_context import (
    SOCIAL_CONTEXT_HEADER,
    make_nonce,
    sanitize_external_text,
    wrap_untrusted,
)

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils


class PromptBuilder:
    def __init__(
        self,
        timeframe: str | None = None,
        logger: Logger | None = None,
        config: Any = None,
        format_utils: "FormatUtils | None" = None,
        overview_formatter: MarketOverviewFormatter | None = None,
        long_term_formatter: LongTermFormatter | None = None,
        technical_formatter: TechnicalFormatter | None = None,
        market_formatter: MarketFormatter | None = None,
        ohlcv_formatter: OhlcvTableFormatter | None = None,
        ev_formatter: EVFrameworkFormatter | None = None,
        timeframe_validator: Any = None,
        template_manager: TemplateManager | None = None,
        level_ladder_formatter: PriceLevelLadderFormatter | None = None,
    ) -> None:

        self.logger = logger
        self.custom_instructions: list[str] = []
        self.context: AnalysisContext | None = None
        self.config = config
        resolved_timeframe = timeframe or (config.TIMEFRAME if config is not None else None)
        if not resolved_timeframe:
            raise ValueError("timeframe is required for PromptBuilder")
        if timeframe_validator is None:
            raise ValueError("timeframe_validator is required for PromptBuilder")
        self.timeframe = timeframe_validator.validate_and_normalize(str(resolved_timeframe))
        if format_utils is None:
            raise ValueError("format_utils is required for PromptBuilder")
        self.format_utils = format_utils
        self.timeframe_validator = timeframe_validator

        if template_manager is None:
            raise ValueError("template_manager is required for PromptBuilder")
        self.template_manager = template_manager
        self.ev_formatter = ev_formatter
        if overview_formatter is None:
            raise ValueError("overview_formatter is required for PromptBuilder")
        self.overview_formatter = overview_formatter
        if long_term_formatter is None:
            raise ValueError("long_term_formatter is required for PromptBuilder")
        self.long_term_formatter = long_term_formatter
        if technical_formatter is None:
            raise ValueError("technical_formatter is required for PromptBuilder")
        self.technical_analysis_formatter = technical_formatter
        if market_formatter is None:
            raise ValueError("market_formatter is required for PromptBuilder")
        self.market_formatter = market_formatter
        if ohlcv_formatter is None:
            raise ValueError("ohlcv_formatter is required for PromptBuilder")
        self.ohlcv_formatter = ohlcv_formatter
        if level_ladder_formatter is None:
            raise ValueError("level_ladder_formatter is required for PromptBuilder")
        self.level_ladder_formatter = level_ladder_formatter

    def build_prompt(
        self,
        context: AnalysisContext,
        additional_context: str | None = None,
        previous_indicators: dict | None = None,
        position_context: str | None = None,
        *,
        ev_inputs: EVInputs | None = None,
        history: str = "",
    ) -> str:

        self.context = context
        return self.assemble({
            "trading_context": self.build_trading_context(context),
            "ohlcv": self.ohlcv_formatter.format_section(context, self.timeframe),
            "external": self.build_external_context(additional_context),
            "history": history,
            "account": self.build_account_section(position_context, ev_inputs),
            "market_state": self.build_market_state(context),
            "market_data": self.build_market_data(context, previous_indicators),
            "payoff": (
                self.ev_formatter.build_payoff_table(ev_inputs, context.current_price, context.technical_data)
                if self.ev_formatter is not None and ev_inputs is not None else ""
            ),
        })

    SECTION_ORDER = (
        "trading_context", "ohlcv", "external", "history", "account",
        "market_state", "market_data", "payoff",
    )
    TASK = (
        "## TASK\n"
        "Based on all the data above, perform a fresh analysis following the numbered Analysis Steps. "
        "Re-derive model-scored confluence from CURRENT indicators. "
        "Treat any previous thesis as a hypothesis to retest against current evidence, not a template to repeat. "
        "If the current data contradicts the prior view, change the decision accordingly."
    )

    def assemble(self, blocks: dict[str, str]) -> str:

        return "\n\n".join(filter(None, [*(blocks.get(name, "") for name in self.SECTION_ORDER), self.TASK]))

    def build_external_context(self, additional_context: str | None) -> str:

        sections = []
        if additional_context:
            clean_context, quarantined = sanitize_external_text(additional_context)
            if quarantined and self.logger is not None:
                self.logger.warning(
                    "Quarantined %d instruction-like line(s) in external context", quarantined
                )
            sections.append(wrap_untrusted(clean_context, make_nonce(), header=SOCIAL_CONTEXT_HEADER))
        if self.custom_instructions:
            custom_context = "\n".join(self.custom_instructions)
            clean_context, quarantined = sanitize_external_text(
                custom_context, max_chars=self.config.RAG_NEWS_MAX_CHARS
            )
            if quarantined and self.logger is not None:
                self.logger.warning(
                    "Quarantined %d instruction-like line(s) in external context", quarantined
                )
            sections.append(wrap_untrusted(clean_context, make_nonce()))
        return "\n\n".join(sections)

    def build_account_section(self, position_context: str | None, ev_inputs: EVInputs | None) -> str:

        sections = []
        if position_context:
            sections.append(position_context.strip())
        if self.ev_formatter is not None and ev_inputs is not None:
            sections.append(f"## TRADING COSTS\n{self.ev_formatter.build_fee_line(ev_inputs)}")
        return "\n\n".join(sections)

    def build_market_state(self, context: AnalysisContext) -> str:

        sections = [self.build_sentiment_section(context.sentiment)]
        if context.market_overview:
            sections.append(self.overview_formatter.format_market_overview(
                context.market_overview,
                analyzed_symbol=context.symbol
            ))
            coin_data = context.market_overview.get("coin_data", {})
            if coin_data and context.symbol:
                ticker_info = coin_data.get(context.symbol.split("/")[0])
                if ticker_info:
                    sections.append(self.market_formatter.format_ticker_data(ticker_info, context.symbol))
        microstructure = context.market_microstructure or {}
        if microstructure:
            formatter = self.market_formatter
            parts = [formatter.format_microstructure_snapshot_notice(self.timeframe, microstructure)]
            if microstructure.get("order_book"):
                parts.append(formatter.format_order_book_depth(
                    microstructure["order_book"], context.symbol, self.timeframe
                ))
            if microstructure.get("recent_trades"):
                parts.append(formatter.format_trade_flow(microstructure["recent_trades"], context.symbol))
            body = "\n\n".join(part for part in parts if part)
            if body:
                sections.append(f"## {context.symbol} Live Microstructure (point-in-time snapshot)\n{body}")
        sections.append(self.market_formatter.format_funding_rate(microstructure.get("funding_rate")))
        sections.append(self.build_coin_details_section(context.coin_details))
        return "\n\n".join(section.strip() for section in sections if section and section.strip())

    def build_market_data(self, context: AnalysisContext, previous_indicators: dict | None) -> str:

        technical = self.technical_analysis_formatter
        blocks = [
            technical.format_technical_analysis(context, self.timeframe, previous_indicators),
            self.level_ladder_formatter.format_ladder(context, self.timeframe),
            self.build_market_period_metrics_section(context.market_metrics),
            self.build_higher_timeframe_section(context),
            technical.format_detected_patterns(context, self.timeframe),
        ]
        body = "\n\n".join(block for block in blocks if block)
        return f"## MARKET DATA (canonical numbers; each value appears once)\n\n{body}" if body else ""

    def build_higher_timeframe_section(self, context: AnalysisContext) -> str:

        lines = []
        if context.long_term_data:
            daily = self.long_term_formatter.format_long_term_analysis(
                context.long_term_data, context.current_price or 0.0
            )
            if daily:
                lines.append(daily)
        weekly = (context.weekly_macro_indicators or {}).get("weekly_macro_trend")
        if weekly:
            text = self.long_term_formatter._format_weekly_macro_section(weekly, context.current_price)
            if text:
                lines.append(text)
        return "### Higher Timeframe (daily and weekly)\n" + "\n".join(lines) if lines else ""

    def _supplied_windows(self) -> str:

        windows = ", ".join(label for label, _ in MarketMetricsCalculator.PERIODS)
        return (
            f"{windows} of {self.timeframe} candles and "
            f"{MarketMetricsCalculator.LONG_TERM_DAYS}d of daily candles"
        )

    def build_trading_context(self, context: AnalysisContext) -> str:
        current_time = datetime.now(timezone.utc)
        candle_status = ""
        timeframe_minutes = self.timeframe_validator.to_minutes(self.timeframe)

        if timeframe_minutes < 1440:
            total_minutes = current_time.hour * 60 + current_time.minute
            minutes_into_candle = total_minutes % timeframe_minutes
            minutes_until_close = timeframe_minutes - minutes_into_candle
            candle_status = f"\n- Next Candle Close: in {minutes_until_close} minutes"
            candle_status += "\n- Data Quality: All indicators based on CLOSED CANDLES ONLY"

        raw_history = (
            f"{OhlcvTableFormatter.CANDLES} {self.timeframe} candles, "
            f"{OhlcvTableFormatter.CANDLES} daily candles, "
            f"{OhlcvTableFormatter.WEEKLY_CANDLES} weekly candles"
        )
        day_of_week = current_time.strftime("%A")
        weekend_note = ""
        if day_of_week in ["Saturday", "Sunday"]:
            weekend_note = (
                "\n        - WEEKEND MODE: Trading volume/liquidity is typically lower. "
                "Be cautious of fakeouts/manipulation."
            )

        milestones = self._get_market_milestones(current_time)

        return (
            f"## Trading Context\n"
            f"- Symbol: {context.symbol}\n"
            f"- Current Day: {day_of_week} (UTC)\n"
            f"- Current Price: {context.current_price} (analysis reference: forming candle last price; basis for levels and payoff)\n"
            f"- Analysis Time: {current_time.strftime('%Y-%m-%d %H:%M:%S')} UTC{candle_status}{weekend_note}\n"
            f"- Primary Timeframe: {self.timeframe} ({timeframe_minutes} min/candle)\n"
            f"- Windows Supplied: {self._supplied_windows()}\n"
            f"- Raw History: {raw_history}\n"
            f"\n### Market Milestones (UTC)\n"
            f"{milestones}"
        )

    @staticmethod
    def _get_market_milestones(current_time: datetime) -> str:
        milestones = []

        def format_delta(delta: timedelta) -> str:
            total_seconds = int(delta.total_seconds())
            hours, remainder = divmod(total_seconds, 3600)
            minutes, _ = divmod(remainder, 60)
            return f"{hours}h {minutes}m"

        next_daily = (current_time + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        milestones.append(f"- Daily Close: in {format_delta(next_daily - current_time)} (00:00 UTC)")

        if current_time.weekday() == 6:
            cme_open = current_time.replace(hour=22, minute=0, second=0, microsecond=0)
            if current_time < cme_open:
                milestones.append(
                    f"- CME/Service Open: in {format_delta(cme_open - current_time)} (Today 22:00 UTC)"
                )
            else:
                milestones.append("- CME/Service Open: Currently Active (since 22:00 UTC)")

        if current_time.weekday() >= 5:
            days_until_monday = (7 - current_time.weekday()) % 7 or 7
            next_weekly = (current_time + timedelta(days=days_until_monday)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            milestones.append(
                f"- Weekly Open: in {format_delta(next_weekly - current_time)} (Mon 00:00 UTC)"
            )

        return "\n".join(milestones) if milestones else "- No major milestones within 24h"

    def build_sentiment_section(self, sentiment_data: dict[str, Any] | None) -> str:
        if not sentiment_data:
            return ""

        historical_data = sentiment_data.get("historical", [])
        sentiment_section = (
            "## Market Sentiment\n"
            f"- Fear & Greed Index now: {sentiment_data.get('fear_greed_index', 'N/A')} "
            f"({sentiment_data.get('value_classification', 'N/A')}; 0 = extreme fear, 100 = extreme greed)"
        )

        if historical_data:
            daily = []
            for day in historical_data:
                ts = day["timestamp"]
                if isinstance(ts, (int, float)):
                    date_str = self.format_utils.format_date_from_timestamp(ts)
                elif isinstance(ts, datetime):
                    date_str = ts.strftime("%Y-%m-%d")
                else:
                    date_str = str(ts)
                daily.append(f"{date_str} {day['value']}")
            sentiment_section += "\n- Daily values, newest first: " + " | ".join(daily)

        return sentiment_section

    def build_market_period_metrics_section(self, market_metrics: dict[str, Any] | None) -> str:
        if not market_metrics:
            return ""
        return self.market_formatter.format_market_period_metrics(market_metrics, self.timeframe)

    def build_coin_details_section(self, coin_details: dict[str, Any] | None) -> str:
        if not coin_details:
            return ""
        return self.market_formatter.format_coin_details_section(coin_details)

    def get_prompt_metadata(self) -> dict[str, str]:

        return self.template_manager.build_prompt_metadata()

    def validate_and_warn(self, system_prompt: str, prompt: str, token_counter: Any = None) -> dict[str, Any]:

        system_tokens = token_counter.count_tokens(system_prompt) if token_counter else max(1, len(system_prompt) // 4)
        prompt_tokens = token_counter.count_tokens(prompt) if token_counter else max(1, len(prompt) // 4)
        total_tokens = system_tokens + prompt_tokens
        warnings: list[str] = []

        if total_tokens > self.config.PROMPT_MAX_TOKENS:
            warnings.append(f"Large prompt: estimated {total_tokens} tokens")
        if "## Response Format" not in system_prompt:
            warnings.append("Missing response format section in system prompt")
        if "```json" not in system_prompt:
            warnings.append("Missing fenced JSON response example in system prompt")
        if "## Analysis Steps" not in system_prompt:
            warnings.append("Missing analysis steps section in system prompt")
        if "Analysis Time:" not in prompt:
            warnings.append("Missing analysis time in user prompt")
        normalized_system_prompt = system_prompt.lower()
        has_untrusted_context_rule = "external" in normalized_system_prompt and "untrusted" in normalized_system_prompt

        if not has_untrusted_context_rule:
            warnings.append("Missing untrusted external context rule in system prompt")
        if self._previous_context_contains_stale_prompt_rules(prompt):
            warnings.append("Previous analysis context contains stale prompt instructions")

        return {
            "valid": not warnings,
            "warnings": warnings,
            "tokens": {
                "system": system_tokens,
                "prompt": prompt_tokens,
                "total": total_tokens,
            },
            "checks": {
                "has_response_format": "## Response Format" in system_prompt,
                "has_json_example": "```json" in system_prompt,
                "has_analysis_steps": "## Analysis Steps" in system_prompt,
                "has_analysis_time": "Analysis Time:" in prompt,
                "has_untrusted_context_rule": has_untrusted_context_rule,
            },
        }

    @staticmethod
    def _previous_context_contains_stale_prompt_rules(system_prompt: str) -> bool:

        if "## PREVIOUS ANALYSIS CONTEXT" not in system_prompt:
            return False
        previous_context = system_prompt.split("## PREVIOUS ANALYSIS CONTEXT", 1)[1]
        previous_context = previous_context.split("### DETERMINISTIC TIME CHECK", 1)[0].lower()
        stale_markers = (
            "## response format",
            "allowed signals",
            "allowed `signal` values",
            "signal-specific json field rules",
            "confluence scoring",
            "position sizing formula",
            "trading signals & confidence",
            "hold signal json fields",
        )
        return any(marker in previous_context for marker in stale_markers)

    def build_system_prompt(
        self,
        symbol: str,
        context: AnalysisContext,
        dynamic_thresholds: dict[str, Any] | None = None,
        model_verbosity: str | None = None,
        *,
        pattern_quality: int | None = None,
        timeframe_alignment: str | None = None,
    ) -> str:

        self.context = context
        eff_verbosity = model_verbosity or self.config.MODEL_VERBOSITY
        base_prompt = self.template_manager.build_system_prompt(
            symbol,
            self.timeframe,
            dynamic_thresholds=dynamic_thresholds,
            model_verbosity=eff_verbosity,
        )
        analysis_steps = self.template_manager.build_analysis_steps(
            symbol,
            self._has_retested_support_resistance(),
            self._supplied_windows()
        )
        decision_rules = self.template_manager.build_decision_rules(
            model_verbosity=eff_verbosity,
            dynamic_thresholds=dynamic_thresholds
        )
        response_template = self.template_manager.build_response_template(
            model_verbosity=eff_verbosity,
            timeframe=self.timeframe,
            pattern_quality=pattern_quality,
            timeframe_alignment=timeframe_alignment,
        )
        return f"{base_prompt}\n\n{decision_rules}\n\n{analysis_steps}\n\n{response_template}"

    def add_custom_instruction(self, instruction: str) -> None:

        self.custom_instructions.append(instruction)

    def _has_retested_support_resistance(self) -> bool:

        if self.context is None:
            return False
        td = self.context.technical_data

        support = last_or_scalar(td.get("retested_support", np.nan))
        resistance = last_or_scalar(td.get("retested_resistance", np.nan))
        return math.isfinite(support) or math.isfinite(resistance)

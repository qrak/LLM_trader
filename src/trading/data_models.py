

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.utils.data_utils import SerializableMixin

LONG_ENTRY_SIGNALS = frozenset({"BUY", "LONG"})
SHORT_ENTRY_SIGNALS = frozenset({"SELL", "SHORT"})
ENTRY_SIGNALS = LONG_ENTRY_SIGNALS | SHORT_ENTRY_SIGNALS
EXIT_SIGNALS = frozenset({"CLOSE", "CLOSE_LONG", "CLOSE_SHORT"})

FILL_DIVERGENCE_MARKER = "EXIT FILL DIVERGENCE"
PHANTOM_CLOSE_MARKER = "PHANTOM ROLLBACK"

FILL_VERIFICATION_DIVERGENT = "divergent"
FILL_VERIFICATION_VERIFIED = "verified"
FILL_VERIFICATION_UNAVAILABLE = "unavailable"
MAX_MARKET_REFERENCE_WINDOW_SECONDS = 120.0
MARKET_VERIFICATION_FIELDS = (
    "fill_verification", "reference_price", "deviation_pct", "reference_source",
    "fill_timestamp", "reference_timestamp", "reference_window_start", "reference_window_end",
    "reference_window_seconds", "reference_symbol", "verification_reason",
    "reference_url", "reference_sample_count", "reference_low", "reference_high",
    "fill_checks", "verification_error",
)


def _reference_window_seconds(value: dict[str, Any]) -> float | None:

    try:
        window = float(value["reference_window_seconds"])
    except (KeyError, TypeError, ValueError, OverflowError):
        window = None
    if window is not None and math.isfinite(window) and window > 0:
        return window
    try:
        start = datetime.fromisoformat(str(value["reference_window_start"]).replace("Z", "+00:00"))
        end = datetime.fromisoformat(str(value["reference_window_end"]).replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if start.tzinfo is None or end.tzinfo is None:
        return None
    span = (end - start).total_seconds()
    return span if math.isfinite(span) and span > 0 else None


def market_verification_is_verified(value: Any) -> bool:

    if not isinstance(value, dict) or value.get("fill_verification") != "verified":
        return False
    if value.get("reference_source") != "binance_spot_agg_trades":
        return False
    try:
        fill = datetime.fromisoformat(str(value["fill_timestamp"]).replace("Z", "+00:00"))
        reference = datetime.fromisoformat(str(value["reference_timestamp"]).replace("Z", "+00:00"))
        price = float(value["reference_price"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if fill.tzinfo is None or reference.tzinfo is None:
        return False
    window = _reference_window_seconds(value)
    if window is None:
        window = 1.0
    lag = (fill - reference).total_seconds()
    return (
        math.isfinite(price) and price > 0
        and window <= MAX_MARKET_REFERENCE_WINDOW_SECONDS
        and 0 <= lag <= window
    )


def execution_quality_is_eligible(value: Any) -> bool:

    if value is None:
        return True
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return False
    return isinstance(value, dict) and value.get("eligible") is True


def is_paper_execution(quality: Any) -> bool:

    if isinstance(quality, str):
        try:
            quality = json.loads(quality)
        except ValueError:
            return False
    return isinstance(quality, dict) and quality.get("paper") is True


def recorded_fees(*fees: Any) -> float:

    return sum(
        float(fee) for fee in fees
        if isinstance(fee, (int, float)) and not isinstance(fee, bool) and math.isfinite(fee) and fee > 0
    )


def paper_pnl_after_fees(pnl_pct: float, pnl_quote: float, notional: float, fees: float) -> tuple[float, float]:

    return (pnl_pct - fees / notional * 100 if notional > 0 else pnl_pct), pnl_quote - fees


def closed_trade_is_eligible(entry_quality: Any, exit_quality: Any, exit_reasoning: str) -> bool:

    if not execution_quality_is_eligible(entry_quality) or not execution_quality_is_eligible(exit_quality):
        return False
    return FILL_DIVERGENCE_MARKER not in exit_reasoning and PHANTOM_CLOSE_MARKER not in exit_reasoning


def entry_direction(signal: str) -> str:

    normalized = signal.upper()
    if normalized in LONG_ENTRY_SIGNALS:
        return "LONG"
    if normalized in SHORT_ENTRY_SIGNALS:
        return "SHORT"
    raise ValueError(f"{signal} is not an entry signal")


class RetiredEvText:
    EV_PLAY = re.compile(r"\+EV play")
    EV_FIGURE = re.compile(r"\+?\$[\d.,]+ EV and ")
    SENTENCE_END = re.compile(r"(?<=[.;])\s+")
    RETIRED = re.compile(
        r"\bEV\b|[Ee]xpected [Vv]alue|fee threshold|-fee bar|1\.5x hurdle|USD threshold"
        r"|per BTC threshold|\bthe \d+(?:\.\d+)? threshold"
    )

    @classmethod
    def strip(cls, text: str) -> str:

        lines = []
        for line in text.split("\n"):
            line = cls.EV_FIGURE.sub("", cls.EV_PLAY.sub("preferred play", line))
            kept = [part for part in cls.SENTENCE_END.split(line) if not cls.RETIRED.search(part)]
            lines.append(" ".join(kept))
        return "\n".join(lines)


@dataclass(slots=True)
class MarketConditions(SerializableMixin):
    trend_direction: str = "NEUTRAL"
    adx: float = 0.0
    rsi: float = 50.0
    rsi_level: str = "NEUTRAL"
    volatility: str = "MEDIUM"
    atr: float = 0.0
    atr_percentage: float = 0.0
    macd_signal: str = "NEUTRAL"
    bb_position: str = "MIDDLE"
    volume_state: str = "NORMAL"
    is_weekend: bool = False
    market_sentiment: str = "NEUTRAL"
    order_book_bias: str = "BALANCED"
    fear_greed_index: int = 50
    trend_strength: float = 0.0
    timeframe_alignment: str | None = None
    choppiness: float | None = None
    vwap: float = 0.0
    mfi: float = 50.0
    cmf: float = 0.0
    bb_percent_b: float = 0.5
    chandelier_long: float = 0.0
    pfe: float = 0.0
    supertrend_direction: str = "NEUTRAL"
    social_sentiment: str = ""
    portfolio_pnl_pct: float = 0.0


@dataclass(slots=True)
class Position(SerializableMixin):

    entry_price: float
    stop_loss: float
    take_profit: float
    size: float
    entry_time: datetime
    confidence: str
    direction: str
    symbol: str
    conditions_at_entry: MarketConditions
    confluence_factors: tuple = field(default_factory=tuple)
    entry_fee: float | None = None
    entry_execution_quality: dict[str, Any] | None = None
    quote_amount: float = 0.0
    size_pct: float = 0.0
    atr_at_entry: float = 0.0
    atr_percentage_at_entry: float = 0.0
    volatility_level: str = "MEDIUM"
    sl_distance_pct: float = 0.0
    tp_distance_pct: float = 0.0
    rr_ratio_at_entry: float = 0.0
    adx_at_entry: float = 0.0
    rsi_at_entry: float = 50.0
    trend_direction_at_entry: str = "NEUTRAL"
    macd_signal_at_entry: str = "NEUTRAL"
    bb_position_at_entry: str = "MIDDLE"
    volume_state_at_entry: str = "NORMAL"
    market_sentiment_at_entry: str = "NEUTRAL"
    order_book_bias_at_entry: str = "BALANCED"
    stop_loss_type_at_entry: str = "unknown"
    stop_loss_check_interval_at_entry: str = "unknown"
    take_profit_type_at_entry: str = "unknown"
    take_profit_check_interval_at_entry: str = "unknown"
    max_drawdown_pct: float = 0.0
    max_profit_pct: float = 0.0
    regime_profile: str = "NEUTRAL"
    paper: bool = False

    def calculate_pnl(self, current_price: float) -> float:

        if self.direction == "LONG":
            return ((current_price - self.entry_price) / self.entry_price) * 100
        return ((self.entry_price - current_price) / self.entry_price) * 100

    def calculate_paper_pnl(self, exit_price: float, exit_fee: float | None) -> float:

        pnl_pct = self.calculate_pnl(exit_price)
        notional = abs(self.size) * self.entry_price
        return paper_pnl_after_fees(pnl_pct, pnl_pct / 100 * notional, notional,
                                    recorded_fees(self.entry_fee, exit_fee))[0]

    def update_metrics(self, current_price: float) -> None:

        pnl = self.calculate_pnl(current_price)

        if pnl < 0 and pnl < self.max_drawdown_pct:
            self.max_drawdown_pct = pnl

        if pnl > 0 and pnl > self.max_profit_pct:
            self.max_profit_pct = pnl

    def is_stop_hit(self, current_price: float) -> bool:

        if self.direction == "LONG":
            return current_price <= self.stop_loss
        return current_price >= self.stop_loss

    def is_target_hit(self, current_price: float) -> bool:

        if self.direction == "LONG":
            return current_price >= self.take_profit
        return current_price <= self.take_profit


@dataclass(slots=True)
class TradeDecision(SerializableMixin):
    timestamp: datetime
    symbol: str
    action: str
    confidence: str
    price: float
    stop_loss: float | None = None
    take_profit: float | None = None
    position_size: float = 0.0
    quote_amount: float = 0.0
    quantity: float = 0.0
    fee: float | None = None
    reasoning: str = ""
    indicators_json: str | dict[str, Any] | None = None
    order_id: str | None = None
    execution_quality: dict[str, Any] | None = None


@dataclass(slots=True)
class TradingMemory(SerializableMixin):
    decisions: list[TradeDecision] = field(default_factory=list)
    max_decisions: int = 10

    @staticmethod
    def _decision_key(decision: TradeDecision) -> str:

        return f"{decision.timestamp.isoformat()}|{decision.action}|{decision.price:.8f}"

    @staticmethod
    def _extract_close_reason(reasoning: str) -> str | None:

        prefix = "Position closed: "
        if not reasoning.startswith(prefix):
            return None
        remainder = reasoning[len(prefix):]
        return remainder.split(".", 1)[0].strip() or None

    @staticmethod
    def _describe_close_reason(reason: str | None, pnl_pct: float | None) -> str | None:

        if not reason:
            return None

        normalized = reason.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized != "stop_loss":
            return reason.replace("_", " ")

        if pnl_pct is None:
            return reason
        if pnl_pct > 0:
            return "profit-protecting stop"
        if pnl_pct < 0:
            return "loss-cutting stop"
        return "breakeven stop"

    @classmethod
    def _format_recent_reasoning(cls, reasoning: str, pnl_pct: float | None) -> str:

        raw_reason = cls._extract_close_reason(reasoning)
        display_reason = cls._describe_close_reason(raw_reason, pnl_pct)
        if not raw_reason or not display_reason or display_reason == raw_reason:
            return reasoning
        return reasoning.replace(f"Position closed: {raw_reason}", f"Position closed: {display_reason}", 1)

    def add_decision(self, decision: TradeDecision) -> None:

        self.decisions.append(decision)
        if len(self.decisions) > self.max_decisions:
            self.decisions.pop(0)

    def get_context_summary(
        self,
        full_history: list["TradeDecision"] | None = None,
        initial_capital: float | None = None,
    ) -> str:

        if not self.decisions:
            return ""

        recent_source = full_history if full_history else self.decisions
        recent = recent_source[-5:]
        lines = []
        if recent:
            lines.append("## Recent Trading History (Last 5 Decisions):")

        history_to_analyze = full_history if full_history else self.decisions
        def _ensure_utc(dt: datetime) -> datetime:
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt
        if full_history is not None and full_history is not self.decisions:
            history_to_analyze = sorted(history_to_analyze, key=lambda x: _ensure_utc(x.timestamp))
        total_pnl_quote = 0.0
        sum_trade_pnl_pct = 0.0
        total_entry_quote = 0.0
        closed_trades = 0
        winning_trades = 0
        close_pnl_by_key: dict[str, float] = {}

        open_position = None
        for decision in history_to_analyze:
            if decision.action in ENTRY_SIGNALS:
                open_position = decision
            elif decision.action in EXIT_SIGNALS and open_position:
                if not closed_trade_is_eligible(
                        open_position.execution_quality, decision.execution_quality, decision.reasoning):
                    open_position = None
                    continue
                if open_position.action in LONG_ENTRY_SIGNALS:
                    pnl_pct = ((decision.price - open_position.price) / open_position.price) * 100
                    pnl_quote = (decision.price - open_position.price) * open_position.quantity
                else:
                    pnl_pct = ((open_position.price - decision.price) / open_position.price) * 100
                    pnl_quote = (open_position.price - decision.price) * open_position.quantity

                if is_paper_execution(decision.execution_quality):
                    quantity = decision.quantity or open_position.quantity
                    notional = quantity * open_position.price or open_position.quote_amount
                    pnl_pct, pnl_quote = paper_pnl_after_fees(
                        pnl_pct, pnl_pct / 100 * notional, notional, recorded_fees(open_position.fee, decision.fee),
                    )
                total_pnl_quote += pnl_quote
                sum_trade_pnl_pct += pnl_pct
                total_entry_quote += open_position.quote_amount or (open_position.price * open_position.quantity)
                closed_trades += 1
                if pnl_pct > 0:
                    winning_trades += 1
                close_pnl_by_key[self._decision_key(decision)] = pnl_pct
                open_position = None

        for decision in recent:
            time_str = f"{decision.timestamp.strftime('%Y-%m-%d %H:%M')} UTC"
            reasoning = self._format_recent_reasoning(
                RetiredEvText.strip(decision.reasoning),
                close_pnl_by_key.get(self._decision_key(decision)),
            )
            lines.append(
                f"- [{time_str}] {decision.action} @ ${decision.price:,.2f} "
                f"(Conf: {decision.confidence}) - {reasoning}"
            )

        if closed_trades > 0:
            pnl_pct_basis = initial_capital if initial_capital is not None else total_entry_quote
            total_pnl_pct = (total_pnl_quote / pnl_pct_basis) * 100 if pnl_pct_basis > 0 else 0.0
            avg_pnl_pct = sum_trade_pnl_pct / closed_trades
            win_rate = (winning_trades / closed_trades) * 100
            lines.append("")
            lines.append(f"## Overall Performance ({closed_trades} Total Closed Trades):")
            lines.append(f"- Total P&L: ${total_pnl_quote:+,.2f} ({total_pnl_pct:+.2f}%)")
            lines.append(f"- Average P&L per Trade: {avg_pnl_pct:+.2f}%")
            lines.append(f"- Win Rate: {win_rate:.1f}% ({winning_trades}/{closed_trades} trades)")

        return "\n".join(lines)

@dataclass(frozen=True)
class LocalExitRequest:
    reason: str
    observed_price: float
    state: str
    intent_key: str
    order_id: str | None
    detail: str


@dataclass(frozen=True)
class UnconfirmedIntentAlert:
    message: str
    intent_key: str | None
    created_at: datetime


@dataclass(slots=True)
class VectorSearchResult(SerializableMixin):
    id: str
    document: str
    similarity: float
    recency: float
    hybrid_score: float
    metadata: dict[str, Any]


@dataclass(slots=True)
class ExitExecutionContext:
    stop_loss_type: str = "unknown"
    stop_loss_check_interval: str = "unknown"
    take_profit_type: str = "unknown"
    take_profit_check_interval: str = "unknown"

    def to_dict(self) -> dict[str, str]:

        return {
            "stop_loss_type": self.stop_loss_type,
            "stop_loss_check_interval": self.stop_loss_check_interval,
            "take_profit_type": self.take_profit_type,
            "take_profit_check_interval": self.take_profit_check_interval,
        }

    def with_defaults(self, defaults: "ExitExecutionContext") -> "ExitExecutionContext":

        return ExitExecutionContext(
            stop_loss_type=self.stop_loss_type if self.stop_loss_type != "unknown" else defaults.stop_loss_type,
            stop_loss_check_interval=(
                self.stop_loss_check_interval if self.stop_loss_check_interval != "unknown"
                else defaults.stop_loss_check_interval
            ),
            take_profit_type=self.take_profit_type if self.take_profit_type != "unknown" else defaults.take_profit_type,
            take_profit_check_interval=(
                self.take_profit_check_interval if self.take_profit_check_interval != "unknown"
                else defaults.take_profit_check_interval
            ),
        )


@dataclass(slots=True)
class RiskAssessment(SerializableMixin):
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    size_pct: float
    quote_amount: float
    entry_fee: float | None
    sl_distance_pct: float
    tp_distance_pct: float
    rr_ratio: float
    volatility_level: str
    regime_profile: str = "NEUTRAL"


@dataclass(slots=True)
class ClosedTradeResult(SerializableMixin):
    entry_price: float
    exit_price: float
    pnl_pct: float
    pnl_quote: float
    quantity: float
    direction: str


@dataclass(slots=True)
class ProviderCostStats(SerializableMixin):
    total_cost: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0

@dataclass(slots=True, frozen=True)
class MarketSnapshot:
    trend_direction: str = "NEUTRAL"
    adx: float = 0.0
    rsi: float = 50.0
    volatility_level: str = "MEDIUM"
    rsi_level: str = "NEUTRAL"
    macd_signal: str = "NEUTRAL"
    volume_state: str = "NORMAL"
    bb_position: str = "MIDDLE"
    is_weekend: bool = False
    market_sentiment: str = "NEUTRAL"
    order_book_bias: str = "BALANCED"
    exit_execution_context: ExitExecutionContext | None = None
    choppiness: float | None = None
    trend_strength: float = 0.0
    atr_percentage: float = 0.0
    mfi: float | None = None
    cmf: float | None = None
    vwap: float = 0.0
    supertrend_direction: str = "NEUTRAL"

    @classmethod
    def from_conditions(
        cls,
        conditions: "MarketConditions",
        exit_execution_context: "ExitExecutionContext | None" = None,
    ) -> "MarketSnapshot":

        return cls(
            trend_direction=conditions.trend_direction,
            adx=float(conditions.adx),
            volatility_level=conditions.volatility,
            rsi_level=conditions.rsi_level,
            macd_signal=conditions.macd_signal,
            volume_state=conditions.volume_state,
            bb_position=conditions.bb_position,
            is_weekend=conditions.is_weekend,
            market_sentiment=conditions.market_sentiment,
            order_book_bias=conditions.order_book_bias,
            exit_execution_context=exit_execution_context,
        )



import copy
import io
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Self

from src.trading.data_models import (
    ENTRY_SIGNALS,
    EXIT_SIGNALS,
    LONG_ENTRY_SIGNALS,
    closed_trade_is_eligible,
    is_paper_execution,
    paper_pnl_after_fees,
    recorded_fees,
)

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.parsing.unified_parser import UnifiedParser
    from src.utils.format_utils import FormatUtils


ENTRY_ACTIONS = ENTRY_SIGNALS
EXIT_ACTIONS = EXIT_SIGNALS


def format_commission(fee: float | None) -> str:

    if fee is None:
        return "unknown (no fill/order fee data)"
    return f"${fee:.4f}"


class BaseNotifier(ABC):
    def __init__(self, logger, config: "Config", unified_parser: "UnifiedParser", formatter: "FormatUtils") -> None:

        self.logger = logger
        self.config = config
        self.unified_parser = unified_parser
        self.formatter = formatter
        self.is_initialized = False

    def with_config(self, config: "Config") -> Self:

        bound = copy.copy(self)
        bound.config = config
        return bound

    def format_exit_monitoring(self) -> str:

        timeframe = self.config.TIMEFRAME
        stop_type = self.config.STOP_LOSS_TYPE
        take_profit_type = self.config.TAKE_PROFIT_TYPE
        stop_interval = self.config.STOP_LOSS_CHECK_INTERVAL
        take_profit_interval = self.config.TAKE_PROFIT_CHECK_INTERVAL

        def label(short_name: str, exit_type: str, interval: str) -> str:
            if exit_type == "hard":
                return f"{short_name}: hard / {interval}"
            return f"{short_name}: soft / {timeframe} close"

        return " | ".join([
            label("SL", stop_type, stop_interval),
            label("TP", take_profit_type, take_profit_interval),
        ])

    @abstractmethod
    async def start(self) -> None:
        pass

    @abstractmethod
    async def wait_until_ready(self) -> None:
        pass

    @abstractmethod
    async def send_message(
            self,
            message: str,
            channel_id: int,
            expire_after: int | None = None
    ) -> Any:
        pass

    @abstractmethod
    async def send_analysis_notification(
            self,
            result: dict,
            symbol: str,
            timeframe: str,
            channel_id: int,
            chart_image: io.BytesIO | None = None,
            execution_note: str | None = None
    ) -> None:
        pass

    @abstractmethod
    async def send_position_status(
            self,
            position: Any,
            current_price: float,
            channel_id: int,
            *,
            verification: str = "unverified",
            verified_at: Any = None,
            verification_detail: str | None = None
    ) -> None:
        pass

    @abstractmethod
    async def send_performance_stats(
            self,
            trade_history: list[dict[str, Any]],
            symbol: str,
            channel_id: int
    ) -> None:
        pass

    @staticmethod
    def get_action_styling(action: str) -> tuple[str, str]:

        color_map = {
            "BUY": "green",
            "SELL": "red",
            "HOLD": "grey",
            "CLOSE": "orange",
            "CLOSE_LONG": "orange",
            "CLOSE_SHORT": "orange",
            "UPDATE": "blue",
        }
        emoji_map = {
            "BUY": "🟢",
            "SELL": "🔴",
            "HOLD": "⚪",
            "CLOSE": "🟠",
            "CLOSE_LONG": "🟠",
            "CLOSE_SHORT": "🟠",
            "UPDATE": "🔵",
        }
        return color_map.get(action, "grey"), emoji_map.get(action, "📊")

    @staticmethod
    def get_pnl_styling(pnl_pct: float) -> tuple[str, str]:

        if pnl_pct > 0:
            return "green", "📈"
        if pnl_pct < 0:
            return "red", "📉"
        return "grey", "➡️"


    def calculate_position_pnl(
            self,
            position: Any,
            current_price: float
    ) -> tuple[float, float]:

        pnl_pct = position.calculate_pnl(current_price)
        if position.direction == "LONG":
            pnl_quote = (current_price - position.entry_price) * position.size
        else:
            pnl_quote = (position.entry_price - current_price) * position.size
        return pnl_pct, pnl_quote

    def calculate_stop_target_distances(
            self,
            position: Any,
            current_price: float
    ) -> tuple[float, float]:

        if current_price is None or current_price <= 0:
            return 0.0, 0.0
        if position.direction == "LONG":
            stop_distance_pct = ((position.stop_loss - current_price) / current_price) * 100
            target_distance_pct = ((position.take_profit - current_price) / current_price) * 100
        else:
            stop_distance_pct = ((current_price - position.stop_loss) / current_price) * 100
            target_distance_pct = ((current_price - position.take_profit) / current_price) * 100
        return stop_distance_pct, target_distance_pct

    @staticmethod
    def calculate_time_held(entry_time: datetime) -> float:

        now = datetime.now(timezone.utc)
        if entry_time.tzinfo is None:
            entry_time = entry_time.replace(tzinfo=timezone.utc)
        time_held = now - entry_time
        return time_held.total_seconds() / 3600

    @staticmethod
    def _extract_close_reason(decision_dict: dict[str, Any]) -> str | None:

        close_reason = decision_dict.get("close_reason")
        if close_reason:
            return str(close_reason)

        reasoning = str(decision_dict.get("reasoning", ""))
        prefix = "Position closed: "
        if reasoning.startswith(prefix):
            parsed_reason = reasoning[len(prefix):].split(".", 1)[0].strip()
            return parsed_reason or None

        return None

    @staticmethod
    def _format_close_reason(close_reason: str | None) -> str | None:

        if not close_reason:
            return None
        return close_reason.replace("_", " ").strip().lower()

    def calculate_performance_stats(
            self,
            trade_history: list[dict[str, Any]]
    ) -> dict[str, Any] | None:

        if not trade_history:
            return None

        total_pnl_quote = 0.0
        sum_trade_pnl_pct = 0.0
        total_fees = 0.0
        net_fees = 0.0
        fees_unknown_trades = 0
        closed_trades = 0
        winning_trades = 0
        open_position = None
        last_closed_trade = None

        for decision_dict in trade_history:
            action = decision_dict.get("action", "")
            price = decision_dict.get("price", 0)

            if action in ENTRY_ACTIONS:
                open_position = decision_dict
            elif action in EXIT_ACTIONS and open_position:
                if not closed_trade_is_eligible(
                        open_position.get("execution_quality"),
                        decision_dict.get("execution_quality"),
                        str(decision_dict.get("reasoning") or "")):
                    open_position = None
                    continue
                open_action = open_position.get("action", "")
                open_price = open_position.get("price", 0)
                open_quantity = open_position.get("quantity", 0.0)
                filled = decision_dict.get("quantity") or 0.0
                if filled > 0 and abs(filled - open_quantity) > max(1e-9, open_quantity * 0.01):
                    open_quantity = filled

                if open_action in LONG_ENTRY_SIGNALS:
                    pnl_pct = ((price - open_price) / open_price) * 100
                    pnl_quote = (price - open_price) * open_quantity
                else:
                    pnl_pct = ((open_price - price) / open_price) * 100
                    pnl_quote = (open_price - price) * open_quantity

                entry_fee = open_position.get("fee")
                exit_fee = decision_dict.get("fee")
                paper = is_paper_execution(decision_dict.get("execution_quality"))
                fees = recorded_fees(entry_fee, exit_fee)
                if entry_fee is None or exit_fee is None:
                    fees_unknown_trades += 1
                if paper or (entry_fee is not None and exit_fee is not None):
                    total_fees += fees
                if paper:
                    pnl_pct, pnl_quote = paper_pnl_after_fees(pnl_pct, pnl_quote, open_price * open_quantity, fees)
                elif entry_fee is not None and exit_fee is not None:
                    net_fees += fees

                total_pnl_quote += pnl_quote
                sum_trade_pnl_pct += pnl_pct
                closed_trades += 1

                if pnl_pct > 0:
                    winning_trades += 1

                last_closed_trade = {
                    "outcome": "WIN" if pnl_pct > 0 else "LOSS" if pnl_pct < 0 else "BREAKEVEN",
                    "close_reason": self._format_close_reason(self._extract_close_reason(decision_dict)),
                    "pnl_pct": pnl_pct,
                    "pnl_quote": pnl_quote,
                }
                open_position = None

        if closed_trades == 0:
            return None

        total_pnl_pct = (
            (total_pnl_quote / self.config.DEMO_QUOTE_CAPITAL) * 100
            if self.config.DEMO_QUOTE_CAPITAL > 0
            else 0.0
        )

        return {
            "total_pnl_quote": total_pnl_quote,
            "total_pnl_pct": total_pnl_pct,
            "total_fees": total_fees,
            "fees_unknown_trades": fees_unknown_trades,
            "fees_complete": fees_unknown_trades == 0,
            "closed_trades": closed_trades,
            "winning_trades": winning_trades,
            "avg_pnl_pct": sum_trade_pnl_pct / closed_trades,
            "win_rate": (winning_trades / closed_trades) * 100,
            "net_pnl": total_pnl_quote - net_fees,
            "last_closed_trade": last_closed_trade,
        }

    @staticmethod
    def extract_analysis_fields(analysis: dict) -> dict[str, Any]:

        return {
            "signal": analysis.get("signal", "UNKNOWN"),
            "confidence": analysis.get("confidence", 0),
            "entry_price": analysis.get("entry_price"),
            "stop_loss": analysis.get("stop_loss"),
            "take_profit": analysis.get("take_profit"),
            "risk_reward_ratio": analysis.get("risk_reward_ratio"),
            "trend": BaseNotifier._dict_or_empty(analysis.get("trend")),
            "key_levels": BaseNotifier._dict_or_empty(analysis.get("key_levels")),
        }

    @staticmethod
    def _dict_or_empty(value: Any) -> dict:

        return value if isinstance(value, dict) else {}

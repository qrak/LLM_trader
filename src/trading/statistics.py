

from typing import TYPE_CHECKING

from src.logger.logger import Logger

from .statistics_calculator import StatisticsCalculator

if TYPE_CHECKING:
    from src.managers.persistence_manager import PersistenceManager

    from .account import TradingAccountService


class TradingStatisticsService:
    def __init__(
        self,
        logger: Logger,
        persistence: "PersistenceManager",
        account: "TradingAccountService | None" = None,
    ):

        self.logger = logger
        self.persistence = persistence
        self.account = account
        self.statistics = persistence.load_statistics()

    def recalculate(self, initial_capital: float = 10000.0) -> None:

        history = self.persistence.load_trade_history(limit=None)
        self.statistics = StatisticsCalculator.calculate_from_history(
            history, initial_capital, warn=self.logger.warning
        )
        self.persistence.save_statistics(self.statistics)
        if self.account is not None:
            self.account.recalculate(initial_capital)
        self.logger.info("Recalculated statistics: %s trades, Win Rate: %.1f%%, Sharpe: %.2f", self.statistics.total_trades, self.statistics.win_rate, self.statistics.sharpe_ratio)

    def get_current_capital(self, initial_capital: float) -> float:

        if self.account is not None:
            return self.account.get_current_capital()
        if self.statistics.total_trades == 0:
            return initial_capital
        return self.statistics.current_capital

    def get_context(self) -> str:

        stats = self.account.statistics if self.account is not None else self.statistics
        return StatisticsCalculator.format_context(stats)

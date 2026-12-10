

from typing import TYPE_CHECKING, Any

from src.logger.logger import Logger

from .data_models import TradeDecision, TradingMemory

if TYPE_CHECKING:
    from src.managers.persistence_manager import PersistenceManager


class TradingMemoryService:
    def __init__(
        self,
        logger: Logger,
        persistence: "PersistenceManager",
        max_memory: int = 10,
        vector_memory: Any | None = None,
        initial_capital: float | None = None,
    ):

        self.logger = logger
        self.persistence = persistence
        self.max_memory = max_memory
        self.vector_memory = vector_memory
        self.initial_capital = initial_capital
        self.memory = self._build_memory_from_history()

    def add_decision(self, decision: TradeDecision) -> None:

        self.memory.add_decision(decision)

    def refresh_from_history(self) -> None:

        self.memory = self._build_memory_from_history()

    def _build_memory_from_history(self) -> TradingMemory:

        memory = TradingMemory(max_decisions=self.max_memory)

        history = self.persistence.load_trade_history()
        if not history:
            return memory

        recent_history = history[-self.max_memory:]

        for trade_data in recent_history:
            try:
                decision = TradeDecision.from_dict(trade_data)
                memory.add_decision(decision)
            except (KeyError, TypeError, ValueError) as e:
                self.logger.warning("Could not load decision from history: %s", e)

        self.logger.info("Built memory with %s decisions from history", len(memory.decisions))
        return memory


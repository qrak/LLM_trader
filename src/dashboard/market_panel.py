from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.dashboard.dashboard_state import DashboardState

if TYPE_CHECKING:
    from src.config.loader import Config


@dataclass(slots=True)
class MarketPanel:
    market_id: str
    config: "Config"
    brain_service: Any
    vector_memory: Any
    analysis_engine: Any
    persistence: Any
    post_mortem_repo: Any
    dashboard_state: DashboardState
    account: Any = None

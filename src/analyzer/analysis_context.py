

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from src.config.markets import DEFAULT_STRATEGY_PROFILE
from src.utils.data_utils import SerializableMixin


@dataclass
class AnalysisContext(SerializableMixin):
    symbol: str
    strategy_profile: str = DEFAULT_STRATEGY_PROFILE
    exchange: str | None = None
    timeframe: str | None = None
    ohlcv_candles: np.ndarray | None = None
    current_price: float | None = None
    timestamps: list[datetime] | None = None
    technical_data: dict[str, Any] = field(default_factory=dict)
    technical_history: dict[str, Any] = field(default_factory=dict)
    technical_patterns: dict[str, Any] = field(default_factory=dict)
    market_metrics: dict[str, Any] = field(default_factory=dict)
    sentiment: dict[str, Any] | None = None
    long_term_data: dict[str, Any] | None = None
    weekly_macro_indicators: dict[str, Any] | None = None
    market_overview: dict[str, Any] = field(default_factory=dict)
    market_microstructure: dict[str, Any] = field(default_factory=dict)
    weekly_ohlcv: np.ndarray | None = None
    coin_details: dict[str, Any] = field(default_factory=dict)

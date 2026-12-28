

import math
from typing import TYPE_CHECKING, Any

from src.indicators.price.risk_reward import risk_reward_ratio_numba
from src.logger.logger import Logger
from src.trading.regime_risk_profile import RegimeRiskProfileSelector

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.trading.data_models import MarketConditions, RiskAssessment


_CONFIG_COST_MISSING = object()


def _positive_fraction(value: Any) -> float:

    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _microstructure_spread_fraction(microstructure: Any) -> float:

    if not isinstance(microstructure, dict):
        return 0.0
    order_book = microstructure.get("order_book")
    if isinstance(order_book, dict):
        spread_percent = _positive_fraction(order_book.get("spread_percent"))
        if spread_percent > 0:
            return spread_percent / 100.0
        spread = _positive_fraction(order_book.get("spread"))
        reference = _positive_fraction(order_book.get("mid_price") or order_book.get("best_bid"))
        if spread > 0 and reference > 0:
            return spread / reference
    ticker = microstructure.get("ticker")
    if isinstance(ticker, dict):
        bid = _positive_fraction(ticker.get("bid") if ticker.get("bid") is not None else ticker.get("BID"))
        ask = _positive_fraction(ticker.get("ask") if ticker.get("ask") is not None else ticker.get("ASK"))
        if bid > 0 and ask > bid:
            mid = (bid + ask) / 2.0
            return (ask - bid) / mid if mid > 0 else 0.0
    return 0.0


def _microstructure_tick_size(microstructure: Any) -> float:

    if not isinstance(microstructure, dict):
        return 0.0
    direct = _positive_fraction(microstructure.get("tick_size"))
    if direct > 0:
        return direct
    order_book = microstructure.get("order_book")
    if isinstance(order_book, dict):
        return _positive_fraction(order_book.get("tick_size"))
    return 0.0


def _config_cost_fraction(config: Any, attribute: str) -> float:

    raw = getattr(config, attribute, _CONFIG_COST_MISSING)
    if raw is _CONFIG_COST_MISSING:
        raise ValueError(f"{attribute} is missing from config")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{attribute} must be a finite non-negative number")
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{attribute} must be a finite non-negative number")
    return value


def compute_technical_min_sl_fraction(
    config: Any,
    current_price: float,
    market_microstructure: dict[str, Any] | None = None,
    *,
    spread_fraction: float | None = None,
    tick_size: float | None = None,
) -> float:

    if isinstance(current_price, bool) or not isinstance(current_price, (int, float)):
        raise TypeError("current_price must be a finite positive number")
    price = float(current_price)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("current_price must be a finite positive number")
    fee = _config_cost_fraction(config, "TRANSACTION_FEE_PERCENT")
    slippage = _config_cost_fraction(config, "SLIPPAGE_PERCENT")
    round_trip_cost = 2.0 * (fee + slippage)
    spread = _positive_fraction(spread_fraction)
    if spread_fraction is None:
        spread = _microstructure_spread_fraction(market_microstructure)
    tick = _positive_fraction(tick_size)
    if tick_size is None:
        tick = _microstructure_tick_size(market_microstructure)
    tick_fraction = tick / price if tick > 0 else 0.0
    return max(round_trip_cost + spread, tick_fraction)


class RiskManager:
    def __init__(self, logger: Logger, config: "Config"):
        self.logger = logger
        self.config = config
        self._last_frictions: list[dict[str, Any]] = []
        self.regime_profile_selector = RegimeRiskProfileSelector()

    def validate_signal(self, signal: str) -> bool:

        return signal in ("BUY", "SELL", "CLOSE", "CLOSE_LONG", "CLOSE_SHORT")

    def _is_valid_position_size(self, position_size: float | None) -> bool:

        return position_size is not None and math.isfinite(position_size) and position_size > 0

    def _get_confidence_fallback_size(self, confidence: str) -> float:

        fallback_sizes = {
            "HIGH": self.config.POSITION_SIZE_FALLBACK_HIGH,
            "MEDIUM": self.config.POSITION_SIZE_FALLBACK_MEDIUM,
            "LOW": self.config.POSITION_SIZE_FALLBACK_LOW,
        }
        fallback_size = fallback_sizes.get(confidence.upper(), self.config.POSITION_SIZE_FALLBACK_MEDIUM)
        if math.isfinite(fallback_size) and fallback_size > 0:
            return fallback_size
        self.logger.warning(
            "Configured fallback position size for %s confidence is invalid, using MEDIUM fallback",
            confidence,
        )
        return self.config.POSITION_SIZE_FALLBACK_MEDIUM

    def _resolve_position_size_pct(self, position_size: float | None, confidence: str,
                                   profile_cap: float | None = None) -> float:

        config_cap = self.config.MAX_POSITION_SIZE
        if not math.isfinite(config_cap) or config_cap <= 0:
            raise ValueError("MAX_POSITION_SIZE must be a positive finite decimal")
        max_size = config_cap if profile_cap is None else min(profile_cap, config_cap)
        if not math.isfinite(max_size) or max_size <= 0:
            raise ValueError("effective position size cap must be a positive finite decimal")

        if position_size is not None and self._is_valid_position_size(position_size):
            requested_size = position_size
            source = "AI"
        else:
            requested_size = self._get_confidence_fallback_size(confidence)
            source = f"configured {confidence.upper()} confidence fallback"
            self.logger.info("Using %s position size: %.2f%%", source, requested_size * 100)

        final_size_pct = min(requested_size, max_size)
        if requested_size > max_size:
            self.logger.warning(
                "%s position size %.2f%% exceeds cap %.2f%%, clamping",
                source,
                requested_size * 100,
                max_size * 100,
            )
            self._last_frictions.append({
                "guard_type": "position_size_clamp",
                "direction": "N/A",
                "suggested_size": requested_size,
                "max_size": max_size,
                "detail": f"Position size {requested_size*100:.1f}% clamped to max {max_size*100:.1f}%",
            })
        self.logger.debug(
            "Resolved position size: source=%s requested=%.4f cap=%.4f final=%.4f",
            source,
            requested_size,
            max_size,
            final_size_pct,
        )
        return final_size_pct

    def _clamp_sl_distance(
        self, final_sl: float, direction: str, current_price: float, volatility_level: str
    ) -> tuple[float, bool]:

        sl_distance_raw = abs(current_price - final_sl) / current_price
        if sl_distance_raw <= 0.10:
            return final_sl, False
        self.logger.warning("SL distance %s exceeds 10%% max, clamping", f"{sl_distance_raw:.1%}")
        self._last_frictions.append({
            "guard_type": "sl_distance_max",
            "direction": direction,
            "suggested_sl": final_sl,
            "suggested_sl_pct": sl_distance_raw,
            "corrected_sl_pct": 0.10,
            "current_price": current_price,
            "volatility_level": volatility_level,
            "detail": f"SL distance {sl_distance_raw*100:.1f}% clamped to max 10%",
        })
        if direction == "LONG":
            return current_price * 0.90, True
        return current_price * 1.10, True

    def _clamp_tp_distance(
        self, final_tp: float, direction: str, current_price: float, volatility_level: str
    ) -> tuple[float, bool]:

        tp_distance_raw = abs(final_tp - current_price) / current_price
        if tp_distance_raw <= 0.50:
            return final_tp, False
        self.logger.warning("TP distance %s exceeds 50%% max, clamping", f"{tp_distance_raw:.1%}")
        self._last_frictions.append({
            "guard_type": "tp_distance_max",
            "direction": direction,
            "suggested_tp": final_tp,
            "suggested_tp_pct": tp_distance_raw,
            "corrected_tp_pct": 0.50,
            "current_price": current_price,
            "volatility_level": volatility_level,
            "detail": f"TP distance {tp_distance_raw*100:.1f}% clamped to max 50%",
        })
        if direction == "LONG":
            return current_price * 1.50, True
        return current_price * 0.50, True

    def calculate_entry_parameters(
        self,
        signal: str,
        current_price: float,
        capital: float,
        confidence: str,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        position_size: float | None = None,
        market_conditions: "MarketConditions | None" = None,
        choppiness: float | None = None,
    ) -> "RiskAssessment":

        from src.trading.data_models import RiskAssessment, entry_direction
        if not math.isfinite(current_price) or current_price <= 0:
            raise ValueError("current_price must be a positive finite number")
        if not math.isfinite(capital) or capital < 0:
            raise ValueError("capital must be a non-negative finite number")
        direction = entry_direction(signal)
        mc = market_conditions
        model_sl = float(stop_loss) if stop_loss and stop_loss > 0 else None
        model_tp = float(take_profit) if take_profit and take_profit > 0 else None
        sl_source = "model" if model_sl is not None else "policy"
        tp_source = "model" if model_tp is not None else "policy"

        atr = _positive_fraction(mc.atr) if mc else 0.0
        if atr <= 0:
            atr = current_price * RegimeRiskProfileSelector.UNMEASURED_ATR_PCT / 100
        atr_pct = _positive_fraction(mc.atr_percentage) if mc else 0.0
        if atr_pct <= 0:
            atr_pct = (atr / current_price) * 100

        if atr_pct > 3:
            volatility_level = "HIGH"
        elif atr_pct < 1.5:
            volatility_level = "LOW"
        else:
            volatility_level = "MEDIUM"

        profile = self.regime_profile_selector.select_profile(
            choppiness=choppiness,
            atr_percentage=atr_pct,
        )
        sl_mult = self.regime_profile_selector.get_sl_multiplier(profile)
        tp_mult = self.regime_profile_selector.get_tp_multiplier(profile)

        dynamic_sl_distance = atr * sl_mult
        dynamic_tp_distance = atr * tp_mult

        if direction == "LONG":
            dynamic_sl = current_price - dynamic_sl_distance
            dynamic_tp = current_price + dynamic_tp_distance
        else:
            dynamic_sl = current_price + dynamic_sl_distance
            dynamic_tp = current_price - dynamic_tp_distance

        if stop_loss and stop_loss > 0:
            final_sl = stop_loss
            self.logger.debug("Using AI-provided SL: $%s", f"{final_sl:,.2f}")
        else:
            final_sl = dynamic_sl
            self.logger.info("Using dynamic SL (2x ATR): $%s", f"{final_sl:,.2f}")

        if take_profit and take_profit > 0:
            final_tp = take_profit
            self.logger.debug("Using AI-provided TP: $%s", f"{final_tp:,.2f}")
        else:
            final_tp = dynamic_tp
            self.logger.info("Using dynamic TP (4x ATR): $%s", f"{final_tp:,.2f}")

        final_sl, sl_clamped = self._clamp_sl_distance(
            final_sl, direction, current_price, volatility_level
        )
        if sl_clamped:
            sl_source = "policy"

        final_tp, tp_clamped = self._clamp_tp_distance(
            final_tp, direction, current_price, volatility_level
        )
        if tp_clamped:
            tp_source = "policy"

        if direction == "LONG":
            sl_replaced = False
            tp_replaced = False
            if final_sl >= current_price:
                self.logger.warning("Invalid SL for LONG (%s >= %s), using dynamic", final_sl, current_price)
                sl_source = "policy"
                self._last_frictions.append({
                    "guard_type": "sl_below_entry",
                    "direction": direction,
                    "suggested_sl": final_sl,
                    "dynamic_sl": dynamic_sl,
                    "current_price": current_price,
                    "volatility_level": volatility_level,
                    "detail": f"SL ${final_sl:,.2f} was above/at entry ${current_price:,.2f}, using dynamic",
                })
                final_sl = dynamic_sl
                sl_replaced = True
            if final_tp <= current_price:
                self.logger.warning("Invalid TP for LONG (%s <= %s), using dynamic", final_tp, current_price)
                tp_source = "policy"
                self._last_frictions.append({
                    "guard_type": "tp_below_entry",
                    "direction": direction,
                    "suggested_tp": final_tp,
                    "dynamic_tp": dynamic_tp,
                    "current_price": current_price,
                    "volatility_level": volatility_level,
                    "detail": f"TP ${final_tp:,.2f} was below/at entry ${current_price:,.2f}, using dynamic",
                })
                final_tp = dynamic_tp
                tp_replaced = True
        else:
            sl_replaced = False
            tp_replaced = False
            if final_sl <= current_price:
                self.logger.warning("Invalid SL for SHORT (%s <= %s), using dynamic", final_sl, current_price)
                sl_source = "policy"
                self._last_frictions.append({
                    "guard_type": "sl_below_entry",
                    "direction": direction,
                    "suggested_sl": final_sl,
                    "dynamic_sl": dynamic_sl,
                    "current_price": current_price,
                    "volatility_level": volatility_level,
                    "detail": f"SL ${final_sl:,.2f} was below/at entry ${current_price:,.2f}, using dynamic",
                })
                final_sl = dynamic_sl
                sl_replaced = True
            if final_tp >= current_price:
                self.logger.warning("Invalid TP for SHORT (%s >= %s), using dynamic", final_tp, current_price)
                tp_source = "policy"
                self._last_frictions.append({
                    "guard_type": "tp_below_entry",
                    "direction": direction,
                    "suggested_tp": final_tp,
                    "dynamic_tp": dynamic_tp,
                    "current_price": current_price,
                    "volatility_level": volatility_level,
                    "detail": f"TP ${final_tp:,.2f} was above/at entry ${current_price:,.2f}, using dynamic",
                })
                final_tp = dynamic_tp
                tp_replaced = True

        if sl_replaced:
            final_sl, sl_clamped = self._clamp_sl_distance(
                final_sl, direction, current_price, volatility_level
            )
            if sl_clamped:
                sl_source = "policy"
        if tp_replaced:
            final_tp, tp_clamped = self._clamp_tp_distance(
                final_tp, direction, current_price, volatility_level
            )
            if tp_clamped:
                tp_source = "policy"

        profile_cap = self.regime_profile_selector.get_position_size_cap(profile)
        final_size_pct = self._resolve_position_size_pct(position_size, confidence, profile_cap)

        allocation = capital * final_size_pct
        quantity = allocation / current_price
        entry_fee: float | None = None

        sl_distance_pct = abs(current_price - final_sl) / current_price
        tp_distance_pct = abs(final_tp - current_price) / current_price
        rr_ratio = risk_reward_ratio_numba(
            current_price, final_sl, final_tp, 1 if direction == "LONG" else -1
        )
        if not math.isfinite(rr_ratio):
            raise ValueError("normalized SL/TP do not form a valid risk/reward setup")

        return RiskAssessment(
            direction=direction,
            entry_price=current_price,
            stop_loss=final_sl,
            take_profit=final_tp,
            quantity=quantity,
            size_pct=final_size_pct,
            quote_amount=allocation,
            entry_fee=entry_fee,
            sl_distance_pct=sl_distance_pct,
            tp_distance_pct=tp_distance_pct,
            rr_ratio=rr_ratio,
            volatility_level=volatility_level,
            regime_profile=profile.value,
            model_stop_loss=model_sl,
            model_take_profit=model_tp,
            sl_source=sl_source,
            tp_source=tp_source,
        )

    def get_and_clear_frictions(self) -> list[dict[str, Any]]:

        frictions = self._last_frictions
        self._last_frictions = []
        return frictions

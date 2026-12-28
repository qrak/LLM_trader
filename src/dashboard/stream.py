from __future__ import annotations

import asyncio
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from .client_ip import resolve_client_ip
from .portfolio import PortfolioProjection
from .routers.performance import PRICE_CHART_DAYS, PRICE_CHART_FALLBACK_TIMEFRAME
from .routers.ws_router import origin_allowed

TABS = ("trading", "brain", "model", "console")
FRAMES = tuple(PRICE_CHART_DAYS)
SEND_TIMEOUT_SECONDS = 5.0
PRICE_PUSH_INTERVAL_SECONDS = 0.9
PRICE_STALE_AFTER_SECONDS = 120.0


@dataclass
class _Client:
    websocket: WebSocket
    tab: str
    market_id: str
    frame: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class DashboardStream:
    def __init__(self, panels, routers, config, logger, max_connections: int = 1000, max_per_ip: int = 10):
        self._panels = {panel.market_id: panel for panel in panels}
        self._order = [panel.market_id for panel in panels]
        self._routers = routers
        self._config = config
        self._logger = logger
        self._clients: dict[WebSocket, _Client] = {}
        self._ip_counts: dict[str, int] = defaultdict(int)
        self._client_ips: dict[WebSocket, str] = {}
        self._max_connections = max_connections
        self._max_per_ip = max_per_ip
        self._revision = 0
        self._report_cache: dict[str, Any] | None = None
        self._last_price_push = 0.0
        self._projection = PortfolioProjection({
            panel.market_id: self._fee_rate(panel.config) for panel in panels
        })

    @staticmethod
    def _fee_rate(config) -> float:
        try:
            value = float(getattr(config, "TRANSACTION_FEE_PERCENT", 0.0))
        except (TypeError, ValueError):
            return 0.0
        return value if math.isfinite(value) and value > 0 else 0.0

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    def _origin_allowed(self, websocket: WebSocket) -> bool:
        return origin_allowed(websocket, self._config)

    def _default_market(self) -> str:
        return self._order[0]

    def _default_frame(self, market_id: str) -> str:
        panel = self._panels[market_id]
        timeframe = str(getattr(panel.config, "TIMEFRAME", "")).lower()
        return timeframe if timeframe in FRAMES else PRICE_CHART_FALLBACK_TIMEFRAME

    def _parse_selection(self, websocket: WebSocket) -> tuple[str, str, str]:
        params = websocket.query_params
        tab = params.get("tab") or "trading"
        if tab not in TABS:
            tab = "trading"
        market_id = params.get("market") or ""
        if market_id not in self._panels:
            market_id = self._default_market()
        frame = params.get("frame") or ""
        if frame not in FRAMES:
            frame = self._default_frame(market_id)
        return tab, market_id, frame

    async def handle_websocket(self, websocket: WebSocket) -> None:
        if not self._origin_allowed(websocket):
            await websocket.close(code=1008, reason="Invalid Origin")
            return
        direct_ip = websocket.client.host if websocket.client else "unknown"
        client_ip = resolve_client_ip(direct_ip, websocket.headers.get("cf-connecting-ip"))
        if len(self._clients) >= self._max_connections:
            await websocket.close(code=1013, reason="Server busy")
            return
        if self._ip_counts[client_ip] >= self._max_per_ip:
            await websocket.close(code=1008, reason="Rate limit exceeded")
            return
        tab, market_id, frame = self._parse_selection(websocket)
        client = _Client(websocket=websocket, tab=tab, market_id=market_id, frame=frame)
        self._clients[websocket] = client
        self._client_ips[websocket] = client_ip
        self._ip_counts[client_ip] += 1
        try:
            await websocket.accept()
            await self._send_initial(client)
            while True:
                text = await websocket.receive_text()
                await self._handle_client_message(client, text)
        except WebSocketDisconnect:
            pass
        except Exception:
            self._logger.debug("Dashboard stream connection failed", exc_info=True)
            try:
                await websocket.close(code=1011)
            except Exception:  # noqa: BLE001
                self._logger.debug("Dashboard stream socket already closed")
        finally:
            self._remove(client)

    def _remove(self, client: _Client) -> None:
        if self._clients.pop(client.websocket, None) is not None:
            ip = self._client_ips.pop(client.websocket, None)
            if ip:
                self._ip_counts[ip] -= 1
                if self._ip_counts[ip] <= 0:
                    self._ip_counts.pop(ip, None)

    async def _send_initial(self, client: _Client) -> None:
        try:
            portfolio = await self._build_portfolio()
            bootstrap = self._build_bootstrap(client)
            await self._send(client, "bootstrap", bootstrap)
            await self._send(client, "portfolio", portfolio)
        except Exception as error:
            self._logger.exception("Dashboard bootstrap failed")
            await self._send_unavailable(client, "bootstrap", error)
            return
        await self._send_market(client)
        await self._send_view(client)

    async def _handle_client_message(self, client: _Client, text: str) -> None:
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        kind = payload.get("type")
        if kind == "select":
            await self._select(client, payload)
        elif kind == "query":
            await self._query(client, payload)

    async def _select(self, client: _Client, payload: dict[str, Any]) -> None:
        tab = payload.get("tab", client.tab)
        market_id = payload.get("market") or payload.get("market_id") or client.market_id
        frame = payload.get("frame", client.frame)
        if tab not in TABS:
            await self._send_unavailable(client, "selection", ValueError("unknown tab"))
            return
        if market_id not in self._panels:
            await self._send_unavailable(client, "selection", ValueError("unknown market"))
            return
        if frame not in FRAMES:
            await self._send_unavailable(client, "selection", ValueError("unknown frame"))
            return
        client.tab = tab
        client.market_id = market_id
        client.frame = frame
        await self._send(client, "selection", {
            "tab": tab,
            "market_id": market_id,
            "frame": frame,
        })
        if tab == "console":
            return
        await self._send_market(client)
        await self._send_view(client)

    async def _query(self, client: _Client, payload: dict[str, Any]) -> None:
        request_id = payload.get("request_id")
        if not isinstance(request_id, (str, int, float)) and request_id is not None:
            request_id = None
        kind = payload.get("panel") or payload.get("kind")
        raw_params = payload.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        try:
            data = await self._build_query(client.market_id, kind, params)
            await self._send(client, "query_result", {
                "request_id": request_id,
                "panel": kind,
                "data": data,
            })
        except Exception as error:
            self._logger.exception("Dashboard query failed")
            await self._send(client, "query_result", {
                "request_id": request_id,
                "panel": kind,
                "error": str(error) or type(error).__name__,
            })

    async def _build_query(self, market_id: str, kind: Any, params: dict[str, Any]) -> Any:
        brain = self._routers[market_id]["brain"]
        if kind == "vectors":
            return await brain.vector_payload(
                query=params.get("query"),
                limit=params.get("limit", 50),
                sort_by=params.get("sort_by", "date"),
                order=params.get("order", "desc"),
                scope=params.get("scope", "recall"),
            )
        if kind == "post_mortems":
            return await brain.get_post_mortems(
                q=params.get("q"), limit=params.get("limit", 20)
            )
        raise ValueError("unknown query panel")

    def _build_bootstrap(self, client: _Client) -> dict[str, Any]:
        markets = [
            {
                "market_id": market_id,
                "pair": panel.config.CRYPTO_PAIR,
                "timeframe": panel.config.TIMEFRAME,
                "exchange": panel.config.MARKET.exchange,
                "provider": panel.config.PROVIDER,
                "strategy_profile": self._market_profile(panel),
                "label": panel.config.MARKET.label(),
                "active": True,
            }
            for market_id in self._order
            for panel in (self._panels[market_id],)
        ]
        return {
            "server_now": self._now().isoformat(),
            "tab": client.tab,
            "market_id": client.market_id,
            "frame": client.frame,
            "markets": markets,
            "tabs": list(TABS),
            "frames": list(FRAMES),
        }

    async def _build_portfolio(self) -> dict[str, Any]:
        report = await self._report()
        if report is None:
            raise RuntimeError("account report unavailable")
        costs_total = None
        try:
            costs = await self._routers[self._default_market()]["monitor"].get_api_costs()
            costs_total = costs.get("total_session_cost")
        except Exception:
            self._logger.debug("Dashboard costs unavailable", exc_info=True)
        profiles = {
            market_id: self._market_profile(self._panels[market_id])
            for market_id in self._order
        }
        data = self._projection.build(report, self._quotes(), costs_total, profiles)
        data["server_now"] = self._now().isoformat()
        return data

    @staticmethod
    def _market_profile(panel) -> str:
        return getattr(
            panel.config,
            "STRATEGY_PROFILE",
            getattr(panel.config.MARKET, "strategy_profile", "default"),
        )

    async def _report(self, *, force: bool = False) -> dict[str, Any]:
        if self._report_cache is not None and not force:
            return self._report_cache
        reports: list[dict[str, Any]] = []
        seen_accounts: set[int] = set()
        accountless: list[str] = []
        for market_id in self._order:
            panel = self._panels[market_id]
            if panel.account is None:
                accountless.append(market_id)
                continue
            account_key = id(panel.account)
            if account_key in seen_accounts:
                continue
            seen_accounts.add(account_key)
            account_report = await self._routers[market_id]["performance"].get_account_report()
            if not isinstance(account_report, dict) or "account" not in account_report:
                raise RuntimeError("account report unavailable")
            reports.append(account_report)
        if accountless:
            reports.append(await self._fallback_report(accountless))
        report = PortfolioProjection.merge_reports(reports)
        self._report_cache = report
        return report

    async def _market_report(self, market_id: str) -> dict[str, Any]:
        panel = self._panels[market_id]
        if panel.account is None:
            return await self._report()
        report = await self._routers[market_id]["performance"].get_account_report()
        if not isinstance(report, dict) or "account" not in report:
            raise RuntimeError("account report unavailable")
        return report

    async def _fallback_report(self, market_ids: list[str] | None = None) -> dict[str, Any]:
        initial = float(getattr(self._config, "DEMO_QUOTE_CAPITAL", 10000.0) or 10000.0)
        pairs: list[dict[str, Any]] = []
        open_positions: list[dict[str, Any]] = []
        allocated = 0.0
        for market_id in self._order if market_ids is None else market_ids:
            panel = self._panels[market_id]
            position = None
            if panel.persistence is not None:
                try:
                    position = panel.persistence.load_position()
                except Exception:  # noqa: BLE001
                    position = None
            summary = None
            if position is not None:
                quote_amount = float(getattr(position, "quote_amount", 0.0) or 0.0)
                entry = float(getattr(position, "entry_price", 0.0) or 0.0)
                size = float(getattr(position, "size", 0.0) or 0.0)
                allocation = quote_amount if quote_amount > 0 else abs(entry * size)
                if math.isfinite(allocation) and allocation > 0:
                    allocated += allocation
                summary = {
                    "side": getattr(position, "direction", None),
                    "entry_price": entry,
                    "size": size,
                    "quote_amount": allocation,
                    "size_pct": getattr(position, "size_pct", 0.0),
                    "entry_fee": getattr(position, "entry_fee", None),
                    "paper": bool(getattr(position, "paper", False)),
                }
                open_positions.append({
                    "pair": getattr(panel.config, "CRYPTO_PAIR", None),
                    "timeframe": getattr(panel.config, "TIMEFRAME", None),
                    **summary,
                })
            pairs.append({
                "market_id": market_id,
                "pair": getattr(panel.config, "CRYPTO_PAIR", None),
                "timeframe": getattr(panel.config, "TIMEFRAME", None),
                "provider": getattr(panel.config, "PROVIDER", None),
                "exchange": getattr(getattr(panel.config, "MARKET", None), "exchange", None),
                "active": True,
                "trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0,
                "realized_pnl_quote": 0.0,
                "realized_pnl_pct": 0.0,
                "profit_factor": None,
                "avg_trade_pct": 0.0,
                "open_position": summary,
            })
        stats = {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate": 0.0,
            "profit_factor": None,
            "max_drawdown_pct": None,
            "total_pnl_quote": 0.0,
            "total_pnl_pct": 0.0,
        }
        return {
            "generated_at": self._now().isoformat(),
            "account": {
                "exchange": getattr(getattr(self._config, "MARKET", None), "exchange", None),
                "market_type": str(getattr(self._config, "MARKET_TYPE", "")),
                "sandbox": bool(getattr(self._config, "EXCHANGE_SANDBOX", False)),
                "initial_capital": initial,
                "current_capital": initial,
                "realized_pnl_quote": 0.0,
                "realized_pnl_pct": 0.0,
                "allocated_quote": allocated,
                "available_quote": initial - allocated,
                "open_positions": open_positions,
            },
            "stats": stats,
            "pairs": pairs,
            "equity": [],
            "trades": [],
        }

    def _quotes(self) -> dict[str, dict[str, Any]]:
        now = self._now()
        quotes: dict[str, dict[str, Any]] = {}
        for market_id, panel in self._panels.items():
            state = panel.dashboard_state
            price_at = state.price_at
            if isinstance(price_at, datetime):
                if price_at.tzinfo is None:
                    price_at = price_at.replace(tzinfo=UTC)
                age = (now - price_at).total_seconds()
                stale = age > PRICE_STALE_AFTER_SECONDS
                price_at_text = price_at.isoformat()
            else:
                stale = False
                price_at_text = None
            next_check = state.next_check_utc
            quotes[market_id] = {
                "price": state.current_price,
                "price_at": price_at_text,
                "stale": stale,
                "fee_rate": self._fee_rate(panel.config),
                "next_check_utc": next_check.isoformat() if next_check is not None else None,
            }
        return quotes

    async def _build_market(self, market_id: str) -> dict[str, Any]:
        brain = self._routers[market_id]["brain"]
        position = await brain.get_current_position()
        status = await brain.get_brain_status()
        next_check = self._panels[market_id].dashboard_state.next_check_utc
        return {
            "market_id": market_id,
            "generated_at": self._now().isoformat(),
            "next_check_utc": next_check.isoformat() if next_check is not None else None,
            "position": position,
            "status": status,
        }

    async def _build_trading_view(self, market_id: str, frame: str) -> dict[str, Any]:
        performance = self._routers[market_id]["performance"]
        monitor = self._routers[market_id]["monitor"]
        brain = self._routers[market_id]["brain"]
        chart = await performance.get_price_chart(timeframe=frame)
        report = await self._market_report(market_id)
        if report is None:
            raise RuntimeError("account report unavailable")
        initial = float((report.get("account") or {}).get("initial_capital") or 0.0)
        equity = []
        for point in report.get("equity") or []:
            enriched = dict(point)
            try:
                value = float(point.get("value"))
            except (TypeError, ValueError):
                equity.append(enriched)
                continue
            enriched["return_pct"] = (value - initial) / initial * 100 if initial > 0 else None
            equity.append(enriched)
        account = {**report, "equity": equity, "drawdown": self._drawdown_series(report)}
        costs = await monitor.get_api_costs()
        status = await brain.get_brain_status()
        return {
            "market_id": market_id,
            "frame": frame,
            "price_chart": chart,
            "account": account,
            "costs": costs,
            "status": status,
        }

    @staticmethod
    def _drawdown_series(report: dict[str, Any]) -> list[dict[str, Any]]:
        account = report.get("account") or {}
        try:
            peak = float(account.get("initial_capital") or 0.0)
        except (TypeError, ValueError):
            peak = 0.0
        points: list[dict[str, Any]] = []
        for point in report.get("equity") or []:
            try:
                value = float(point.get("value"))
            except (TypeError, ValueError):
                continue
            peak = max(peak, value)
            drawdown = (value - peak) / peak * 100 if peak > 0 else 0.0
            points.append({"time": point.get("time"), "value": drawdown})
        return points

    async def _build_brain_view(self, market_id: str) -> dict[str, Any]:
        brain = self._routers[market_id]["brain"]
        monitor = self._routers[market_id]["monitor"]
        decision = await brain.get_decision_summary(
            experience_limit=5, rule_limit=5, journal_limit=5, blocked_limit=5
        )
        generated_at = self._now().isoformat()
        vectors = await brain.vector_payload(limit=5, sort_by="similarity")
        vectors["generated_at"] = generated_at
        return {
            "market_id": market_id,
            "generated_at": generated_at,
            "decision": decision,
            "vectors": vectors,
            "post_mortems": await brain.get_post_mortems(limit=20),
            "rules": await brain.get_active_rules(),
            "blocked": await brain.get_blocked_trades(limit=50),
            "news": await monitor.get_news(preview=True),
            "status": await brain.get_brain_status(),
        }

    async def _build_model_view(self, market_id: str) -> dict[str, Any]:
        monitor = self._routers[market_id]["monitor"]
        return {
            "market_id": market_id,
            "generated_at": self._now().isoformat(),
            "prompt": await monitor.get_last_prompt(),
            "response": await monitor.get_last_response(),
        }

    async def _build_view(self, client: _Client) -> dict[str, Any] | None:
        if client.tab == "trading":
            return await self._build_trading_view(client.market_id, client.frame)
        if client.tab == "brain":
            return await self._build_brain_view(client.market_id)
        if client.tab == "model":
            return await self._build_model_view(client.market_id)
        return None

    def _next_revision(self) -> int:
        self._revision += 1
        return self._revision

    async def _send(self, client: _Client, kind: str, data: Any) -> bool:
        message = {"type": kind, "revision": self._next_revision(), "data": data}
        return await self._send_text(client, json.dumps(message, default=str, separators=(",", ":")))

    async def _send_text(self, client: _Client, text: str) -> bool:
        if client.websocket not in self._clients:
            return False
        try:
            await asyncio.wait_for(client.lock.acquire(), timeout=SEND_TIMEOUT_SECONDS)
        except TimeoutError:
            await self._close_client(client)
            return False
        try:
            await asyncio.wait_for(client.websocket.send_text(text), timeout=SEND_TIMEOUT_SECONDS)
            return True
        except Exception:  # noqa: BLE001
            await self._close_client(client)
            return False
        finally:
            client.lock.release()

    async def _close_client(self, client: _Client) -> None:
        self._remove(client)
        try:
            await client.websocket.close(code=1011)
        except Exception:  # noqa: BLE001
            self._logger.debug("Dashboard client already closed")

    async def _send_unavailable(self, client: _Client, section: str, error: Exception) -> None:
        await self._send(client, "unavailable", {
            "section": section,
            "message": str(error) or type(error).__name__,
        })

    async def _send_market(self, client: _Client) -> None:
        try:
            market = await self._build_market(client.market_id)
        except Exception as error:
            self._logger.exception("Dashboard market payload failed")
            await self._send_unavailable(client, "market", error)
            return
        await self._send(client, "market", market)

    async def _send_view(self, client: _Client) -> None:
        try:
            view = await self._build_view(client)
        except Exception as error:
            self._logger.exception("Dashboard view payload failed")
            await self._send_unavailable(client, "view", error)
            return
        if view is not None:
            await self._send(client, "view", {
                "view": client.tab,
                "market_id": client.market_id,
                "frame": client.frame,
                **view,
            })

    async def _broadcast(self, kind: str, data: Any) -> None:
        text = json.dumps(
            {"type": kind, "revision": self._next_revision(), "data": data},
            default=str, separators=(",", ":"),
        )
        for client in list(self._clients.values()):
            await self._send_text(client, text)

    async def _push_portfolio(self) -> None:
        try:
            portfolio = await self._build_portfolio()
        except Exception:
            self._logger.exception("Dashboard portfolio push failed")
            return
        await self._broadcast("portfolio", portfolio)

    async def _push_for_market(
        self,
        market_id: str,
        *,
        market: bool = True,
        tabs: tuple[str, ...] | None = None,
    ) -> None:
        clients = [client for client in list(self._clients.values()) if client.market_id == market_id]
        if tabs is not None:
            clients = [client for client in clients if client.tab in tabs]
        if not clients:
            return
        if market:
            try:
                payload = await self._build_market(market_id)
            except Exception as error:
                self._logger.exception("Dashboard market push failed")
                for client in clients:
                    await self._send_unavailable(client, "market", error)
            else:
                text = json.dumps(
                    {"type": "market", "revision": self._next_revision(), "data": payload},
                    default=str, separators=(",", ":"),
                )
                for client in clients:
                    await self._send_text(client, text)
        cache: dict[tuple[str, str, str], str] = {}
        for client in clients:
            if client.tab == "console":
                continue
            key = (client.tab, client.market_id, client.frame)
            if key not in cache:
                try:
                    view = await self._build_view(client)
                except Exception as error:
                    self._logger.exception("Dashboard view push failed")
                    await self._send_unavailable(client, "view", error)
                    continue
                if view is None:
                    continue
                envelope = {
                    "type": "view",
                    "revision": self._next_revision(),
                    "data": {"view": client.tab, **view},
                }
                cache[key] = json.dumps(envelope, default=str, separators=(",", ":"))
            await self._send_text(client, cache[key])

    async def _push_views(self, *, tabs: tuple[str, ...]) -> None:
        cache: dict[tuple[str, str, str], str] = {}
        for client in list(self._clients.values()):
            if client.tab not in tabs:
                continue
            key = (client.tab, client.market_id, client.frame)
            if key not in cache:
                try:
                    view = await self._build_view(client)
                except Exception as error:
                    self._logger.exception("Dashboard view push failed")
                    await self._send_unavailable(client, "view", error)
                    continue
                if view is None:
                    continue
                envelope = {
                    "type": "view",
                    "revision": self._next_revision(),
                    "data": {"view": client.tab, **view},
                }
                cache[key] = json.dumps(envelope, default=str, separators=(",", ":"))
            await self._send_text(client, cache[key])

    def _invalidate_report(self) -> None:
        self._report_cache = None

    def _invalidate_market(
        self,
        market_id: str,
        *,
        price: bool = False,
        brain: bool = True,
        costs: bool = True,
    ) -> None:
        state = self._panels[market_id].dashboard_state
        if costs:
            state.invalidate_cache("costs")
        if brain:
            state.invalidate_brain_caches()
        if price:
            state.invalidate_cache_prefix("price_chart:")

    async def publish_cycle(self, market_id: str) -> None:
        state = self._panels[market_id].dashboard_state
        state.invalidate_cache("costs")
        state.invalidate_brain_caches()
        state.invalidate_cache_prefix("price_chart:")
        self._invalidate_report()
        await self._push_portfolio()
        await self._push_for_market(market_id)

    async def publish_trade_closed(self, market_id: str) -> None:
        self._invalidate_report()
        self._invalidate_market(market_id)
        await self._push_portfolio()
        await self._push_for_market(market_id, market=False)
        await self._push_views(tabs=("trading", "brain"))

    async def publish_brain_updated(self, market_id: str) -> None:
        self._invalidate_market(market_id, brain=True, costs=False)
        await self._push_for_market(market_id)

    async def publish_news(self, market_id: str) -> None:
        self._invalidate_market(market_id, brain=False, costs=False)
        self._panels[market_id].dashboard_state.invalidate_cache("news")
        await self._push_for_market(market_id, market=False, tabs=("brain",))

    async def publish_price(self, _market_id: str, _price: float, _at: str) -> None:
        now = time.monotonic()
        if now - self._last_price_push < PRICE_PUSH_INTERVAL_SECONDS:
            return
        self._last_price_push = now
        await self._push_portfolio()

    async def publish_countdown(self, _market_id: str) -> None:
        await self._push_portfolio()

    async def publish_lifecycle(self, market_id: str) -> None:
        self._invalidate_market(market_id, brain=True, costs=False)
        await self._push_for_market(market_id, tabs=("trading", "brain"))

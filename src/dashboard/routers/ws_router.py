
import asyncio
import json
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..client_ip import resolve_client_ip


class ConnectionManager:
    def __init__(self, max_connections: int = 1000, max_per_ip: int = 10):
        self.active_connections: set[WebSocket] = set()
        self.ip_counts: dict[str, int] = defaultdict(int)
        self.client_keys: dict[WebSocket, str] = {}
        self._send_locks: dict[WebSocket, asyncio.Lock] = {}
        self.max_connections = max_connections
        self.max_per_ip = max_per_ip

    @staticmethod
    def _client_key(websocket: WebSocket) -> str:

        direct_ip = websocket.client.host if websocket.client else "unknown"
        return resolve_client_ip(direct_ip, websocket.headers.get("cf-connecting-ip"))

    async def connect(self, websocket: WebSocket) -> bool:

        if len(self.active_connections) >= self.max_connections:
            await websocket.close(code=1013, reason="Server busy")
            return False

        client_ip = self._client_key(websocket)
        if self.ip_counts[client_ip] >= self.max_per_ip:
            await websocket.close(code=1008, reason="Rate limit exceeded")
            return False

        self.active_connections.add(websocket)
        self.client_keys[websocket] = client_ip
        self._send_locks[websocket] = asyncio.Lock()
        self.ip_counts[client_ip] += 1

        try:
            await websocket.accept()
            return True
        except Exception:  # noqa: BLE001
            self.disconnect(websocket)
            return False

    def disconnect(self, websocket: WebSocket):

        if websocket not in self.active_connections:
            return
        self.active_connections.remove(websocket)
        self._send_locks.pop(websocket, None)
        client_ip = self.client_keys.pop(websocket, None)
        if client_ip is None:
            return
        self.ip_counts[client_ip] -= 1
        if self.ip_counts[client_ip] <= 0:
            del self.ip_counts[client_ip]

    async def send(self, websocket: WebSocket, data: dict[str, Any]) -> None:

        payload = json.dumps(data, default=str, separators=(",", ":"))
        async with self._send_locks[websocket]:
            await websocket.send_text(payload)

    async def broadcast(self, data: dict[str, Any]):

        for connection in list(self.active_connections):
            try:
                await self.send(connection, data)
            except Exception:  # noqa: BLE001
                self.disconnect(connection)


class WebSocketRouter:
    SNAPSHOT_REQUEST_INTERVAL_SECONDS = 5.0

    def __init__(self, manager_instance, config, dashboard_state):
        self.router = APIRouter(tags=["websocket"])
        self.manager = manager_instance
        self.config = config
        self.dashboard_state = dashboard_state
        self.snapshot_provider: Callable[[], Awaitable[dict[str, Any]]] | None = None

        self.router.add_api_websocket_route("/ws", self.websocket_endpoint)
        self.router.add_api_route("/api/status/countdown", self.get_countdown, methods=["GET"])
        self.router.add_api_route("/api/status/state", self.get_lifecycle_state, methods=["GET"])

    async def websocket_endpoint(self, websocket: WebSocket):

        origin = websocket.headers.get("origin")
        if origin:
            allowed = False

            host = websocket.headers.get("host")
            if host:
                try:
                    parsed = urlparse(origin)
                    origin_host = parsed.netloc
                except Exception:  # noqa: BLE001
                    origin_host = None

                if origin_host == host:
                    allowed = True

            if not allowed and self.config and self.config.DASHBOARD_ENABLE_CORS:
                cors_origins = self.config.DASHBOARD_CORS_ORIGINS
                if "*" in cors_origins or origin in cors_origins:
                    allowed = True

            if not allowed:
                await websocket.close(code=1008, reason="Invalid Origin")
                return

        if await self.manager.connect(websocket):
            try:
                await self._send_snapshot(websocket)
                last_snapshot_at = 0.0
                while True:
                    text = await websocket.receive_text()
                    if not self._requests_snapshot(text):
                        continue
                    now = time.monotonic()
                    if now - last_snapshot_at < self.SNAPSHOT_REQUEST_INTERVAL_SECONDS:
                        continue
                    last_snapshot_at = now
                    await self._send_snapshot(websocket)
            except WebSocketDisconnect:
                self.manager.disconnect(websocket)
            except Exception:  # noqa: BLE001
                self.manager.disconnect(websocket)
                await websocket.close(code=1011)

    async def _send_snapshot(self, websocket: WebSocket) -> None:

        provider = self.snapshot_provider
        if provider is None:
            return
        data = await provider()
        await self.manager.send(websocket, {"type": "snapshot", "data": data})

    @staticmethod
    def _requests_snapshot(text: str) -> bool:

        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            return False
        return isinstance(payload, dict) and payload.get("type") == "snapshot"

    async def get_countdown(self) -> dict[str, Any]:

        if self.dashboard_state:
            return self.dashboard_state.get_countdown_data()
        return {"next_check_utc": None, "seconds_remaining": None}

    async def get_lifecycle_state(self) -> dict[str, Any]:

        if self.dashboard_state:
            return self.dashboard_state.get_lifecycle_state()
        return {"available": False}

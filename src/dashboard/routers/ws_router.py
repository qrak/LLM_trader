
import asyncio
import json
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, WebSocket

from ..client_ip import resolve_client_ip


def origin_allowed(websocket: WebSocket, config: Any) -> bool:

    origin = websocket.headers.get("origin")
    if not origin:
        return True
    parsed = urlparse(origin)
    if websocket.headers.get("host") and parsed.netloc == websocket.headers.get("host"):
        return True
    if getattr(config, "DASHBOARD_ENABLE_CORS", False):
        origins = getattr(config, "DASHBOARD_CORS_ORIGINS", []) or []
        return "*" in origins or origin in origins
    return False


class ConnectionManager:
    def __init__(self, max_connections: int = 1000, max_per_ip: int = 10, config: Any = None):
        self.active_connections: set[WebSocket] = set()
        self.ip_counts: dict[str, int] = defaultdict(int)
        self.client_keys: dict[WebSocket, str] = {}
        self._send_locks: dict[WebSocket, asyncio.Lock] = {}
        self.max_connections = max_connections
        self.max_per_ip = max_per_ip
        self._config = config

    @staticmethod
    def _client_key(websocket: WebSocket) -> str:

        direct_ip = websocket.client.host if websocket.client else "unknown"
        return resolve_client_ip(direct_ip, websocket.headers.get("cf-connecting-ip"))

    async def connect(self, websocket: WebSocket) -> bool:

        if self._config is not None and not origin_allowed(websocket, self._config):
            await websocket.close(code=1008, reason="Invalid Origin")
            return False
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

class WebSocketRouter:
    def __init__(self, config, dashboard_state):
        self.router = APIRouter(tags=["websocket"])
        self.config = config
        self.dashboard_state = dashboard_state
        self.router.add_api_route("/api/status/countdown", self.get_countdown, methods=["GET"])
        self.router.add_api_route("/api/status/state", self.get_lifecycle_state, methods=["GET"])

    async def get_countdown(self) -> dict[str, Any]:

        if self.dashboard_state:
            return self.dashboard_state.get_countdown_data()
        return {"next_check_utc": None, "seconds_remaining": None}

    async def get_lifecycle_state(self) -> dict[str, Any]:

        if self.dashboard_state:
            return self.dashboard_state.get_lifecycle_state()
        return {"available": False}

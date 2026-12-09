
import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..console_buffer import ConsoleBuffer
from ..log_stream import LogStreamHandler
from .ws_router import ConnectionManager

PING_INTERVAL_SECONDS = 30.0
PAGE_REQUEST_INTERVAL_SECONDS = 1.0
PAGE_REQUESTS_PER_CONNECTION = 60
MAX_PAGE_BYTES = 4 * 1024 * 1024


class ConsoleRouter:
    def __init__(
        self,
        buffer: ConsoleBuffer,
        log_stream_handler: LogStreamHandler,
        logger,
        connection_manager: ConnectionManager,
    ):
        self.router = APIRouter(prefix="/api/console", tags=["console"])
        self.buffer = buffer
        self._handler = log_stream_handler
        self.logger = logger
        self._connections = connection_manager
        self._register_routes()

    def _register_routes(self) -> None:
        @self.router.websocket("/live")
        async def console_live(websocket: WebSocket):

            if not await self._connections.connect(websocket):
                return
            sid, queue = self._handler.subscribe()
            send_lock = asyncio.Lock()
            try:
                await self._send(websocket, send_lock, self._pages_payload())
                await self._run(websocket, queue, send_lock)
            except WebSocketDisconnect:
                pass
            except Exception as error:
                self.logger.debug("Console stream ended: %s", error, exc_info=True)
            finally:
                self._handler.unsubscribe(sid)
                self._connections.disconnect(websocket)

    async def _run(
        self,
        websocket: WebSocket,
        queue: asyncio.Queue[str | None],
        send_lock: asyncio.Lock,
    ) -> None:

        tasks = [
            asyncio.create_task(self._stream(websocket, queue, send_lock)),
            asyncio.create_task(self._read(websocket, send_lock)),
        ]
        for task in tasks:
            task.add_done_callback(self._consume_result)
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()

    @staticmethod
    def _consume_result(task: asyncio.Task[None]) -> None:

        if not task.cancelled():
            task.exception()

    async def _stream(
        self,
        websocket: WebSocket,
        queue: asyncio.Queue[str | None],
        send_lock: asyncio.Lock,
    ) -> None:

        signature = self.buffer.signature()
        while True:
            try:
                line = await asyncio.wait_for(queue.get(), timeout=PING_INTERVAL_SECONDS)
            except asyncio.TimeoutError:
                await self._send(websocket, send_lock, {"type": "ping"})
                continue
            if line is None:
                return
            current = self.buffer.signature()
            if current != signature:
                signature = current
                await self._send(websocket, send_lock, self._pages_payload())
            await self._send(websocket, send_lock, {"type": "log", "line": line})

    async def _read(self, websocket: WebSocket, send_lock: asyncio.Lock) -> None:

        served = 0
        last_served_at = 0.0
        while True:
            text = await websocket.receive_text()
            date = self._page_request(text)
            if date is None:
                continue
            served += 1
            if served > PAGE_REQUESTS_PER_CONNECTION:
                await websocket.close(code=1008, reason="Rate limit exceeded")
                return
            wait = PAGE_REQUEST_INTERVAL_SECONDS - (time.monotonic() - last_served_at)
            if wait > 0:
                await asyncio.sleep(wait)
            last_served_at = time.monotonic()
            await self._send(websocket, send_lock, self._page_payload(date))

    @staticmethod
    def _page_request(text: str) -> str | None:

        try:
            message = json.loads(text)
        except (TypeError, ValueError):
            return None
        if not isinstance(message, dict) or message.get("type") != "page":
            return None
        date = message.get("date")
        if not isinstance(date, str) or not date or len(date) > 32:
            return None
        return date

    @staticmethod
    async def _send(websocket: WebSocket, send_lock: asyncio.Lock, payload: dict[str, Any]) -> None:

        async with send_lock:
            await websocket.send_json(payload)

    def _pages_payload(self) -> dict[str, Any]:

        return {"type": "pages", "today": self.buffer.today, "days": self.buffer.days()}

    def _page_payload(self, date_str: str) -> dict[str, Any]:

        lines = self.buffer.lines_for(date_str)
        if lines is None:
            return {
                "type": "page",
                "date": date_str,
                "label": "",
                "lines": [],
                "total": 0,
                "returned": 0,
                "error": "unknown day",
            }
        kept = self._bounded(lines)
        today = self.buffer.today
        return {
            "type": "page",
            "date": date_str,
            "label": "Today" if date_str == today else date_str.replace("_", "-"),
            "lines": kept,
            "total": len(lines),
            "returned": len(kept),
        }

    @staticmethod
    def _bounded(lines: list[str]) -> list[str]:

        kept: list[str] = []
        size = 0
        for line in reversed(lines):
            size += len(line.encode("utf-8"))
            if kept and size > MAX_PAGE_BYTES:
                break
            kept.append(line)
        kept.reverse()
        return kept



import asyncio
import logging
from collections import deque
from uuid import uuid4

from .log_redaction import LogRedactor


class LogStreamHandler(logging.Handler):
    def __init__(self, max_queue_size: int = 500):
        super().__init__(logging.INFO)
        self.max_queue_size = max_queue_size
        self._subscribers: dict[str, tuple[asyncio.Queue[str | None], str | None]] = {}
        self._recent: deque[tuple[str, str]] = deque(maxlen=200)
        self._loop: asyncio.AbstractEventLoop | None = None

    def emit(self, record: logging.LogRecord) -> None:

        if getattr(record, "skip_live_stream", False):
            return
        display = getattr(record, "stream_message", None) or getattr(record, "display_message", None)
        if display is not None:
            record = logging.makeLogRecord(dict(record.__dict__, msg=display, args=()))
        try:
            msg = LogRedactor.apply(self.format(record))
            market_id = str(getattr(record, "market_id", "") or "")
            self._recent.append((market_id, msg))
            for queue, wanted in list(self._subscribers.values()):
                if wanted is not None and market_id not in (wanted, ""):
                    continue
                try:
                    queue.put_nowait(msg)
                except asyncio.QueueFull:
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    try:
                        queue.put_nowait(msg)
                    except asyncio.QueueFull:
                        pass
        except Exception:  # noqa: BLE001
            self.handleError(record)

    def subscribe(self, market_id: str | None = None) -> tuple[str, asyncio.Queue[str | None]]:

        sid = uuid4().hex
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=self.max_queue_size)
        self._subscribers[sid] = (queue, market_id)

        for recent_market, line in self._recent:
            if market_id is not None and recent_market not in (market_id, ""):
                continue
            try:
                queue.put_nowait(line)
            except asyncio.QueueFull:
                break

        return sid, queue

    def unsubscribe(self, subscriber_id: str) -> None:

        entry = self._subscribers.pop(subscriber_id, None)
        if entry is not None:
            queue, _ = entry
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass


class LogStreamManager:
    def __init__(self, max_queue_size: int = 500):
        self.handler = LogStreamHandler(max_queue_size=max_queue_size)
        self.handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
        )

    def attach_to_logger(self, logger: logging.Logger) -> None:

        logger.addHandler(self.handler)

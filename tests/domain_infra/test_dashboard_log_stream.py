

from __future__ import annotations

import asyncio
import io
import logging

import pytest
from rich.console import Console

from src.dashboard.log_stream import LogStreamHandler, LogStreamManager
from src.logger.logger import Logger
from src.logger.market_log_context import MarketLogContext, MarketLogIdentity


@pytest.fixture
def log_manager() -> LogStreamManager:
    return LogStreamManager(max_queue_size=100)


def test_log_stream_backpressure_drops_oldest_line_and_caps_history():

    handler = LogStreamHandler(max_queue_size=2)
    sid, queue = handler.subscribe()
    for index in range(3):
        handler.emit(logging.LogRecord("test", logging.INFO, "", 0, f"burst {index}", (), None))
    assert queue.qsize() == 2
    assert "burst 1" in queue.get_nowait()
    assert "burst 2" in queue.get_nowait()
    handler.unsubscribe(sid)

    ring = LogStreamHandler(max_queue_size=250)
    for index in range(250):
        ring.emit(logging.LogRecord("test", logging.INFO, "", 0, f"ring {index}", (), None))
    late_id, late_queue = ring.subscribe()
    assert late_queue.qsize() == 200
    replayed = [late_queue.get_nowait() for _ in range(late_queue.qsize())]
    assert "ring 50" in replayed[0]
    assert "ring 249" in replayed[-1]
    ring.unsubscribe(late_id)


def test_handler_subscribe_emit_unsubscribe_lifecycle(log_manager):

    sid, queue = log_manager.handler.subscribe()
    assert type(sid) is str and sid
    assert type(queue) is asyncio.Queue
    assert queue.empty()

    log_manager.handler.emit(logging.LogRecord("test", logging.INFO, "", 0, "Hello world", (), None))
    line = queue.get_nowait()
    assert type(line) is str
    assert "Hello world" in line

    log_manager.handler.unsubscribe(sid)
    while not queue.empty():
        queue.get_nowait()
    log_manager.handler.emit(logging.LogRecord("test", logging.INFO, "", 0, "After unsub", (), None))
    assert queue.empty()


def test_emit_reaches_every_subscriber_and_late_joiners_get_history(log_manager):

    for index in range(5):
        log_manager.handler.emit(logging.LogRecord("test", logging.INFO, "", 0, f"Pre-msg {index}", (), None))

    first_id, first_queue = log_manager.handler.subscribe()
    second_id, second_queue = log_manager.handler.subscribe()
    assert not first_queue.empty()
    assert not second_queue.empty()

    log_manager.handler.emit(logging.LogRecord("test", logging.INFO, "", 0, "Shared message", (), None))
    first_lines = [first_queue.get_nowait() for _ in range(first_queue.qsize())]
    second_lines = [second_queue.get_nowait() for _ in range(second_queue.qsize())]
    assert first_lines == second_lines
    assert any("Pre-msg 0" in line for line in first_lines)
    assert "Shared message" in first_lines[-1]

    late_id, late_queue = log_manager.handler.subscribe()
    late_lines = [late_queue.get_nowait() for _ in range(late_queue.qsize())]
    assert "Shared message" in late_lines[-1]
    log_manager.handler.unsubscribe(first_id)
    log_manager.handler.unsubscribe(second_id)
    log_manager.handler.unsubscribe(late_id)


def test_debug_is_file_only_and_other_levels_still_reach_public_stream(log_manager, tmp_path):

    terminal = io.StringIO()
    logger = Logger("test", log_dir=str(tmp_path), logger_debug=True, console=Console(file=terminal))
    log_manager.attach_to_logger(logger)
    sid, queue = log_manager.handler.subscribe()
    try:
        for level in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR):
            logger.log(level, "Level %d", level)
    finally:
        logger.close()

    main_log = next(tmp_path.glob("test/*/test.log")).read_text(encoding="utf-8")
    error_log = next(tmp_path.glob("test/*/errors.log")).read_text(encoding="utf-8")
    assert "[DEBUG]" in main_log and "Level 10" in main_log
    assert "Level 10" not in error_log and "Level 40" in error_log
    assert "Level 10" not in terminal.getvalue() and "Level 20" in terminal.getvalue()
    lines = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [line.split("] ", 1)[1] for line in lines] == [
        "test: [system] Level 20", "test: [system] Level 30", "test: [system] Level 40"
    ]
    late_id, late_queue = log_manager.handler.subscribe()
    assert [late_queue.get_nowait() for _ in range(late_queue.qsize())] == lines
    log_manager.handler.unsubscribe(late_id)
    log_manager.handler.unsubscribe(sid)


async def test_the_ring_replays_the_last_lines_to_a_new_subscriber():

    handler = LogStreamHandler(max_queue_size=10)
    for index in range(4):
        handler.emit(logging.LogRecord("test", logging.INFO, "", 0, f"line {index}", (), None))

    sid, queue = handler.subscribe()
    replayed = [queue.get_nowait() for _ in range(queue.qsize())]

    assert replayed == [f"line {index}" for index in range(4)]
    handler.unsubscribe(sid)


def test_records_marked_skip_live_stream_stay_out_of_the_stream(log_manager):

    sid, queue = log_manager.handler.subscribe()
    hidden = logging.LogRecord("test", logging.INFO, "", 0, "Full prompt content: secret", (), None)
    hidden.skip_live_stream = True
    log_manager.handler.emit(hidden)
    assert queue.empty()

    log_manager.handler.emit(logging.LogRecord("test", logging.INFO, "", 0, "visible line", (), None))
    assert "visible line" in queue.get_nowait()

    late_id, late_queue = log_manager.handler.subscribe()
    replayed = [late_queue.get_nowait() for _ in range(late_queue.qsize())]
    assert not any("secret" in line for line in replayed)
    log_manager.handler.unsubscribe(sid)
    log_manager.handler.unsubscribe(late_id)


def test_a_display_message_replaces_the_streamed_body(log_manager):

    sid, queue = log_manager.handler.subscribe()
    record = logging.LogRecord("test", logging.INFO, "", 0, "Full prompt content: %s", ("x" * 5000,), None)
    record.display_message = "Full prompt content: <truncated>"
    log_manager.handler.emit(record)

    line = queue.get_nowait()
    assert line.endswith("test: Full prompt content: <truncated>")
    assert "xxxx" not in line
    log_manager.handler.unsubscribe(sid)


def test_a_stream_message_outranks_the_console_message(log_manager):

    sid, queue = log_manager.handler.subscribe()
    record = logging.LogRecord("test", logging.INFO, "", 0, "Full prompt content: %s", ("x" * 5000,), None)
    record.display_message = "Full prompt content: ## Market Data\n4h: +1%"
    record.stream_message = "Full prompt content: <truncated>"
    log_manager.handler.emit(record)

    line = queue.get_nowait()
    assert line.endswith("test: Full prompt content: <truncated>")
    assert "Market Data" not in line
    log_manager.handler.unsubscribe(sid)


def test_a_display_message_reaches_the_console_but_not_the_file(tmp_path):

    terminal = io.StringIO()
    logger = Logger("test", log_dir=str(tmp_path), console=Console(file=terminal))
    try:
        logger.info(
            "Full prompt content: %s",
            "x" * 5000,
            extra={"display_message": "Full prompt content: <truncated>"},
        )
    finally:
        logger.close()

    assert "Full prompt content: <truncated>" in terminal.getvalue()
    assert "xxxx" not in terminal.getvalue()
    assert "x" * 5000 in next(tmp_path.glob("test/*/test.log")).read_text(encoding="utf-8")


def test_market_log_context_tags_records_and_filters_live_subscribers(tmp_path):
    btc = MarketLogIdentity("a" * 64, "BTC/USDC 4h")
    eth = MarketLogIdentity("b" * 64, "ETH/USDT 1h")
    logger = Logger("test", log_dir=str(tmp_path), console=Console(file=io.StringIO()))
    handler = LogStreamHandler(max_queue_size=20)
    logger.addHandler(handler)
    btc_id, btc_queue = handler.subscribe(btc.market_id)
    all_id, all_queue = handler.subscribe()
    try:
        with MarketLogContext.bind(btc):
            logger.info("BTC work")
        with MarketLogContext.bind(eth):
            logger.info("ETH work")
        logger.info("Shared work")
    finally:
        btc_lines = [btc_queue.get_nowait() for _ in range(btc_queue.qsize())]
        all_lines = [all_queue.get_nowait() for _ in range(all_queue.qsize())]
        handler.unsubscribe(btc_id)
        handler.unsubscribe(all_id)
        logger.close()

    assert any("[BTC/USDC 4h] BTC work" in line for line in btc_lines)
    assert any("[system] Shared work" in line for line in btc_lines)
    assert not any("ETH work" in line for line in btc_lines)
    joined = "\n".join(all_lines)
    assert all(prefix in joined for prefix in ("[BTC/USDC 4h] BTC work", "[ETH/USDT 1h] ETH work", "[system] Shared work"))

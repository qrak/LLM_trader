
from __future__ import annotations

import logging
from pathlib import Path

from src.dashboard.console_archive import ConsoleArchive
from src.dashboard.console_buffer import ConsoleBuffer
from src.dashboard.log_redaction import LogRedactor
from src.dashboard.log_stream import LogStreamHandler

SECRETS = (
    "sk-live-abcdefghijklmnopqrstuvwx",
    "api_key=AKIAIOSFODNN7EXAMPLE",
    "DEEPSEEK_API_KEY=1234567890abcdef",
    "Authorization: Bearer abcdefghijklmnop12345",
    "BOT_TOKEN=" + "MTA1" + "Njg5NzMyMDE2NTE5MzY0Mg.GaBcDe.abcdefghijklmnopqrstuvwxyz1",
    "password: hunter2hunter2",
)


def value_of(secret: str) -> str:
    return secret.split("=", 1)[-1].split(": ", 1)[-1]


def record(message: str) -> logging.LogRecord:
    return logging.LogRecord("Bot", logging.INFO, "", 0, message, (), None)


def test_no_credential_reaches_the_stream_ring_or_the_day_page():
    handler = LogStreamHandler(max_queue_size=50)
    buffer = ConsoleBuffer()
    sid, queue = handler.subscribe()
    try:
        for secret in SECRETS:
            handler.emit(record(f"login attempt with {secret}"))
        streamed = [queue.get_nowait() for _ in range(queue.qsize())]
    finally:
        handler.unsubscribe(sid)

    for line in streamed:
        buffer.append(line)

    blob = "\n".join([*streamed, *(buffer.lines_for(buffer.today) or [])])

    for secret in SECRETS:
        assert value_of(secret) not in blob
    assert "[redacted]" in blob


def test_no_credential_reaches_a_file_backed_day_page(tmp_path: Path):
    folder = tmp_path / "Bot" / "2026_12_06"
    folder.mkdir(parents=True)
    lines = [
        f"[06.12.2026 10:00:0{index} +01:00] [INFO] app.py.run - login attempt with {secret}"
        for index, secret in enumerate(SECRETS)
    ]
    (folder / "Bot.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    page = ConsoleArchive(tmp_path, "Bot").load()["2026_12_06"]
    blob = "\n".join(page)

    for secret in SECRETS:
        assert value_of(secret) not in blob
    assert "[redacted]" in blob


def test_harmless_numbers_and_identifiers_survive_the_redactor():
    text = (
        "Input tokens: 5 · output tokens: 1,204 · token budget 12,000 · "
        "sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 · "
        "request 123e4567-e89b-12d3-a456-426614174000"
    )

    assert LogRedactor.apply(text) == text


def test_a_credential_is_masked_in_place_not_dropped():
    redacted = LogRedactor.apply("login failed for api_key=1234567890abcdef")

    assert redacted == "login failed for api_key=[redacted]"

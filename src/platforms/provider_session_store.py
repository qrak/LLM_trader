from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, TypeGuard

from src.utils.data_utils import atomic_write_json


class ProviderSessionStore:
    VERSION = 1

    def __init__(self, path: str | Path, logger: Any | None = None) -> None:

        self.path = Path(path)
        self.logger = logger
        self._sessions: dict[tuple[str, str, str], str] = {}
        self._load()

    def snapshot(self) -> dict[tuple[str, str, str], str]:

        return dict(self._sessions)

    def get_or_create(self, header: str, base_url: str, model: str) -> str:

        key = (header, base_url, model)
        session_id = self._sessions.get(key)
        if session_id is None:
            session_id = f"llm-trader-{uuid.uuid4().hex[:16]}"
            self._sessions[key] = session_id
            self._save()
        return session_id

    def _load(self) -> None:

        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            self._warn("Ignoring unreadable provider session file %s: %s", self.path, error)
            return
        entries = payload.get("sessions") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            self._warn("Ignoring malformed provider session file %s", self.path)
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            header = entry.get("header")
            base_url = entry.get("base_url")
            model = entry.get("model")
            session_id = entry.get("session_id")
            if not (
                isinstance(header, str) and header
                and isinstance(base_url, str) and base_url
                and isinstance(model, str) and model
            ):
                continue
            if not self._valid_session_id(session_id):
                continue
            self._sessions[(header, base_url, model)] = session_id

    def _save(self) -> None:

        payload = {
            "version": self.VERSION,
            "sessions": [
                {"header": header, "base_url": base_url, "model": model, "session_id": session_id}
                for (header, base_url, model), session_id in sorted(self._sessions.items())
            ],
        }
        try:
            atomic_write_json(self.path, payload, fsync=True)
        except OSError as error:
            self._warn("Could not persist provider sessions to %s: %s", self.path, error)

    @staticmethod
    def _valid_session_id(value: Any) -> TypeGuard[str]:

        return (
            isinstance(value, str)
            and 1 <= len(value) <= 256
            and value == value.strip()
            and all(32 < ord(char) < 127 for char in value)
        )

    def _warn(self, message: str, *args: Any) -> None:

        if self.logger is not None:
            self.logger.warning(message, *args)

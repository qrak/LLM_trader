from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.logger.logger import Logger
from src.utils.data_utils import atomic_write_json, serialize_for_json


class MicrostructureSnapshotStore:

    FILE_NAME = "microstructure_snapshots.json"

    def __init__(self, logger: Logger, data_dir: str) -> None:
        self.logger = logger
        self.path = Path(data_dir) / "trading" / self.FILE_NAME

    def load(self) -> dict[str, dict[str, Any]]:

        if not self.path.exists():
            return {}
        try:
            with open(self.path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            self.logger.warning("Microstructure snapshot load failed: %s", exc)
            return {}
        return data if isinstance(data, dict) else {}

    def save(self, snapshots: dict[str, dict[str, Any]]) -> None:

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.path, serialize_for_json(snapshots))
        except OSError as exc:
            self.logger.warning("Microstructure snapshot save failed: %s", exc)

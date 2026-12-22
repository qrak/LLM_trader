from __future__ import annotations

import ast
from pathlib import Path
from typing import ClassVar


class AstCache:
    _entries: ClassVar[dict[tuple[str, int, int], tuple[ast.Module, str]]] = {}

    @classmethod
    def _key(cls, path: Path) -> tuple[str, int, int]:
        statistics = path.stat()
        return str(path), statistics.st_mtime_ns, statistics.st_size

    @classmethod
    def parse_and_text(cls, path: Path) -> tuple[ast.Module, str]:
        key = cls._key(path)
        entry = cls._entries.get(key)
        if entry is None:
            text = path.read_text(encoding="utf-8")
            entry = (ast.parse(text), text)
            cls._entries[key] = entry
        return entry

    @classmethod
    def parse(cls, path: Path) -> ast.Module:
        return cls.parse_and_text(path)[0]

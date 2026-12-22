from __future__ import annotations

import argparse
import io
import tokenize
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_LENGTH = 120
SOURCE_DIRECTORIES = ("src", "scripts")
START_FILE = "start.py"
TEXT_TOKENS = frozenset({
    tokenize.STRING,
    tokenize.COMMENT,
})


class LineLengthCheckerError(RuntimeError):
    pass


class LineLengthChecker:
    def __init__(self, root: Path = PROJECT_ROOT, max_length: int = MAX_LENGTH) -> None:
        self.root = root.resolve()
        self.max_length = max_length
        self.files = self._scanned_files()

    def _scanned_files(self) -> list[Path]:
        files: list[Path] = []
        for directory in SOURCE_DIRECTORIES:
            path = self.root / directory
            if path.is_dir():
                files.extend(sorted(path.rglob("*.py")))
        start_file = self.root / START_FILE
        if start_file.is_file():
            files.append(start_file)
        return files

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()

    @staticmethod
    def _text_spans(path: Path, lines: list[str]) -> dict[int, list[tuple[int, int]]]:
        spans: dict[int, list[tuple[int, int]]] = {}
        open_fstrings: list[tuple[int, int]] = []

        def add_span(start: tuple[int, int], end: tuple[int, int]) -> None:
            for line in range(start[0], end[0] + 1):
                line_start = start[1] if line == start[0] else 0
                line_end = end[1] if line == end[0] else len(lines[line - 1])
                spans.setdefault(line, []).append((line_start, line_end))

        try:
            text = "\n".join(lines)
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            for token in tokens:
                if token.type in TEXT_TOKENS:
                    add_span(token.start, token.end)
                elif token.type == getattr(tokenize, "FSTRING_START", -1):
                    open_fstrings.append(token.start)
                elif token.type == getattr(tokenize, "FSTRING_END", -1) and open_fstrings:
                    add_span(open_fstrings.pop(), token.end)
        except (SyntaxError, tokenize.TokenError) as exc:
            raise LineLengthCheckerError(f"{path}: {exc}") from exc
        return spans

    def long_lines(self, path: Path) -> list[str]:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise LineLengthCheckerError(f"{path}: {exc}") from exc
        if all(len(line) <= self.max_length for line in lines):
            return []
        spans = self._text_spans(path, lines)
        relative = self._relative(path)
        violations: list[str] = []
        for number, line in enumerate(lines, start=1):
            removed = spans.get(number, [])
            if not removed:
                width = len(line)
            else:
                kept = list(line)
                for start, end in removed:
                    for index in range(start, min(end, len(kept))):
                        kept[index] = ""
                width = len("".join(kept).rstrip())
            if width > self.max_length:
                violations.append(f"LONG {relative}:{number} {width}")
        return violations

    def check(self) -> list[str]:
        violations: list[str] = []
        for path in self.files:
            violations.extend(self.long_lines(path))
        return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fail when the code on a Python line exceeds 120 characters with string content removed."
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="repository root to scan")
    arguments = parser.parse_args()
    checker = LineLengthChecker(root=arguments.root)
    try:
        violations = checker.check()
    except LineLengthCheckerError as exc:
        print(f"Line-length gate is broken: {exc}")
        return 2
    if not violations:
        print("Line length: no line carries more than 120 characters of code outside string content.")
        return 0
    print(f"Lines carrying more than {checker.max_length} code characters: {len(violations)}")
    for violation in violations:
        print(f"  {violation}")
    print("Wrap the code. String and comment content is not counted.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

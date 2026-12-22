

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DASHBOARD_COPY = (
    "src/dashboard/static/index.html",
    "src/dashboard/static/landing.html",
)

PERSONAL_PHRASES = (
    r"Piotr",
    r"Kurnicki",
    r"\bBSH\b",
    r"Sprzęt Gospodarstwa",
    r"Supply Controller",
    r"open to offers",
    r"hobbyist",
    r"no computer-science degree",
    r"professional backend engineer",
    r"remote or on-site",
)

PERSONAL_PLACES = (r"Wrocław", r"Wroclaw")

FIRST_PERSON = (r"\bI'm\b", r"\bI've\b", r"\bI build\b", r"\bmy\b", r"\bMy\b")


def _markdown_files() -> list[Path]:

    root = sorted(REPO_ROOT.glob("*.md"))
    docs = sorted((REPO_ROOT / "docs").rglob("*.md"))
    agents = sorted((REPO_ROOT / "src").rglob("AGENTS.md"))
    return root + docs + agents


def test_markdown_has_no_personal_identifiers():
    offenders = []
    for path in _markdown_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for phrase in PERSONAL_PHRASES + PERSONAL_PLACES:
                if re.search(phrase, line, re.IGNORECASE):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{number} ({phrase})")
    assert not offenders, offenders


def test_shipped_dashboard_copy_has_no_personal_identifiers():
    offenders = []
    for relative in DASHBOARD_COPY:
        path = REPO_ROOT / relative
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for phrase in PERSONAL_PHRASES + PERSONAL_PLACES:
                if re.search(phrase, line, re.IGNORECASE):
                    offenders.append(f"{relative}:{number} ({phrase})")
    assert not offenders, offenders


def test_shipped_dashboard_copy_is_not_first_person():
    offenders = []
    for relative in DASHBOARD_COPY:
        path = REPO_ROOT / relative
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for phrase in FIRST_PERSON:
                if re.search(phrase, line):
                    offenders.append(f"{relative}:{number} ({phrase})")
    assert not offenders, offenders

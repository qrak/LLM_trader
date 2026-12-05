from __future__ import annotations

from pathlib import Path

from scripts.check_line_length import MAX_LENGTH, LineLengthChecker

ROOT = Path(__file__).resolve().parents[2]


def _write(root: Path, relative: str, source: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def test_the_repository_has_no_overlong_code_lines() -> None:
    assert LineLengthChecker().check() == []


def test_the_limit_is_120_characters() -> None:
    assert MAX_LENGTH == 120


def test_a_long_code_line_is_reported(tmp_path: Path) -> None:
    _write(tmp_path, "src/pkg/module.py", "value = " + "a + " * 40 + "a\n")

    violations = LineLengthChecker(root=tmp_path).check()

    assert any(violation.startswith("LONG src/pkg/module.py:1") for violation in violations)


def test_string_content_does_not_count_towards_the_limit(tmp_path: Path) -> None:
    _write(tmp_path, "src/pkg/module.py", 'TEXT = "' + "x" * 200 + '"\n')

    assert LineLengthChecker(root=tmp_path).check() == []


def test_a_long_fstring_prompt_is_not_a_code_line(tmp_path: Path) -> None:
    source = 'def prompt(name: str) -> str:\n    return f"prefix {name} ' + "word " * 40 + '"\n'
    _write(tmp_path, "src/pkg/module.py", source)

    assert LineLengthChecker(root=tmp_path).check() == []


def test_the_scripts_directory_is_scanned(tmp_path: Path) -> None:
    _write(tmp_path, "scripts/tool.py", "value = " + "a + " * 40 + "a\n")

    violations = LineLengthChecker(root=tmp_path).check()

    assert any(violation.startswith("LONG scripts/tool.py:1") for violation in violations)


def test_the_tests_directory_is_not_scanned(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_module.py", "value = " + "a + " * 40 + "a\n")

    assert LineLengthChecker(root=tmp_path).check() == []


def test_the_local_hook_runs_both_gates() -> None:
    hook = (ROOT / ".githooks/pre-commit").read_text(encoding="utf-8")

    assert "ruff check" in hook
    assert "scripts/check_line_length.py" in hook


def test_ci_runs_both_gates() -> None:
    workflow = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")

    assert "scripts/check_line_length.py" in workflow
    assert "ruff check src scripts start.py" in workflow


def test_the_ruff_config_selects_the_unused_argument_rules() -> None:
    config = (ROOT / "ruff.toml").read_text(encoding="utf-8")

    assert '"ARG"' in config
    assert '"tests/**"' in config


def test_agents_and_contributing_document_both_gates() -> None:
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    for text in (agents, contributing):
        assert "check_line_length.py" in text
        assert "ARG" in text
        assert "120" in text

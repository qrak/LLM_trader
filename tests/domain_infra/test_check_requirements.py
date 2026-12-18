from __future__ import annotations

from pathlib import Path

from scripts.check_requirements import find_missing, requirement_files


def test_requirement_files_is_only_the_core_list(tmp_path):
    (tmp_path / "requirements.txt").write_text("packaging\n", encoding="utf-8")
    (tmp_path / "requirements-torch.txt").write_text("torch\n", encoding="utf-8")
    assert [path.name for path in requirement_files(tmp_path)] == ["requirements.txt"]


def test_missing_requirement_and_version_mismatch_are_reported(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("packaging\npytest==1.0\n", encoding="utf-8")
    missing = find_missing(requirements)
    assert "pytest==1.0" in missing
    assert all("packaging" not in line for line in missing)


def test_constraints_are_checked_for_installed_packages(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("packaging\n", encoding="utf-8")
    constraints = Path(tmp_path / "constraints.txt")
    constraints.write_text("pytest==1.0\n", encoding="utf-8")
    missing = find_missing(requirements, constraints)
    assert missing == ["pytest==1.0"]

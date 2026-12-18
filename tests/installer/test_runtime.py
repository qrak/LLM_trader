from __future__ import annotations

import os

import pytest

from installer.runtime import VenvPlan, commit_venv


def _venv(path, marker):
    path.mkdir(parents=True)
    (path / "marker").write_text(marker, encoding="utf-8")


def test_commit_venv_switches_only_after_staging_exists_and_keeps_old(tmp_path):
    target = tmp_path / ".venv"
    staging = tmp_path / ".venv.installing"
    _venv(target, "old")
    _venv(staging, "new")
    plan = VenvPlan(python=staging / "python", target=target, staging=staging)
    assert commit_venv(tmp_path, plan, lambda _: None) == target
    assert (target / "marker").read_text(encoding="utf-8") == "new"
    backups = list((tmp_path / ".installer" / "replaced").glob("venv-*/marker"))
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == "old"


def test_commit_venv_restores_old_when_rename_of_new_fails(tmp_path, monkeypatch):
    target = tmp_path / ".venv"
    staging = tmp_path / ".venv.installing"
    _venv(target, "old")
    _venv(staging, "new")
    real_replace = os.replace
    calls = []

    def failing_replace(source, destination):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("simulated failure")
        return real_replace(source, destination)

    monkeypatch.setattr("installer.runtime.os.replace", failing_replace)
    plan = VenvPlan(python=staging / "python", target=target, staging=staging)
    with pytest.raises(OSError, match="simulated"):
        commit_venv(tmp_path, plan, lambda _: None)
    assert (target / "marker").read_text(encoding="utf-8") == "old"


def test_commit_without_staging_is_a_no_op(tmp_path):
    target = tmp_path / ".venv"
    _venv(target, "existing")
    plan = VenvPlan(python=target / "python", target=target, staging=None)
    commit_venv(tmp_path, plan, lambda _: None)
    assert (target / "marker").read_text(encoding="utf-8") == "existing"


def _sync_args(**overrides):
    from argparse import Namespace
    values = {"skip_deps": False, "no_browser": True}
    values.update(overrides)
    return Namespace(**values)


def _installed_python(tmp_path):
    path = tmp_path / ".venv" / "python"
    path.parent.mkdir()
    path.write_bytes(b"")
    return path


def test_sync_runtime_builds_aside_then_commits_only_after_dependency_check(tmp_path, monkeypatch):
    import installer.__main__ as cli
    calls = []
    staging_python = tmp_path / ".venv.installing" / "python"
    plan = VenvPlan(python=staging_python, target=tmp_path / ".venv", staging=staging_python.parent)
    python = _installed_python(tmp_path)
    monkeypatch.setattr(cli, "venv_python", lambda root: python)
    monkeypatch.setattr(cli, "dependencies_are_satisfied", lambda root, python: False)
    monkeypatch.setattr(cli, "prepare_venv", lambda *args, **kwargs: calls.append("prepare") or plan)

    def install(root, python, log):
        assert python == staging_python
        calls.append("install")

    monkeypatch.setattr(cli, "install_dependencies", install)
    monkeypatch.setattr(cli, "commit_venv", lambda *args: calls.append("commit"))
    assert cli._sync_runtime(tmp_path, _sync_args()) == 0
    assert calls == ["prepare", "install", "commit"]


def test_sync_runtime_keeps_active_environment_when_install_fails(tmp_path, monkeypatch):
    import installer.__main__ as cli
    from installer.runtime import RuntimeInstallError
    plan = VenvPlan(python=tmp_path / "staging-python", target=tmp_path / ".venv", staging=tmp_path / "staging")
    commits = []
    python = _installed_python(tmp_path)
    monkeypatch.setattr(cli, "venv_python", lambda root: python)
    monkeypatch.setattr(cli, "dependencies_are_satisfied", lambda root, python: False)
    monkeypatch.setattr(cli, "prepare_venv", lambda *args, **kwargs: plan)

    def failing_install(*args):
        raise RuntimeInstallError("pip failed")

    monkeypatch.setattr(cli, "install_dependencies", failing_install)
    monkeypatch.setattr(cli, "commit_venv", lambda *args: commits.append(1))
    with pytest.raises(RuntimeInstallError, match="pip failed"):
        cli._sync_runtime(tmp_path, _sync_args())
    assert commits == []


def test_sync_runtime_skips_satisfied_environment_without_staging(tmp_path, monkeypatch):
    import installer.__main__ as cli
    python = _installed_python(tmp_path)
    monkeypatch.setattr(cli, "venv_python", lambda root: python)
    monkeypatch.setattr(cli, "dependencies_are_satisfied", lambda root, python: True)

    def unexpected(*args, **kwargs):
        raise AssertionError("must not rebuild a satisfied environment")

    monkeypatch.setattr(cli, "prepare_venv", unexpected)
    monkeypatch.setattr(cli, "install_dependencies", unexpected)
    monkeypatch.setattr(cli, "commit_venv", unexpected)
    assert cli._sync_runtime(tmp_path, _sync_args()) == 0



from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest

import start as start_module
from start import CompositionRoot















def _probe(name: str, daemon: bool) -> threading.Thread:
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait, name=name, daemon=daemon)
    thread.stop = stop  # type: ignore[attr-defined]
    thread.start()
    return thread


def test_live_threads_skips_the_main_thread_and_daemons():
    daemon = _probe("probe-daemon", True)
    try:
        live = CompositionRoot._live_threads()
        assert threading.main_thread() not in live
        assert daemon not in live
    finally:
        daemon.stop.set()
        daemon.join()


def test_live_threads_keeps_a_non_daemon():
    worker = _probe("probe-worker", False)
    try:
        assert worker in CompositionRoot._live_threads()
    finally:
        worker.stop.set()
        worker.join()


def test_describe_threads_marks_daemons():
    daemon = _probe("probe-daemon", True)
    worker = _probe("probe-worker", False)
    try:
        assert CompositionRoot._describe_threads([daemon, worker]) == "probe-daemon*, probe-worker"
    finally:
        daemon.stop.set()
        worker.stop.set()
        daemon.join()
        worker.join()


def test_finish_exit_returns_when_nothing_is_stuck(monkeypatch):
    root = CompositionRoot.__new__(CompositionRoot)
    root.logger = MagicMock()
    monkeypatch.setattr(CompositionRoot, "_live_threads", staticmethod(list))

    root._finish_exit(42)

    root.logger.warning.assert_not_called()


def test_finish_exit_forces_the_process_out_when_a_thread_is_stuck(monkeypatch, tmp_path):
    root = CompositionRoot.__new__(CompositionRoot)
    root.logger = MagicMock()
    stuck = _probe("probe-worker", False)
    diag = tmp_path / "exit_diag.log"
    monkeypatch.setattr(CompositionRoot, "_live_threads", staticmethod(lambda: [stuck]))
    monkeypatch.setattr(
        CompositionRoot,
        "_open_exit_diag",
        staticmethod(lambda: open(diag, "a", encoding="utf-8")),  # noqa: SIM115
    )
    monkeypatch.setattr(start_module, "EXIT_THREAD_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(start_module.logging, "shutdown", lambda: None)
    monkeypatch.setattr(start_module.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    try:
        with pytest.raises(SystemExit) as exit_info:
            root._finish_exit(42)
    finally:
        stuck.stop.set()
        stuck.join()

    assert exit_info.value.code == 42
    assert "probe-worker" in root.logger.warning.call_args.args[2]
    assert "forced exit" in diag.read_text(encoding="utf-8")

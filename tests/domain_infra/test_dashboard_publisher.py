
import logging
from pathlib import Path
from typing import Any

from src.dashboard.dashboard_state import DashboardState
from src.dashboard.publisher import DashboardProviders, DashboardPublisher

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static"


class _RecordingManager:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def broadcast(self, data: dict[str, Any]) -> None:
        self.messages.append(data)


def _state() -> tuple[DashboardState, _RecordingManager]:
    state = DashboardState()
    manager = _RecordingManager()
    state.connection_manager = manager  # type: ignore[assignment]
    return state, manager


def _providers(**overrides: Any) -> DashboardProviders:
    payloads: dict[str, Any] = {
        "status": {"action": "BUY"},
        "position": {"has_position": True},
        "costs": {"total_session_cost": 0.01},
        "stats": {"total_trades": 3},
        "decision": {"generated_at": "2026-12-06T10:00:00+00:00"},
        "rules": [{"rule_text": "avoid chasing"}],
    }
    payloads.update(overrides)

    async def serve(key: str) -> Any:
        value = payloads[key]
        if isinstance(value, Exception):
            raise value
        return value

    return DashboardProviders(
        status=lambda: serve("status"),
        position=lambda: serve("position"),
        costs=lambda: serve("costs"),
        stats=lambda: serve("stats"),
        decision=lambda: serve("decision"),
        rules=lambda: serve("rules"),
    )


def _kinds(messages: list[dict[str, Any]]) -> list[str]:
    return [message["type"] for message in messages]


async def test_snapshot_carries_every_light_payload_and_the_countdown():
    state, _ = _state()
    publisher = DashboardPublisher(state, _providers(), logging.getLogger("test"))

    snapshot = await publisher.snapshot()

    assert set(snapshot) == {
        "status", "position", "costs", "stats", "decision", "rules", "countdown"
    }
    assert snapshot["rules"] == [{"rule_text": "avoid chasing"}]


async def test_snapshot_skips_a_failing_payload_and_keeps_the_rest(caplog):
    state, _ = _state()
    publisher = DashboardPublisher(
        state, _providers(status=RuntimeError("brain offline")), logging.getLogger("test")
    )

    with caplog.at_level(logging.ERROR):
        snapshot = await publisher.snapshot()

    assert "status" not in snapshot
    assert "position" in snapshot
    assert "Dashboard payload status is unavailable" in caplog.text


async def test_cycle_drops_the_served_caches_then_pushes_every_panel():
    state, manager = _state()
    publisher = DashboardPublisher(state, _providers(), logging.getLogger("test"))
    for key in (
        "brain_status",
        "position",
        "decision_summary",
        "rules",
        "statistics",
        "costs",
        "vectors_50_date_desc",
        "price_chart:4h",
    ):
        state.set_cached(key, {"stale": True})
    state.set_cached("news", {"keep": True})

    await publisher.cycle()

    assert _kinds(manager.messages) == [
        "status", "position", "costs", "decision", "rules", "invalidate"
    ]
    assert manager.messages[5]["channels"] == ["price", "last_prompt", "last_response"]
    for key in (
        "brain_status",
        "position",
        "decision_summary",
        "rules",
        "statistics",
        "costs",
        "vectors_50_date_desc",
        "price_chart:4h",
    ):
        assert state.get_cached(key) is None
    assert state.get_cached("news") == {"keep": True}


async def test_trade_closed_pushes_the_settled_position_and_invalidates_history():
    state, manager = _state()
    publisher = DashboardPublisher(state, _providers(), logging.getLogger("test"))
    state.set_cached("performance_history", {"stale": True})

    await publisher.trade_closed()

    assert _kinds(manager.messages) == ["position", "stats", "costs", "invalidate"]
    assert manager.messages[3]["channels"] == ["history", "vectors", "post_mortems"]
    assert state.get_cached("performance_history") is None


async def test_brain_updated_republishes_status_and_rules():
    state, manager = _state()
    publisher = DashboardPublisher(state, _providers(), logging.getLogger("test"))

    await publisher.brain_updated()

    assert _kinds(manager.messages) == ["status", "rules", "invalidate"]
    assert manager.messages[2]["channels"] == ["vectors", "post_mortems"]


async def test_news_refreshed_drops_the_news_cache_before_invalidating():
    state, manager = _state()
    publisher = DashboardPublisher(state, _providers(), logging.getLogger("test"))
    state.set_cached("news", [{"title": "stale"}])

    await publisher.news_refreshed()

    assert manager.messages == [{"type": "invalidate", "channels": ["news"]}]
    assert state.get_cached("news") is None


async def test_state_publishes_only_with_a_publisher_attached():
    state, manager = _state()

    await state.publish_cycle()
    await state.publish_trade_closed()
    await state.publish_brain_updated()
    await state.publish_news()

    assert manager.messages == []

    calls: list[str] = []

    class _Publisher:
        async def cycle(self) -> None:
            calls.append("cycle")

        async def trade_closed(self) -> None:
            calls.append("trade_closed")

        async def brain_updated(self) -> None:
            calls.append("brain_updated")

        async def news_refreshed(self) -> None:
            calls.append("news")

        async def snapshot(self) -> dict[str, Any]:
            return {}

    state.publisher = _Publisher()  # type: ignore[assignment]

    await state.publish_cycle()
    await state.publish_trade_closed()
    await state.publish_brain_updated()
    await state.publish_news()

    assert calls == ["cycle", "trade_closed", "brain_updated", "news"]


async def test_a_brain_rebuild_completion_republishes_the_brain_panels():
    state, manager = _state()
    publisher = DashboardPublisher(state, _providers(), logging.getLogger("test"))
    state.publisher = publisher

    await state.mark_brain_rebuild_completed("rules rebuilt")

    assert _kinds(manager.messages) == [
        "brain_rebuild_completed", "status", "rules", "invalidate"
    ]
    assert manager.messages[-1]["channels"] == ["vectors", "post_mortems"]


def test_dashboard_client_never_polls():
    main_js = (STATIC_DIR / "main.js").read_text(encoding="utf-8")

    assert "setInterval" not in main_js
    assert "setTimeout(" not in main_js
    assert "PollInterval" not in main_js
    for endpoint in (
        "/api/brain/status",
        "/api/brain/position",
        "/api/brain/rules",
        "/api/brain/decision-summary",
        "/api/performance/stats",
        "/api/monitor/costs",
        "/api/monitor/news",
        "/api/brain/refresh",
    ):
        assert endpoint not in main_js


def test_tab_activation_is_announced_to_the_lazy_panels():
    ui_js = (STATIC_DIR / "modules" / "ui.js").read_text(encoding="utf-8")

    assert "tab-activated" in ui_js
    assert "window.updateDecisionPanel" not in ui_js
    for panel in ("news_panel.js", "log_viewer.js", "vector_panel.js", "lessons_panel.js"):
        text = (STATIC_DIR / "modules" / panel).read_text(encoding="utf-8")
        assert "tab-activated" in text
        assert "dashboard:invalidate" in text

async def test_shared_account_trade_closed_updates_peer_panels():
    state_a, manager_a = _state()
    state_b, manager_b = _state()
    publisher_a = DashboardPublisher(state_a, _providers(), logging.getLogger("test"))
    publisher_b = DashboardPublisher(state_b, _providers(), logging.getLogger("test"))
    state_a.publisher = publisher_a
    state_b.publisher = publisher_b
    state_a.account_peers = [state_b]
    state_a.set_cached("statistics", {"stale": True})
    state_b.set_cached("statistics", {"stale": True})
    state_b.set_cached("performance_history", {"stale": True})

    await state_a.publish_trade_closed()

    assert _kinds(manager_a.messages) == ["position", "stats", "costs", "invalidate"]
    assert _kinds(manager_b.messages) == ["stats", "costs", "invalidate"]
    assert manager_b.messages[0]["data"] == {"total_trades": 3}
    assert manager_b.messages[2]["channels"] == ["history"]
    assert state_a.get_cached("statistics") is None
    assert state_b.get_cached("statistics") is None
    assert state_b.get_cached("performance_history") is None


from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

from src.platforms.alternative_me import AlternativeMeAPI


class _FakeResponse:
    def __init__(self, payload, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    async def json(self):
        return self.payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class _FakeSession:
    def __init__(self, payload=None, status: int = 200) -> None:
        self.payload = payload
        self.status = status
        self.calls = 0
        self.closed = False

    def get(self, url, timeout=None):
        self.calls += 1
        return _FakeResponse(self.payload, self.status)

    async def close(self) -> None:
        self.closed = True


def _history_payload(limit: int = 7) -> dict:
    now = int(datetime.now(UTC).timestamp())
    return {
        "data": [
            {
                "value": str(20 + index),
                "value_classification": "Fear",
                "timestamp": str(now - index * 86_400),
            }
            for index in range(limit)
        ]
    }


def _client(tmp_path, session: _FakeSession) -> AlternativeMeAPI:
    client = AlternativeMeAPI(
        MagicMock(),
        data_dir=str(tmp_path),
        cache_update_hours=12,
        base_url="https://api.alternative.me",
    )
    client.session = session
    return client


async def test_history_is_fetched_once_inside_the_cache_window(tmp_path):
    session = _FakeSession(_history_payload())
    client = _client(tmp_path, session)

    first = await client.get_historical_fear_greed(days=7)
    second = await client.get_historical_fear_greed(days=7)

    assert session.calls == 1
    assert len(first) == 7
    assert first == second


async def test_history_is_refetched_after_the_cache_window(tmp_path):
    session = _FakeSession(_history_payload())
    client = _client(tmp_path, session)
    await client.get_historical_fear_greed(days=7)
    client.history_update = datetime.now(UTC) - timedelta(hours=13)

    await client.get_historical_fear_greed(days=7)

    assert session.calls == 2


async def test_a_wider_window_bypasses_a_narrower_cached_history(tmp_path):
    session = _FakeSession(_history_payload(limit=30))
    client = _client(tmp_path, session)
    await client.get_historical_fear_greed(days=7)

    wider = await client.get_historical_fear_greed(days=30)

    assert session.calls == 2
    assert len(wider) == 30


async def test_a_failed_fetch_keeps_the_previous_history(tmp_path):
    session = _FakeSession(_history_payload())
    client = _client(tmp_path, session)
    cached = await client.get_historical_fear_greed(days=7)
    client.history_update = datetime.now(UTC) - timedelta(hours=13)
    session.status = 500

    fallback = await client.get_historical_fear_greed(days=7)

    assert session.calls == 2
    assert fallback == cached


async def test_history_from_a_previous_utc_day_is_refetched(tmp_path):
    payload = _history_payload()
    for row in payload["data"]:
        row["timestamp"] = str(int(row["timestamp"]) - 86_400)
    session = _FakeSession(payload)
    client = _client(tmp_path, session)

    await client.get_historical_fear_greed(days=7)
    await client.get_historical_fear_greed(days=7)

    assert session.calls == 2


async def test_current_index_from_a_previous_utc_day_is_refetched(tmp_path):
    yesterday = int(datetime.now(UTC).timestamp()) - 86_400
    session = _FakeSession({"data": [{"value": "5", "value_classification": "Extreme Fear", "timestamp": str(yesterday)}]})
    client = _client(tmp_path, session)

    await client.get_fear_greed_index()
    await client.get_fear_greed_index()

    assert session.calls == 2


async def test_history_survives_a_restart_without_a_request(tmp_path):
    first = AlternativeMeAPI(MagicMock(), data_dir=str(tmp_path), cache_update_hours=12, base_url="https://api.alternative.me")
    first.session = _FakeSession(_history_payload())
    await first.get_historical_fear_greed(days=7)
    await first.close()

    second = AlternativeMeAPI(MagicMock(), data_dir=str(tmp_path), cache_update_hours=12, base_url="https://api.alternative.me")
    await second.initialize()
    session = _FakeSession(_history_payload())
    second.session = session
    try:
        restored = await second.get_historical_fear_greed(days=7)
    finally:
        await second.close()

    assert session.calls == 0
    assert len(restored) == 7

import re
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from src.config import loader
from src.config.settings_editor import SettingsEditor
from src.dashboard.docs import DocsLibrary
from src.dashboard.routers.settings import SettingsRouter

CONFIG_TEXT = (
    "[general]\n"
    "# Markets comment\n"
    "crypto_pairs = BTC/USDC\n"
    "timeframes = 4h\n"
    "# Candle comment\n"
    "candle_limit = 999\n"
    "ai_chart_candle_limit = 125\n"
    "market_type = spot\n"
    "\n"
    "[ai_providers]\n"
    "provider = custom\ncustom_base_url = http://localhost:1234/v1\n"
    "\n"
    "[model_config]\n"
    "max_tokens = 1024\n"
)

KEYS_EXAMPLE = "DEEPSEEK_API_KEY=\nOPENCODE_API_KEY=\nBOT_TOKEN_DISCORD=\n"

KEYS_TEXT = "DEEPSEEK_API_KEY=file-secret-value\nOPENCODE_API_KEY=other-secret-value\n"

DOC_README = (
    "# Documentation\n"
    "\n"
    "| a | b |\n"
    "|---|---|\n"
    "| 1 | 2 |\n"
    "\n"
    "[Setup](SETUP.md) [Bad](javascript:alert(1))\n"
    "\n"
    "<script>alert(1)</script>\n"
    "\n"
    "![Shot](assets/x.png)\n"
)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


@pytest.fixture
def desk(tmp_path, monkeypatch):
    config = tmp_path / "config.ini"
    keys = tmp_path / "keys.env"
    example = tmp_path / "keys.env.example"
    write(config, CONFIG_TEXT)
    write(keys, KEYS_TEXT)
    write(example, KEYS_EXAMPLE)
    write(tmp_path / "docs" / "README.md", DOC_README)
    write(tmp_path / "docs" / "SETUP.md", "# Setup\n")
    write(tmp_path / "docs" / "assets" / "x.png", "png")
    write(tmp_path / "README.md", "# Overview\n")
    write(tmp_path / "CONTRIBUTING.md", "# Contributing\n")
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    editor = SettingsEditor(
        config_paths=[config],
        keys_path=keys,
        keys_example_path=example,
        logger=MagicMock(),
    )
    docs = DocsLibrary(root=tmp_path)
    router = SettingsRouter(
        logger=MagicMock(),
        settings_editor=editor,
        docs_library=docs,
        trusted_networks=["192.0.2.0/24"],
    )
    app = FastAPI()
    app.include_router(router.router)
    return SimpleNamespace(
        app=app,
        config=config,
        keys=keys,
        editor=editor,
        docs=docs,
    )


@pytest.fixture
def local_client(desk):
    client = TestClient(
        desk.app,
        client=("127.0.0.1", 50000),
        headers={"host": "localhost:8000", "origin": "http://localhost:8000"},
    )
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def remote_client(desk):
    client = TestClient(desk.app)
    try:
        yield client
    finally:
        client.close()


def test_status_reports_local_for_loopback(local_client):
    response = local_client.get("/api/settings/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["local"] is True
    assert payload["docs"][0]["slug"] == "docs"


def test_status_reports_remote_for_non_loopback(remote_client):
    response = remote_client.get("/api/settings/status")

    assert response.status_code == 200
    assert response.json()["local"] is False


def test_remote_settings_are_forbidden(remote_client):
    etag = "0" * 64
    update = {
        "etag": etag,
        "updates": [
            {"section": "general", "key": "candle_limit", "value": "500"}
        ],
        "markets": [
            {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "auto", "provider": "default"}
        ],
    }
    key = {"etag": etag, "key": "DEEPSEEK_API_KEY", "value": "new-secret"}

    assert remote_client.get("/api/settings/config").status_code == 403
    assert remote_client.get("/api/settings/keys").status_code == 403
    assert remote_client.post("/api/settings/config", json=update).status_code == 403
    assert remote_client.post("/api/settings/keys", json=key).status_code == 403
    assert remote_client.post("/api/settings/keys/init").status_code == 403


def test_tunnel_header_is_forbidden(local_client):
    response = local_client.get(
        "/api/settings/config",
        headers={"cf-connecting-ip": "203.0.113.7"},
    )

    assert response.status_code == 403


def test_public_forwarded_for_is_forbidden(local_client):
    response = local_client.get(
        "/api/settings/config",
        headers={"x-forwarded-for": "203.0.113.7"},
    )

    assert response.status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        {"x-forwarded-for": "127.0.0.1, 203.0.113.7"},
        {"x-real-ip": "203.0.113.7"},
        {"forwarded": "for=127.0.0.1"},
    ],
    ids=["appended-hop", "real-ip", "rfc7239"],
)
def test_spoofed_proxy_chain_is_forbidden(local_client, headers):
    assert local_client.get("/api/settings/config", headers=headers).status_code == 403


def test_foreign_host_is_forbidden(local_client):
    for host in ("evil.example", "[::1"):
        response = local_client.get(
            "/api/settings/config",
            headers={"host": host},
        )
        assert response.status_code == 403


def test_foreign_origin_is_forbidden(local_client):
    response = local_client.get(
        "/api/settings/config",
        headers={"origin": "https://evil.example"},
    )

    assert response.status_code == 403


def test_ipv6_loopback_is_allowed(desk):
    with TestClient(
        desk.app,
        client=("::1", 50000),
        headers={"host": "[::1]:8000"},
    ) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 200


def wireguard_client(desk, peer="192.0.2.4", host="192.0.2.1:8000"):
    return TestClient(
        desk.app,
        client=(peer, 50000),
        headers={"host": host, "origin": f"http://{host}"},
    )


def test_a_wireguard_peer_is_allowed(desk):
    with wireguard_client(desk) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 200


def test_a_wireguard_peer_reaches_the_desk_by_the_machine_name(desk):
    with TestClient(
        desk.app,
        client=("192.0.2.4", 50000),
        headers={"host": f"{socket.gethostname().lower()}:8000"},
    ) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 200


def test_a_wireguard_peer_behind_the_tunnel_header_is_forbidden(desk):
    with TestClient(
        desk.app,
        client=("192.0.2.4", 50000),
        headers={"host": "192.0.2.1:8000", "cf-connecting-ip": "203.0.113.7"},
    ) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 403


def test_a_wireguard_peer_with_a_lan_host_header_is_forbidden(desk):

    with TestClient(
        desk.app,
        client=("192.0.2.4", 50000),
        headers={"host": "198.51.100.3:8000"},
    ) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 403


def test_a_wireguard_peer_with_a_foreign_origin_is_forbidden(desk):
    with TestClient(
        desk.app,
        client=("192.0.2.4", 50000),
        headers={"host": "192.0.2.1:8000", "origin": "https://evil.example"},
    ) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 403


def test_a_forwarded_hop_outside_the_tunnel_is_forbidden(desk):
    with TestClient(
        desk.app,
        client=("192.0.2.4", 50000),
        headers={"host": "192.0.2.1:8000", "x-forwarded-for": "198.51.100.5"},
    ) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 403


def test_a_lan_peer_without_the_tunnel_is_forbidden(desk):
    with TestClient(
        desk.app,
        client=("198.51.100.50", 50000),
        headers={"host": "198.51.100.3:8000"},
    ) as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 403


def trusted_network_client(desk, peer, host):
    router = SettingsRouter(
        logger=MagicMock(),
        settings_editor=desk.editor,
        docs_library=desk.docs,
        trusted_networks=["192.0.2.5/32", "192.0.2.28/32"],
    )
    app = FastAPI()
    app.include_router(router.router)
    return TestClient(
        app,
        client=(peer, 50000),
        headers={"host": host, "origin": f"http://{host}"},
    )


def test_a_configured_trusted_network_peer_is_allowed(desk):
    with trusted_network_client(desk, "192.0.2.5", "192.0.2.28:8000") as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 200


def test_a_peer_outside_configured_trusted_networks_is_forbidden(desk):
    with trusted_network_client(desk, "192.0.2.50", "192.0.2.28:8000") as client:
        response = client.get("/api/settings/config")

    assert response.status_code == 403


def test_a_trusted_network_peer_with_an_untrusted_host_is_forbidden(desk):
    with trusted_network_client(desk, "192.0.2.5", "192.0.2.28:8000") as client:
        response = client.get("/api/settings/config", headers={"host": "evil.example"})

    assert response.status_code == 403


def test_trusted_networks_are_read_from_the_dashboard_section(tmp_path, monkeypatch):
    config = tmp_path / "config.ini"
    write(config, CONFIG_TEXT + "\n[dashboard]\ntrusted_networks = 192.0.2.0/24, 192.0.2.5/32\n")
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")

    assert loader.Config(config_paths=[config]).DASHBOARD_TRUSTED_NETWORKS == [
        "192.0.2.0/24",
        "192.0.2.5/32",
    ]


def test_invalid_trusted_network_is_rejected(tmp_path, monkeypatch):
    config = tmp_path / "config.ini"
    write(config, CONFIG_TEXT + "\n[dashboard]\ntrusted_networks = not-a-network\n")
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")

    with pytest.raises(RuntimeError, match="trusted_networks"):
        loader.Config(config_paths=[config])


def test_local_can_read_config_and_keys_without_values(local_client):
    config = local_client.get("/api/settings/config")
    keys = local_client.get("/api/settings/keys")

    assert config.status_code == 200
    payload = config.json()
    assert payload["sections"][0]["keys"][0]["key"] == "candle_limit"
    assert payload["markets"] == [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "auto", "provider": "default"}
    ]
    assert payload["active_markets"] == []
    options = payload["market_options"]
    assert options["timeframes"][0] == "5m"
    assert options["exchanges"] == ["auto", "binance", "kucoin"]
    providers = {item["name"]: item for item in options["providers"]}
    assert providers["default"]["name"] == "default"
    assert providers["deepseek"]["ready"] is True
    assert providers["openrouter"]["ready"] is False
    assert "file-secret-value" not in config.text
    assert "other-secret-value" not in config.text
    assert keys.status_code == 200
    assert "file-secret-value" not in keys.text
    assert "other-secret-value" not in keys.text


def test_config_save_persists_the_value_and_keeps_comments(local_client, desk):
    etag = local_client.get("/api/settings/config").json()["etag"]
    response = local_client.post(
        "/api/settings/config",
        json={
            "etag": etag,
            "updates": [
                {"section": "general", "key": "candle_limit", "value": "500"}
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["updated"][0]["value"] == "500"
    text = desk.config.read_text(encoding="utf-8")
    assert "candle_limit = 500" in text
    assert "# Markets comment" in text
    assert "# Candle comment" in text


def test_config_save_returns_the_key_on_validation_error(local_client, desk):
    before = desk.config.read_bytes()
    etag = local_client.get("/api/settings/config").json()["etag"]
    response = local_client.post(
        "/api/settings/config",
        json={
            "etag": etag,
            "updates": [
                {"section": "ai_providers", "key": "provider", "value": "nope"}
            ],
        },
    )

    assert response.status_code == 400
    payload = response.json()
    assert payload["section"] == "ai_providers"
    assert payload["key"] == "provider"
    assert desk.config.read_bytes() == before


def test_config_save_rejects_a_stale_etag(local_client, desk):
    etag = local_client.get("/api/settings/config").json()["etag"]
    with desk.config.open("a", encoding="utf-8", newline="") as handle:
        handle.write("# manual edit\n")
    response = local_client.post(
        "/api/settings/config",
        json={
            "etag": etag,
            "updates": [
                {"section": "general", "key": "candle_limit", "value": "500"}
            ],
        },
    )

    assert response.status_code == 409
    assert "# manual edit" in desk.config.read_text(encoding="utf-8")


def test_keys_save_never_returns_the_value(local_client, desk):
    etag = local_client.get("/api/settings/keys").json()["etag"]
    response = local_client.post(
        "/api/settings/keys",
        json={"etag": etag, "key": "DEEPSEEK_API_KEY", "value": "brand-new-secret"},
    )

    assert response.status_code == 200
    assert "brand-new-secret" not in response.text
    assert "brand-new-secret" in desk.keys.read_text(encoding="utf-8")


def test_docs_are_public_and_rewrite_links(remote_client):
    response = remote_client.get("/api/settings/docs/docs")

    assert response.status_code == 200
    payload = response.json()
    html = payload["html"]
    assert payload["title"] == "Documentation home"
    assert "<table>" in html
    assert 'href="#docs/setup"' in html
    assert 'src="/docs-assets/x.png"' in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert 'href="javascript:' not in html


def test_unknown_doc_is_404(remote_client):
    response = remote_client.get("/api/settings/docs/nope")

    assert response.status_code == 404
    assert response.json()["error"] == "Document not found."


def local_client_with_reload(desk, requester):
    router = SettingsRouter(
        logger=MagicMock(),
        settings_editor=desk.editor,
        docs_library=desk.docs,
        started_at=1234.5,
        reload_requester=requester,
    )
    app = FastAPI()
    app.include_router(router.router)
    return TestClient(
        app,
        client=("127.0.0.1", 50000),
        headers={"host": "localhost:8000", "origin": "http://localhost:8000"},
    )


def test_reload_is_accepted_once_from_loopback(desk):
    calls = []

    def requester():
        calls.append("reload")

    with local_client_with_reload(desk, requester) as client:
        response = client.post("/api/settings/reload")

    assert response.status_code == 202
    assert response.json() == {"restarting": True}
    assert calls == ["reload"]


def test_reload_reports_the_refusal_reason(desk):
    with local_client_with_reload(
        desk, lambda: "A shutdown is already in progress."
    ) as client:
        response = client.post("/api/settings/reload")

    assert response.status_code == 409
    assert response.json()["error"] == "A shutdown is already in progress."


def test_reload_without_a_hook_is_unavailable(desk):
    with local_client_with_reload(desk, None) as client:
        response = client.post("/api/settings/reload")

    assert response.status_code == 503


def test_reload_is_forbidden_from_remote(remote_client):
    response = remote_client.post("/api/settings/reload")

    assert response.status_code == 403
    assert "trusted network" in response.json()["error"]


def test_status_reports_the_process_start_time(desk):
    with local_client_with_reload(desk, lambda: None) as client:
        response = client.get("/api/settings/status")

    assert response.json()["started_at"] == 1234.5


def repo_file(*parts):
    return Path(__file__).resolve().parents[2].joinpath(*parts)


def test_every_docs_page_is_allowlisted_or_listed_as_excluded():
    allowed = {path for path, _title in DocsLibrary.DOCS.values()}
    excluded = {
        "docs/MCP.md",
        "docs/PUBLIC-NUMBERS.md",
        "docs/PROVIDER_CACHE.md",
        "docs/changelog-archive-2025.md",
        "docs/changelog-archive-2026.md",
    }
    on_disk = {f"docs/{path.name}" for path in repo_file("docs").glob("*.md")}

    assert on_disk - allowed == excluded


def test_docs_library_escapes_raw_html_on_the_server():
    assert DocsLibrary()._md.options["html"] is False


def test_settings_desk_needs_no_cdn_script():
    page = repo_file("src", "dashboard", "static", "admin", "index.html")

    assert "cdn.jsdelivr.net" not in page.read_text(encoding="utf-8")


def test_both_pages_request_the_same_stylesheet_version():
    static = repo_file("src", "dashboard", "static")
    dashboard = (static / "index.html").read_text(encoding="utf-8")
    desk = (static / "admin" / "index.html").read_text(encoding="utf-8")

    versions = {
        re.search(r"style\.css\?v=([\w.]+)", text).group(1)
        for text in (dashboard, desk)
    }

    assert len(versions) == 1


def client_with_router(desk, **kwargs):
    router = SettingsRouter(
        logger=MagicMock(),
        settings_editor=desk.editor,
        docs_library=desk.docs,
        **kwargs,
    )
    app = FastAPI()
    app.include_router(router.router)
    client = TestClient(
        app,
        client=("127.0.0.1", 50000),
        headers={"host": "localhost:8000", "origin": "http://localhost:8000"},
    )
    return router, client


def test_markets_save_round_trips_two_rows_and_inserts_optional_keys(local_client, desk, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-test-secret")
    snapshot = local_client.get("/api/settings/config").json()
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "deepseek"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "binance", "provider": "openrouter"},
    ]

    response = local_client.post(
        "/api/settings/config",
        json={"etag": snapshot["etag"], "updates": [], "markets": rows},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["markets"] == rows
    assert payload["restart_required"] is True
    assert "env-test-secret" not in response.text
    text = desk.config.read_text(encoding="utf-8")
    assert "crypto_pairs = BTC/USDC, ETH/USDC" in text
    assert "timeframes = 4h, 1h" in text
    assert "pair_exchanges = binance, binance" in text
    assert "pair_providers = deepseek, openrouter" in text
    assert "# Markets comment" in text
    assert "# Candle comment" in text
    again = local_client.get("/api/settings/config").json()
    assert again["markets"] == rows
    assert again["etag"] == payload["etag"]


def test_config_get_reads_active_markets_provider_at_call_time(desk):
    router, client = client_with_router(desk)
    active = [
        {
            "pair": "BTC/USDC",
            "timeframe": "4h",
            "exchange": "binance",
            "provider": "deepseek",
            "status": "running",
        }
    ]
    with client:
        assert client.get("/api/settings/config").json()["active_markets"] == []
        router.active_markets_provider = lambda: active
        assert client.get("/api/settings/config").json()["active_markets"] == active
        router.active_markets_provider = None
        assert client.get("/api/settings/config").json()["active_markets"] == []


def test_market_row_validation_error_returns_422_row_and_field_without_writing(local_client, desk):
    before = desk.config.read_bytes()
    etag = local_client.get("/api/settings/config").json()["etag"]
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "default"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "nope", "provider": "default"},
    ]

    response = local_client.post(
        "/api/settings/config",
        json={"etag": etag, "updates": [], "markets": rows},
    )

    assert response.status_code == 422
    payload = response.json()
    assert payload["row"] == 2
    assert payload["field"] == "exchange"
    assert "error" in payload
    assert desk.config.read_bytes() == before


def test_empty_markets_and_both_empty_requests_are_422(local_client, desk):
    before = desk.config.read_bytes()
    etag = local_client.get("/api/settings/config").json()["etag"]

    empty_markets = local_client.post(
        "/api/settings/config", json={"etag": etag, "updates": [], "markets": []}
    )
    both_empty = local_client.post(
        "/api/settings/config", json={"etag": etag, "updates": []}
    )

    assert empty_markets.status_code == 422
    assert both_empty.status_code == 422
    assert desk.config.read_bytes() == before


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("crypto_pairs", "ETH/USDC"),
        ("timeframes", "1h"),
        ("pair_exchanges", "binance"),
        ("pair_providers", "default"),
    ],
)
def test_regular_update_of_a_market_key_is_422(local_client, desk, key, value):
    before = desk.config.read_bytes()
    etag = local_client.get("/api/settings/config").json()["etag"]

    response = local_client.post(
        "/api/settings/config",
        json={
            "etag": etag,
            "updates": [{"section": "general", "key": key, "value": value}],
        },
    )

    assert response.status_code == 422
    assert response.json()["key"] == key
    assert desk.config.read_bytes() == before


def test_two_admins_with_the_same_etag_second_save_is_409_and_file_stays(local_client, desk, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-test-secret")
    etag_a = local_client.get("/api/settings/config").json()["etag"]
    rows_a = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "deepseek"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "binance", "provider": "openrouter"},
    ]
    rows_b = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "deepseek"}
    ]

    response_a = local_client.post(
        "/api/settings/config",
        json={"etag": etag_a, "updates": [], "markets": rows_a},
    )
    assert response_a.status_code == 200
    saved_by_a = desk.config.read_bytes()
    response_b = local_client.post(
        "/api/settings/config",
        json={"etag": etag_a, "updates": [], "markets": rows_b},
    )

    assert response_b.status_code == 409
    assert desk.config.read_bytes() == saved_by_a
    assert local_client.get("/api/settings/config").json()["markets"] == rows_a


def test_market_guard_refusal_returns_409_without_writing(desk):
    before = desk.config.read_bytes()
    seen = []

    def guard(candidate):
        seen.append(candidate.MARKETS)
        return "BTC/USDC 4h @ auto has an open position."

    router, client = client_with_router(desk)
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "auto", "provider": "default"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "auto", "provider": "default"},
    ]
    with client:
        router.market_guard = guard
        etag = client.get("/api/settings/config").json()["etag"]
        response = client.post(
            "/api/settings/config",
            json={"etag": etag, "updates": [], "markets": rows},
        )

    assert response.status_code == 409
    assert response.json()["error"] == "BTC/USDC 4h @ auto has an open position."
    assert desk.config.read_bytes() == before
    assert len(seen) == 1
    assert [spec.pair for spec in seen[0]] == ["BTC/USDC", "ETH/USDC"]


def test_market_guard_acceptance_allows_the_save(desk):
    seen = []
    router, client = client_with_router(desk)
    with client:
        router.market_guard = lambda candidate: seen.append(len(candidate.MARKETS)) or None
        etag = client.get("/api/settings/config").json()["etag"]
        response = client.post(
            "/api/settings/config",
            json={
                "etag": etag,
                "updates": [],
                "markets": [
                    {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "auto", "provider": "default"}
                ],
            },
        )

    assert response.status_code == 200
    assert seen == [1]
    assert "crypto_pairs = ETH/USDC" in desk.config.read_text(encoding="utf-8")


def test_reload_market_guard_refusal_returns_409_and_skips_the_reload(desk):
    events = []

    def guard(candidate):
        events.append(("guard", candidate.MARKETS))
        return "Position is open on BTC/USDC."

    router, client = client_with_router(
        desk, reload_requester=lambda: events.append(("reload",)) or None
    )
    router.market_guard = guard
    with client:
        response = client.post("/api/settings/reload")

    assert response.status_code == 409
    assert response.json()["error"] == "Position is open on BTC/USDC."
    assert len(events) == 1
    assert events[0][0] == "guard"
    specs = events[0][1]
    assert [(spec.pair, spec.timeframe, spec.exchange, spec.provider) for spec in specs] == [
        ("BTC/USDC", "4h", "auto", "default")
    ]


def test_reload_calls_market_guard_and_accepts_when_it_returns_none(desk):
    events = []
    _router, client = client_with_router(
        desk,
        reload_requester=lambda: events.append("reload") or None,
        market_guard=lambda candidate: events.append(len(candidate.MARKETS)) or None,
    )
    with client:
        response = client.post("/api/settings/reload")

    assert response.status_code == 202
    assert events == [1, "reload"]


def test_executor_enabled_with_two_markets_is_422_over_http(local_client, desk):
    write(desk.config, CONFIG_TEXT + "\n[executor_api]\nenabled = true\n")
    before = desk.config.read_bytes()
    etag = local_client.get("/api/settings/config").json()["etag"]
    rows = [
        {"pair": "BTC/USDC", "timeframe": "4h", "exchange": "auto", "provider": "default"},
        {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "auto", "provider": "default"},
    ]

    response = local_client.post(
        "/api/settings/config",
        json={"etag": etag, "updates": [], "markets": rows},
    )

    assert response.status_code == 422
    assert "paper mode only" in response.json()["error"]
    assert desk.config.read_bytes() == before



def test_a_plain_setting_update_is_checked_by_the_market_guard_before_writing(desk):
    before = desk.config.read_bytes()
    seen = []

    def guard(candidate):
        seen.append(candidate.CANDLE_LIMIT)
        return "ETH/USDC 1h @ binance holds an open position."

    router, client = client_with_router(desk)
    with client:
        router.market_guard = guard
        etag = client.get("/api/settings/config").json()["etag"]
        response = client.post(
            "/api/settings/config",
            json={"etag": etag, "updates": [{"section": "general", "key": "candle_limit", "value": "500"}]},
        )

    assert response.status_code == 409
    assert response.json()["error"] == "ETH/USDC 1h @ binance holds an open position."
    assert seen == [500]
    assert desk.config.read_bytes() == before


def test_the_desk_ties_each_save_to_the_etag_its_form_was_read_with():
    source = (Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static" / "admin" / "admin.js").read_text(
        encoding="utf-8"
    )
    render = source[source.index("function renderMarkets(config)"):source.index("async function loadMarkets")]

    assert "state.config.etag" not in render
    save_settings = source[source.index("async function saveSettings"):source.index("function renderMarkets(config)")]
    assert "state.markets.etag" not in save_settings
    assert "state.markets && !state.markets.dirty" in save_settings
    assert "state.config && state.config.etag === base" in source

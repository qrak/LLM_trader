import asyncio
import configparser
import json
from pathlib import Path

import httpx
import pytest

from src.config.loader import Config
from src.utils.jev_client import JevClient, JevError, JevResponse

ANSWERS = {
    "answers": {
        "relevant": {"type": "noul", "noul": 0.8},
        "event_type": {
            "type": "choice",
            "choice": "Regulation",
            "probabilities": {"regulation": 0.7, "other": "bad"},
            "confidence": 0.7,
        },
        "materiality": {"type": "score", "score": 2.0, "confidence": 0.9},
    },
    "model": "typesafe/jev-1.14.0",
    "usage": {"input_tokens": 1000, "output_tokens": 0, "cost": 0.0005},
}


def make_client(handler, **overrides):
    overrides.setdefault("input_cost_per_million", 0.04)
    return JevClient(
        url="https://example.test/jev",
        model="typesafe/jev-1.14.0",
        api_key="secret",
        timeout_seconds=5,
        transport=httpx.MockTransport(handler),
        **overrides,
    )


async def test_ask_posts_the_request_and_reads_answers_and_cost():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers["authorization"]
        return httpx.Response(200, json=ANSWERS)

    response = await make_client(handler).ask(
        {"symbol": "BTC/USDC"}, {"relevant": {"type": "noul"}}
    )

    assert captured["auth"] == "Bearer secret"
    assert captured["body"] == {
        "model": "typesafe/jev-1.14.0",
        "state": {"symbol": "BTC/USDC"},
        "questions": {"relevant": {"type": "noul"}},
    }
    assert response.model == "typesafe/jev-1.14.0"
    assert response.input_tokens == 1000
    assert response.cost_usd == pytest.approx(0.0005)
    assert response.noul("relevant") == 0.8
    assert response.choice("event_type") == "regulation"
    assert response.choice_confidence("event_type") == 0.7
    assert response.choice_probabilities("event_type") == {"regulation": 0.7}
    assert response.score("materiality") == 2.0
    assert response.score_confidence("materiality") == 0.9
    assert response.choice("missing") is None
    assert response.noul("missing") is None


async def test_cost_falls_back_to_input_tokens_when_usage_has_no_cost():
    body = {
        "answers": {},
        "usage": {"input_tokens": 1_000_000, "output_tokens": 0},
    }
    response = await make_client(
        lambda request: httpx.Response(200, json=body),
        input_cost_per_million=0.042,
    ).ask({}, {})
    assert response.cost_usd == pytest.approx(0.042)


async def test_missing_usage_leaves_cost_unknown():
    response = await make_client(
        lambda request: httpx.Response(200, json={"answers": {}, "model": "m"})
    ).ask({}, {})
    assert response.cost_usd is None
    assert response.input_tokens == 0
    assert response.output_tokens == 0
    assert response.model == "m"


async def test_error_status_and_malformed_answers_raise_jev_error():
    client = make_client(lambda request: httpx.Response(400, text="bad request"))
    with pytest.raises(JevError, match="400") as error:
        await client.ask({}, {})
    assert error.value.status_code == 400

    client = make_client(lambda request: httpx.Response(200, json={"answers": []}))
    with pytest.raises(JevError, match="answers") as error:
        await client.ask({}, {})
    assert error.value.status_code is None

    client = make_client(lambda request: httpx.Response(200, text="not json"))
    with pytest.raises(JevError, match="invalid JSON"):
        await client.ask({}, {})

    client = make_client(lambda request: httpx.Response(200, json={"answers": {}}))
    with pytest.raises(JevError, match="relevant"):
        await client.ask({}, {"relevant": {"type": "noul"}})

    client = make_client(lambda request: httpx.Response(200, json={
        "answers": {"relevant": {"type": "noul"}},
    }))
    with pytest.raises(JevError, match="noul"):
        await client.ask({}, {"relevant": {"type": "noul"}})

    client = make_client(lambda request: httpx.Response(200, json={
        "answers": {"event_type": {"type": "choice", "choice": "unknown"}},
    }))
    with pytest.raises(JevError, match="allowed"):
        await client.ask(
            {},
            {"event_type": {"type": "choice", "criteria": {"regulation": "x"}}},
        )


def test_response_ignores_non_finite_values():
    response = JevResponse(
        answers={
            "x": {"noul": float("nan"), "choice": " ", "score": True, "confidence": "0.5"},
        },
        model="m",
    )
    assert response.noul("x") is None
    assert response.choice("x") is None
    assert response.score("x") is None
    assert response.score_confidence("x") == 0.5
    assert JevResponse._finite(10**400) is None


def make_config(jev=None, env=None):
    config = object.__new__(Config)
    config._config_data = {} if jev is None else {"jev": jev}
    config._env_vars = dict(env or {})
    return config


def test_jev_defaults_to_disabled_commandcode():
    config = make_config()
    assert config.JEV_ENABLED is False
    assert config.JEV_PROVIDER == "commandcode"
    assert config.JEV_URL == "https://api.commandcode.ai/provider/v1/systemone"
    assert config.JEV_MODEL == "typesafe/jev-1.14.0"
    assert config.JEV_TIMEOUT_SECONDS == 20.0
    assert config.JEV_INPUT_COST_PER_MILLION == 0.04
    assert config.JEV_API_KEY_ENV == "COMMANDCODE_API_KEY"


def test_jev_provider_selects_endpoint_model_cost_and_key():
    config = make_config(
        {"enabled": True, "provider": "opencode"},
        {"OPENCODE_API_KEY": "oc-key"},
    )
    assert config.JEV_ENABLED is True
    assert config.JEV_URL == "https://opencode.ai/inference/go/systemone/v1/systemone"
    assert config.JEV_MODEL == "jev-1.14"
    assert config.JEV_INPUT_COST_PER_MILLION == 0.042
    assert config.JEV_API_KEY == "oc-key"

    overridden = make_config(
        {
            "enabled": True,
            "provider": "openrouter",
            "url": "https://custom.test/decisions",
            "model": "custom/jev",
            "timeout_seconds": 5,
            "input_cost_per_million": 0.1,
        },
        {"OPENROUTER_API_KEY": "or-key"},
    )
    assert overridden.JEV_URL == "https://custom.test/decisions"
    assert overridden.JEV_MODEL == "custom/jev"
    assert overridden.JEV_TIMEOUT_SECONDS == 5.0
    assert overridden.JEV_INPUT_COST_PER_MILLION == 0.1
    assert overridden.JEV_API_KEY_ENV == "OPENROUTER_API_KEY"
    assert overridden.JEV_API_KEY == "or-key"


def test_jev_rejects_an_unknown_provider():
    with pytest.raises(ValueError, match="provider"):
        _ = make_config({"provider": "unknown"}).JEV_PROVIDER


@pytest.mark.asyncio
async def test_jev_deadline_covers_entire_request():
    async def slow(request):
        await asyncio.sleep(0.1)
        return httpx.Response(200, json=ANSWERS)

    client = make_client(slow)
    client.timeout_seconds = 0.01
    with pytest.raises(JevError, match="timeout"):
        await client.ask({}, {"relevant": {"type": "noul"}})


def test_jev_rejects_foreign_host_with_custom_path():
    with pytest.raises(ValueError, match="commandcode"):
        _ = make_config({"provider": "opencode", "url": "https://API.CommandCode.ai.:443/custom"}).JEV_URL


def test_jev_rejects_unknown_boolean_invalid_overrides_and_foreign_defaults():
    with pytest.raises(ValueError, match="enabled"):
        _ = make_config({"enabled": "disabled"}).JEV_ENABLED
    with pytest.raises(ValueError, match="timeout_seconds"):
        _ = make_config({"timeout_seconds": True}).JEV_TIMEOUT_SECONDS
    with pytest.raises(ValueError, match="timeout_seconds"):
        _ = make_config({"timeout_seconds": -1})._validate_jev()
    with pytest.raises(ValueError, match="input_cost_per_million"):
        _ = make_config({"input_cost_per_million": False}).JEV_INPUT_COST_PER_MILLION
    with pytest.raises(ValueError, match="input_cost_per_million"):
        _ = make_config({"input_cost_per_million": -0.1})._validate_jev()
    with pytest.raises(ValueError, match="https"):
        _ = make_config({"url": "http://example.test"})._validate_jev()
    with pytest.raises(ValueError, match="commandcode"):
        _ = make_config({
            "provider": "opencode",
            "url": "https://api.commandcode.ai/provider/v1/systemone",
        }).JEV_URL
    with pytest.raises(ValueError, match="commandcode"):
        _ = make_config({
            "provider": "opencode",
            "model": "typesafe/jev-1.14.0",
        }).JEV_MODEL


def test_shipped_jev_template_leaves_endpoint_and_cost_to_the_provider():
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(
        Path(__file__).resolve().parents[2] / "config" / "trading.ini.example",
        encoding="utf-8",
    )
    assert "url" not in parser["jev"]
    assert "model" not in parser["jev"]
    assert "input_cost_per_million" not in parser["jev"]

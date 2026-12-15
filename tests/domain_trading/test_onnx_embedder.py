import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.composition import provisioners as provisioners_module
from src.composition.startup_support import get_best_device
from src.config.loader import config
from src.trading.onnx_embedder import OnnxEmbedder


def test_missing_model_files_name_the_preparation_script(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="prepare_embedding_onnx"):
        OnnxEmbedder(tmp_path)


def test_unknown_embedding_backend_is_refused(monkeypatch):
    monkeypatch.setattr(config, "get_config", lambda section, key, default=None: "tensorflow")
    with pytest.raises(ValueError, match="backend"):
        config.EMBEDDING_BACKEND


def test_embedding_backend_accepts_onnx(monkeypatch):
    monkeypatch.setattr(config, "get_config", lambda section, key, default=None: " ONNX ")
    assert config.EMBEDDING_BACKEND == "onnx"


def test_best_device_falls_back_to_cpu_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert get_best_device() == "cpu"


def test_provisioner_loads_the_onnx_backend_when_configured(monkeypatch, tmp_path: Path):
    sentinel = object()
    fake_module = types.ModuleType("src.trading.onnx_embedder")
    fake_module.OnnxEmbedder = lambda model_dir, idle_release_seconds: sentinel
    monkeypatch.setitem(sys.modules, "src.trading.onnx_embedder", fake_module)

    provider = SimpleNamespace(
        config=SimpleNamespace(
            EMBEDDING_BACKEND="onnx",
            EMBEDDING_ONNX_DIR=str(tmp_path),
            EMBEDDING_ONNX_IDLE_RELEASE_SECONDS=None,
        ),
        logger=None,
    )
    result = provisioners_module.ProvisioningMixin._load_embedding_model(provider, "cpu")

    assert result is sentinel

class _FakeSession:
    def __init__(self, loads: list[int]):
        loads.append(1)

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def run(self, _outputs, feeds):
        width = feeds["input_ids"].shape[1]
        return [np.arange(width * 4, dtype=np.float64).reshape(1, width, 4) + 1.0]


def _fake_embedder(monkeypatch, idle_release_seconds):
    loads: list[int] = []
    tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1, 2], attention_mask=[1, 1]))
    monkeypatch.setattr(OnnxEmbedder, "_load_tokenizer", lambda self: tokenizer)
    monkeypatch.setattr(OnnxEmbedder, "_load_session", lambda self: _FakeSession(loads))
    return OnnxEmbedder("unused", idle_release_seconds), loads


def test_idle_session_is_released_and_reloaded_with_the_same_vector(monkeypatch):
    trims: list[int] = []
    monkeypatch.setattr(OnnxEmbedder, "_return_freed_memory", staticmethod(lambda: trims.append(1)))
    kept, _ = _fake_embedder(monkeypatch, None)
    released, loads = _fake_embedder(monkeypatch, 0.05)
    expected = kept.encode("eth")
    deadline = time.monotonic() + 2
    while released._session is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert released._session is None
    assert trims == [1]
    vector = released.encode("eth")
    assert len(loads) == 2
    assert vector.dtype == np.float32
    np.testing.assert_array_equal(vector, expected)


def test_session_stays_loaded_without_idle_release(monkeypatch):
    embedder, loads = _fake_embedder(monkeypatch, None)
    embedder.encode("a")
    embedder.encode("b")
    assert embedder._session is not None
    assert embedder._release_timer is None
    assert len(loads) == 1


def test_returning_freed_memory_never_raises():
    OnnxEmbedder._return_freed_memory()


@pytest.mark.parametrize(("raw", "expected"), [("", None), ("120", 120.0), (" 0.5 ", 0.5)])
def test_idle_release_seconds_is_parsed(monkeypatch, raw, expected):
    monkeypatch.setattr(config, "get_config", lambda section, key, default=None: raw)
    assert config.EMBEDDING_ONNX_IDLE_RELEASE_SECONDS == expected


@pytest.mark.parametrize("raw", ["0", "-5"])
def test_non_positive_idle_release_seconds_is_refused(monkeypatch, raw):
    monkeypatch.setattr(config, "get_config", lambda section, key, default=None: raw)
    with pytest.raises(ValueError, match="onnx_idle_release_seconds"):
        _ = config.EMBEDDING_ONNX_IDLE_RELEASE_SECONDS

import sys
import types
from pathlib import Path
from types import SimpleNamespace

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
    fake_module.OnnxEmbedder = lambda model_dir: sentinel
    monkeypatch.setitem(sys.modules, "src.trading.onnx_embedder", fake_module)

    provider = SimpleNamespace(
        config=SimpleNamespace(EMBEDDING_BACKEND="onnx", EMBEDDING_ONNX_DIR=str(tmp_path)),
        logger=None,
    )
    result = provisioners_module.ProvisioningMixin._load_embedding_model(provider, "cpu")

    assert result is sentinel

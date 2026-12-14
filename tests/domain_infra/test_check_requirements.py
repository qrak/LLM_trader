from __future__ import annotations

from pathlib import Path

from scripts.check_requirements import (
    embedding_backend,
    extra_requirement_files,
    requirement_files,
)


def write_config(root: Path, name: str, body: str) -> Path:

    directory = root / "config"
    directory.mkdir(exist_ok=True)
    path = directory / name
    path.write_text(body, encoding="utf-8")
    return path


def write_core_requirements(root: Path) -> None:

    (root / "requirements.txt").write_text("packaging\n", encoding="utf-8")
    (root / "requirements-torch.txt").write_text("torch\n", encoding="utf-8")


def test_torch_backend_adds_the_torch_requirements_file(tmp_path):
    write_config(tmp_path, "models.ini", "[embedding]\nbackend = torch\n")
    write_core_requirements(tmp_path)

    assert embedding_backend(tmp_path) == "torch"
    assert extra_requirement_files(tmp_path) == [tmp_path / "requirements-torch.txt"]
    assert [path.name for path in requirement_files(tmp_path)] == [
        "requirements.txt",
        "requirements-torch.txt",
    ]


def test_onnx_backend_leaves_torch_and_sentence_transformers_out(tmp_path):
    write_config(tmp_path, "models.ini", "[embedding]\nbackend = onnx\n")
    write_core_requirements(tmp_path)

    assert embedding_backend(tmp_path) == "onnx"
    assert extra_requirement_files(tmp_path) == []
    assert [path.name for path in requirement_files(tmp_path)] == ["requirements.txt"]


def test_missing_live_config_falls_back_to_the_tracked_template(tmp_path):
    write_config(tmp_path, "models.ini.example", "[embedding]\nbackend = torch\n")
    write_core_requirements(tmp_path)

    assert embedding_backend(tmp_path) == "torch"
    assert extra_requirement_files(tmp_path) == [tmp_path / "requirements-torch.txt"]


def test_missing_section_keeps_torch_as_the_default(tmp_path):
    write_config(tmp_path, "models.ini", "[model_config]\nmodel_verbosity = medium\n")
    write_core_requirements(tmp_path)

    assert embedding_backend(tmp_path) == "torch"


def test_backend_value_is_stripped_and_lowercased(tmp_path):
    write_config(tmp_path, "models.ini", "[embedding]\nbackend =  ONNX \n")
    write_core_requirements(tmp_path)

    assert embedding_backend(tmp_path) == "onnx"
    assert extra_requirement_files(tmp_path) == []

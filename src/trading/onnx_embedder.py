from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Tokenizer


class OnnxEmbedder:
    MODEL_FILE = "model.onnx"
    TOKENIZER_FILE = "tokenizer.json"
    MAX_TOKENS = 512
    MAX_THREADS = 4
    PROVIDERS = ("CPUExecutionProvider",)

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self._tokenizer = self._load_tokenizer()
        self._session = self._load_session()
        self._input_names = tuple(item.name for item in self._session.get_inputs())

    def _load_tokenizer(self) -> Tokenizer:
        path = self.model_dir / self.TOKENIZER_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"ONNX embedding tokenizer not found: {path}. Run scripts/prepare_embedding_onnx.py."
            )
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.enable_truncation(max_length=self.MAX_TOKENS)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        return tokenizer

    def _load_session(self) -> onnxruntime.InferenceSession:
        path = self.model_dir / self.MODEL_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"ONNX embedding model not found: {path}. Run scripts/prepare_embedding_onnx.py."
            )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, min(self.MAX_THREADS, os.cpu_count() or 1))
        options.log_severity_level = 3
        return onnxruntime.InferenceSession(
            str(path), sess_options=options, providers=list(self.PROVIDERS)
        )

    def encode(self, text: str) -> np.ndarray:
        encoding = self._tokenizer.encode(text)
        input_ids = np.array([encoding.ids], dtype=np.int64)
        feeds = {
            "input_ids": input_ids,
            "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids)
        hidden = np.asarray(self._session.run(None, feeds)[0], dtype=np.float32)
        embedding = hidden[0, 0, :]
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError(f"ONNX embedding produced no usable vector for {text[:60]!r}")
        return embedding / norm

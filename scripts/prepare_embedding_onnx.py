from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ID = "Xenova/bge-base-en-v1.5"
MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
REMOTE_MODEL = f"onnx/{MODEL_FILE}"
TORCH_MODEL = "BAAI/bge-base-en-v1.5"
MIN_COSINE = 0.9999
CORPUS = (
    "BTC/USDC 4h HOLD, ADX 19.46, trend NEUTRAL",
    "Lesson: stop_loss closed at breakeven after 80% progress to take profit",
    "Trade #96 premature_entry: entry taken before the retest confirmed",
    "short ETH/USDT into overbought RSI 78 with bearish divergence on 4h",
    "risk_reward 2.1 entry 47467 stop 46120 target 49800 position 3%",
)


class EmbeddingOnnxPreparer:
    def __init__(self, target: Path) -> None:
        self.target = target

    def download(self) -> None:
        from huggingface_hub import hf_hub_download

        staging = self.target.parent / f".{self.target.name}-download"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            for remote, name in ((REMOTE_MODEL, MODEL_FILE), (TOKENIZER_FILE, TOKENIZER_FILE)):
                source = Path(hf_hub_download(REPO_ID, remote, local_dir=str(staging)))
                self._copy(source, self.target / name)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        final = self.target / MODEL_FILE
        print(f"downloaded {final} ({final.stat().st_size / 1048576:.0f} MB)")

    @staticmethod
    def _copy(source: Path, destination: Path) -> None:

        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, destination.open("wb") as writer:
            shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)

    def verify(self) -> float:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from sentence_transformers import SentenceTransformer

        from src.trading.onnx_embedder import OnnxEmbedder

        reference = SentenceTransformer(TORCH_MODEL, device="cpu").encode(
            list(CORPUS), normalize_embeddings=True, convert_to_numpy=True
        )
        embedder = OnnxEmbedder(self.target)
        vectors = np.array([embedder.encode(text) for text in CORPUS])
        cosine = float((vectors * reference).sum(axis=1).min())
        print(f"min cosine against torch: {cosine:.8f} (threshold {MIN_COSINE})")
        return cosine


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare and verify the ONNX bge-base-en-v1.5 embedding files."
    )
    parser.add_argument(
        "--dir",
        default="data/models/bge-base-en-v1.5-onnx",
        help="target directory for model.onnx and tokenizer.json",
    )
    parser.add_argument("--verify-only", action="store_true", help="skip the download")
    args = parser.parse_args()
    preparer = EmbeddingOnnxPreparer(Path(args.dir))
    if not args.verify_only:
        preparer.download()
    cosine = preparer.verify()
    if cosine < MIN_COSINE:
        print("FAILED: the ONNX vectors differ from torch; do not switch the backend")
        return 1
    print("OK: the ONNX backend reproduces the torch vectors")
    return 0


if __name__ == "__main__":
    sys.exit(main())

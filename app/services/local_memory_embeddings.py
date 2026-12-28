"""Local Chinese sentence embeddings for personal memory. Downloads are explicit."""

from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.config import Settings


_SOURCE = "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/75c43b069aac4d136ba6bc1122f995fedcfd2781"
_FILES = {
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
}


def _verified(path: Path, expected: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected


def install(directory: Path) -> None:
    import httpx

    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        for source, digest in _FILES.items():
            destination = directory / Path(source).name
            if _verified(destination, digest):
                continue
            staged = Path(tmp) / destination.name
            with httpx.stream("GET", f"{_SOURCE}/{source}", follow_redirects=True, timeout=90) as response:
                response.raise_for_status()
                with staged.open("wb") as output:
                    for chunk in response.iter_bytes():
                        output.write(chunk)
            if not _verified(staged, digest):
                raise ValueError(f"Checksum mismatch for {destination.name}")
            staged.replace(destination)


@lru_cache(maxsize=1)
def _model(directory: Path):
    for source, digest in _FILES.items():
        if not _verified(directory / Path(source).name, digest):
            raise RuntimeError("Run python -m app.services.local_memory_embeddings --install")
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(directory / "model_quantized.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def embed_texts(settings: Settings, texts: list[str]) -> list[list[float]]:
    import numpy as np

    tokenizer, session = _model(settings.project_root / settings.memory_onnx_dir)
    vectors = []
    for start in range(0, len(texts), 8):
        batch = tokenizer.encode_batch(texts[start:start + 8])
        inputs = {
            "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in batch], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in batch], dtype=np.int64),
        }
        # BGE uses the CLS token of the final hidden state.
        pooled = session.run(["last_hidden_state"], inputs)[0][:, 0]
        vectors.extend((pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).tolist())
    return vectors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", required=True)
    parser.parse_args()
    settings = Settings()
    install(settings.project_root / settings.memory_onnx_dir)
    vector = embed_texts(settings, ["对话记忆"])[0]
    print(f"Local BGE model ready ({len(vector)} dimensions)")

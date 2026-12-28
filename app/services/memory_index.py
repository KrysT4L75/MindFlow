from __future__ import annotations

import hashlib
import logging
import math
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.services.ai import get_sync_http_client
from app.services.privacy import PrivacySanitizer


logger = logging.getLogger(__name__)
_INDEX_LOCK = threading.Lock()


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@lru_cache(maxsize=8)
def _open_index(path: str, name: str) -> tuple[Any, Any]:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    Path(path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(
        name=name, embedding_function=None, metadata={"hnsw:space": "cosine"},
    )
    return client, collection


class MemoryIndex:
    """Rank DB-authorized segments. Chroma stores vectors and identifiers only."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.memory_embedding_provider.strip().lower()
        if self.provider == "onnx":
            self.base_url = ""
            self.model = "bge-small-zh-v1.5-onnx-q8"
        elif self.provider == "openai":
            self.base_url = settings.openai_base_url.rstrip("/")
            self.model = settings.memory_embedding_model.strip() or settings.openai_embedding_model
        else:
            self.base_url = settings.ollama_base_url.rstrip("/")
            self.model = settings.memory_embedding_model.strip() or "bge-m3"

    def _collection(self):
        directory = (self.settings.project_root / self.settings.memory_chroma_persist_dir).resolve()
        # Different providers and models may use incompatible embedding spaces.
        space = _digest(f"{self.provider}|{self.base_url}|{self.model}")[:20]
        with _INDEX_LOCK:
            return _open_index(str(directory), f"memory_segments_{space}")[1]

    def search(
        self, *, user_id: int, session_id: int, candidates: dict[int, str], query: str, k: int,
    ) -> list[int]:
        """Return distinct segment IDs in similarity order, leaving any shortfall to recency."""
        if not self.settings.knowledge_vector_enabled or k <= 0 or not query.strip() or not candidates:
            return []
        if self.provider not in {"onnx", "ollama", "openai"}:
            return []
        if self.provider == "openai" and not self.settings.openai_api_key:
            return []
        privacy = PrivacySanitizer()
        texts = {i: privacy.sanitize(text) for i, text in candidates.items() if text.strip()}
        if not texts:
            return []
        try:
            return self._rank(user_id, session_id, texts, privacy.sanitize(query), min(k, len(texts)))
        except Exception as exc:
            # Provider exceptions can include private text, credentials or endpoints.
            logger.warning("Memory vector search unavailable (%s)", type(exc).__name__)
            return []

    def _rank(self, user_id: int, session_id: int, texts: dict[int, str], query: str, k: int) -> list[int]:
        collection = self._collection()
        metadata = {
            f"{user_id}:{session_id}:{i}": {
                "user_id": user_id, "session_id": session_id, "segment_id": i, "digest": _digest(text),
            }
            for i, text in texts.items()
        }
        current = collection.get(ids=list(metadata), include=["metadatas"])
        indexed = dict(zip(current["ids"], current["metadatas"]))
        changed = [key for key, row in metadata.items() if indexed.get(key) != row]
        if self.provider == "onnx":
            query = "为这个句子生成表示以用于检索相关文章：" + query
        vectors = self._embed([query, *(texts[metadata[key]["segment_id"]] for key in changed)])
        if changed:
            collection.upsert(ids=changed, embeddings=vectors[1:], metadatas=[metadata[key] for key in changed])

        # Filter before top-k so irrelevant users, removed rows and already selected
        # recent segments cannot occupy a result slot. Recheck versions on return.
        result = collection.query(
            query_embeddings=[vectors[0]],
            n_results=k,
            where={"$and": [
                {"user_id": user_id}, {"session_id": session_id}, {"segment_id": {"$in": list(texts)}},
            ]},
            include=["metadatas"],
        )
        hits = []
        for key, row in zip(result["ids"][0], result["metadatas"][0]):
            if key in metadata and metadata[key] == row and row["segment_id"] not in hits:
                hits.append(row["segment_id"])
        return hits[:k]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        timeout = min(5.0, self.settings.embedding_timeout_seconds)
        vectors = []
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            payload = {"model": self.model, "input": batch}
            if self.provider == "onnx":
                from app.services.local_memory_embeddings import embed_texts

                values = embed_texts(self.settings, batch)
            elif self.provider == "openai":
                response = get_sync_http_client().post(
                    f"{self.base_url}/embeddings", json=payload, timeout=timeout,
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                )
                response.raise_for_status()
                rows = sorted(response.json()["data"], key=lambda row: row["index"])
                if [row["index"] for row in rows] != list(range(len(batch))):
                    raise ValueError("Invalid embedding indices")
                values = [row["embedding"] for row in rows]
            else:
                response = get_sync_http_client().post(f"{self.base_url}/api/embed", json=payload, timeout=timeout)
                response.raise_for_status()
                values = response.json()["embeddings"]
            if len(values) != len(batch):
                raise ValueError("Invalid embedding count")
            for vector in values:
                if not any(vector) or not all(math.isfinite(v) for v in vector):
                    raise ValueError("Invalid embedding values")
                if vectors and len(vector) != len(vectors[0]):
                    raise ValueError("Embedding dimension changed")
                vectors.append(vector)
        return vectors

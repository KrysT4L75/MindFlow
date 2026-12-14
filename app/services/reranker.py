from __future__ import annotations

import logging
import math
from collections import Counter
import threading
from typing import Any, Callable, Sequence, TypeVar

from app.core.config import Settings
from app.services.ai import get_sync_http_client


logger = logging.getLogger(__name__)

T = TypeVar("T")

_LOCAL_RERANKER_LOCK = threading.Lock()
_LOCAL_RERANKER_CACHE: dict[str, Any] = {}


class PluggableReranker:
    """Three-tier pluggable reranker: external /v1/rerank API, local ONNX, or heuristic fallback.

    Includes a confidence-margin skip gate so decisive hybrid retrieval hits skip
    external network calls completely while ambiguous complex queries get cross-encoder reranking.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        # Per service instance, so a Harness run can distinguish successful API use from fallback.
        self.usage: Counter[str] = Counter()
        self.provider = str(getattr(settings, "reranker_provider", "heuristic") or "heuristic").strip().lower()
        self.base_url = str(getattr(settings, "reranker_base_url", "https://api.siliconflow.cn/v1/rerank") or "").strip()
        self.api_key = str(getattr(settings, "reranker_api_key", "") or "").strip()
        self.model = str(getattr(settings, "reranker_model", "BAAI/bge-reranker-v2-m3") or "").strip()
        self.top_n = max(2, int(getattr(settings, "reranker_top_n", 8)))
        self.timeout_seconds = max(0.2, float(getattr(settings, "reranker_timeout_seconds", 1.5)))
        self.skip_margin = max(0.0, float(getattr(settings, "reranker_skip_margin", 0.25)))

    @property
    def external_configured(self) -> bool:
        if self.provider == "api":
            return bool(self.base_url and self.api_key and self.model)
        if self.provider == "local_onnx":
            return bool(self.model)
        return False

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "active": self.provider if self.external_configured else "heuristic",
            "model": self.model if self.external_configured else "local_heuristic",
            "topN": self.top_n,
            "skipMargin": self.skip_margin,
            "timeoutSeconds": self.timeout_seconds,
        }

    def should_skip_external(self, candidates: Sequence[Any]) -> bool:
        if len(candidates) < 2 or self.skip_margin <= 0.0:
            return False
        top_score = float(getattr(candidates[0], "score", 0.0))
        second_score = float(getattr(candidates[1], "score", 0.0))
        return top_score >= 0.8 and (top_score - second_score) >= self.skip_margin

    def rerank(
        self,
        query: str,
        candidates: list[T],
        top_k: int,
        *,
        text_of: Callable[[T], str],
        score_of: Callable[[T], float],
        with_score: Callable[[T, float], T],
        heuristic_fn: Callable[[str, list[T], int], list[T]],
    ) -> list[T]:
        if not candidates:
            return []
        if not self.external_configured:
            self.usage["heuristic"] += 1
            return heuristic_fn(query, candidates, top_k)
        if len(candidates) == 1 or self.should_skip_external(candidates):
            self.usage["single" if len(candidates) == 1 else "marginSkipped"] += 1
            return heuristic_fn(query, candidates, top_k)

        pool = candidates[: max(top_k, self.top_n)]
        documents = [text_of(item) for item in pool]

        try:
            self.usage["attempted"] += 1
            if self.provider == "api":
                scores = self._score_via_api(query, documents)
            elif self.provider == "local_onnx":
                scores = self._score_via_local_onnx(query, documents)
            else:
                return heuristic_fn(query, candidates, top_k)
            if set(scores) != set(range(len(pool))) or not all(math.isfinite(v) for v in scores.values()):
                raise ValueError("Incomplete or invalid reranker response")
        except Exception as exc:
            self.usage["fallback"] += 1
            logger.warning("Reranker %s failed (%s), using heuristic", self.provider, type(exc).__name__)
            return heuristic_fn(query, candidates, top_k)

        self.usage["succeeded"] += 1
        scored = [
            with_score(item, scores[idx] * 0.85 + float(score_of(item)) * 0.15)
            for idx, item in enumerate(pool)
        ]
        scored.sort(key=score_of, reverse=True)
        return scored[:top_k]

    def _score_via_api(self, query: str, documents: list[str]) -> dict[int, float]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": False,
        }
        response = get_sync_http_client().post(
            self.base_url,
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        raw_results = body.get("results") or []
        scores: dict[int, float] = {}
        for entry in raw_results:
            if not isinstance(entry, dict) or "index" not in entry:
                continue
            idx = int(entry["index"])
            val = float(entry.get("relevance_score", entry.get("score")))
            if 0 <= idx < len(documents):
                scores[idx] = val
        return scores

    def _score_via_local_onnx(self, query: str, documents: list[str]) -> dict[int, float]:
        with _LOCAL_RERANKER_LOCK:
            encoder = _LOCAL_RERANKER_CACHE.get(self.model)
            if encoder is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                encoder = TextCrossEncoder(model_name=self.model)
                _LOCAL_RERANKER_CACHE[self.model] = encoder
        raw_scores = list(encoder.rerank(query, documents))
        return {idx: float(score) for idx, score in enumerate(raw_scores)}

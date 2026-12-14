from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import dataclass
from typing import Hashable

from pypdf import PdfReader
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.entities import KnowledgeChunk
from app.services.reranker import PluggableReranker
from app.services.vector_store import FALLBACK_RETRIEVAL_LABEL, PRIMARY_RETRIEVAL_LABEL, ChromaKnowledgeStore


logger = logging.getLogger(__name__)

_BM25_CACHE_LOCK = threading.Lock()


@dataclass
class _Bm25Index:
    postings: dict[str, list[tuple[int, int]]]
    lengths: dict[int, int]
    average_length: float


_BM25_INDEX_CACHE: dict[tuple[tuple[int, int], ...], _Bm25Index] = {}
_VECTOR_SYNC_CACHE_LOCK = threading.Lock()
_VECTOR_VERIFIED_FINGERPRINTS: dict[tuple[str, str, str], tuple[tuple[int, int], ...]] = {}


@dataclass
class SearchResult:
    chunk_id: int | None
    source: str
    content: str
    score: float


@dataclass
class RetrievalCandidate:
    result: SearchResult
    vector_score: float = 0.0
    bm25_score: float = 0.0


class KnowledgeService:
    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.vector_store = ChromaKnowledgeStore(settings)
        self.reranker = PluggableReranker(settings)

    def count(self) -> int:
        return self.db.query(KnowledgeChunk).count()

    def ensure_source(self, source: str, content: str) -> int:
        chunks = chunk_text(content, self.settings.knowledge_chunk_size, self.settings.knowledge_chunk_overlap)
        existing = [
            chunk.content
            for chunk in self.db.query(KnowledgeChunk)
            .filter(KnowledgeChunk.source == source)
            .order_by(KnowledgeChunk.source_index.asc())
            .all()
        ]
        if existing == chunks:
            return len(existing)
        return self.ingest(source, content)

    def status(self) -> dict:
        vector_chunks = None
        vector_error = getattr(self.vector_store, "error", "")
        if self.vector_store.can_embed:
            try:
                vector_chunks = self.vector_store.count()
            except Exception as exc:
                vector_error = f"{type(exc).__name__}: {exc}"
        return {
            "retrievalOrder": [
                PRIMARY_RETRIEVAL_LABEL,
                f"{FALLBACK_RETRIEVAL_LABEL} when OPENAI_API_KEY/chromadb/vector call is unavailable",
            ],
            "primaryRetrieval": PRIMARY_RETRIEVAL_LABEL,
            "fallbackRetrieval": FALLBACK_RETRIEVAL_LABEL,
            "databaseChunks": self.count(),
            "vectorEnabled": self.settings.knowledge_vector_enabled,
            "vectorAvailable": self.vector_store.can_embed,
            "vectorRequired": self.settings.knowledge_vector_required,
            "embeddingModel": self.settings.openai_embedding_model,
            "vectorChunks": vector_chunks,
            "chromaPersistDir": self.settings.chroma_persist_dir,
            "chromaCollectionName": self.settings.chroma_collection_name,
            "chromaSnapshotDir": self.settings.chroma_snapshot_dir,
            "candidateK": self.settings.knowledge_candidate_k,
            "hybridVectorWeight": self.settings.knowledge_hybrid_vector_weight,
            "hybridBm25Weight": self.settings.knowledge_hybrid_bm25_weight,
            "rerankEnabled": self.settings.knowledge_rerank_enabled,
            "reranker": self.reranker.status(),
            "vectorError": vector_error,
        }

    def rebuild_vector_index(self) -> int:
        if not self.vector_store.can_embed:
            raise RuntimeError(getattr(self.vector_store, "error", "") or "Chroma 向量库不可用")
        rows = self.db.query(KnowledgeChunk).order_by(KnowledgeChunk.source.asc(), KnowledgeChunk.source_index.asc()).all()
        self._sync_vector_chunks(rows)
        self.db.commit()
        self._invalidate_caches()
        return len(rows)

    def backup_vector_index(self) -> str:
        if not self.vector_store.can_embed:
            raise RuntimeError(getattr(self.vector_store, "error", "") or "Chroma 向量库不可用")
        snapshot = self.vector_store.snapshot()
        if snapshot is None:
            raise RuntimeError("Chroma 持久化目录不存在，无法生成快照")
        return snapshot

    def ingest(self, source: str, content: str) -> int:
        chunks = chunk_text(content, self.settings.knowledge_chunk_size, self.settings.knowledge_chunk_overlap)
        self._delete_vector_source(source)
        self.db.query(KnowledgeChunk).filter(KnowledgeChunk.source == source).delete()
        rows = []
        for index, chunk in enumerate(chunks):
            row = KnowledgeChunk(source=source, source_index=index, content=chunk)
            self.db.add(row)
            rows.append(row)
        self.db.flush()
        self._index_vector_chunks(rows)
        self.db.commit()
        self._invalidate_caches()
        return len(chunks)

    def ingest_file(self, filename: str, data: bytes) -> int:
        lower = filename.lower()
        if lower.endswith(".pdf"):
            text = extract_pdf(data)
        else:
            text = data.decode("utf-8", errors="ignore")
        return self.ingest(filename, text)

    def retrieve(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        top_k = top_k or self.settings.knowledge_top_k
        candidate_k = self._candidate_k(top_k)
        chunks = self.db.query(KnowledgeChunk).order_by(KnowledgeChunk.source.asc(), KnowledgeChunk.source_index.asc()).all()
        # Primary retrieval uses hybrid recall: semantic vector candidates
        # plus cached BM25 keyword candidates, followed by pluggable reranking.
        vector_results = self._retrieve_vector(query, candidate_k, chunks)
        bm25_results = self._retrieve_bm25(query, candidate_k, chunks)
        ranked = self._fuse_and_rerank(query, vector_results, bm25_results, top_k)
        if ranked:
            return self._expand_best(ranked, top_k)
        return []

    def _retrieve_bm25(self, query: str, top_k: int, chunks: list[KnowledgeChunk] | None = None) -> list[SearchResult]:
        chunks = chunks if chunks is not None else self.db.query(KnowledgeChunk).all()
        scores = bm25_scores(query, chunks)
        ranked = [
            SearchResult(chunk.id, chunk.source, chunk.content, scores.get(chunk.id, 0.0))
            for chunk in chunks
            if chunk.id is not None and scores.get(chunk.id, 0.0) > 0
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

    def _fuse_and_rerank(
        self,
        query: str,
        vector_results: list[SearchResult],
        bm25_results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        candidates: dict[Hashable, RetrievalCandidate] = {}
        vector_scores = {result_key(item): item.score for item in vector_results if item.score > 0}
        bm25_scores_by_key = {result_key(item): item.score for item in bm25_results if item.score > 0}
        normalized_vector = normalize_scores(vector_scores)
        normalized_bm25 = normalize_scores(bm25_scores_by_key)

        for item in [*vector_results, *bm25_results]:
            key = result_key(item)
            candidate = candidates.get(key)
            if candidate is None:
                candidate = RetrievalCandidate(result=item)
                candidates[key] = candidate
            candidate.vector_score = max(candidate.vector_score, normalized_vector.get(key, 0.0))
            candidate.bm25_score = max(candidate.bm25_score, normalized_bm25.get(key, 0.0))

        if not candidates:
            return []

        vector_weight = max(0.0, self.settings.knowledge_hybrid_vector_weight) if vector_results else 0.0
        bm25_weight = max(0.0, self.settings.knowledge_hybrid_bm25_weight)
        if vector_weight == 0.0 and bm25_weight == 0.0:
            bm25_weight = 1.0
        total_weight = vector_weight + bm25_weight

        fused = []
        for candidate in candidates.values():
            score = (
                candidate.vector_score * vector_weight
                + candidate.bm25_score * bm25_weight
            ) / total_weight
            fused.append(replace_score(candidate.result, score))

        fused.sort(key=lambda item: item.score, reverse=True)
        fused = fused[:self._candidate_k(top_k)]
        return self._rerank(query, fused, top_k)

    def _rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not self.settings.knowledge_rerank_enabled:
            return candidates[:top_k]
        return self.reranker.rerank(
            query,
            candidates,
            top_k,
            text_of=lambda item: item.content,
            score_of=lambda item: item.score,
            with_score=replace_score,
            heuristic_fn=self._heuristic_rerank,
        )

    def _heuristic_rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        reranked = [
            replace_score(item, rerank_score(query, item.content, item.score))
            for item in candidates
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]

    def _candidate_k(self, top_k: int) -> int:
        return max(top_k, self.settings.knowledge_candidate_k)

    def _retrieve_vector(self, query: str, top_k: int, chunks: list[KnowledgeChunk] | None = None) -> list[SearchResult]:
        if not self.vector_store.can_embed:
            return []
        try:
            self._ensure_vector_index(chunks)
            query_embedding = self.vector_store.embed_texts([query])[0]
            hits = self.vector_store.query(query_embedding, top_k)
        except Exception as exc:
            self._handle_vector_error("retrieve", exc)
            return []
        chunk_by_id = {chunk.id: chunk for chunk in (chunks or []) if chunk.id is not None}
        results = []
        for hit in hits:
            chunk = chunk_by_id.get(hit.chunk_id) if hit.chunk_id is not None else None
            if chunk is None and hit.chunk_id is not None:
                chunk = self.db.get(KnowledgeChunk, hit.chunk_id)
            results.append(
                SearchResult(
                    chunk.id if chunk is not None else hit.chunk_id,
                    chunk.source if chunk is not None else hit.source,
                    chunk.content if chunk is not None else hit.content,
                    hit.score,
                )
            )
        return results

    def _ensure_vector_index(self, rows: list[KnowledgeChunk] | None = None) -> None:
        rows = rows if rows is not None else self.db.query(KnowledgeChunk).order_by(KnowledgeChunk.source.asc(), KnowledgeChunk.source_index.asc()).all()
        if not rows:
            return
        fingerprint = _corpus_fingerprint(rows)
        store_key = (str(getattr(self.vector_store, "persist_dir", "")), self.settings.chroma_collection_name, self.settings.openai_embedding_model)
        with _VECTOR_SYNC_CACHE_LOCK:
            if _VECTOR_VERIFIED_FINGERPRINTS.get(store_key) == fingerprint:
                return
        if (
            self.vector_store.count() == len(rows)
            and all(row.embedding_json for row in rows)
            and self.vector_store.has_exact_chunk_ids(rows)
        ):
            with _VECTOR_SYNC_CACHE_LOCK:
                _VECTOR_VERIFIED_FINGERPRINTS[store_key] = fingerprint
            return
        self._sync_vector_chunks(rows)
        self.db.commit()
        with _VECTOR_SYNC_CACHE_LOCK:
            _VECTOR_VERIFIED_FINGERPRINTS[store_key] = fingerprint

    def _invalidate_caches(self) -> None:
        with _BM25_CACHE_LOCK:
            _BM25_INDEX_CACHE.clear()
        store_key = (str(getattr(self.vector_store, "persist_dir", "")), self.settings.chroma_collection_name, self.settings.openai_embedding_model)
        with _VECTOR_SYNC_CACHE_LOCK:
            _VECTOR_VERIFIED_FINGERPRINTS.pop(store_key, None)

    def _delete_vector_source(self, source: str) -> None:
        if not self.vector_store.can_embed:
            return
        try:
            self.vector_store.delete_source(source)
        except Exception as exc:
            self._handle_vector_error("delete_source", exc)

    def _index_vector_chunks(self, chunks: list[KnowledgeChunk]) -> None:
        if not chunks or not self.vector_store.can_embed:
            return
        try:
            embeddings = self._embeddings_for_chunks(chunks)
            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding_json = json.dumps(embedding, separators=(",", ":"))
            self.vector_store.upsert_chunks(chunks, embeddings)
        except Exception as exc:
            self._handle_vector_error("index", exc)

    def _sync_vector_chunks(self, chunks: list[KnowledgeChunk]) -> None:
        # Propagate failures to retrieve()'s fallback or the explicit admin rebuild.
        # A failed sync must never publish a verified fingerprint.
        embeddings = self._embeddings_for_chunks(chunks)
        self.vector_store.sync_chunks(chunks, embeddings)
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding_json = json.dumps(embedding, separators=(",", ":"))

    def _embeddings_for_chunks(self, chunks: list[KnowledgeChunk]) -> list[list[float]]:
        embeddings: list[list[float] | None] = []
        missing_indexes = []
        missing_texts = []
        for index, chunk in enumerate(chunks):
            embedding = parse_embedding(chunk.embedding_json)
            embeddings.append(embedding)
            if embedding is None:
                missing_indexes.append(index)
                missing_texts.append(chunk.content)
        if missing_texts:
            new_embeddings = self.vector_store.embed_texts(missing_texts)
            for index, embedding in zip(missing_indexes, new_embeddings):
                embeddings[index] = embedding
        resolved = [embedding for embedding in embeddings if embedding is not None]
        if len(resolved) != len(chunks):
            raise ValueError("Embedding response count did not match knowledge chunks.")
        return resolved

    def _handle_vector_error(self, action: str, exc: Exception) -> None:
        if self.settings.knowledge_vector_required:
            raise exc
        logger.warning(
            "%s %s failed; falling back to %s: %s",
            PRIMARY_RETRIEVAL_LABEL,
            action,
            FALLBACK_RETRIEVAL_LABEL,
            exc,
        )

    def _expand_best(self, ranked: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not ranked:
            return []
        best = ranked[0]
        expanded = self._expand(best)
        results = [expanded]
        for item in ranked[1:]:
            if item.chunk_id != expanded.chunk_id and len(results) < top_k:
                results.append(item)
        return results

    def _expand(self, result: SearchResult) -> SearchResult:
        if result.chunk_id is None:
            return result
        chunk = self.db.get(KnowledgeChunk, result.chunk_id)
        if chunk is None:
            return result
        neighbors = (
            self.db.query(KnowledgeChunk)
            .filter(KnowledgeChunk.source == chunk.source)
            .filter(KnowledgeChunk.source_index >= max(0, chunk.source_index - 1))
            .filter(KnowledgeChunk.source_index <= chunk.source_index + 1)
            .order_by(KnowledgeChunk.source_index.asc())
            .all()
        )
        # Neighbor expansion must respect the same section boundaries as ingestion.
        def section(text: str) -> str:
            first, _, _ = text.partition("\n")
            return first if first.startswith("[") and first.endswith("]") else ""

        path = section(chunk.content)
        content = "\n\n".join(item.content for item in neighbors if section(item.content) == path)
        return SearchResult(chunk.id, chunk.source, content, result.score)


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_CLAUSE_START_RE = re.compile(r"^(?:[-*•]\s+|\d+[.)、]\s+)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*")


def chunk_text(content: str, size: int, overlap: int) -> list[str]:
    """Structure-aware chunker preserving Markdown headings, policy clauses, and paragraphs."""
    normalized = (content or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    if size <= 0:
        raise ValueError("knowledge_chunk_size must be positive")
    sections = _split_markdown_sections(normalized)
    chunks: list[str] = []
    for breadcrumb, body in sections:
        # Reserve room for actual text even for unusually long headings.
        title_limit = max(0, size // 2 - 3)
        prefix = f"[{breadcrumb[:title_limit]}]\n" if breadcrumb and title_limit else ""
        effective_size = size - len(prefix)
        units = _extract_semantic_units(body)
        if not units:
            continue

        section_chunks = _pack_semantic_units(units, effective_size, min(max(0, overlap), effective_size // 2))
        for piece in section_chunks:
            text = f"{prefix}{piece}".strip()
            if text:
                chunks.append(text)
    return chunks


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    headings: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_breadcrumb = ""

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_breadcrumb, body))

    for line in text.split("\n"):
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, title))
            current_breadcrumb = " > ".join(item[1] for item in headings)
        else:
            current_lines.append(line)

    flush()
    return sections


def _extract_semantic_units(body: str) -> list[str]:
    units: list[str] = []
    raw_blocks = re.split(r"\n\s*\n", body)
    for block in raw_blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if any(_CLAUSE_START_RE.match(line) for line in lines):
            current_clause: list[str] = []
            for line in lines:
                if _CLAUSE_START_RE.match(line) and current_clause:
                    units.append(" ".join(current_clause))
                    current_clause = [line]
                else:
                    current_clause.append(line)
            if current_clause:
                units.append(" ".join(current_clause))
        else:
            units.append(" ".join(lines))
    return units


def _pack_semantic_units(units: list[str], max_size: int, overlap: int) -> list[str]:
    packed: list[str] = []
    buffer: list[str] = []
    buffer_len = 0

    def flush_buffer() -> None:
        nonlocal buffer, buffer_len
        if buffer:
            packed.append("\n".join(buffer))
            buffer = []
            buffer_len = 0

    for unit in units:
        if len(unit) > max_size:
            flush_buffer()
            packed.extend(_split_long_unit(unit, max_size, overlap))
            continue
        added_len = len(unit) + (1 if buffer else 0)
        if buffer and buffer_len + added_len > max_size:
            flush_buffer()
        buffer.append(unit)
        buffer_len += len(unit) + (1 if len(buffer) > 1 else 0)

    flush_buffer()
    return packed


def _split_long_unit(unit: str, max_size: int, overlap: int) -> list[str]:
    sentences = [item.strip() for item in _SENTENCE_SPLIT_RE.split(unit) if item.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_size:
            if current:
                chunks.append(current)
                current = ""
            step = max(1, max_size - overlap)
            for start in range(0, len(sentence), step):
                chunks.append(sentence[start:start + max_size])
                if start + max_size >= len(sentence):
                    break
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:].strip() if overlap > 0 else ""
                candidate_with_tail = f"{tail} {sentence}".strip() if tail else sentence
                current = candidate_with_tail if len(candidate_with_tail) <= max_size else sentence
            else:
                current = sentence
    if current:
        chunks.append(current)
    return chunks


def _corpus_fingerprint(chunks: list[KnowledgeChunk]) -> tuple[tuple[int, int], ...]:
    return tuple((int(chunk.id), hash(chunk.content)) for chunk in chunks if chunk.id is not None)


def hybrid_score(query: str, content: str) -> float:
    return token_cosine(query, content) * 0.75 + keyword_score(query, content) * 0.25


def bm25_scores(query: str, chunks: list[KnowledgeChunk]) -> dict[int, float]:
    query_terms = counts(tokenize(query))
    if not query_terms or not chunks:
        return {}

    fingerprint = _corpus_fingerprint(chunks)
    if not fingerprint:
        return {}

    with _BM25_CACHE_LOCK:
        cached = _BM25_INDEX_CACHE.get(fingerprint)
    if cached is None:
        postings: dict[str, list[tuple[int, int]]] = {}
        lengths: dict[int, int] = {}
        for chunk in chunks:
            if chunk.id is None:
                continue
            frequencies = counts(tokenize(chunk.content))
            lengths[chunk.id] = sum(frequencies.values())
            for term, frequency in frequencies.items():
                postings.setdefault(term, []).append((chunk.id, frequency))
        cached = _Bm25Index(postings, lengths, sum(lengths.values()) / len(lengths) or 1.0)
        with _BM25_CACHE_LOCK:
            if len(_BM25_INDEX_CACHE) >= 8:
                _BM25_INDEX_CACHE.pop(next(iter(_BM25_INDEX_CACHE)))
            _BM25_INDEX_CACHE[fingerprint] = cached

    total_docs = len(cached.lengths)
    k1, b = 1.5, 0.75
    scores: dict[int, float] = {}
    for term, query_frequency in query_terms.items():
        posting = cached.postings.get(term, [])
        df = len(posting)
        idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
        query_boost = 1.0 + math.log(query_frequency)
        for chunk_id, frequency in posting:
            norm = k1 * (1.0 - b + b * cached.lengths[chunk_id] / cached.average_length)
            gain = idf * query_boost * (frequency * (k1 + 1.0)) / (frequency + norm)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + gain
    return scores


def rerank_score(query: str, content: str, base_score: float) -> float:
    lexical = hybrid_score(query, content)
    coverage = query_token_coverage(query, content)
    phrase = phrase_score(query, content)
    return base_score * 0.55 + lexical * 0.25 + coverage * 0.15 + phrase * 0.05


def query_token_coverage(query: str, content: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    content_tokens = set(tokenize(content))
    return len(query_tokens & content_tokens) / len(query_tokens)


def phrase_score(query: str, content: str) -> float:
    normalized_query = compact_text(query)
    if not normalized_query:
        return 0.0
    normalized_content = compact_text(content)
    if normalized_query in normalized_content:
        return 1.0
    return keyword_score(query, content)


def compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def normalize_scores(scores: dict[Hashable, float]) -> dict[Hashable, float]:
    positives = [score for score in scores.values() if score > 0]
    if not positives:
        return {key: 0.0 for key in scores}
    lowest = min(positives)
    highest = max(positives)
    if math.isclose(lowest, highest):
        return {key: 1.0 if score > 0 else 0.0 for key, score in scores.items()}
    return {
        key: (score - lowest) / (highest - lowest) if score > 0 else 0.0
        for key, score in scores.items()
    }


def result_key(result: SearchResult) -> Hashable:
    return result.chunk_id if result.chunk_id is not None else (result.source, result.content)


def replace_score(result: SearchResult, score: float) -> SearchResult:
    return SearchResult(result.chunk_id, result.source, result.content, score)


def parse_embedding(raw: str | None) -> list[float] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or not data:
        return None
    if not all(isinstance(item, (int, float)) for item in data):
        return None
    return [float(item) for item in data]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]", text.lower())
    grams = words[:]
    compact = "".join(ch for ch in text.lower() if "\u4e00" <= ch <= "\u9fff")
    grams.extend(compact[i:i + 2] for i in range(max(0, len(compact) - 1)))
    return [item for item in grams if item.strip()]


def token_cosine(left: str, right: str) -> float:
    left_counts = counts(tokenize(left))
    right_counts = counts(tokenize(right))
    if not left_counts or not right_counts:
        return 0.0
    dot = sum(value * right_counts.get(key, 0) for key, value in left_counts.items())
    left_norm = math.sqrt(sum(value * value for value in left_counts.values()))
    right_norm = math.sqrt(sum(value * value for value in right_counts.values()))
    return 0.0 if left_norm == 0 or right_norm == 0 else dot / (left_norm * right_norm)


def keyword_score(query: str, content: str) -> float:
    terms = [term for term in re.split(r"[\s，。！？、；：,.!?;:]+", query.lower()) if len(term) >= 2]
    if not terms:
        return 0.0
    lower = content.lower()
    matched = sum(1 for term in terms if term in lower)
    return min(1.0, matched / len(terms))


def counts(values: list[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result


def extract_pdf(data: bytes) -> str:
    from io import BytesIO

    reader = PdfReader(BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

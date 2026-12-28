"""Choose completed summaries independently of the unfinished tail and raw window."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.models.entities import ChatMemorySegment
from app.schemas.dtos import AiMessage
from app.services.memory import history_summary_message, summarize_history_for_memory
from app.services.memory_index import MemoryIndex
from app.services.memory_segments import MemorySegmentPlan, MemorySegmentStore
from app.services.privacy import PrivacySanitizer


@dataclass(frozen=True)
class RecalledSegment:
    row: ChatMemorySegment
    reason: str

    def trace(self) -> dict:
        return {
            "segmentId": self.row.id,
            "ordinal": self.row.ordinal,
            "startMessageId": self.row.start_message_id,
            "endMessageId": self.row.end_message_id,
            "source": self.row.summary_source,
            "reason": self.reason,
        }


def recall_segments(
    segments: list[ChatMemorySegment], *, user_id: int, session_id: int, query: str, settings: Settings,
) -> list[RecalledSegment]:
    rows = sorted(
        (s for s in segments if s.user_id == user_id and s.session_id == session_id),
        key=lambda s: s.ordinal,
    )
    limit = settings.memory_recall_top_k
    if len(rows) <= limit:
        return [RecalledSegment(row, "all") for row in rows]

    boundary = len(rows) - min(settings.memory_recall_recent_segments, limit)
    reasons = {s.id: "recent" for s in rows[boundary:]}
    remaining = limit - len(reasons)
    if remaining and settings.knowledge_vector_enabled:
        candidates = {s.id: s.summary for s in rows[:boundary]}
        hits = MemoryIndex(settings).search(
            user_id=user_id, session_id=session_id, candidates=candidates, query=query, k=remaining,
        )
        for hit in hits:
            if hit in candidates:
                reasons[hit] = "semantic"
            if len(reasons) == limit:
                break
    for row in reversed(rows[:boundary]):
        if len(reasons) == limit:
            break
        reasons.setdefault(row.id, "fallback")
    return [RecalledSegment(row, reasons[row.id]) for row in rows if row.id in reasons]


def assemble_segmented_memory(
    store: MemorySegmentStore,
    plan: MemorySegmentPlan,
    settings: Settings,
    query: str,
    block_summary: str,
    tail_summary: str,
) -> tuple[list[AiMessage], str, dict]:
    """Persist a newly closed block or retry, then render one chronological brief."""
    privacy = PrivacySanitizer()
    limit = max(1, settings.memory_summary_max_chars)
    block_summary = privacy.sanitize(block_summary).strip()[:limit]
    tail_summary = privacy.sanitize(tail_summary).strip()[:limit]
    # A legacy session may have many unprocessed blocks. Give the newest one
    # the model slot and record independent rule extracts for the rest. Later
    # turns upgrade one provisional row at a time from its original messages.
    entries = []
    for block in plan.pending:
        if block is plan.target and block_summary:
            entries.append((block, block_summary, "llm"))
        else:
            entries.append((block, summarize_history_for_memory(block.messages, limit), "rules"))
    if not plan.pending and plan.retry and block_summary:
        entries.append((plan.retry, block_summary, "llm"))

    by_ordinal = {row.ordinal: row for row in plan.segments}
    for row in store.save_many(entries):
        by_ordinal[row.ordinal] = row
    selected = recall_segments(
        list(by_ordinal.values()), user_id=store.user_id, session_id=store.session_id, query=query, settings=settings,
    )
    parts = [(f"第{hit.row.ordinal + 1}段", hit.row.summary[:limit]) for hit in selected]
    sources = {hit.row.summary_source for hit in selected}
    if plan.tail:
        parts.append(("尚未成段", tail_summary or summarize_history_for_memory(plan.tail, limit)))
        sources.add("llm" if tail_summary else "rules")
    brief = parts[0][1] if len(parts) == 1 else "\n".join(f"【{label}】{text}" for label, text in parts)
    details = {
        "summarySource": next(iter(sources)) if len(sources) == 1 else "mixed",
        "olderMessageCount": len(by_ordinal) * store.segment_size + len(plan.tail),
        "segmentCount": len(by_ordinal),
        "recalledSegments": [hit.trace() for hit in selected],
        "tailMessageCount": len(plan.tail),
    }
    return [history_summary_message(brief), *plan.recent], brief, details

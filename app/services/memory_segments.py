from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import case
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.models.entities import ChatMemorySegment, ChatMessage, ChatSession
from app.schemas.dtos import AiMessage
from app.services.privacy import PrivacySanitizer


@dataclass(frozen=True)
class PendingSegment:
    user_id: int
    session_id: int
    ordinal: int
    start_message_id: int
    end_message_id: int
    messages: list[AiMessage]


@dataclass(frozen=True)
class MemorySegmentPlan:
    segments: list[ChatMemorySegment]
    pending: list[PendingSegment]
    tail: list[AiMessage]
    recent: list[AiMessage]
    # A retry is already represented in segments. Replace it in place if successful.
    retry: PendingSegment | None = None

    @property
    def target(self) -> PendingSegment | None:
        return self.pending[-1] if self.pending else self.retry


class MemorySegmentStore:
    """Plan fixed blocks over the session's append-only messages, independently of Redis."""

    def __init__(self, db: Session, user_id: int, session_id: int, segment_size: int = 12):
        if segment_size < 1:
            raise ValueError("segment_size must be positive")
        self.db = db
        self.user_id = user_id
        self.session_id = session_id
        self.segment_size = segment_size
        self.privacy = PrivacySanitizer()

    def _segments(self):
        return self.db.query(ChatMemorySegment).filter_by(
            user_id=self.user_id, session_id=self.session_id, message_count=self.segment_size
        )

    def load(self, recent_count: int, *, cached: list[AiMessage] | None = None) -> MemorySegmentPlan:
        if recent_count < 0:
            raise ValueError("recent_count cannot be negative")
        history = (
            self.db.query(ChatMessage)
            .join(ChatSession, ChatSession.id == ChatMessage.session_id)
            .filter(
                ChatMessage.session_id == self.session_id,
                ChatMessage.user_id == self.user_id,
                ChatSession.user_id == self.user_id,
            )
        )
        # IDs can have gaps or be interleaved with other sessions. Use message order,
        # not numeric ID differences or summary creation time, to establish each range.
        ordered = history.with_entities(ChatMessage.id).order_by(ChatMessage.created_at, ChatMessage.id)
        ids = [row.id for row in ordered]
        cutoff = max(0, len(ids) - recent_count)
        size = self.segment_size
        count = cutoff // size
        # Redis can serve a complete short conversation. Once the list has rolled
        # over or is incomplete, resolve exact boundaries against the source rows.
        if not count and cached and len(cached) == len(ids):
            cached = [AiMessage(role=m.role, content=self.privacy.sanitize(m.content)) for m in cached]
            return MemorySegmentPlan([], [], cached[:cutoff], cached[cutoff:])
        rows = self._segments().filter(ChatMemorySegment.ordinal < count).all() if count else []
        by_range = {(r.ordinal, r.start_message_id, r.end_message_id): r for r in rows}
        segments = []
        missing = []
        retry = None
        needed = ids[count * size:]
        for ordinal in range(count):
            start = ordinal * size
            row = by_range.get((ordinal, ids[start], ids[start + size - 1]))
            if row is None:
                missing.append(ordinal)
            else:
                segments.append(row)
                if row.summary_source != "rules" or retry is not None:
                    continue
                retry = ordinal
            needed.extend(ids[start:start + size])

        # Read only unsummarized content, at most one retry and the raw recent window.
        messages = {}
        for offset in range(0, len(needed), 500):
            batch = history.with_entities(ChatMessage.id, ChatMessage.role, ChatMessage.content)
            for row in batch.filter(ChatMessage.id.in_(needed[offset:offset + 500])):
                messages[row.id] = AiMessage(role=row.role.lower(), content=self.privacy.sanitize(row.content))

        def block(ordinal: int) -> PendingSegment:
            start = ordinal * size
            source = ids[start:start + size]
            return PendingSegment(
                self.user_id, self.session_id, ordinal, source[0], source[-1], [messages[i] for i in source]
            )

        return MemorySegmentPlan(
            segments=segments,
            pending=[block(i) for i in missing],
            tail=[messages[i] for i in ids[count * size:cutoff]],
            recent=[messages[i] for i in ids[cutoff:]],
            retry=block(retry) if retry is not None else None,
        )

    def save(self, block: PendingSegment, summary: str, source: str) -> ChatMemorySegment:
        return self.save_many([(block, summary, source)])[0]

    def save_many(self, entries: list[tuple[PendingSegment, str, str]]) -> list[ChatMemorySegment]:
        """Write in the caller's transaction. Concurrent turns may only upgrade rules to LLM."""
        values = []
        for block, summary, source in entries:
            if (block.user_id, block.session_id, len(block.messages)) != (
                self.user_id, self.session_id, self.segment_size
            ):
                raise ValueError("segment scope or size mismatch")
            if not summary.strip() or source not in {"llm", "rules"}:
                raise ValueError("invalid summary or source")
            values.append(dict(
                user_id=self.user_id, session_id=self.session_id, ordinal=block.ordinal,
                start_message_id=block.start_message_id, end_message_id=block.end_message_id,
                message_count=self.segment_size, summary=self.privacy.sanitize(summary.strip()), summary_source=source,
            ))

        stored = {}
        table = ChatMemorySegment.__table__
        for offset in range(0, len(values), 100):
            batch = values[offset:offset + 100]
            if self.db.get_bind().dialect.name == "sqlite":
                insert = sqlite_insert(table).values(batch)
                incoming = insert.excluded
                statement = insert.on_conflict_do_update(
                    set_={"summary": incoming.summary, "summary_source": incoming.summary_source},
                    where=(table.c.summary_source == "rules") & (incoming.summary_source == "llm"),
                )
            else:
                insert = mysql_insert(table).values(batch)
                incoming = insert.inserted
                upgrade = (table.c.summary_source == "rules") & (incoming.summary_source == "llm")
                # MySQL evaluates assignments left to right. Check the original source first.
                statement = insert.on_duplicate_key_update([
                    ("summary", case((upgrade, incoming.summary), else_=table.c.summary)),
                    ("summary_source", case((upgrade, incoming.summary_source), else_=table.c.summary_source)),
                ])
            self.db.execute(statement)
            ordinals = [item["ordinal"] for item in batch]
            rows = self._segments().filter(ChatMemorySegment.ordinal.in_(ordinals))
            for row in rows.with_for_update().populate_existing():
                stored[row.ordinal, row.start_message_id, row.end_message_id] = row
        return [stored[b.ordinal, b.start_message_id, b.end_message_id] for b, _, _ in entries]

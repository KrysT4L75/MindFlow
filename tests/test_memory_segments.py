import unittest
from datetime import datetime, timedelta

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models.entities import ChatMemorySegment, ChatMessage, ChatSession, UserAccount
from app.services.memory_segments import MemorySegmentStore


class MemorySegmentStoreTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.db = Session(engine, autoflush=False)
        self.addCleanup(self.db.close)
        self.db.add_all([
            UserAccount(id=i, username=f"user{i}", password_hash="test", display_name="Test")
            for i in (1, 2)
        ])
        self.db.add_all([
            ChatSession(id=i, user_id=owner, public_id=f"session{i}", title="Test")
            for i, owner in [(1, 1), (2, 1), (3, 2)]
        ])
        self.db.commit()
        self.store = MemorySegmentStore(self.db, user_id=1, session_id=1)

    def append(self, start, stop):
        self.db.add_all([
            ChatMessage(
                session_id=1, user_id=1, role="USER" if i % 2 else "ASSISTANT",
                content=f"M{i}", created_at=datetime(2025, 1, 1),
            )
            for i in range(start, stop + 1)
        ])
        self.db.commit()

    def test_incremental_blocks_survive_cache_eviction_without_recompressing_saved_content(self):
        previous = 0
        for total in (0, 1, 8, 9, 19, 20, 22, 32, 44, 105):
            with self.subTest(total=total):
                self.append(previous + 1, total)
                plan = self.store.load(8)
                finished = max(0, previous - 8) // 12
                complete = max(0, total - 8) // 12
                self.assertEqual([s.ordinal for s in plan.segments], list(range(finished)))
                self.assertEqual([b.ordinal for b in plan.pending], list(range(finished, complete)))
                new_messages = [m for b in plan.pending for m in b.messages] + plan.tail + plan.recent
                self.assertEqual([m.content for m in new_messages], [f"M{i}" for i in range(12 * finished + 1, total + 1)])
                self.assertEqual(len(plan.recent), min(8, total))
                self.assertEqual(len(plan.tail), max(0, total - 8) % 12)
                self.assertIsNone(plan.retry)
                self.store.save_many([(b, f"summary {b.ordinal}", "llm") for b in plan.pending])
                self.db.commit()
                previous = total

        statements = []
        event.listen(self.db.get_bind(), "before_cursor_execute", lambda c, cur, sql, args, ctx, many: statements.append((sql, args)))
        self.assertEqual(len(self.store.load(8).segments), 8)
        self.assertEqual(len(statements), 3)
        raw = [args for sql, args in statements if "chat_messages.content" in sql]
        self.assertEqual(len(raw), 1)
        self.assertEqual(list(raw[0][-9:]), list(range(97, 106)))

    def test_partial_backfill_retries_one_rule_block_and_never_replaces_an_llm_result(self):
        self.append(1, 44)
        first, second, third = self.store.load(8).pending
        rows = self.store.save_many([(third, "rule C", "rules"), (first, "rule A", "rules")])
        self.assertEqual([r.ordinal for r in rows], [2, 0])
        first_id = rows[1].id
        self.db.commit()
        plan = self.store.load(8)
        self.assertEqual([s.ordinal for s in plan.segments], [0, 2])
        self.assertEqual(plan.pending, [second])
        self.assertEqual(plan.retry, first)
        self.assertEqual(self.store.save(plan.retry, "semantic A", "llm").id, first_id)
        self.store.save(second, "semantic B", "llm")
        self.assertEqual(self.store.save(first, "stale A", "rules").summary, "semantic A")
        self.assertEqual(self.store.save(first, "replacement A", "llm").summary, "semantic A")
        self.assertEqual(self.store.load(8).retry, third)
        self.store.save(third, "semantic C", "llm")
        self.assertIsNone(self.store.load(8).retry)
        self.assertEqual(self.db.query(ChatMemorySegment).count(), 3)

    def test_scopes_ordering_privacy_and_caller_owned_transactions(self):
        self.append(1, 19)
        self.db.add_all([
            ChatMessage(user_id=1, session_id=2, role="USER", content="another session"),
            ChatMessage(user_id=2, session_id=3, role="USER", content="another user"),
            ChatMessage(
                session_id=1, user_id=1, role="USER", content="phone 13800138000",
                created_at=datetime(2025, 1, 1) - timedelta(seconds=1),
            ),
        ])
        self.db.commit()
        block = self.store.load(8).pending[0]
        self.assertEqual(block.messages[0].content, "phone [已脱敏]")
        self.assertEqual(block.messages[-1].content, "M11")
        self.assertEqual(block.messages[0].role, "user")
        self.assertGreater(block.start_message_id, block.end_message_id)
        self.assertEqual(self.store.save(block, "user@example.org", "llm").summary, "[已脱敏]")
        self.db.rollback()
        self.assertEqual(self.db.query(ChatMemorySegment).count(), 0)
        self.store.save(block, "first", "llm")
        self.db.commit()
        for user, session in ((1, 2), (2, 3), (2, 1)):
            other = MemorySegmentStore(self.db, user, session)
            self.assertFalse(other.load(8).segments)
            with self.assertRaises(ValueError):
                other.save(block, "invalid", "llm")
        self.assertFalse(MemorySegmentStore(self.db, 2, 1).load(8).recent)

    def test_changed_limits_and_interior_deletion_do_not_reuse_misaligned_segments(self):
        self.append(1, 21)
        self.store.save(self.store.load(8).pending[0], "old segment", "llm")
        self.db.commit()
        self.assertFalse(self.store.load(10).segments)
        self.assertEqual(len(self.store.load(0).tail), 9)
        self.assertFalse(MemorySegmentStore(self.db, 1, 1, segment_size=6).load(8).segments)
        self.db.delete(self.db.get(ChatMessage, 4))
        self.db.commit()
        plan = self.store.load(8)
        self.assertFalse(plan.segments)
        self.assertEqual(plan.pending[0].end_message_id, 13)
        self.store.save(plan.pending[0], "new segment", "llm")
        self.assertEqual([s.summary for s in self.store.load(8).segments], ["new segment"])
        with self.assertRaises(ValueError):
            self.store.load(-1)
        with self.assertRaises(ValueError):
            MemorySegmentStore(self.db, 1, 1, segment_size=0)

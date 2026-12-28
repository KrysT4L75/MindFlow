import unittest
from types import SimpleNamespace

from app.schemas.dtos import AiMessage
from app.services.memory import compact_history_for_prompt, split_history_for_prompt, summarize_history_for_memory


def settings(**overrides):
    values = {
        "memory_compaction_enabled": True,
        "memory_compaction_recent_messages": 4,
        "memory_summary_max_chars": 220,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class MemoryCompactionTests(unittest.TestCase):
    def test_compaction_keeps_recent_messages_and_adds_internal_summary(self):
        history = [AiMessage(role="user" if i % 2 == 0 else "assistant", content=f"第{i}条消息 13800138000") for i in range(10)]

        compacted, brief = compact_history_for_prompt(history, settings(), "我最近还是睡不着")

        self.assertEqual(compacted[0].role, "system")
        self.assertIn("历史摘要", compacted[0].content)
        self.assertEqual(len(compacted), 5)
        self.assertTrue(compacted[-1].content.startswith("第9条消息"))
        self.assertNotIn("13800138000", brief)
        self.assertIn("[已脱敏]", brief)
        self.assertNotIn("我最近还是睡不着", brief)
        self.assertNotIn("第6条消息", brief)
        self.assertIn("第0条消息", brief)
        self.assertIn("第5条消息", brief)

    def test_compaction_can_be_disabled(self):
        history = [AiMessage(role="user", content=f"历史{i}") for i in range(10)]

        compacted, brief = compact_history_for_prompt(history, settings(memory_compaction_enabled=False), "")

        self.assertEqual(compacted, history)
        self.assertEqual(brief, "无相关历史记忆。")

    def test_split_has_no_gaps_or_overlap_and_preserves_roles_and_whitespace(self):
        config = settings(memory_compaction_recent_messages=8, chat_history_limit=2)
        for count in (0, 1, 4, 5, 8, 9, 20, 40):
            with self.subTest(count=count):
                history = [
                    AiMessage(role="user" if i % 2 == 0 else "assistant", content=f" {i}\n  原文 ")
                    for i in range(count)
                ]
                window = split_history_for_prompt(history, config)
                self.assertEqual(window.older, history[:-8])
                self.assertEqual(window.recent, history[-8:])
                compacted, brief = compact_history_for_prompt(window, config, semantic_brief="只保留此摘要")
                self.assertEqual([m for m in compacted if m.role != "system"], history[-8:])
                self.assertEqual(len(compacted), min(count, 8) + int(count > 8))
                self.assertEqual(brief, "只保留此摘要" if count > 8 else "无相关历史记忆。")

    def test_lightweight_inherits_the_shared_window_unless_overridden(self):
        history = [AiMessage(role="user", content=str(i)) for i in range(10)]
        self.assertEqual(split_history_for_prompt(history, settings(), lightweight=True).recent, history[-4:])
        config = settings(lightweight_chat_history_messages=6)
        self.assertEqual(split_history_for_prompt(history, config, lightweight=True).older, history[:4])
        self.assertEqual(split_history_for_prompt(history, config).older, history[:6])

    def test_summary_is_bounded(self):
        history = [AiMessage(role="user", content="压力" * 200)]

        brief = summarize_history_for_memory(history, max_chars=80)

        self.assertLessEqual(len(brief), 80)


if __name__ == "__main__":
    unittest.main()

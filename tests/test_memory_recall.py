import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.autonomous import ContextAgent, ResponseAgent
from app.agents.events import AgentTask, CollaborationBlackboard
from app.core.config import Settings
from app.core.database import Base
from app.models.entities import ChatMemorySegment, ChatMessage, ChatSession, UserAccount
from app.schemas.dtos import AiMessage
from app.services.memory_index import MemoryIndex
from app.services.memory_recall import recall_segments


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            ChatMemorySegment(id=i, ordinal=i - 1, user_id=1, session_id=1, summary=f"S{i}")
            for i in range(1, 7)
        ]
        self.settings = Settings(_env_file=None, knowledge_vector_enabled=True)

    def select(self, rows):
        hits = recall_segments(rows, user_id=1, session_id=1, query="旧问题", settings=self.settings)
        return [(hit.row.id, hit.reason) for hit in hits]

    @patch.object(MemoryIndex, "search")
    def test_all_through_four_then_only_rank_older_candidates(self, search):
        for count in range(5):
            self.assertEqual(self.select(self.rows[:count]), [(i + 1, "all") for i in range(count)])
        search.assert_not_called()
        search.return_value = [3, 1]
        self.assertEqual(self.select(self.rows[:5]), [(1, "semantic"), (3, "semantic"), (4, "recent"), (5, "recent")])
        search.assert_called_once_with(user_id=1, session_id=1, query="旧问题", candidates={1: "S1", 2: "S2", 3: "S3"}, k=2)

    @patch.object(MemoryIndex, "search")
    def test_partial_and_invalid_hits_fill_by_time_without_duplicates(self, search):
        other = ChatMemorySegment(id=7, ordinal=8, user_id=2, session_id=2, summary="别人的消息")
        search.return_value = [6, 7, 1, 1, 77]
        self.assertEqual(self.select([other, *reversed(self.rows)]),
                         [(1, "semantic"), (4, "fallback"), (5, "recent"), (6, "recent")])
        self.assertNotIn(7, search.call_args.kwargs["candidates"])
        search.return_value = []
        expected = [(3, "fallback"), (4, "fallback"), (5, "recent"), (6, "recent")]
        self.assertEqual(self.select(self.rows), expected)
        self.settings.knowledge_vector_enabled = False
        self.assertEqual(self.select(self.rows), expected)
        self.assertEqual(search.call_count, 2)

    @patch.object(MemoryIndex, "search")
    def test_configurable_budgets(self, search):
        self.settings.memory_recall_top_k = 1
        self.assertEqual(self.select(self.rows), [(6, "recent")])
        search.assert_not_called()
        self.settings.memory_recall_recent_segments = 0
        search.return_value = [2, 3]
        self.assertEqual(self.select(self.rows), [(2, "semantic")])


class SegmentedPromptTests(unittest.TestCase):
    topics = [
        "父母不同意我直接就业，坚持要我继续读研究生。",
        "和家人讨论毕业后先工作还是继续升学，双方还没有谈拢。",
        "我正在学习 Python，想对列表进行排序。",
        "周末和朋友一起去打羽毛球。",
        "宿舍里有人晚上大声打游戏。",
        "我想换成周三下午的游泳课。",
    ]

    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        db = Session(engine, autoflush=False)
        self.addCleanup(db.close)
        user = UserAccount(username="student", display_name="学生", password_hash="test")
        session = ChatSession(public_id="session", user=user, title="对话")
        db.add_all([user, session])
        db.commit()
        self.settings = Settings(
            _env_file=None, ai_provider="mock", knowledge_vector_enabled=False,
            redis_memory_max_messages=20, memory_embedding_provider="onnx",
        )
        self.client = Mock()
        self.services = SimpleNamespace(
            settings=self.settings, db=db, user=user, session=session, session_public_id=session.public_id,
            display_name=user.display_name, memory=Mock(), private_memory=Mock(), knowledge=Mock(),
            model_registry=SimpleNamespace(client_for=lambda _: self.client),
        )
        self.services.private_memory.load.return_value = []
        self.services.knowledge.retrieve.return_value = []
        self.history = []

    def turn(self, count, response, question="请继续上次的话题", cached=20):
        db = self.services.db
        for i in range(len(self.history), count):
            m = AiMessage(role="assistant" if i % 2 else "user", content=f"M[{i + 1}]")
            self.history.append(m)
            db.add(ChatMessage(session_id=self.services.session.id, user_id=self.services.user.id,
                               role=m.role.upper(), content=m.content))
        db.commit()
        self.services.memory.load_recent.return_value = self.history[-cached:]
        self.client.complete.reset_mock()
        self.client.complete.side_effect = [response if isinstance(response, Exception) else json.dumps(response)]
        board = CollaborationBlackboard(turn_id="t", user_input=question, model_input=question)
        task = AgentTask(id="context", title="Context")
        context = ContextAgent(self.services).act(task, board).artifacts[0]
        result = ResponseAgent(self.services).act(task, board.add_artifact(context)).artifacts[0]
        prompt = result.payload["messages"]
        self.assertEqual(prompt[-9:-1], self.history[-8:])
        self.assertEqual(prompt[-1].content, question)
        self.assertEqual(sum(m.content.count(context.payload["memoryBrief"]) for m in prompt), 1)
        self.assertLessEqual(self.client.complete.call_count, 1)
        db.commit()
        return context.payload

    def request(self):
        return json.loads(self.client.complete.call_args.args[0][-1].content)

    def test_rollover_raw_retry_and_reuse_at_exact_boundary(self):
        first = self.turn(20, TimeoutError())
        self.assertEqual(first["summarySource"], "rules")
        first_id = first["recalledSegments"][0]["segmentId"]
        second = self.turn(22, {"segmentBrief": "S1", "memoryBrief": "T1"}, cached=2)
        self.assertEqual(self.request()["segmentHistory"], [m.model_dump() for m in self.history[:12]])
        self.assertEqual(self.request()["olderHistory"], [m.model_dump() for m in self.history[12:14]])
        self.assertEqual(first_id, second["recalledSegments"][0]["segmentId"])
        self.assertIn("S1", second["memoryBrief"])
        self.assertIn("T1", second["memoryBrief"])
        third = self.turn(32, {"memoryBrief": "S2", "knowledgeQuery": "考试"}, question="我很焦虑")
        self.assertEqual(self.request()["olderHistory"], [m.model_dump() for m in self.history[12:24]])
        self.assertNotIn("S1", str(self.request()))
        self.assertEqual(third["tailMessageCount"], 0)
        self.assertNotIn("T1", third["memoryBrief"])
        same = self.turn(32, {})
        self.client.complete.assert_not_called()
        self.assertEqual(same["memoryBrief"], third["memoryBrief"])
        self.assertEqual(self.services.db.query(ChatMemorySegment).count(), 2)

    def test_long_legacy_session_bounds_model_work_and_recovers_one_block_at_a_time(self):
        first = self.turn(82, {"memoryBrief": "本轮零散摘要", "segmentBrief": "最后一段"})
        self.assertEqual(first["segmentCount"], 6)
        self.assertEqual(first["tailMessageCount"], 2)
        self.assertEqual(len(self.request()["segmentHistory"]), 12)
        self.assertEqual(len(self.request()["olderHistory"]), 2)
        self.assertEqual([s["ordinal"] for s in first["recalledSegments"]], [2, 3, 4, 5])
        self.assertIn("最后一段", first["memoryBrief"])
        self.assertIn("本轮零散摘要", first["memoryBrief"])
        self.turn(84, {"segmentBrief": "补第一段", "memoryBrief": "新零散摘要"})
        self.assertEqual(self.request()["segmentHistory"][0]["content"], "M[1]")
        rows = self.services.db.query(ChatMemorySegment).order_by(ChatMemorySegment.ordinal).all()
        self.assertEqual([s.summary_source for s in rows], ["llm", "rules", "rules", "rules", "rules", "llm"])

    def test_local_chinese_embeddings_recover_old_topic_alongside_newest_segments(self):
        path = self.settings.project_root / self.settings.memory_onnx_dir
        if not (path / "model_quantized.onnx").is_file():
            self.skipTest("Install the local BGE model to run the Chinese retrieval smoke test")
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
        collection = client.create_collection(
            name=f"recall_{uuid4().hex}", embedding_function=None, metadata={"hnsw:space": "cosine"},
        )
        self.addCleanup(client.delete_collection, collection.name)
        with patch.object(MemoryIndex, "_collection", return_value=collection):
            for i, topic in enumerate(self.topics, 1):
                self.turn(i * 12 + 8, {"memoryBrief": topic})
            self.settings.knowledge_vector_enabled = True
            payload = self.turn(82, {"memoryBrief": "这周要交作业。"}, question="爸妈又在催我考研，我还是想毕业就找工作")
        hits = payload["recalledSegments"]
        self.assertEqual([hit["ordinal"] for hit in hits], [0, 1, 4, 5])
        self.assertEqual([hit["reason"] for hit in hits], ["semantic", "semantic", "recent", "recent"])
        self.assertEqual(collection.count(), 4)
        self.assertNotIn("Python", payload["memoryBrief"])
        self.assertIn("这周要交作业", payload["memoryBrief"])
        self.services.knowledge.retrieve.assert_not_called()

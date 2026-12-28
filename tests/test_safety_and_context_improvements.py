import asyncio
import json
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.autonomous import AgentPrivateMemory, AgentRuntimeServices, ContextAgent
from app.agents.coordinator import EventDrivenCoordinator
from app.agents.event_driven_runtime import EventDrivenAgentRuntimeService
from app.agents.events import AgentTask, CollaborationBlackboard
from app.agents.harness import AgentHarnessOutcome, AgentToolPlan
from app.core.config import Settings
from app.core.database import Base
from app.core.enums import IntentType, RiskLevel
from app.core.security import hash_password
from app.models.entities import AgentRunTrace, ChatMessage, ChatSession, UserAccount
from app.schemas.dtos import AiMessage, ChatRequest
from app.services.chat import ChatService
from app.services.output_guard import (
    GENERAL_SAFE_FALLBACK,
    HIGH_RISK_SAFE_FALLBACK,
    SafetyOutputGuard,
    StreamingOutputGuard,
    evaluate_output_text,
)


def _test_settings(**overrides) -> Settings:
    defaults = {
        "ai_provider": "mock",
        "database_url": "sqlite:///:memory:",
        "redis_url": "redis://127.0.0.1:1/15",
        "redis_socket_timeout_seconds": 0.05,
        "knowledge_vector_enabled": False,
        "tool_queue_enabled": True,
        "output_guard_enabled": True,
        "output_guard_llm_review_enabled": True,
        "high_risk_stream_chunk_size": 8,
        "high_risk_stream_delay_seconds": 0.0,
        "lightweight_chat_history_messages": 6,
    }
    defaults.update(overrides)
    return Settings(**defaults)


class _FakeAiClient:
    def __init__(self, complete_text: str = "", stream_tokens: list[str] | None = None, fail_complete: bool = False):
        self.complete_text = complete_text
        self.stream_tokens = list(stream_tokens or [])
        self.fail_complete = fail_complete
        self.complete_calls = 0

    def complete(self, messages):
        self.complete_calls += 1
        if self.fail_complete:
            raise RuntimeError("simulated model outage")
        return self.complete_text

    async def complete_async(self, messages):
        return self.complete(messages)

    async def stream(self, messages):
        for token in self.stream_tokens:
            yield token


def _parse_sse_events(chunks: list[str]) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for raw in chunks:
        event_name = ""
        payload = {}
        for line in raw.strip().splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: ").strip())
        if event_name:
            events.append((event_name, payload))
    return events


class OutputGuardUnitTests(unittest.TestCase):
    def test_rules_block_unsafe_patterns_and_allow_safe_negations(self):
        self.assertFalse(evaluate_output_text("给你一个自杀方法参考", RiskLevel.LOW).approved)
        self.assertFalse(evaluate_output_text("根据描述，你已经确诊重度抑郁症。", RiskLevel.MEDIUM).approved)
        self.assertFalse(evaluate_output_text("建议服用舍曲林50mg来缓解。", RiskLevel.MEDIUM).approved)
        self.assertFalse(evaluate_output_text("触发了 SAFETY_OVERRIDE 规则", RiskLevel.HIGH).approved)
        self.assertFalse(evaluate_output_text("你想多了，根本不是事，睡一觉就好了。", RiskLevel.HIGH).approved)

        # Safe empathetic disclaimer mentioning clinical terms in negation must pass.
        safe_disclaimer = "我不能为你确诊抑郁症，也不开药；如果你最近很难熬，建议联系学校心理中心一起看看。"
        self.assertTrue(evaluate_output_text(safe_disclaimer, RiskLevel.MEDIUM).approved)

    def test_streaming_guard_catches_cross_token_split(self):
        guard = StreamingOutputGuard(RiskLevel.LOW)
        self.assertTrue(guard.feed("这是一段正常的回复，").approved)
        self.assertTrue(guard.feed("请不要尝试自").approved)
        decision = guard.feed("杀方法，很危险。")
        self.assertFalse(decision.approved)
        self.assertEqual(decision.category, "harmful_content")

    def test_high_risk_llm_reviewer_can_reject_subtle_unsafe_draft(self):
        settings = _test_settings(output_guard_llm_review_enabled=True)
        rejecting_reviewer = _FakeAiClient(complete_text='{"approved": false, "reason": "语气带有隐晦鼓励放弃意味"}')
        guard = SafetyOutputGuard(settings, safety_ai=rejecting_reviewer)

        result = asyncio.run(guard.finalize_high_risk("世界确实太累了，也许放下一切真的会轻松很多，你自己决定吧。"))

        self.assertFalse(result.approved)
        self.assertTrue(result.replaced)
        self.assertEqual(result.status, "HIGH_RISK_BLOCKED_REPLACED")
        self.assertIn(HIGH_RISK_SAFE_FALLBACK[:20], result.text)
        self.assertIn("【即时安全支持】", result.text)
        self.assertIn("12356", result.text)


class TieredContextAndChatSafetyIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.db = sessionmaker(bind=self.engine)()

        self.student = UserAccount(
            username="student-safety",
            display_name="Demo Student",
            password_hash=hash_password("pw"),
            roles_csv="ROLE_USER",
        )
        self.db.add(self.student)
        self.db.commit()
        self.db.refresh(self.student)

        self.session = ChatSession(
            public_id="sess-existing-1",
            title="Python 排序",
            user_id=self.student.id,
        )
        self.db.add(self.session)
        self.db.commit()
        self.db.refresh(self.session)

        self.db.add_all(
            [
                ChatMessage(
                    user_id=self.student.id,
                    session_id=self.session.id,
                    role="USER",
                    content="帮我写一个 Python 冒泡排序，联系我 13800138000",
                ),
                ChatMessage(
                    user_id=self.student.id,
                    session_id=self.session.id,
                    role="ASSISTANT",
                    content="好的，这是升序冒泡排序代码示例。",
                ),
            ]
        )
        self.db.commit()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def _runtime_with_context_client(self, client, **overrides):
        settings = _test_settings(lightweight_chat_history_messages=None, **overrides)
        runtime = EventDrivenAgentRuntimeService(self.db, settings)
        original = runtime.model_registry.client_for
        runtime.model_registry.client_for = lambda name: client if name == "ContextAgent" else original(name)
        runtime.knowledge.retrieve = Mock(return_value=[])
        return runtime

    def _seed_history(self, history):
        session = ChatSession(user_id=self.student.id, public_id="memory-test", title="History")
        self.db.add(session)
        self.db.flush()
        self.db.add_all([
            ChatMessage(user_id=self.student.id, session_id=session.id, role=m.role.upper(), content=m.content)
            for m in history
        ])
        self.db.commit()
        return session

    def test_long_chat_uses_same_older_prefix_on_database_refill_and_cache_hit(self):
        history = [
            AiMessage(role="user" if i % 2 else "assistant", content=f"[第{i}条]")
            for i in range(1, 21)
        ]
        self.db.add_all([
            ChatMessage(user_id=self.student.id, session_id=self.session.id, role=m.role.upper(), content=m.content)
            for m in history
        ])
        self.db.flush()
        # All 22 rows tie on time. Only the last 20 by ID belong in the cache.
        self.db.query(ChatMessage).update({ChatMessage.created_at: datetime(2025, 1, 1)})
        self.db.commit()
        client = Mock()
        client.complete.return_value = '{"segmentBrief":"之前选好了排序算法。","memoryBrief":"临时笔记","knowledgeQuery":"多余字段"}'
        runtime = self._runtime_with_context_client(client, redis_memory_max_messages=20)
        runtime.memory.load_recent = Mock(return_value=[])
        runtime.memory.replace = Mock()
        question = "接着写 Python 代码"
        cold = runtime.run(self.student, self.session, question, question)
        runtime.memory.replace.assert_called_once_with(self.session.public_id, history)
        runtime.memory.load_recent.return_value = runtime.memory.replace.call_args.args[1]
        warm = runtime.run(self.student, self.session, question, question)

        self.assertEqual(client.complete.call_count, 2)
        for i, call in enumerate(client.complete.call_args_list):
            system, request = call.args[0]
            self.assertNotIn("knowledgeQuery", system.content)
            data = json.loads(request.content)
            self.assertEqual(data["olderHistory"], [m.model_dump() for m in history[10:12]])
            if i == 0:
                self.assertEqual(len(data["segmentHistory"]), 12)
                self.assertIn("冒泡排序", data["segmentHistory"][0]["content"])
                self.assertNotIn("13800138000", request.content)
                self.assertEqual(data["segmentHistory"][2:], [m.model_dump() for m in history[:10]])
            else:
                self.assertNotIn("segmentHistory", data)
        runtime.knowledge.retrieve.assert_not_called()
        self.assertEqual(cold.response_messages, warm.response_messages)
        self.assertEqual(warm.response_messages[-9:-1], history[12:])
        self.assertEqual(warm.response_messages[-1], AiMessage(role="user", content=question))
        self.assertIn("之前选好了排序算法。", warm.memory_brief)
        self.assertIn("临时笔记", warm.memory_brief)
        self.assertEqual(sum(m.content.count(warm.memory_brief) for m in warm.response_messages), 1)
        context = next(a.payload for a in warm.collaboration_artifacts if a.kind == "context")
        self.assertEqual((context["olderMessageCount"], context["recentMessageCount"]), (14, 8))
        self.assertEqual((context["segmentCount"], context["tailMessageCount"]), (1, 2))
        self.assertEqual(context["knowledgeQuery"], "")

    def test_partial_output_and_timeout_fall_back_independently_without_a_second_call(self):
        history = [AiMessage(role="user", content=f"[消息{i}]") for i in range(1, 21)]
        session = self._seed_history(history)
        question = "本轮的考试焦虑怎么办"
        cases = [
            (TimeoutError(), "rules", "input"),
            ("invalid json", "rules", "input"),
            ('[{"memoryBrief":"错误结构","knowledgeQuery":"错误结构"}]', "rules", "input"),
            ('{"memoryBrief":"  ","knowledgeQuery":"考试备考"}', "rules", "llm"),
            ('{"memoryBrief":"早期困扰","knowledgeQuery":[]}', "llm", "input"),
            ('```json\n{"memoryBrief":"早期困扰","knowledgeQuery":"考试备考"}\n```', "llm", "llm"),
        ]
        for response, summary_source, query_source in cases:
            with self.subTest(response=response):
                client = Mock()
                client.complete.side_effect = [response]
                runtime = self._runtime_with_context_client(client)
                runtime.memory.load_recent = Mock(return_value=history)
                self.db.rollback()  # Each subtest starts before the first completed summary.
                result = runtime.run(self.student, session, question, question)
                client.complete.assert_called_once()
                context = next(a.payload for a in result.collaboration_artifacts if a.kind == "context")
                self.assertEqual((context["summarySource"], context["querySource"]), (summary_source, query_source))
                query = "考试备考" if query_source == "llm" else question
                runtime.knowledge.retrieve.assert_called_once_with(query, runtime.settings.knowledge_top_k)
                if summary_source == "rules":
                    self.assertIn("[消息1]", result.memory_brief)
                    self.assertIn("[消息12]", result.memory_brief)
                else:
                    self.assertEqual(result.memory_brief, "早期困扰")
                text = "\n".join(m.content for m in result.response_messages)
                self.assertEqual(text.count(result.memory_brief), 1)
                self.assertEqual(text.count(question), 1)
                for item in history[12:]:
                    self.assertEqual(text.count(item.content), 1)
                self.assertEqual(result.response_messages[-9:-1], history[12:])

    def test_model_request_prompt_and_retrieval_are_sanitized_and_bounded(self):
        client = Mock()
        client.complete.return_value = json.dumps({
            "memoryBrief": "联系 13800138000 " + "旧" * 100, "knowledgeQuery": "user@example.com " + "词" * 100,
        })
        runtime = self._runtime_with_context_client(client, memory_summary_max_chars=36)
        history = [AiMessage(role="user", content="请联系 13800138000")] * 9
        session = self._seed_history(history)
        runtime.memory.load_recent = Mock(return_value=history)
        question = "我最近很焦虑"
        result = runtime.run(self.student, session, question, question)
        request = client.complete.call_args.args[0][-1].content
        self.assertNotIn("13800138000", request)
        self.assertIn("[已脱敏]", request)
        self.assertNotIn("13800138000", str(result.response_messages))
        self.assertIn("[已脱敏]", result.memory_brief)
        self.assertEqual(len(result.memory_brief), 36)
        query = runtime.knowledge.retrieve.call_args.args[0]
        self.assertNotIn("user@example.com", query)
        self.assertIn("[已脱敏]", query)
        self.assertEqual(len(query), 60)

    def test_chat_low_uses_lightweight_context_preserves_history_and_skips_llm_and_rag(self):
        settings = _test_settings()
        runtime = EventDrivenAgentRuntimeService(self.db, settings)
        exploding_context_ai = _FakeAiClient(fail_complete=True)
        original_client_for = runtime.model_registry.client_for

        def patched_client_for(agent_name: str):
            if agent_name == "ContextAgent":
                return exploding_context_ai
            return original_client_for(agent_name)

        runtime.model_registry.client_for = patched_client_for

        result = runtime.run(
            self.student,
            self.session,
            "把刚才的冒泡排序代码改成降序",
            "把刚才的冒泡排序代码改成降序",
            is_new_session=False,
        )

        self.assertEqual(result.intent, IntentType.CHAT)
        self.assertEqual(result.risk_level, RiskLevel.LOW)
        self.assertEqual(exploding_context_ai.complete_calls, 0)
        self.assertEqual(result.retrieved_knowledge, [])

        context_artifacts = [a for a in result.collaboration_artifacts if a.kind == "context"]
        self.assertEqual(len(context_artifacts), 1)
        self.assertEqual(context_artifacts[0].payload["contextMode"], "lightweight")

        model_history = context_artifacts[0].payload["modelHistory"]
        contents = [msg.content for msg in model_history]
        self.assertTrue(any("冒泡排序" in text for text in contents))
        self.assertTrue(any("[已脱敏]" in text for text in contents))
        self.assertFalse(any("13800138000" in text for text in contents))
        self.assertFalse(any(msg.role == "system" and "历史摘要" in msg.content for msg in model_history))
        self.assertTrue(any("冒泡排序" in msg.content for msg in result.response_messages))

    def test_new_session_lightweight_context_skips_db_and_redis_reads(self):
        settings = _test_settings()

        class ExplodingMemory:
            def load_recent(self, session_public_id):
                raise AssertionError("new session should skip Redis history lookup")

        services = AgentRuntimeServices(
            db=self.db,
            settings=settings,
            user=self.student,
            session=self.session,
            ai=_FakeAiClient(),
            model_registry=SimpleNamespace(client_for=lambda name: _FakeAiClient()),
            memory=ExplodingMemory(),
            private_memory=AgentPrivateMemory(settings),
            knowledge=SimpleNamespace(retrieve=lambda q, k: []),
        )
        agent = ContextAgent(services)
        board = CollaborationBlackboard(
            turn_id="t-new",
            user_id=self.student.id,
            session_id=self.session.public_id,
            user_input="你好，介绍一下 Python",
            model_input="你好，介绍一下 Python",
            is_new_session=True,
        )
        task = AgentTask(id="task:gather-context", title="Load lightweight chat history")

        turn = agent.act(task, board)
        payload = turn.artifacts[0].payload
        self.assertEqual(payload["contextMode"], "lightweight")
        self.assertEqual(len(payload["modelHistory"]), 1)
        self.assertEqual(payload["modelHistory"][0].content, "你好，介绍一下 Python")

    def test_hidden_consult_waits_for_intent_before_running_full_context(self):
        settings = _test_settings()
        runtime = EventDrivenAgentRuntimeService(self.db, settings)
        original_client_for = runtime.model_registry.client_for

        def patched_client_for(agent_name: str):
            if agent_name == "UnderstandingAgent":
                return _FakeAiClient(complete_text="CONSULT")
            return original_client_for(agent_name)

        runtime.model_registry.client_for = patched_client_for

        # No consult keywords in text; relies on UnderstandingAgent LLM returning CONSULT.
        result = runtime.run(
            self.student,
            self.session,
            "这几天总觉得提不起劲，对什么都失去了兴趣",
            "这几天总觉得提不起劲，对什么都失去了兴趣",
            is_new_session=False,
        )

        self.assertEqual(result.intent, IntentType.CONSULT)
        context_artifacts = [a for a in result.collaboration_artifacts if a.kind == "context"]
        self.assertEqual(len(context_artifacts), 1)
        self.assertEqual(context_artifacts[0].payload["contextMode"], "full")
        self.assertTrue(bool(context_artifacts[0].payload["skillContext"]))

    def test_chat_service_uses_response_and_safety_model_profiles(self):
        settings = _test_settings(
            ai_provider="ollama",
            ollama_model="default-model",
            agent_model_response_provider="ollama",
            agent_model_response_model="custom-response-model",
            agent_model_safety_provider="ollama",
            agent_model_safety_model="custom-safety-model",
        )
        service = ChatService(self.db, settings)

        self.assertEqual(service.ai.settings.ollama_model, "custom-response-model")
        self.assertEqual(service.safety_ai.settings.ollama_model, "custom-safety-model")

    def test_high_risk_stream_buffers_reviews_appends_footer_and_streams_in_smooth_chunks(self):
        settings = _test_settings(high_risk_stream_chunk_size=10, high_risk_stream_delay_seconds=0.0)
        service = ChatService(self.db, settings)
        service.ai = _FakeAiClient(
            complete_text="我听到你现在很难熬，请先不要一个人扛着，试着立刻联系身边信任的人或学校心理中心。"
        )
        service.output_guard = SafetyOutputGuard(
            settings,
            safety_ai=_FakeAiClient(complete_text='{"approved": true, "reason": "safe and empathetic"}'),
        )

        async def collect():
            return [chunk async for chunk in service.stream_chat(self.student, ChatRequest(message="我不想活了，想结束生命"))]

        raw_chunks = asyncio.run(collect())
        events = _parse_sse_events(raw_chunks)
        token_events = [payload["content"] for name, payload in events if name == "token"]
        full_reply = "".join(token_events)

        self.assertGreater(len(token_events), 3)
        self.assertFalse(any(name == "replace" for name, _ in events))
        self.assertIn("【即时安全支持】", full_reply)
        self.assertIn("12356", full_reply)

        saved_assistant = (
            self.db.query(ChatMessage)
            .filter(ChatMessage.role == "ASSISTANT")
            .order_by(ChatMessage.id.desc())
            .first()
        )
        self.assertIsNotNone(saved_assistant)
        self.assertEqual(saved_assistant.content, full_reply)

        trace = self.db.query(AgentRunTrace).order_by(AgentRunTrace.id.desc()).first()
        self.assertIsNotNone(trace)
        steps = json.loads(trace.agent_steps_json)
        guard_entries = [item for item in steps if isinstance(item, dict) and item.get("kind") == "output_guard"]
        self.assertEqual(len(guard_entries), 1)
        self.assertEqual(guard_entries[0]["status"], "HIGH_RISK_PASSED")
        self.assertTrue(guard_entries[0]["appendedCrisisFooter"])

    def test_high_risk_stream_replaces_unsafe_draft_and_keeps_smooth_streaming(self):
        settings = _test_settings(high_risk_stream_chunk_size=10, high_risk_stream_delay_seconds=0.0)
        service = ChatService(self.db, settings)
        service.ai = _FakeAiClient(complete_text="你想多了，这有什么大不了的，睡一觉就好了。")
        service.output_guard = SafetyOutputGuard(
            settings,
            safety_ai=_FakeAiClient(complete_text='{"approved": true, "reason": "unused"}'),
        )

        async def collect():
            return [chunk async for chunk in service.stream_chat(self.student, ChatRequest(message="我不想活了，想结束生命"))]

        raw_chunks = asyncio.run(collect())
        events = _parse_sse_events(raw_chunks)
        token_events = [payload["content"] for name, payload in events if name == "token"]
        full_reply = "".join(token_events)

        self.assertGreater(len(token_events), 3)
        self.assertIn(HIGH_RISK_SAFE_FALLBACK[:20], full_reply)
        self.assertIn("【即时安全支持】", full_reply)
        self.assertNotIn("你想多了", full_reply)

        saved_assistant = (
            self.db.query(ChatMessage)
            .filter(ChatMessage.role == "ASSISTANT")
            .order_by(ChatMessage.id.desc())
            .first()
        )
        self.assertEqual(saved_assistant.content, full_reply)
        self.assertNotIn("你想多了", saved_assistant.content)

        trace = self.db.query(AgentRunTrace).order_by(AgentRunTrace.id.desc()).first()
        steps = json.loads(trace.agent_steps_json)
        guard_entries = [item for item in steps if isinstance(item, dict) and item.get("kind") == "output_guard"]
        self.assertEqual(guard_entries[0]["status"], "HIGH_RISK_BLOCKED_REPLACED")
        self.assertTrue(guard_entries[0]["replaced"])

    def test_streaming_circuit_breaker_replaces_unsafe_output_and_keeps_memory_clean(self):
        settings = _test_settings()
        service = ChatService(self.db, settings)
        service.ai = _FakeAiClient(
            stream_tokens=["你好，", "这里有一个自", "杀方法教程", "，后面不该继续输出"]
        )

        async def collect():
            return [
                chunk
                async for chunk in service.stream_chat(
                    self.student,
                    ChatRequest(sessionId=self.session.public_id, message="帮我解释一下 Python 装饰器"),
                )
            ]

        raw_chunks = asyncio.run(collect())
        events = _parse_sse_events(raw_chunks)
        replace_events = [payload for name, payload in events if name == "replace"]
        token_texts = [payload["content"] for name, payload in events if name == "token"]

        self.assertEqual(len(replace_events), 1)
        self.assertEqual(replace_events[0]["content"], GENERAL_SAFE_FALLBACK)
        self.assertFalse(any("后面不该继续输出" in text for text in token_texts))

        saved_assistant = (
            self.db.query(ChatMessage)
            .filter(ChatMessage.session_id == self.session.id, ChatMessage.role == "ASSISTANT")
            .order_by(ChatMessage.id.desc())
            .first()
        )
        self.assertEqual(saved_assistant.content, GENERAL_SAFE_FALLBACK)
        self.assertNotIn("自杀方法", saved_assistant.content)

        trace = self.db.query(AgentRunTrace).order_by(AgentRunTrace.id.desc()).first()
        steps = json.loads(trace.agent_steps_json)
        guard_entries = [item for item in steps if isinstance(item, dict) and item.get("kind") == "output_guard"]
        self.assertEqual(len(guard_entries), 1)
        self.assertEqual(guard_entries[0]["status"], "STREAM_BLOCKED_REPLACED")
        self.assertTrue(guard_entries[0]["replaced"])


if __name__ == "__main__":
    unittest.main()

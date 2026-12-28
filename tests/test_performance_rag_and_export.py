import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from tempfile import TemporaryDirectory
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.autonomous import AgentPrivateMemory, AgentRuntimeServices, ContextAgent, ResponseAgent
from app.agents.coordinator import EventDrivenCoordinator
from app.agents.event_driven_runtime import EventDrivenAgentRuntimeService
from app.agents.events import (
    AgentArtifact,
    AgentEventType,
    AgentTask,
    AgentTurnResult,
    CollaborationBlackboard,
    TaskPriority,
)
from app.agents.registry import AgentCapability, AgentDecision, AgentProfile, AgentRegistry
from app.api.routes import router
from app.core.config import Settings
from app.core.database import Base, get_db
from app.core.enums import EmotionLabel, IntentType, RiskLevel, ToolJobKind, ToolJobStatus, ToolStatus
from app.core.security import hash_password
from app.models.entities import ChatMessage, ChatSession, KnowledgeChunk, PsychologicalReport, ToolJob, UserAccount
from app.schemas.dtos import AiMessage
from app.services.ai import AiClient
from app.services.memory import RedisShortTermMemoryStore
from app.services.tool_queue import ToolQueueWorker
from app.services.knowledge import KnowledgeService, SearchResult, _BM25_INDEX_CACHE, bm25_scores, chunk_text
from app.services.reranker import PluggableReranker
from app.services.tools import ToolOrchestrationService


def _settings(**overrides) -> Settings:
    defaults = {
        "ai_provider": "mock",
        "database_url": "sqlite:///:memory:",
        "redis_url": "redis://127.0.0.1:1/15",
        "redis_socket_timeout_seconds": 0.05,
        "knowledge_vector_enabled": False,
        "reranker_provider": "heuristic",
        "excel_ledger_mode": "database",
    }
    defaults.update(overrides)
    return Settings(**defaults)


class _SlowParallelAgent:
    thread_safe_act = True

    def __init__(self, name: str, capability: AgentCapability, confidence: float, barrier: threading.Barrier):
        self.profile = AgentProfile(name=name, capabilities=frozenset({capability}))
        self.confidence = confidence
        self.barrier = barrier

    def decide(self, task, board):
        return AgentDecision(True, self.confidence, f"{self.profile.name} claims")

    def act(self, task, board):
        self.barrier.wait(timeout=5)
        kind = "intent" if self.profile.name == "FastUnderstanding" else "risk"
        payload = {"intent": "CHAT"} if kind == "intent" else {"risk": "LOW"}
        return AgentTurnResult(
            artifacts=(
                AgentArtifact(
                    id=f"{self.profile.name}:{kind}",
                    owner=self.profile.name,
                    kind=kind,
                    payload=payload,
                    task_id=task.id,
                ),
            )
        )


class ParallelCoordinatorAndContextMergeTests(unittest.TestCase):
    def test_parallel_round_runs_thread_safe_agents_concurrently_with_deterministic_order(self):
        settings = SimpleNamespace(
            agent_max_rounds=1,
            agent_max_claims_per_round=4,
            agent_max_claims_per_agent=1,
            agent_final_acceptance_min_confidence=0.6,
            agent_parallel_round_execution=True,
        )
        coordinator_agent = SimpleNamespace(
            name="CoordinatorAgent",
            root_task=lambda board: AgentTask(
                id="task:root",
                title="Resolve",
                description=board.user_input,
                priority=TaskPriority.NORMAL,
                metadata={"kind": "root"},
            ),
            remember_acceptance=lambda artifact_id, reason: None,
        )
        barrier = threading.Barrier(2)
        registry = AgentRegistry([
            _SlowParallelAgent("FastUnderstanding", AgentCapability.UNDERSTANDING, 0.80, barrier=barrier),
            _SlowParallelAgent("FastSafety", AgentCapability.SAFETY, 0.90, barrier=barrier),
        ])
        board = CollaborationBlackboard(turn_id="t-par", user_input="hello", model_input="hello")

        # Both agents must enter act() before either may finish, independent of machine speed.
        result = EventDrivenCoordinator(registry, coordinator_agent, settings).run(board)
        published_actors = [e.actor for e in result.events if e.type == AgentEventType.ARTIFACT_PUBLISHED]
        self.assertEqual(published_actors, ["FastSafety", "FastUnderstanding"])

    def test_context_agent_short_history_and_long_history_each_use_at_most_one_llm_call(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        try:
            user = UserAccount(username="u1", display_name="U1", password_hash=hash_password("pw"), roles_csv="ROLE_USER")
            db.add(user)
            db.commit()
            session = ChatSession(public_id="sess-merge", title="stress", user_id=user.id)
            db.add(session)
            db.commit()

            # Short history needs a query only. Even a spurious summary must be ignored.
            short_ai = Mock()
            short_ai.complete.return_value = json.dumps({"knowledgeQuery": "期末 考试 失眠 压力", "memoryBrief": "多余摘要"})
            short_history = [
                AiMessage(role="user", content="最近考试压力大"),
                AiMessage(role="assistant", content="我听到你压力很大"),
            ]
            db.add_all([
                ChatMessage(user_id=user.id, session_id=session.id, role=m.role.upper(), content=m.content)
                for m in short_history
            ])
            db.commit()
            settings = _settings()
            services = AgentRuntimeServices(
                db=db,
                settings=settings,
                user=user,
                session=session,
                ai=short_ai,
                model_registry=SimpleNamespace(client_for=lambda name: short_ai),
                memory=SimpleNamespace(load_recent=lambda sid: short_history),
                private_memory=AgentPrivateMemory(settings),
                knowledge=SimpleNamespace(retrieve=lambda q, k: []),
            )
            agent = ContextAgent(services)
            board = CollaborationBlackboard(
                turn_id="t-short",
                user_id=user.id,
                session_id=session.public_id,
                user_input="昨晚又失眠了很焦虑",
                model_input="昨晚又失眠了很焦虑",
            )
            turn_short = agent.act(AgentTask(id="task:gather-context", title="Gather"), board)
            short_ai.complete.assert_called_once()
            self.assertNotIn("memoryBrief", short_ai.complete.call_args.args[0][0].content)
            self.assertEqual(turn_short.artifacts[0].payload["contextMode"], "full")
            self.assertEqual(turn_short.artifacts[0].payload["knowledgeQuery"], "期末 考试 失眠 压力")
            self.assertEqual(turn_short.artifacts[0].payload["summarySource"], "none")
            self.assertEqual(turn_short.artifacts[0].payload["modelHistory"][:-1], short_history)

            long_ai = Mock()
            long_ai.complete.return_value = json.dumps({"memoryBrief": "持续备考压力与连续失眠。", "knowledgeQuery": "考试焦虑 失眠 应对"})
            long_history = short_history + [
                AiMessage(role="user" if i % 2 else "assistant", content=f"历史消息[{i}]") for i in range(3, 21)
            ]
            db.add_all([
                ChatMessage(user_id=user.id, session_id=session.id, role=m.role.upper(), content=m.content)
                for m in long_history[2:]
            ])
            db.commit()
            services.model_registry = SimpleNamespace(client_for=lambda name: long_ai)
            services.memory = SimpleNamespace(load_recent=lambda sid: long_history)
            services.knowledge = Mock()
            services.knowledge.retrieve.return_value = [SearchResult(1, "sleep", "检索证据样本", 1.0)]
            with patch("app.services.memory.summarize_history_for_memory") as rules:
                context = agent.act(AgentTask(id="task:gather-context", title="Gather"), board).artifacts[0]
            rules.assert_not_called()
            long_ai.complete.assert_called_once()
            request = json.loads(long_ai.complete.call_args.args[0][-1].content)
            self.assertEqual(request["olderHistory"], [m.model_dump() for m in long_history[:12]])
            self.assertEqual(request["recentHistory"], [m.model_dump() for m in long_history[12:]])
            self.assertEqual(request["currentInput"], board.model_input)
            self.assertEqual(context.payload["memoryBrief"], "持续备考压力与连续失眠。")
            self.assertEqual(context.payload["knowledgeQuery"], "考试焦虑 失眠 应对")
            services.knowledge.retrieve.assert_called_once_with("考试焦虑 失眠 应对", settings.knowledge_top_k)

            reply = ResponseAgent(services).act(AgentTask(id="reply", title="Reply"), board.add_artifact(context))
            prompt = reply.artifacts[0].payload["messages"]
            self.assertEqual(prompt[-9:-1], long_history[12:])
            self.assertEqual(prompt[-1], AiMessage(role="user", content=board.model_input))
            text = "\n".join(m.content for m in prompt)
            self.assertEqual(text.count(context.payload["memoryBrief"]), 1)
            self.assertEqual(text.count(board.model_input), 1)
            self.assertIn("检索证据样本", text)
            self.assertIn("应用 skill", text)
            for index, message in enumerate(long_history):
                self.assertEqual(text.count(message.content), int(index >= 12))
        finally:
            db.close()
            engine.dispose()

    def test_context_boundary_mock_contract_and_malformed_output(self):
        # Exercise the cache-only compatibility path with no database service.
        ai = AiClient(_settings(memory_segments_enabled=False))
        services = SimpleNamespace(
            settings=ai.settings, model_registry=SimpleNamespace(client_for=lambda _: ai),
            private_memory=Mock(), knowledge=SimpleNamespace(retrieve=lambda q, k: []), memory=Mock(),
            session_public_id="mock",
        )
        agent = ContextAgent(services)
        task = AgentTask(id="context", title="Context")
        board = CollaborationBlackboard(turn_id="test", model_input="考试焦虑", user_input="考试焦虑")
        history = [AiMessage(role="user", content=f"作业{i}") for i in range(9)]
        with patch.object(ai, "complete", wraps=ai.complete) as complete:
            services.memory.load_recent.return_value = history[:8]
            short = agent.act(task, board).artifacts[0].payload
            self.assertEqual(short["summarySource"], "none")
            self.assertEqual(short["knowledgeQuery"], "考试焦虑")
            self.assertEqual(short["modelHistory"][:-1], history[:8])
            services.memory.load_recent.return_value = history
            long = agent.act(task, board).artifacts[0].payload
            self.assertEqual(long["memoryBrief"], "模拟摘要：作业0")
            self.assertEqual(long["knowledgeQuery"], "考试焦虑")
            self.assertEqual(long["modelHistory"][1:-1], history[1:])
            complete.return_value = '{"memoryBrief": ["wrong type"], "knowledgeQuery": {}}'
            failed = agent.act(task, board).artifacts[0].payload
            self.assertEqual(failed["memoryBrief"], "学生近期关注：作业0")
            self.assertEqual(failed["knowledgeQuery"], "考试焦虑")
            self.assertEqual((failed["summarySource"], failed["querySource"]), ("rules", "input"))
            self.assertEqual(complete.call_count, 3)

    def test_database_agent_stays_on_caller_and_results_preserve_order(self):
        caller = threading.get_ident()
        barrier = threading.Barrier(2)
        def act(task, board):
            barrier.wait(timeout=5)
            return threading.get_ident()
        coordinator = EventDrivenCoordinator(AgentRegistry([]), None, _settings())
        candidates = [(None, SimpleNamespace(agent=SimpleNamespace(act=act, thread_safe_act=v))) for v in (True, False)]
        worker_id, db_id = coordinator._execute_batch(candidates, CollaborationBlackboard(turn_id="parallel"))
        self.assertEqual(db_id, caller)
        self.assertNotEqual(worker_id, caller)

    def test_high_risk_proposal_waits_for_pending_context(self):
        agent = ResponseAgent(SimpleNamespace())
        board = CollaborationBlackboard(turn_id="pending", user_input="test")
        for key, value in (("risk", "HIGH"), ("intent", "RISK")):
            board = board.add_artifact(AgentArtifact(id=key, owner="agent", kind=key, payload={key: value}))
        task = AgentTask(id="reply", title="reply", required_capabilities=frozenset({AgentCapability.RESPONSE.value}))
        pending = AgentTask(id="gather", title="gather", required_capabilities=frozenset({AgentCapability.CONTEXT.value}))
        board = board.add_task(pending)
        self.assertFalse(agent.decide(task, board).claim)
        board = board.add_artifact(AgentArtifact(id="ctx", owner="agent", kind="context", payload={}))
        self.assertTrue(agent.decide(task, board).claim)

    def test_redis_failure_evicts_cached_client_and_cools_down(self):
        settings = _settings(redis_url="redis://example.invalid:10001")
        with patch("app.services.memory.import_module") as module, patch(
            "app.services.memory.time.monotonic", return_value=100.0
        ) as clock:
            factory = module.return_value.Redis.from_url
            first = RedisShortTermMemoryStore(settings)
            self.assertIs(RedisShortTermMemoryStore(settings).client, first.client)
            first.client.lrange.side_effect = TimeoutError("offline")
            self.assertEqual(first.load_recent("session"), [])
            self.assertIsNone(RedisShortTermMemoryStore(settings).client)
            self.assertEqual(factory.call_count, 1)
            clock.return_value = 116.0
            self.assertIsNotNone(RedisShortTermMemoryStore(settings).client)
            self.assertEqual(factory.call_count, 2)


class MarkdownChunkingAndRerankerTests(unittest.TestCase):
    def test_markdown_chunker_preserves_headings_clauses_and_section_boundaries(self):
        doc = """# 考试季心理支持

## 考前一周

考前一周建议做现实计划，分成高频重点和基础保分。

- 每天固定休息与吃饭，不靠通宵换安全感。
- 走神时用 10 分钟微番茄钟重新启动。

## 考前一天

考前一天重点是降低变量，准备证件和文具。
"""
        chunks = chunk_text(doc, size=220, overlap=32)

        self.assertGreaterEqual(len(chunks), 2)
        week_chunks = [c for c in chunks if "考前一周" in c]
        day_chunks = [c for c in chunks if "考前一天" in c]
        self.assertTrue(any(c.startswith("[考试季心理支持 > 考前一周]") for c in week_chunks))
        self.assertTrue(any(c.startswith("[考试季心理支持 > 考前一天]") for c in day_chunks))
        # Sections must never bleed into each other.
        self.assertFalse(any("考前一周建议" in c and "准备证件和文具" in c for c in chunks))

    def test_small_chunks_respect_total_size_and_do_not_repeat_a_final_partial_window(self):
        pieces = chunk_text("# " + "题" * 100 + "\n" + "文" * 41, size=40, overlap=64)
        self.assertTrue(all(len(piece) <= 40 for piece in pieces))
        self.assertEqual(len(pieces), 4)
        self.assertEqual(len(chunk_text("文" * 93, 50, 7)), 2)
        with self.assertRaises(ValueError):
            chunk_text("正文", 0, 0)

    def test_failed_vector_sync_is_retried(self):
        service = KnowledgeService(None, _settings())
        store = Mock(can_embed=True, persist_dir="test-vector-sync")
        service.vector_store = store
        store.count.return_value = 0
        store.sync_chunks.side_effect = RuntimeError("offline")
        rows = [KnowledgeChunk(id=1, content="test", embedding_json="[0.2]")]
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                service._ensure_vector_index(rows)
        self.assertEqual(store.sync_chunks.call_count, 2)

    def test_bm25_cache_returns_consistent_scores_and_tracks_updates(self):
        _BM25_INDEX_CACHE.clear()
        chunks = [
            KnowledgeChunk(id=1, source="a.md", source_index=0, content="[考试季 > 失眠]\n考前失眠可以用慢呼气放松。"),
            KnowledgeChunk(id=2, source="b.md", source_index=0, content="[人际关系]\n宿舍沟通冲突如何表达感受。"),
        ]
        first = bm25_scores("考前失眠怎么放松", chunks)
        cache_size_after_first = len(_BM25_INDEX_CACHE)
        second = bm25_scores("考前失眠怎么放松", chunks)

        self.assertEqual(first, second)
        self.assertGreater(first[1], first.get(2, 0.0))
        self.assertEqual(len(_BM25_INDEX_CACHE), cache_size_after_first)
        chunks[0].content = "新段落"
        self.assertNotIn(1, bm25_scores("考试失眠", chunks))

    def test_pluggable_reranker_skip_gate_api_rerank_and_fallback(self):
        settings = _settings(
            reranker_provider="api",
            reranker_base_url="https://api.siliconflow.cn/v1/rerank",
            reranker_api_key="test-key",
            reranker_model="BAAI/bge-reranker-v2-m3",
            reranker_skip_margin=0.25,
        )
        reranker = PluggableReranker(settings)
        decisive = [
            SearchResult(1, "a.md", "doc A", 0.95),
            SearchResult(2, "b.md", "doc B", 0.50),
        ]
        self.assertTrue(reranker.should_skip_external(decisive))

        ambiguous = [
            SearchResult(1, "a.md", "doc A", 0.72),
            SearchResult(2, "b.md", "doc B", 0.69),
        ]
        self.assertFalse(reranker.should_skip_external(ambiguous))

        fake_resp = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"results": [{"index": 1, "relevance_score": 0.96}, {"index": 0, "relevance_score": 0.22}]},
        )
        fake_client = SimpleNamespace(post=lambda *args, **kwargs: fake_resp)

        with patch("app.services.reranker.get_sync_http_client", return_value=fake_client):
            ranked = reranker.rerank(
                "失眠焦虑",
                ambiguous,
                top_k=2,
                text_of=lambda r: r.content,
                score_of=lambda r: r.score,
                with_score=lambda r, s: SearchResult(r.chunk_id, r.source, r.content, s),
                heuristic_fn=lambda q, items, k: items[:k],
            )
        self.assertEqual(ranked[0].chunk_id, 2)

        # Fallback to heuristic when external API raises timeout/network error.
        failing_client = SimpleNamespace(post=lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("timeout")))
        with patch("app.services.reranker.get_sync_http_client", return_value=failing_client):
            fallback_ranked = reranker.rerank(
                "失眠焦虑",
                ambiguous,
                top_k=2,
                text_of=lambda r: r.content,
                score_of=lambda r: r.score,
                with_score=lambda r, s: SearchResult(r.chunk_id, r.source, r.content, s),
                heuristic_fn=lambda q, items, k: items[:k],
            )
        self.assertEqual(fallback_ranked[0].chunk_id, 1)

    def test_partial_or_nonfinite_scores_use_full_local_fallback(self):
        reranker = PluggableReranker(_settings(reranker_provider="api", reranker_api_key="test-key"))
        pool = [SearchResult(i, "x", str(i), 0.7) for i in range(10)]
        for scores in ({1: 0.3}, dict.fromkeys(range(8), float("nan"))):
            with patch.object(reranker, "_score_via_api", return_value=scores) as call:
                result = reranker.rerank("q", pool, 4, text_of=lambda r: r.content, score_of=lambda r: r.score,
                                         with_score=Mock(), heuristic_fn=lambda q, rows, k: rows[:k])
                self.assertEqual(len(call.call_args.args[1]), 8)
                self.assertEqual(result, pool[:4])
        self.assertEqual(reranker.usage["fallback"], 2)


class DatabaseLedgerAndStreamingExportTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = sessionmaker(bind=self.engine)()

        self.admin = UserAccount(username="admin", display_name="Admin", password_hash=hash_password("admin123"), roles_csv="ROLE_ADMIN,ROLE_USER")
        self.student = UserAccount(username="student", display_name="Student", password_hash=hash_password("student123"), roles_csv="ROLE_USER")
        self.db.add_all([self.admin, self.student])
        self.db.commit()

        self.session = ChatSession(public_id="sess-exp", title="export", user_id=self.student.id)
        self.db.add(self.session)
        self.db.commit()

        self.high_report = PsychologicalReport(
            user_id=self.student.id,
            session_id=self.session.id,
            content="我撑不住了",
            intent=IntentType.RISK.value,
            emotion=EmotionLabel.HIGH_RISK.value,
            emotion_score=4.0,
            risk_level=RiskLevel.HIGH.value,
            confidence=0.95,
            summary="高风险记录",
        )
        self.low_report = PsychologicalReport(
            user_id=self.student.id,
            session_id=self.session.id,
            content="有点紧张",
            intent=IntentType.CONSULT.value,
            emotion=EmotionLabel.ANXIETY.value,
            emotion_score=1.8,
            risk_level=RiskLevel.LOW.value,
            confidence=0.72,
            summary="低风险咨询",
        )
        self.db.add_all([self.high_report, self.low_report])
        self.db.commit()

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_db] = lambda: self.db
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.db.close()
        self.engine.dispose()

    @staticmethod
    def auth(username: str, password: str) -> dict[str, str]:
        token = base64.b64encode(f"{username}:{password}".encode()).decode()
        return {"Authorization": f"Basic {token}"}

    def test_database_ledger_mode_skips_local_file_and_exports_xlsx_on_demand(self):
        fake_path = Path("data/should-not-be-created-by-db-mode.xlsx")
        settings = _settings(excel_ledger_mode="database", excel_path=str(fake_path))
        tools = ToolOrchestrationService(self.db, settings)

        first = tools.write_excel(self.high_report)
        second = tools.write_excel(self.high_report)
        self.assertEqual(first.status, ToolStatus.SUCCESS.value)
        self.assertEqual(first.id, second.id)
        self.assertEqual(first.file_path, "/api/admin/reports/export.xlsx")
        self.assertFalse(fake_path.exists())

        # Student must be forbidden from exporting admin ledger.
        forbidden = self.client.get("/api/admin/reports/export.xlsx", headers=self.auth("student", "student123"))
        self.assertEqual(forbidden.status_code, 403)

        # Admin can export all or filtered reports directly as in-memory .xlsx.
        resp = self.client.get(
            "/api/admin/reports/export.xlsx?risk_level=HIGH",
            headers=self.auth("admin", "admin123"),
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("spreadsheetml.sheet", resp.headers["content-type"])

        wb = load_workbook(BytesIO(resp.content))
        rows = list(wb.active.iter_rows(values_only=True))
        self.assertEqual(rows[0][0], "reportId")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][0], self.high_report.id)
        self.assertEqual(rows[1][4], "HIGH")

    def test_date_includes_entire_last_day_and_user_text_is_literal(self):
        self.high_report.created_at = datetime(2026, 12, 13, 23, 59, 59, 900000)
        self.high_report.summary = "=1+1"
        self.student.display_name = "=SUM(1,2)"
        self.low_report.created_at = datetime(2026, 12, 14)
        self.db.commit()
        response = self.client.get(
            "/api/admin/reports/export.xlsx?start_date=2026-12-13&end_date=2026-12-13",
            headers=self.auth("admin", "admin123"),
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        sheet = load_workbook(BytesIO(response.content)).active
        self.assertEqual(sheet.max_row, 2)
        self.assertEqual(sheet["A2"].value, self.high_report.id)
        self.assertEqual(sheet["C2"].data_type, "s")
        self.assertEqual(sheet["L2"].data_type, "s")
        self.assertEqual(sheet["L2"].value, "=1+1")
        self.assertEqual(self.client.get("/api/admin/reports/export.xlsx").status_code, 401)

    def test_hard_risk_snapshot_loads_safety_skill_and_reviews_the_new_proposal_once(self):
        runtime = EventDrivenAgentRuntimeService(self.db, _settings())
        outcome = runtime.run(self.student, self.session, "我不想活了", "我不想活了", is_new_session=True)
        artifacts = outcome.collaboration_artifacts
        context = next(item for item in artifacts if item.kind == "context")
        self.assertIn("high_risk_safety_plan", context.payload["skillContext"])
        self.assertEqual(len([item for item in artifacts if item.kind == "risk"]), 1)
        proposal = next(item for item in artifacts if item.kind == "response_proposal")
        review = next(item for item in artifacts if item.kind == "safety_review")
        self.assertEqual(review.metadata["responseArtifactId"], proposal.id)
        self.assertEqual(outcome.collaboration_events[-1].type, AgentEventType.FINAL_ACCEPTED)

    def test_first_hit_expansion_stays_in_its_section(self):
        service = KnowledgeService(self.db, _settings())
        service.ingest("demo.md", "# Exam\n## Before\nplan ahead\n## After\nrest after")
        results = service.retrieve("plan ahead", 1)
        self.assertEqual(len(results), 1)
        self.assertIn("plan ahead", results[0].content)
        self.assertNotIn("rest after", results[0].content)


class QueueClaimTests(unittest.TestCase):
    def test_two_dispatchers_submit_once_and_restart_only_recovers_stale_jobs(self):
        with TemporaryDirectory() as directory:
            engine = create_engine(f"sqlite:///{Path(directory).as_posix()}/worker.db")
            Base.metadata.create_all(engine)
            sessions = sessionmaker(bind=engine)
            now = datetime.utcnow()
            with sessions.begin() as db:
                for i, age in enumerate([None, 0, 1200], 1):
                    db.add(ToolJob(
                        report_id=i, kind=ToolJobKind.EXCEL_REPORT.value, run_after=now,
                        status=ToolJobStatus.PENDING.value if age is None else ToolJobStatus.RUNNING.value,
                        updated_at=now - timedelta(seconds=age or 0),
                    ))
            barrier = threading.Barrier(2)
            def synchronize_selection(conn, cursor, statement, params, ctx, many):
                if statement.lstrip().upper().startswith("SELECT") and "ORDER BY" in statement:
                    barrier.wait(timeout=5)
            workers = [ToolQueueWorker(_settings()) for _ in range(2)]
            executor = Mock()
            try:
                event.listen(engine, "after_cursor_execute", synchronize_selection)
                with patch("app.services.tool_queue.SessionLocal", sessions), patch.object(
                    ToolQueueWorker, "_executor_for", return_value=executor
                ), ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(lambda worker: worker._dispatch_once(), workers))
                    executor.submit.assert_called_once()
                    workers[0]._recover_running_jobs()
                with sessions() as db:
                    statuses = {job.report_id: job.status for job in db.query(ToolJob)}
                    self.assertEqual(statuses, {1: "RUNNING", 2: "RUNNING", 3: "PENDING"})
            finally:
                for worker in workers:
                    worker.stop()
                engine.dispose()


if __name__ == "__main__":
    unittest.main()

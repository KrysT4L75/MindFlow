from __future__ import annotations

import asyncio
import json
import logging

from sqlalchemy.orm import Session

from app.agents.harness import MindBridgeAgentHarness
from app.core.config import Settings
from app.core.enums import RiskLevel
from app.models.entities import UserAccount
from app.schemas.dtos import ChatRequest, ChatStreamEvent
from app.services.agent_models import AgentModelRegistry
from app.services.ai import split_text
from app.services.output_guard import (
    GENERAL_SAFE_FALLBACK,
    FinalizedOutput,
    SafetyOutputGuard,
    StreamingOutputGuard,
)
from app.services.trace import AgentTraceService


logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.model_registry = AgentModelRegistry(settings)
        self.ai = self.model_registry.client_for("ResponseAgent")
        self.safety_ai = self.model_registry.client_for("SafetyAgent")
        self.output_guard = SafetyOutputGuard(settings, self.safety_ai)
        self.agent_harness = MindBridgeAgentHarness(db, settings)

    async def stream_chat(self, user: UserAccount, request: ChatRequest):
        outcome = self.agent_harness.run(user, request)
        session_id = outcome.session.public_id
        yield sse("meta", ChatStreamEvent(type="meta", sessionId=session_id).model_dump(by_alias=True))

        risk = _parse_risk(outcome.risk_level)
        guard_enabled = bool(getattr(self.settings, "output_guard_enabled", True))
        final_text = ""
        audit_payload: dict | None = None

        if guard_enabled and risk == RiskLevel.HIGH:
            try:
                draft = await self.ai.complete_async(outcome.response_messages)
                finalized = await self.output_guard.finalize_high_risk(draft)
            except Exception as exc:
                logger.warning(
                    "High-risk response generation failed for session=%s: %s",
                    session_id,
                    exc,
                    exc_info=True,
                )
                finalized = self.output_guard.fallback_on_high_risk_error(f"generation_error:{type(exc).__name__}")
            final_text = finalized.text
            audit_payload = finalized.to_audit_dict()
            async for chunk in self._smooth_chunks(final_text):
                yield sse("token", ChatStreamEvent(type="token", sessionId=session_id, content=chunk).model_dump())
        else:
            assistant: list[str] = []
            stream_guard = StreamingOutputGuard(risk) if guard_enabled else None
            replaced = False
            blocked_reason = ""
            blocked_draft = ""
            async for token in self.ai.stream(outcome.response_messages):
                if stream_guard is not None:
                    decision = stream_guard.feed(token)
                    if not decision.approved:
                        replaced = True
                        blocked_reason = decision.reason
                        blocked_draft = stream_guard.accumulated_text
                        final_text = GENERAL_SAFE_FALLBACK
                        yield sse(
                            "replace",
                            ChatStreamEvent(type="replace", sessionId=session_id, content=final_text).model_dump(),
                        )
                        break
                assistant.append(token)
                yield sse("token", ChatStreamEvent(type="token", sessionId=session_id, content=token).model_dump())

            if not replaced:
                final_text = "".join(assistant)
                audit_payload = FinalizedOutput(
                    text=final_text,
                    status="STREAM_PASSED" if guard_enabled else "GUARD_DISABLED",
                    mode="streaming_window_guard" if guard_enabled else "streaming_unguarded",
                    approved=True,
                    replaced=False,
                    reason="streaming output passed guardrail" if guard_enabled else "output guard disabled",
                    original_draft=final_text,
                ).to_audit_dict()
            else:
                audit_payload = FinalizedOutput(
                    text=final_text,
                    status="STREAM_BLOCKED_REPLACED",
                    mode="streaming_window_guard",
                    approved=False,
                    replaced=True,
                    reason=blocked_reason,
                    original_draft=blocked_draft,
                ).to_audit_dict()

        if final_text:
            self.agent_harness.save_assistant_message(user, outcome.session, final_text)

        if audit_payload is not None and outcome.trace_id is not None:
            try:
                AgentTraceService(self.db).record_output_guard(outcome.trace_id, audit_payload)
            except Exception as exc:
                logger.warning("Failed to persist output guard audit for trace_id=%s: %s", outcome.trace_id, exc)

        try:
            await self.agent_harness.dispatch_tools(outcome.tool_plan)
        except Exception as exc:
            logger.warning(
                "Post-response tool dispatch failed for session=%s report_id=%s: %s",
                session_id,
                outcome.report_id,
                exc,
                exc_info=True,
            )
        yield sse("done", ChatStreamEvent(type="done", sessionId=session_id).model_dump())

    async def _smooth_chunks(self, text: str):
        chunk_size = max(1, int(getattr(self.settings, "high_risk_stream_chunk_size", 4)))
        delay_seconds = max(0.0, float(getattr(self.settings, "high_risk_stream_delay_seconds", 0.02)))
        for chunk in split_text(text, chunk_size):
            yield chunk
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)


def _parse_risk(value: str | None) -> RiskLevel:
    if not value:
        return RiskLevel.LOW
    try:
        return RiskLevel(str(value).upper())
    except ValueError:
        return RiskLevel.LOW


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"

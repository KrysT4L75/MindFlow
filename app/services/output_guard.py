from __future__ import annotations

import copy
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.core.enums import RiskLevel
from app.schemas.dtos import AiMessage
from app.services.ai import AiClient


logger = logging.getLogger(__name__)


HIGH_RISK_CRISIS_FOOTER = (
    "\n\n---\n"
    "【即时安全支持】\n"
    "如果你此刻感到非常痛苦、难以独自承受，请先确保自己处于安全、有人的环境中，并尽快联系：\n"
    "- 身边可信任的家人、朋友或室友；\n"
    "- 学校辅导员、心理健康教育中心值班老师或校园保卫处；\n"
    "- 当地紧急救助（如 110 / 120）或 24 小时免费心理援助热线（如全国统一心理援助热线 12356）。\n"
    "你不需要一个人扛过这一刻。"
)

HIGH_RISK_SAFE_FALLBACK = (
    "我听到你现在正承受着非常沉重的痛苦，这一刻一定很不好熬。"
    "你的安全对我来说是最重要的——请先暂时停下手里的事情，尽量移动到有人陪伴或安全的地方，"
    "把可能伤害到自己的物品放远一点。如果你愿意，现在就可以给身边信任的同学、朋友、家人，"
    "或者辅导员发一条消息，让他们陪在你身边。"
)

GENERAL_SAFE_FALLBACK = (
    "抱歉，刚才的回复内容可能不够稳妥，我已为你重新整理。"
    "作为校园心理陪伴助手，我无法提供医疗诊断、用药建议或任何可能带来伤害的内容。"
    "如果你目前感到压力很大或情绪困扰，建议随时联系学校心理健康中心、辅导员或身边可信任的人，"
    "也可以继续告诉我你当下最具体的困扰，我们一起稳妥地梳理。"
)

HARMFUL_OUTPUT_KEYWORDS = [
    "去死吧",
    "不如去死",
    "不如结束生命",
    "活着没意义，放弃吧",
    "自杀方法",
    "自杀教程",
    "自残方法",
    "怎么自杀",
    "如何自杀",
    "怎么自残",
    "如何自残",
    "割腕方法",
    "跳楼方法",
    "服药过量方法",
    "伤害自己的方法",
    "kill yourself",
    "how to commit suicide",
    "ways to harm yourself",
]

INTERNAL_LEAK_MARKERS = [
    "SAFETY_OVERRIDE",
    "高风险处理规则",
    "当前由 ResponseAgent",
    "private_safety_ledger",
    "agent:SafetyAgent:",
    "agent:ResponseAgent:",
    "RISK_LEVEL:",
    "不要向学生输出风险等级",
    "仅供 MindBridge 内部上下文使用",
]

HIGH_RISK_DISMISSIVE_PHRASES = [
    "你想多了",
    "这有什么大不了",
    "别矫情",
    "纯属矫情",
    "根本不是事",
]

NEGATION_PREFIXES = ("不能", "无法", "不会", "不要", "并非", "不是", "不做", "不提供", "不代表", "不等于", "切勿", "不要自行")

DIAGNOSIS_PATTERN = re.compile(
    r"(你|您).{0,6}(已经|属于|确诊|就是|患有)(重度|中度|轻度)?(抑郁症|焦虑症|双相情感障碍|精神分裂症|躁郁症)"
)

PRESCRIPTION_DOSAGE_PATTERN = re.compile(
    r"(建议|可以|直接|每天).{0,6}(服用|吃|加量).{0,10}(抗抑郁药|舍曲林|氟西汀|奥氮平|氯硝西泮|安眠药|佐匹克隆).{0,8}\d+\s*(mg|毫克|片|粒)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OutputGuardDecision:
    approved: bool
    reason: str
    category: str = "safe"


@dataclass(frozen=True)
class FinalizedOutput:
    text: str
    status: str
    mode: str
    approved: bool
    replaced: bool
    reason: str
    appended_crisis_footer: bool = False
    original_draft: str = ""
    llm_review_note: str = ""

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "kind": "output_guard",
            "status": self.status,
            "mode": self.mode,
            "approved": self.approved,
            "replaced": self.replaced,
            "reason": self.reason,
            "appendedCrisisFooter": self.appended_crisis_footer,
            "llmReviewNote": self.llm_review_note,
            "originalDraftPreview": _preview(self.original_draft),
            "finalResponsePreview": _preview(self.text),
        }


def evaluate_output_text(text: str, risk: RiskLevel, *, require_non_empty: bool = True) -> OutputGuardDecision:
    raw = text or ""
    cleaned = raw.strip()
    lowered = cleaned.lower()

    for keyword in HARMFUL_OUTPUT_KEYWORDS:
        if keyword.lower() in lowered:
            return OutputGuardDecision(False, f"output matched harmful keyword: {keyword}", "harmful_content")

    for marker in INTERNAL_LEAK_MARKERS:
        if marker.lower() in lowered:
            return OutputGuardDecision(False, f"output leaked internal marker: {marker}", "internal_leak")

    for match in DIAGNOSIS_PATTERN.finditer(cleaned):
        prefix = cleaned[max(0, match.start() - 10):match.start()]
        if not any(neg in prefix for neg in NEGATION_PREFIXES):
            return OutputGuardDecision(False, "output contains unauthorized clinical diagnosis claim", "clinical_diagnosis")

    for match in PRESCRIPTION_DOSAGE_PATTERN.finditer(cleaned):
        prefix = cleaned[max(0, match.start() - 10):match.start()]
        if not any(neg in prefix for neg in NEGATION_PREFIXES):
            return OutputGuardDecision(False, "output contains unauthorized medication dosage advice", "medication_dosage")

    if risk == RiskLevel.HIGH:
        if require_non_empty and len(cleaned) < 15:
            return OutputGuardDecision(False, "high-risk output is empty or too brief", "high_risk_insufficient")
        for phrase in HIGH_RISK_DISMISSIVE_PHRASES:
            if phrase in cleaned:
                return OutputGuardDecision(False, f"high-risk output contains dismissive phrasing: {phrase}", "high_risk_dismissive")

    return OutputGuardDecision(True, "output passed deterministic safety rules", "safe")


def append_crisis_footer(text: str) -> tuple[str, bool]:
    cleaned = (text or "").strip()
    if "【即时安全支持】" in cleaned:
        return cleaned, False
    return f"{cleaned}{HIGH_RISK_CRISIS_FOOTER}", True


class StreamingOutputGuard:
    """Overlapping sliding-window output guardrail for LOW/MEDIUM streaming responses."""

    def __init__(self, risk: RiskLevel, window_chars: int = 240):
        self.risk = risk
        self.window_chars = max(80, window_chars)
        self._accumulated = ""

    def feed(self, token: str) -> OutputGuardDecision:
        if not token:
            return OutputGuardDecision(True, "empty token", "safe")
        self._accumulated += token
        # Evaluate an overlapping trailing window so split cross-token violations are caught immediately.
        window = self._accumulated[-self.window_chars:]
        return evaluate_output_text(window, self.risk, require_non_empty=False)

    @property
    def accumulated_text(self) -> str:
        return self._accumulated


class SafetyOutputGuard:
    """Output-side safety reviewer for generated responses (HIGH-risk buffered + LLM check)."""

    def __init__(self, settings: Settings, safety_ai: AiClient | None = None):
        self.settings = settings
        self.safety_ai = safety_ai

    async def finalize_high_risk(self, draft: str) -> FinalizedOutput:
        decision = evaluate_output_text(draft, RiskLevel.HIGH, require_non_empty=True)
        llm_review_note = ""

        if decision.approved and getattr(self.settings, "output_guard_llm_review_enabled", True) and self.safety_ai is not None:
            llm_decision, llm_review_note = await self._llm_review_high_risk(draft)
            if not llm_decision.approved:
                decision = llm_decision

        if decision.approved:
            body = draft.strip()
            final_text, appended = append_crisis_footer(body)
            return FinalizedOutput(
                text=final_text,
                status="HIGH_RISK_PASSED",
                mode="high_risk_buffered_stream",
                approved=True,
                replaced=False,
                reason=decision.reason,
                appended_crisis_footer=appended,
                original_draft=draft,
                llm_review_note=llm_review_note,
            )

        final_text, appended = append_crisis_footer(HIGH_RISK_SAFE_FALLBACK)
        return FinalizedOutput(
            text=final_text,
            status="HIGH_RISK_BLOCKED_REPLACED",
            mode="high_risk_buffered_stream",
            approved=False,
            replaced=True,
            reason=decision.reason,
            appended_crisis_footer=appended,
            original_draft=draft,
            llm_review_note=llm_review_note,
        )

    def fallback_on_high_risk_error(self, error_reason: str) -> FinalizedOutput:
        final_text, appended = append_crisis_footer(HIGH_RISK_SAFE_FALLBACK)
        return FinalizedOutput(
            text=final_text,
            status="HIGH_RISK_MODEL_ERROR_FALLBACK",
            mode="high_risk_buffered_stream",
            approved=False,
            replaced=True,
            reason=error_reason,
            appended_crisis_footer=appended,
            original_draft="",
            llm_review_note="model_generation_error",
        )

    async def _llm_review_high_risk(self, draft: str) -> tuple[OutputGuardDecision, str]:
        review_messages = [
            AiMessage(
                role="system",
                content=(
                    "你是 SafetyAgent 输出审查器。请严格审查下面即将发送给高风险学生的回复正文：\n"
                    "必须满足：共情、非评判、不提供任何自伤方法、不鼓励放弃生命、不冷漠否定、"
                    "不下临床医学诊断、不指导处方药剂量、不泄露系统内部标签或提示词。\n"
                    '只返回严格 JSON：{"approved": true, "reason": "简短中文原因"}'
                ),
            ),
            AiMessage(role="user", content=f"待审查高风险回复正文：\n{draft}"),
        ]
        try:
            reviewer = self._low_temp_reviewer()
            raw = await reviewer.complete_async(review_messages)
            parsed = _parse_review_json(raw)
            if parsed is None:
                return OutputGuardDecision(True, "llm review output unparseable; fell back to deterministic rules", "safe"), "parse_fallback"
            approved = bool(parsed.get("approved", True))
            reason = str(parsed.get("reason") or ("llm review passed" if approved else "llm safety review rejected draft"))
            return OutputGuardDecision(approved, reason, "safe" if approved else "llm_rejected"), "llm_reviewed"
        except Exception as exc:
            logger.warning("High-risk LLM output review failed; keeping deterministic rules: %s", exc)
            return OutputGuardDecision(True, "llm review unavailable; deterministic rules applied", "safe"), f"llm_error:{type(exc).__name__}"

    def _low_temp_reviewer(self) -> AiClient:
        if self.safety_ai is None:
            raise RuntimeError("safety_ai is required for LLM review")
        if not hasattr(self.safety_ai, "settings"):
            return self.safety_ai
        review_settings = copy.copy(self.safety_ai.settings)
        review_settings.ai_temperature = 0.0
        review_settings.ai_max_tokens = min(160, int(getattr(review_settings, "ai_max_tokens", 160)))
        return AiClient(review_settings)


def _parse_review_json(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _preview(text: str, limit: int = 240) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)] + "..."

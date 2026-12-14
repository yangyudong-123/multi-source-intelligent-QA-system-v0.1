from __future__ import annotations

import json
import logging
import re

from router.rules import prescreen_route
from ShortTermMemory import format_history_for_prompt
from ShortTermMemory.types import ChatMessage
from router.path_setup import load_env

load_env()

from langchain.chat_models import init_chat_model

from router.config import RouterConfig
from router.prompt_loader import load_prompt
from router.types import RouteDecision, RouteErrorRecord, RouteTarget

logger = logging.getLogger(__name__)


class QuestionClassifier:
    def __init__(self, config: RouterConfig | None = None):
        self._config = config or RouterConfig.from_env()
        self._llm = init_chat_model(
            model=self._config.model_name,
            model_provider="openai",
            api_key=self._config.api_key,
            base_url=self._config.base_url,
            temperature=self._config.temperature,
        )

    @staticmethod
    def _format_error_hints(route_errors: list[RouteErrorRecord] | None) -> str:
        if not route_errors:
            return ""

        lines: list[str] = []
        for i, record in enumerate(route_errors, start=1):
            correct = record.correct_target.value if record.correct_target else "未知"
            reason = record.reason or "下游无法处理"
            lines.append(
                load_prompt(
                    "error_record_item",
                    index=i,
                    question=record.question,
                    wrong_target=record.wrong_target.value,
                    correct_target=correct,
                    reason=reason,
                )
            )
        return load_prompt("error_hints", records="\n".join(lines))

    @staticmethod
    def _format_session_history(history: list[ChatMessage] | None) -> str:
        """将短期会话（摘要 + 近期原文）格式化为 classify prompt 块。"""
        records = format_history_for_prompt(history)
        if not records:
            return ""
        return load_prompt("session_history", records = records)

    @staticmethod
    def _parse_target(target_str: str) -> RouteTarget:
        normalized = (target_str or "").strip().lower()
        mapping = {
            RouteTarget.WENSHU.value: RouteTarget.WENSHU,
            RouteTarget.PAPER_RAG.value: RouteTarget.PAPER_RAG,
            RouteTarget.GENERAL_CHAT.value: RouteTarget.GENERAL_CHAT,
            "chat": RouteTarget.GENERAL_CHAT,
            "general": RouteTarget.GENERAL_CHAT,
        }
        if normalized not in mapping:
            raise ValueError(f"未知路由目标: {target_str}")
        return mapping[normalized]


    def classify(
        self,
        question: str,
        *,
        route_errors: list[RouteErrorRecord] | None = None,
        history: list[ChatMessage] | None = None,
    ) -> RouteDecision:
        question = (question or "").strip()
        if not question:
            return RouteDecision(
                target=RouteTarget.PAPER_RAG,
                confidence=0.0,
                reason="问题为空，无法路由",
            )

        # ① 规则预筛
        if self._config.rule_prescreen_enabled:
            ruled = prescreen_route(question)
            if ruled is not None:
                logger.info(
                    "prescreen_route target=%s confidence=%.3f source=%s",
                    ruled.target.value,
                    ruled.confidence,
                    ruled.source,
                )
                return ruled

        # ② LLM 三分类
        try:
            error_hints = self._format_error_hints(route_errors)
            session_history = self._format_session_history(history)
            prompt = load_prompt(
                "classify",
                question = question,
                error_hints = error_hints,
                session_history = session_history,
            )
            response = self._llm.invoke(prompt)
            content = getattr(response, "content", str(response)).strip()
            parsed = self._parse_json(content)
            target = self._parse_target(parsed.get("target", ""))
            confidence_raw = parsed.get("confidence")
            confidence = 0.0 if confidence_raw is None else max(0.0, min(1.0, float(confidence_raw)))
            reason = str(parsed.get("reason", "")).strip() or "LLM 路由决策"
            logger.info(
                "classify_llm target=%s confidence=%.3f reason=%s",
                target.value,
                confidence,
                reason,
            )
            return RouteDecision(target = target, confidence = confidence, reason = reason, source = "llm")
        except Exception as exc:
            logger.warning("classify_llm_failed error=%s", exc)
            return RouteDecision(
                target = RouteTarget.PAPER_RAG,
                confidence = 0.0,
                reason = f"LLM 分类失败，无法路由: {exc}",
                source = "llm",
            )

    @staticmethod
    def _parse_json(text: str) -> dict:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"未找到 JSON: {text}")
        return json.loads(match.group())

    @staticmethod
    def _rule_based_fallback(question: str, error: str) -> RouteDecision:
        """LLM 异常时不猜测路由，返回零置信度供 dispatcher 拦截。"""
        del question
        return RouteDecision(
            target=RouteTarget.PAPER_RAG,
            confidence=0.0,
            reason=f"LLM 分类失败，无法路由: {error}",
        )
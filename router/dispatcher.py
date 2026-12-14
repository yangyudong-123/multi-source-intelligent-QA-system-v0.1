from __future__ import annotations

import logging
import time

import asyncio

from LongTermMemory.manager import LongTermMemoryManager
from ShortTermMemory.session_memory import SessionMemory
from ShortTermMemory.types import ChatMessage
from router.adapters.general_chat_adapter import GeneralChatAdapter
from router.adapters.paper_rag_adapter import PaperRagAdapter
from router.adapters.wenshu_adapter import WenshuAdapter
from router.classifier import QuestionClassifier
from router.config import RouterConfig
from router.mismatch import alternate_domain_target, detect_route_mismatch, is_domain_target
from router.route_memory import RouteErrorMemory
from router.types import QueryResponse, RouteDecision, RouteTarget

logger = logging.getLogger(__name__)

CLARIFY_ANSWER_TEMPLATE = (
    "需要澄清：您的问题在「业务数据查询」和「文章/学术问答」之间不够明确"
    "（confidence={confidence:.2f}，阈值 {threshold:.2f}）。\n"
    "请补充说明，例如：\n"
    " - 查销售额、订单量等 → 业务数据\n"
    " - 查算法原理、论文实验等 → 文章内容"
)


class QuestionRouter:
    def __init__(
        self,
        memory: RouteErrorMemory | None = None,
        session_memory: SessionMemory | None = None,
        long_term_memory: LongTermMemoryManager | None = None,
        config: RouterConfig | None = None,
    ) -> None:
        self._config = config or RouterConfig.from_env()
        self._classifier = QuestionClassifier(self._config)
        self._paper_rag = PaperRagAdapter()
        self._wenshu = WenshuAdapter()
        self._general_chat = GeneralChatAdapter(self._config)
        self._memory = memory or RouteErrorMemory()
        self._session_memory = session_memory or SessionMemory()
        self._long_term_memory = long_term_memory or LongTermMemoryManager()
        self._memory_extract_tasks: set[asyncio.Task[None]] = set()

    @property
    def memory(self) -> RouteErrorMemory:
        return self._memory

    @property
    def session_memory(self) -> SessionMemory:
        return self._session_memory

    @property
    def long_term_memory(self) -> LongTermMemoryManager:
        return self._long_term_memory

    def classify(self, question: str, history: list[ChatMessage] | None = None) -> RouteDecision:
        return self._classifier.classify(
            question,
            route_errors=self._memory.list(),
            history=history,
        )

    def _threshold_for(self, target: RouteTarget) -> float:
        if target == RouteTarget.GENERAL_CHAT:
            return self._config.min_confidence_chat
        return self._config.min_confidence_domain

    def _needs_clarify(self, decision: RouteDecision) -> bool:
        """仅 domain 低置信 → 澄清；general_chat 低置信仍走 chat。"""
        if decision.target == RouteTarget.GENERAL_CHAT:
            return False
        return decision.confidence < self._config.min_confidence_domain

    def record_route_error(
        self,
        question: str,
        wrong_target: RouteTarget,
        *,
        correct_target: RouteTarget | None = None,
        reason: str = "",
    ) -> None:
        self._memory.add(
            question,
            wrong_target,
            correct_target=correct_target,
            reason=reason,
        )

    def _record_clarify(self, question: str, decision: RouteDecision) -> None:
        self._memory.add(
            question,
            decision.target,
            correct_target=None,
            reason=f"领域歧义需澄清（confidence={decision.confidence:.2f}）: {decision.reason}",
        )

    def _build_clarify_response(self, question: str, decision: RouteDecision) -> QueryResponse:
        threshold = self._threshold_for(decision.target)
        return QueryResponse(
            question=question,
            target=decision.target,
            route_reason=decision.reason,
            answer=CLARIFY_ANSWER_TEMPLATE.format(
                confidence=decision.confidence,
                threshold=threshold,
            ),
            metadata={
                "confidence": decision.confidence,
                "min_confidence_domain": self._config.min_confidence_domain,
                "unroutable": True,
                "clarify": True,
            },
            unroutable=True,
            decision_source=decision.source,
        )

    async def _dispatch(
        self,
        question: str,
        target: RouteTarget,
        *,
        session_id: str,
        history: list[ChatMessage] | None,
        degraded: bool = False,
        degraded_reason: str = "",
    ) -> dict | None:
        logger.info(
            "dispatch_begin target=%s session_id=%s degraded=%s",
            target.value,
            session_id,
            degraded,
        )
        t0 = time.monotonic()
        result: dict | None = None
        if target == RouteTarget.WENSHU:
            result = await self._wenshu.query(question, history=history)
        elif target == RouteTarget.PAPER_RAG:
            result = self._paper_rag.query(
                question,
                session_id=session_id,
                history=history,
            )
        elif target == RouteTarget.GENERAL_CHAT:
            result = await self._general_chat.query(
                question,
                history=history,
                degraded=degraded,
                degraded_reason=degraded_reason,
            )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        answer_len = len((result or {}).get("answer", "") or "")
        logger.info(
            "dispatch_done target=%s answer_len=%d elapsed_ms=%d has_sql=%s",
            target.value,
            answer_len,
            elapsed_ms,
            bool((result or {}).get("sql")),
        )
        return result

    def _persist_turn_sync(
        self,
        *,
        session_id: str,
        question: str,
        answer: str,
        target_value: str,
    ) -> None:
        self._session_memory.append_turn(
            session_id,
            user_content=question,
            assistant_content=answer,
        )
        self._session_memory.update_meta(session_id, last_target=target_value)

    def _on_memory_extract_task_done(self, task: asyncio.Task[None]) -> None:
        self._memory_extract_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("memory_extract_background_failed: %s", exc, exc_info=exc)

    async def _run_memory_extract_background(
        self,
        *,
        user_id: str,
        session_id: str,
        question: str,
        answer: str,
        recent_history: list[ChatMessage],
    ) -> None:
        t0 = time.monotonic()
        logger.info(
            "memory_extract_begin user_id=%s session_id=%s",
            user_id,
            session_id,
        )
        try:
            await asyncio.to_thread(
                self._long_term_memory.maybe_extract_and_save,
                user_id=user_id,
                session_id=session_id,
                user_message=question,
                assistant_message=answer,
                recent_history=recent_history,
            )
        except Exception:
            logger.exception(
                "memory_extract_failed user_id=%s session_id=%s",
                user_id,
                session_id,
            )
            return
        logger.info(
            "memory_extract_done user_id=%s session_id=%s elapsed_ms=%d",
            user_id,
            session_id,
            int((time.monotonic() - t0) * 1000),
        )

    def _schedule_memory_extract(
        self,
        *,
        user_id: str,
        session_id: str,
        question: str,
        answer: str,
    ) -> None:
        if not self._long_term_memory.enabled:
            return

        recent = list(self._session_memory.get_history_for_model(session_id))

        if not self._long_term_memory.async_extract:
            self._long_term_memory.maybe_extract_and_save(
                user_id=user_id,
                session_id=session_id,
                user_message=question,
                assistant_message=answer,
                recent_history=recent,
            )
            return

        task = asyncio.create_task(
            self._run_memory_extract_background(
                user_id=user_id,
                session_id=session_id,
                question=question,
                answer=answer,
                recent_history=recent,
            ),
            name=f"memory_extract:{session_id[:8]}",
        )
        self._memory_extract_tasks.add(task)
        task.add_done_callback(self._on_memory_extract_task_done)
        logger.info("memory_extract_scheduled user_id=%s session_id=%s", user_id, session_id)

    def _persist_turn_and_schedule_memory_extract(
        self,
        *,
        session_id: str,
        user_id: str,
        question: str,
        answer: str,
        target_value: str,
    ) -> None:
        self._persist_turn_sync(
            session_id=session_id,
            question=question,
            answer=answer,
            target_value=target_value,
        )
        # TODO 闲聊说的话是否也记录进长期记忆
        self._schedule_memory_extract(
            user_id=user_id,
            session_id=session_id,
            question=question,
            answer=answer,
        )

    async def _route_domain_with_fallback(
        self,
        question: str,
        decision: RouteDecision,
        *,
        session_id: str,
        history: list[ChatMessage] | None,
        auto_reroute: bool,
    ) -> tuple[RouteDecision, dict, bool, bool]:
        """
        # 允许系统在检测到领域不匹配时，尝试另一个领域，如果两个领域都不匹配，就降级到通用问答。
        返回: (final_decision, result, rerouted, degraded)
        """
        original_target = decision.target
        result = await self._dispatch(
            question,
            decision.target,
            session_id=session_id,
            history=history,
        )
        rerouted = False
        degraded = False

        if not auto_reroute or not is_domain_target(decision.target) or result is None:
            return decision, result or {}, rerouted, degraded

        mismatch, mismatch_reason = detect_route_mismatch(decision.target, result)
        if mismatch:
            logger.info(
                "route_mismatch target=%s reason=%s",
                decision.target.value,
                mismatch_reason,
            )
            alt = alternate_domain_target(decision.target)
            if alt is not None:
                logger.info("reroute_try alt=%s", alt.value)
                self._memory.add(
                    question,
                    decision.target,
                    correct_target=alt,
                    reason=mismatch_reason,
                )
                alt_result = await self._dispatch(
                    question,
                    alt,
                    session_id=session_id,
                    history=history,
                )
                alt_mismatch, _ = detect_route_mismatch(alt, alt_result or {})
                if not alt_mismatch:
                    decision = RouteDecision(
                        target=alt,
                        confidence=decision.confidence,
                        reason=f"自动重路由（原 {original_target.value} 不匹配：{mismatch_reason}）",
                        source=decision.source,
                    )
                    return decision, alt_result or {}, True, False

                # ③ domain 失败 → 降级 general_chat
                logger.info("degrade_to_general_chat reason=%s", mismatch_reason)
                degraded = True
                chat_result = await self._dispatch(
                    question,
                    RouteTarget.GENERAL_CHAT,
                    session_id=session_id,
                    history=history,
                    degraded=True,
                    degraded_reason=f"{original_target.value}/{alt.value}: {mismatch_reason}",
                )
                decision = RouteDecision(
                    target=RouteTarget.GENERAL_CHAT,
                    confidence=decision.confidence,
                    reason=f"领域对话失败，降级通用对话（{mismatch_reason}）",
                    source=decision.source,
                )
                return decision, chat_result or {}, True, True

        return decision, result or {}, rerouted, degraded

    async def route_and_answer(
        self,
        question: str,
        *,
        session_id: str = "",
        user_id: str = "",
        history: list[ChatMessage] | None = None,
        auto_reroute: bool = True,
        persist_session: bool = True,
    ) -> QueryResponse:
        question = (question or "").strip()
        sid = session_id.strip()

        if history is None and sid and persist_session:
            history = self._session_memory.get_history_for_model(sid)
        elif history is None:
            history = []

        history = self._long_term_memory.inject_into_history(user_id, history)
        logger.info(
            "route_and_answer_begin session_id=%s user_id=%s history_turns=%d",
            sid or "",
            user_id or "",
            len(history),
        )
        decision = self.classify(question, history=history)
        needs_clarify = self._needs_clarify(decision)
        logger.info(
            "route_decision target=%s confidence=%.3f source=%s needs_clarify=%s reason=%s",
            decision.target.value,
            decision.confidence,
            decision.source,
            needs_clarify,
            decision.reason,
        )

        # clarify：仅 domain 低置信
        if needs_clarify:
            logger.info("route_clarify session_id=%s", sid or "")
            self._record_clarify(question, decision)
            response = self._build_clarify_response(question, decision)
            if persist_session and sid:
                self._persist_turn_and_schedule_memory_extract(
                    session_id=sid,
                    user_id=user_id,
                    question=question,
                    answer=response.answer,
                    target_value=decision.target.value,
                )
            logger.info(
                "route_and_answer_done target=%s rerouted=%s degraded=%s unroutable=%s answer_len=%d",
                decision.target.value,
                False,
                False,
                True,
                len(response.answer),
            )
            return response

        original_target = decision.target
        rerouted = False
        degraded = False

        if is_domain_target(decision.target):
            decision, result, rerouted, degraded = await self._route_domain_with_fallback(
                question,
                decision,
                session_id=sid or "router",
                history=history,
                auto_reroute=auto_reroute,
            )
        else:
            result = await self._dispatch(
                question,
                decision.target,
                session_id=sid or "router",
                history=history,
            )

        answer = (result or {}).get("answer", "")
        response = QueryResponse(
            question=question,
            target=decision.target,
            route_reason=decision.reason,
            answer=answer,
            metadata=result or {},
            original_target=original_target if (rerouted or degraded) else None,
            rerouted=rerouted and not degraded,
            degraded=degraded,
            unroutable=False,
            decision_source=decision.source,
        )

        if persist_session and sid:
            self._persist_turn_and_schedule_memory_extract(
                session_id=sid,
                user_id=user_id,
                question=question,
                answer=answer,
                target_value=decision.target.value,
            )

        logger.info(
            "route_and_answer_done target=%s rerouted=%s degraded=%s unroutable=%s answer_len=%d",
            decision.target.value,
            rerouted,
            degraded,
            False,
            len(answer),
        )
        return response

    async def close(self) -> None:
        if self._memory_extract_tasks:
            logger.info(
                "memory_extract_waiting count=%d",
                len(self._memory_extract_tasks),
            )
            await asyncio.gather(*self._memory_extract_tasks, return_exceptions=True)
            self._memory_extract_tasks.clear()

        self._long_term_memory.close()
        await self._wenshu.close()
        await self._general_chat.close()
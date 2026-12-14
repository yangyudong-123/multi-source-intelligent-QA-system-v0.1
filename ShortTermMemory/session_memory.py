from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ShortTermMemory.history_summarizer import HistorySummarizer
from ShortTermMemory.session_config import SessionMemoryConfig
from ShortTermMemory.types import ChatMessage

SUMMARY_PREFIX = "【更早对话摘要】"

@dataclass
class SessionRecord:
    session_id: str
    messages: list[ChatMessage] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    # ---------- 分层压缩状态 ----------
    summary: str = ""
    # messages[0 : summarized_message_count] 已并入 summary
    summarized_message_count: int = 0

class SessionMemory:
    """
    短期记忆：当前会话内的多轮对话。
    - 生命周期：单次 session（TTL 过期清理）
    - 写入：每轮 QA 结束后 append
    - 读取：invoke 子系统前 get_history_for_model()
  """

    def __init__(self,
                 config: SessionMemoryConfig | None = None,
                 summarizer: HistorySummarizer | None = None,
                 ) -> None:
        self._config = config or SessionMemoryConfig.from_env()
        self._summarizer = summarizer or HistorySummarizer(
            model_name = self._config.summary_model,
        )
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionRecord] = {}

    def resolve_session_id(self, session_id: str | None) -> str:
        sid = (session_id or "").strip()
        if sid:
            with self._lock:
                self._purge_expired_unlocked()
                if sid in self._sessions:
                    return sid
            # 客户端带了 id 但服务端没有：当作新会话沿用该 id
            with self._lock:
                self._sessions[sid] = SessionRecord(session_id=sid)
                return sid
        return self.new_session()

    def new_session(self) -> str:
        sid = uuid.uuid4().hex
        with self._lock:
            self._purge_expired_unlocked()
            self._sessions[sid] = SessionRecord(session_id=sid)
        return sid

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def get_meta(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self._sessions.get(session_id)
            return dict(rec.meta) if rec else {}


    # 给会话记元信息（不是给模型看的对话正文）
    def update_meta(self, session_id: str, **kwargs: Any) -> None:  # **kwargs:表示可以接收任意数量的关键字参数。
        with self._lock:
            rec = self._sessions.get(session_id)
            if not rec:
                return
            rec.meta.update(kwargs)
            rec.updated_at = time.time()

    def get_history_for_model(self, session_id: str) -> list[ChatMessage]:
        """返回截断后的 history，供 paper_rag / wenshu 使用。"""
        with self._lock:
            self._purge_expired_unlocked()
            rec = self._sessions.get(session_id)
            if not rec:
                return []
            if self._config.summary_enabled:
                self._maybe_update_summary_unlocked(rec)
                return self._build_layered_history_unlocked(rec)

            messages = list(rec.messages)

        return self._trim_for_model(messages)


    # 把本轮QA写进短期记忆
    def append_turn(
        self,
        session_id: str,
        *,
        user_content: str,
        assistant_content: str,
    ) -> None:
        user_content = (user_content or "").strip()
        assistant_content = (assistant_content or "").strip()
        if not user_content:
            return

        if len(assistant_content) > self._config.max_assistant_chars:
            assistant_content = (
                assistant_content[: self._config.max_assistant_chars]
                + "\n…（回答已截断，仅保留前文供多轮上下文）"
            )

        with self._lock:
            self._purge_expired_unlocked()
            rec = self._sessions.get(session_id)
            if rec is None:
                rec = SessionRecord(session_id=session_id)
                self._sessions[session_id] = rec

            rec.messages.append({"role": "user", "content": user_content})
            if assistant_content:
                rec.messages.append({"role": "assistant", "content": assistant_content})

            if len(rec.messages) > self._config.max_messages:
                dropped = len(rec.messages) - self._config.max_messages
                rec.messages = rec.messages[-self._config.max_messages :]
                rec.summarized_message_count = max(0, rec.summarized_message_count - dropped)

            if self._config.summary_enabled:  # 更换摘要
                self._maybe_update_summary_unlocked(rec)

            rec.updated_at = time.time()


    # ----------------- 内部分层压缩 -----------------

    def _archive_boundary(self, message_count: int) -> int:
        """[0, boundary) 应被摘要；[boundary, end) 保留原文。"""
        keep = max(0, self._config.recent_verbatim_messages)
        return max(0, message_count - keep)

    def _maybe_update_summary_unlocked(self, rec: SessionRecord) -> None:
        boundary = self._archive_boundary(len(rec.messages))
        if boundary <= rec.summarized_message_count:
            return

        new_chunk = rec.messages[rec.summarized_message_count : boundary]
        if not new_chunk:
            return

        try:  # 新摘要 = LLM(旧摘要 + 新增待摘要消息)
            rec.summary = self._summarizer.merge(
                existing_summary=rec.summary,
                new_messages=new_chunk,
                max_chars=self._config.max_summary_chars,
            )
            rec.summarized_message_count = boundary
        except Exception:
            # 摘要失败时不阻塞主流程：仅保留原文滑窗（由 _build_layered_history 处理）
            pass

    def _build_layered_history_unlocked(self, rec: SessionRecord) -> list[ChatMessage]:
        recent = list(rec.messages[rec.summarized_message_count :])
        recent = self._trim_recent_for_budget(recent, rec.summary)

        result: list[ChatMessage] = []
        summary = (rec.summary or "").strip()
        if summary:
            result.append(
                {
                    "role": "system",
                    "content": f"{SUMMARY_PREFIX}\n{summary}",
                }
            )
        result.extend(recent)
        return result

    def _trim_recent_for_budget(
        self,
        recent: list[ChatMessage],
        summary: str,
    ) -> list[ChatMessage]:
        """在总字符预算内保留尽可能多的近期原文（从最新往前）。"""
        budget = self._config.max_history_chars
        summary_len = len((summary or "").strip())
        remaining = max(0, budget - summary_len)

        if not recent or remaining <= 0:
            return recent[-1:] if recent else []

        kept: list[ChatMessage] = []
        total = 0
        for msg in reversed(recent):
            content = (msg.get("content") or "")
            chunk_len = len(content)
            if kept and total + chunk_len > remaining:
                break
            kept.append(
                {
                    "role": msg.get("role") or "user",
                    "content": content,
                }
            )
            total += chunk_len
        kept.reverse()
        return kept

    def _trim_for_model(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """未启用摘要时的旧逻辑：仅滑窗截断。"""
        if not messages:
            return []

        kept: list[ChatMessage] = []
        total_chars = 0
        for msg in reversed(messages):
            content = msg.get("content") or ""
            role = msg.get("role") or "user"
            chunk_len = len(content)
            if kept and total_chars + chunk_len > self._config.max_history_chars:
                break
            kept.append({"role": role, "content": content})
            total_chars += chunk_len
        kept.reverse()
        return kept

    def _purge_expired_unlocked(self) -> None:
        now = time.time()
        expired = [
            sid
            for sid, rec in self._sessions.items()
            if now - rec.updated_at > self._config.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

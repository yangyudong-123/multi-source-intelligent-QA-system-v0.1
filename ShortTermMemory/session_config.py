from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class SessionMemoryConfig:
    """短期会话记忆配置（可通过 .env 覆盖）。"""

  # 会话空闲超过该秒数则视为过期（进程内清理）
    ttl_seconds: int = 24*60*60
    # 最多保留多少条消息（user+assistant 各算 1 条）；超出丢弃最早的
    max_messages: int = 40
    # 单条 assistant 回答写入 history 时的最大字符数（表格类回答会很长）
    max_assistant_chars: int = 4000
    # 投递给子系统前，history 的总字符预算（粗估 token）
    max_history_chars: int = 6000


    # ---------- 分层压缩（近原文 + 远摘要）----------
    summary_enabled: bool = True
    # 最近保留原文的消息条数（默认 6 = 3 轮 user+assistant）
    recent_verbatim_messages: int = 6
    # 摘要最大字符数（写入 SessionRecord.summary）
    max_summary_chars: int = 3000
    # 摘要所用模型；空则读 SESSION_SUMMARY_MODEL / ROUTER_LLM_MODEL / LLM_DEFAULT_MODEL
    summary_model: str = ""


    @classmethod
    def from_env(cls) -> SessionMemoryConfig:
        return cls(
            ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "86400")),
            max_messages=int(os.getenv("SESSION_MAX_MESSAGES", "40")),
            max_assistant_chars=int(os.getenv("SESSION_MAX_ASSISTANT_CHARS", "4000")),
            max_history_chars=int(os.getenv("SESSION_MAX_HISTORY_CHARS", "6000")),

            summary_enabled=os.getenv("SESSION_SUMMARY_ENABLED", "true").lower()
            in ("1", "true", "yes", "on"),
            recent_verbatim_messages=int(
                os.getenv("SESSION_RECENT_VERBATIM_MESSAGES", "6")
            ),
            max_summary_chars=int(os.getenv("SESSION_MAX_SUMMARY_CHARS", "1500")),
            summary_model=os.getenv("SESSION_SUMMARY_MODEL", "").strip(),
        )

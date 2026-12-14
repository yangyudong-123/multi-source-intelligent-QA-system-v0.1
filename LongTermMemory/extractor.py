from __future__ import annotations

import json
import re
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from LongTermMemory.config import LongTermMemoryConfig
from LongTermMemory.types import MemoryExtractResult, MemoryNamespace
from ShortTermMemory.types import ChatMessage

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompt"

_REMEMBER_KEYWORDS = (
    "记住", "记下", "别忘了", "不要忘记", "以后默认", "今后默认", "叫我", "我是", "我负责",
)
_DELETE_KEYWORDS = ("忘掉", "忘记", "删除记忆", "不要记住", "取消记忆")
_NAMESPACE_PATTERNS: list[tuple[re.Pattern[str], MemoryNamespace, str]] = [
    (re.compile(r"以后.*默认|今后.*默认|默认.*(?:查|看|用)"), "preference", "regex:default_preference"),
    (re.compile(r"叫我\s*(.+)"), "fact", "regex:call_me"),
    (re.compile(r"我是\s*(.+)"), "fact", "regex:i_am"),
    (re.compile(r"记住[：:]\s*(.+)"), "fact", "regex:remember_colon"),
    (re.compile(r"记住\s*(.+)"), "fact", "regex:remember_plain"),
]


def _load_prompt(name: str, **kwargs: str) -> str:
    raw = (_PROMPTS_DIR / f"{name}.prompt").read_text(encoding="utf-8")
    return raw.format(**kwargs) if kwargs else raw


def _dialogue_to_text(messages: list[ChatMessage]) -> str: # 结构化聊天记录转换成大模型容易阅读的对话文本
    lines: list[str] = []
    for msg in messages:
        role = (msg.get("role") or "unknown").strip()
        content = (msg.get("content") or "").strip()
        if not content or role == "system":
            continue
        if role == "user":
            lines.append(f"用户: {content}")
        elif role == "assistant":
            lines.append(f"助手: {content}")
        else:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _strip_memory_prefix(text: str) -> str:
    text = (text or "").strip()
    for prefix in ("记住：", "记住:", "记下：", "记下:", "记住", "记下"):
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


class MemoryExtractor:
    def __init__(self, config: LongTermMemoryConfig | None = None) -> None:
        self._config = config or LongTermMemoryConfig.from_env()
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            from router.path_setup import load_env

            load_env()
            import os

            self._llm = init_chat_model(
                model=self._config.llm_model,
                model_provider="openai",
                api_key=os.getenv("OPENAI_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL"),
                temperature=0.0,
            )
        return self._llm

    def extract_by_keyword(self, user_message: str) -> MemoryExtractResult | None:
        text = (user_message or "").strip()
        if not text:
            return None

        lower = text.lower()
        for kw in _DELETE_KEYWORDS:
            if kw in text:
                content = _strip_memory_prefix(text.replace(kw, "", 1))
                return MemoryExtractResult(
                    action="delete",
                    content=content,
                    confidence=0.95,
                    reason=f"keyword:{kw}",
                )

        matched = any(kw in text for kw in _REMEMBER_KEYWORDS)
        if not matched:
            return None

        for pattern, namespace, reason in _NAMESPACE_PATTERNS:
            m = pattern.search(text)
            if not m:
                continue
            content = _strip_memory_prefix(m.group(1) if m.lastindex else text)
            if not content:
                continue
            return MemoryExtractResult(
                action="create",
                namespace=namespace,
                content=content,
                confidence=0.92,
                reason=reason,
            )

        content = _strip_memory_prefix(text)
        if content:
            return MemoryExtractResult(
                action="create",
                namespace="fact",
                content=content,
                confidence=0.85,
                reason="keyword:generic_remember",
            )
        return None

    def extract_by_llm(
        self,
        user_message: str,
        recent_history: list[ChatMessage],
        *,
        existing_memories: str = "（无）",
    ) -> MemoryExtractResult | None:
        prompt = _load_prompt(
            "extract_long_term_memory",
            recent_dialogue=_dialogue_to_text(recent_history),
            user_message=user_message,
            existing_memories=existing_memories or "（无）",
        )
        try:
            llm = self._get_llm()
            resp = llm.invoke(
                [
                    SystemMessage(content="你只输出 JSON。"),
                    HumanMessage(content=prompt),
                ]
            )
            raw = (resp.content or "").strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
            data = json.loads(raw)
        except Exception:
            return None

        action = str(data.get("action", "none")).strip().lower()
        if action not in ("create", "update", "delete", "none"):
            action = "none"
        if action == "none":
            return MemoryExtractResult(action="none", reason="llm:none")

        namespace = str(data.get("namespace", "fact")).strip().lower()
        if namespace not in ("preference", "fact", "instruction", "episodic"):
            namespace = "fact"

        confidence = float(data.get("confidence", 0.0))
        if confidence < self._config.min_confidence:
            return MemoryExtractResult(action="none", reason="llm:low_confidence")

        return MemoryExtractResult(
            action=action,  # type: ignore[arg-type]
            namespace=namespace,  # type: ignore[arg-type]
            content=str(data.get("content", "")).strip(),
            memory_id=str(data.get("memory_id", "")).strip(),
            confidence=confidence,
            reason=str(data.get("reason", "llm")),
        )

    def extract(
        self,
        user_message: str,
        recent_history: list[ChatMessage],
        *,
        existing_memories: str = "（无）",
    ) -> MemoryExtractResult:
        if self._config.keyword_enabled:
            hit = self.extract_by_keyword(user_message)
            if hit is not None:
                return hit

        if self._config.llm_enabled:
            hit = self.extract_by_llm(
                user_message,
                recent_history,
                existing_memories=existing_memories,
            )
            if hit is not None:
                return hit

        return MemoryExtractResult(action="none", reason="no_match")
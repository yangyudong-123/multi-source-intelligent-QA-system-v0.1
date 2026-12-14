from __future__ import annotations

import logging

from LongTermMemory.config import LongTermMemoryConfig
from LongTermMemory.extractor import MemoryExtractor
from LongTermMemory.formatter import (
    LONG_TERM_MEMORY_HEADER,
    format_memories_for_extract,
    format_memories_for_prompt,
)
from LongTermMemory.store import MongoLongTermStore, normalize_content_hash
from LongTermMemory.types import MemoryExtractResult, MemoryRecord
from ShortTermMemory.types import ChatMessage

logger = logging.getLogger(__name__)

DEFAULT_NAMESPACES = ("preference", "fact", "instruction")


class LongTermMemoryManager:
    def __init__(
        self,
        config: LongTermMemoryConfig | None = None,
        store: MongoLongTermStore | None = None,
        extractor: MemoryExtractor | None = None,
    ) -> None:
        self._config = config or LongTermMemoryConfig.from_env()
        self._store = store or MongoLongTermStore(self._config)
        self._extractor = extractor or MemoryExtractor(self._config)

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def async_extract(self) -> bool:
        return self._config.async_extract

    def resolve_user_id(self, user_id: str | None) -> str:
        uid = (user_id or "").strip()
        return uid or "anonymous"

    def recall_for_prompt(self, user_id: str) -> str:
        if not self.enabled:
            return ""

        uid = self.resolve_user_id(user_id)
        records = self._store.list_active(
            uid,
            namespaces=list(DEFAULT_NAMESPACES),
            limit=self._config.recall_limit,
        )
        return format_memories_for_prompt(
            records,
            max_chars=self._config.max_prompt_chars,
        )

    def inject_into_history(
        self,
        user_id: str,
        history: list[ChatMessage] | None,
    ) -> list[ChatMessage]:
        block = self.recall_for_prompt(user_id)
        if not block:
            return list(history or [])

        system_msg: ChatMessage = {
            "role": "system",
            "content": f"{LONG_TERM_MEMORY_HEADER}\n{block}",
        }
        return [system_msg, *(history or [])]

    def list_memories(self, user_id: str) -> list[MemoryRecord]:
        return self._store.list_active(
            self.resolve_user_id(user_id),
            limit=self._config.recall_limit,
        )

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        return self._store.soft_delete(self.resolve_user_id(user_id), memory_id)

    def create_memory(
        self,
        user_id: str,
        content: str,
        *,
        namespace: str = "fact",
        source_session_id: str = "",
        confidence: float = 1.0,
    ) -> MemoryRecord:
        record = MemoryRecord(
            memory_id="",
            user_id=self.resolve_user_id(user_id),
            namespace=namespace,  # type: ignore[arg-type]
            content=content.strip(),
            source_session_id=source_session_id,
            confidence=confidence,
        )
        return self._store.create(record)

    def _apply_extract_result(
        self,
        user_id: str,
        session_id: str,
        result: MemoryExtractResult,
    ) -> MemoryRecord | None:
        uid = self.resolve_user_id(user_id)

        if result.action == "none" or not result.content and result.action != "delete":
            return None

        if result.action == "delete":
            if result.memory_id:
                self._store.soft_delete(uid, result.memory_id)
                return None
            target = self._store.find_latest_active(uid)
            if target is not None:
                self._store.soft_delete(uid, target.memory_id)
            return None

        content = (result.content or "").strip()
        if not content:
            return None

        if result.action == "update":
            if result.memory_id:
                updated = self._store.update(
                    uid,
                    result.memory_id,
                    content=content,
                    namespace=result.namespace,
                    confidence=result.confidence,
                    source_session_id=session_id,
                )
                if updated:
                    return updated

            content_hash = normalize_content_hash(content)
            existing = self._store.find_by_content_hash(uid, content_hash)
            if existing:
                return self._store.update(
                    uid,
                    existing.memory_id,
                    content=content,
                    namespace=result.namespace,
                    confidence=result.confidence,
                    source_session_id=session_id,
                )

        record = MemoryRecord(
            memory_id="",
            user_id=uid,
            namespace=result.namespace,
            content=content,
            source_session_id=session_id,
            confidence=result.confidence,
        )
        return self._store.create(record)

    def maybe_extract_and_save(      # 整个自动长期记忆写入流程的统一入口
        self,
        *,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
        recent_history: list[ChatMessage] | None = None,
    ) -> MemoryRecord | None:
        if not self.enabled:
            return None

        recent = list(recent_history or [])
        recent.append({"role": "user", "content": user_message})
        if assistant_message:
            recent.append({"role": "assistant", "content": assistant_message})
        recent = recent[-6:]

        try:
            uid = self.resolve_user_id(user_id)
            existing_records = self._store.list_active(  # 获取用户最近的长期记忆
                uid,
                namespaces=list(DEFAULT_NAMESPACES),
                limit=self._config.recall_limit,
            )
            existing_text = format_memories_for_extract(
                existing_records,
                max_chars=self._config.max_prompt_chars,
            )
            result = self._extractor.extract(  # 提取 action/content/memory_id 等长期记忆
                user_message,
                recent,
                existing_memories=existing_text,
            )
            logger.info(
                "long_term_memory_extract user_id=%s action=%s reason=%s",
                user_id,
                result.action,
                result.reason,
            )
            return self._apply_extract_result(user_id, session_id, result)   # 按 result 写 Mongo
        except Exception:
            logger.exception("long_term_memory_extract_failed user_id=%s", user_id)
            return None

    def close(self) -> None:
        self._store.close()
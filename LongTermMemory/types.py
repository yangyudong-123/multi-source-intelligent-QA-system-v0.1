from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

MemoryNamespace = Literal["preference", "fact", "instruction", "episodic"]# 偏好、事实、指令、情景
MemoryStatus = Literal["active", "deleted"] # 有效、软删除
MemoryAction = Literal["create", "update", "delete", "none"]


# 定义 Agent 长期记忆系统的数据结构


@dataclass
class MemoryRecord:
    memory_id: str
    user_id: str
    namespace: MemoryNamespace
    content: str
    structured: dict[str, Any] = field(default_factory=dict)
    status: MemoryStatus = "active"
    source_session_id: str = ""
    confidence: float = 1.0
    content_hash: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_mongo(self) -> dict[str, Any]:  # 存储
        return {
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "namespace": self.namespace,
            "content": self.content,
            "structured": self.structured,
            "status": self.status,
            "source_session_id": self.source_session_id,
            "confidence": self.confidence,
            "content_hash": self.content_hash,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> MemoryRecord:  # 读取
        return cls(
            memory_id=str(doc.get("memory_id", "")),
            user_id=str(doc.get("user_id", "")),
            namespace=doc.get("namespace", "fact"),
            content=str(doc.get("content", "")),
            structured=dict(doc.get("structured") or {}),
            status=doc.get("status", "active"),
            source_session_id=str(doc.get("source_session_id", "")),
            confidence=float(doc.get("confidence", 1.0)),
            content_hash=str(doc.get("content_hash", "")),
            created_at=str(doc.get("created_at", "")),
            updated_at=str(doc.get("updated_at", "")),
        )


@dataclass
class MemoryExtractResult:
    action: MemoryAction
    namespace: MemoryNamespace = "fact"
    content: str = ""
    memory_id: str = ""
    confidence: float = 0.0
    reason: str = ""










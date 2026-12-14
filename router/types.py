from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

RouteSource = Literal["rule", "llm"]

class RouteTarget(str, Enum):
    PAPER_RAG = "paper_rag"
    WENSHU = "wenshu"
    GENERAL_CHAT = "general_chat"


@dataclass
class RouteDecision:
    target: RouteTarget
    confidence: float
    reason: str
    source: RouteSource = "llm"  # rule=规则预筛, llm=模型分类


@dataclass
class RouteErrorRecord:
    """一次错误路由记录，供后续分类时作为负样本提示。"""

    question: str
    wrong_target: RouteTarget
    correct_target: RouteTarget | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "wrong_target": self.wrong_target.value,
            "correct_target": self.correct_target.value if self.correct_target else None,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouteErrorRecord:
        wrong = RouteTarget(data["wrong_target"])
        correct_raw = data.get("correct_target")
        correct = RouteTarget(correct_raw) if correct_raw else None
        return cls(
            question=str(data.get("question", "")).strip(),
            wrong_target=wrong,
            correct_target=correct,
            reason=str(data.get("reason", "")).strip(),
        )


@dataclass
class QueryResponse:
    question: str
    target: RouteTarget
    route_reason: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)
    original_target: RouteTarget | None = None
    rerouted: bool = False
    unroutable: bool = False      # 仅 domain 歧义澄清（clarify）
    degraded: bool = False         # domain 双失败后降级到 general_chat
    decision_source: RouteSource = "llm"
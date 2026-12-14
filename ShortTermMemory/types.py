from __future__ import annotations

from typing import Literal, TypedDict


ChatRole = Literal["user", "assistant", "system"]


class ChatMessage(TypedDict, total=False):
    """与 paper_rag.state.ChatMessage 结构一致，便于透传。"""
    role: ChatRole
    content: str
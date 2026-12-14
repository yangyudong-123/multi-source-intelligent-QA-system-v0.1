from __future__ import annotations

from ShortTermMemory.types import ChatMessage

SUMMARY_PREFIX = "【更早对话摘要】"


def format_history_for_prompt(history: list[ChatMessage] | None) -> str:
    """
    将 get_history_for_model() 返回的 history 格式化为 prompt 文本。
    首条可能是 system 角色的摘要；其余为近期原文。
    """
    if not history:
        return ""

    lines: list[str] = []
    for msg in history:
        role = (msg.get("role") or "unknown").strip()
        content = (msg.get("content") or "").strip()
        if not content:
            continue

        if role == "system":
            # session_memory 写入的摘要块
            if content.startswith(SUMMARY_PREFIX):
                lines.append(content)
            else:
                lines.append(f"{SUMMARY_PREFIX}\n{content}")
        elif role == "user":
            lines.append(f"用户: {content}")
        elif role == "assistant":
            lines.append(f"助手: {content}")
        else:
            lines.append(f"{role}: {content}")

    return "\n".join(lines)


def format_history_with_header(
    history: list[ChatMessage] | None,
    *,
    header: str = "【会话历史】",
) -> str:
    body = format_history_for_prompt(history)
    if not body:
        return ""
    return f"{header}\n{body}"
from __future__ import annotations

import os
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from ShortTermMemory.types import ChatMessage


_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def _load_prompt(name: str, **kwargs: str) -> str:
    raw = (_PROMPTS_DIR / f"{name}.prompt").read_text(encoding="utf-8")
    return raw.format(**kwargs) if kwargs else raw


def _dialogue_to_text(messages: list[ChatMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = (msg.get("role") or "unknown").strip()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            lines.append(f"用户: {content}")
        elif role == "assistant":
            lines.append(f"助手: {content}")
        else:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)



def _resolve_summary_model(config_model: str) -> str:
    if config_model:
        return config_model
    return (
        os.getenv("SESSION_SUMMARY_MODEL", "").strip()
        or os.getenv("ROUTER_LLM_MODEL", "").strip()
        or os.getenv("LLM_DEFAULT_MODEL", "qwen3-max")
    )



class HistorySummarizer:
    """将较早的对话片段合并进会话摘要。"""

    def __init__(self, *, model_name: str = "", temperature: float = 0.0) -> None:
        self._model_name = model_name
        self._temperature = temperature
        self._llm = None

    def _get_llm(self, model_name: str):
        if self._llm is None:
            self._llm = init_chat_model(
                model=model_name,
                model_provider="openai",
                api_key=os.getenv("OPENAI_API_KEY", os.getenv("DASHSCOPE_API_KEY", "")),
                base_url=os.getenv(
                    "OPENAI_BASE_URL",
                    "https://dashscope.aliyuncs.com/compatible-mode/v1",
                ),
                temperature=self._temperature,
            )
        return self._llm

    def merge(
        self,
        *,
        existing_summary: str,
        new_messages: list[ChatMessage],
        max_chars: int,
    ) -> str:
        if not new_messages:
            return (existing_summary or "").strip()

        dialogue = _dialogue_to_text(new_messages)
        if not dialogue:
            return (existing_summary or "").strip()

        existing = (existing_summary or "").strip()
        if existing:
            existing_summary_block = (
                "【已有摘要（请在此基础上增量合并，去重，新信息覆盖旧矛盾信息）】\n"
                f"{existing}\n"
            )
        else:
            existing_summary_block = "【已有摘要】\n（无，请根据下方对话新建摘要）\n"

        prompt = _load_prompt(
            "session_summary",
            max_chars=str(max_chars),
            existing_summary_block=existing_summary_block,
            dialogue=dialogue,
        )

        model_name = _resolve_summary_model(self._model_name)
        llm = self._get_llm(model_name)
        response = llm.invoke(
            [
                SystemMessage(content="你是严谨的对话摘要助手。"),
                HumanMessage(content=prompt),
            ]
        )
        summary = (getattr(response, "content", None) or str(response)).strip()
        if len(summary) > max_chars:
            summary = summary[:max_chars] + "…"
        return summary






















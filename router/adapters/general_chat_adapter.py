from __future__ import annotations

import logging
import time

from ShortTermMemory import format_history_with_header
from ShortTermMemory.types import ChatMessage
from router.config import RouterConfig
from router.path_setup import load_env
from router.prompt_loader import load_prompt

load_env()

from langchain.chat_models import init_chat_model

logger = logging.getLogger(__name__)


def extract_llm_text(response) -> str:
    """
    从 LangChain AIMessage 提取用户可见正文。
    不把 reasoning_content 当闲聊答案（那是思考链，不应展示给用户）。
    """
    content = getattr(response, "content", None)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str) and block.strip():
                parts.append(block.strip())
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content") or ""
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()

    return ""


class GeneralChatAdapter:
    def __init__(self, config: RouterConfig | None = None) -> None:
        self._config = config or RouterConfig.from_env()
        self._llm = init_chat_model(
            model=self._config.chat_model_name or self._config.model_name,
            model_provider="openai",
            api_key=self._config.api_key,
            base_url=self._config.base_url,
            temperature=self._config.chat_temperature,
            max_tokens=self._config.chat_max_tokens,
            # 千问 3：关闭思考链，避免 content 为空、正文落在 reasoning_content
            extra_body={"enable_thinking": False},
        )

    @staticmethod
    def _format_session_history(history: list[ChatMessage] | None) -> str:
        return format_history_with_header(history, header="【近期会话】")

    async def query(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
        *,
        degraded: bool = False,
        degraded_reason: str = "",
    ) -> dict:
        session_history = self._format_session_history(history)
        prompt = load_prompt(
            "general_chat",
            question=question.strip(),
            session_history=session_history,
        )
        if degraded:
            prompt += (
                f"\n\n【降级说明】上游业务/文章问答未能处理：{degraded_reason}。"
                "请向用户解释，并引导其换一种问法或明确要查数据还是查文章。"
            )

        logger.info("general_chat_query_begin degraded=%s", degraded)
        t0 = time.monotonic()
        try:
            response = await self._llm.ainvoke(prompt)
            answer = extract_llm_text(response)
        except Exception:
            logger.exception("general_chat LLM 调用失败")
            answer = ""
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.info(
            "general_chat_query_done answer_len=%d elapsed_ms=%d",
            len(answer),
            elapsed_ms,
        )

        if not answer:
            logger.warning(
                "general_chat 返回空 content | model=%s",
                self._config.chat_model_name or self._config.model_name,
            )

        return {
            "answer": answer or "抱歉，我暂时无法回答这个问题。",
            "degraded": degraded,
            "degraded_reason": degraded_reason,
        }

    async def close(self) -> None:
        return
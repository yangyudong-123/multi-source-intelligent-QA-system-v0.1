"""
文章 RAG - 问题准备 / 重写节点

读：original_query, history, paper_id, paper_title
写：rewritten_query
"""

import json
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from ShortTermMemory import format_history_for_prompt
from RAG_application.logger.logger import logger
from RAG_application.model.llm_utils import get_llm_client
from RAG_application.retrieval_paper.agent.state import RetrievalGraphState, ChatMessage
from RAG_application.utils.load_prompt import load_prompt
from RAG_application.utils.task_utils import add_running_task, add_done_task



def _format_history(history: list[ChatMessage] | None) -> str:
    if not history:
        return "（无历史会话）"
    text = format_history_for_prompt(history)
    return text or "（无历史会话）"


def _parse_llm_json(content: str) -> dict:
    """解析 LLM 返回的 JSON，兼容 ```json 代码块。"""
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)


def rewrite_query_with_llm(
    query: str,
    history: list[ChatMessage] | None,
    *,
    paper_id: str = "",
    paper_title: str = "",
) -> str:
    """
    改写用户问题

    :return: rewritten_query；失败时 fallback 为原始 query
    """
    logger.info("开始用 LLM 进行用户问题重写")

    try:
        prompt = load_prompt(
            "rewritten_query",
            history_text=_format_history(history),
            query=query,
            paper_id=paper_id or "（未指定，可在全库检索）",
            paper_title=paper_title or "（未指定）",
        )
    except Exception as e:
        logger.error(f"加载 rewritten_query 提示词失败: {e}")
        return query

    client = get_llm_client(json_mode=True)
    messages = [
        SystemMessage(content="你是专业的学术文献检索助手，擅长理解用户意图并改写检索问题。"),
        HumanMessage(content=prompt),
    ]

    try:
        response = client.invoke(messages)
        result = _parse_llm_json(response.content)

        rewritten = (result.get("rewritten_query") or "").strip()
        if not rewritten:
            logger.warning("LLM 返回 rewritten_query 为空，fallback 到 original_query")
            return query

        logger.info(f"问题重写成功 | original='{query}' | rewritten='{rewritten}'")
        return rewritten

    except Exception as e:
        logger.error(f"LLM 问题重写失败，fallback 到 original_query: {e}")
        return query


def node_query_rewritten(state: RetrievalGraphState) -> dict:
    """
    LangGraph 节点：问题重写。
    """
    node_name = sys._getframe().f_code.co_name
    session_id = state.get("session_id") or "anonymous"
    is_stream = state.get("is_stream", False)

    logger.info("--- node_query_rewritten 开始 ---")
    add_running_task(session_id, node_name, is_stream)

    try:
        original_query = (state.get("original_query") or "").strip()
        if not original_query:
            logger.warning("original_query 为空")
            return {"rewritten_query": ""}

        # 若上游已经写好 rewritten_query，可选择跳过（避免重复调用 LLM）
        existing = (state.get("rewritten_query") or "").strip()
        if existing:
            logger.info("state 中已有 rewritten_query，跳过重写")
            return {"rewritten_query": existing}

        history = state.get("history") or []
        paper_id = (state.get("paper_id") or "").strip()
        paper_title = (state.get("paper_title") or "").strip()

        rewritten_query = rewrite_query_with_llm(
            query=original_query,
            history=history,
            paper_id=paper_id,
            paper_title=paper_title,
        )

        return {"rewritten_query": rewritten_query}

    finally:
        add_done_task(session_id, node_name, is_stream)


if __name__ == "__main__":
    from RAG_application.retrieval_paper.agent.state import create_default_state

    # 测试 1：多轮指代
    demo_state = create_default_state(
        session_id="rewrite_test_001",
        original_query="它的核心方法是什么？",
        paper_title="REArtGS++",
        history=[
            {"role": "user", "content": "我想了解 REArtGS++ 这篇文章"},
            {"role": "assistant", "content": "好的，这篇文章讲的是 articulation reconstruction。"},
        ],
    )

    result = node_query_rewritten(demo_state)
    print("rewritten_query:", result.get("rewritten_query"))
import re
import sys

from ShortTermMemory import format_history_for_prompt
from RAG_application.logger.logger import logger
from RAG_application.model.llm_utils import get_llm_client
from RAG_application.retrieval_paper.agent.state import RetrievalGraphState, ChatMessage
from RAG_application.utils.load_prompt import load_prompt
from RAG_application.utils.task_utils import add_running_task, add_done_task, set_task_result
from RAG_application.utils.sse_utils import push_to_session, SSEEvent

"""
文章 RAG - 答案生成节点

    step_1 检查是否已有 answer（上游提前终止时）
    step_2 拼 prompt（reranked_docs + history + question）
    step_3 调 LLM 生成 answer（支持流式）
    step_4 写历史记录（预留接口）

读：original_query, rewritten_query, history, paper_id, paper_title, reranked_docs, is_stream
写：prompt, answer
"""

MAX_CONTEXT_CHARS = 12000


def step_1_check_answer(state):
    """
    如果已经有answer，则直接返回并跳过后续生成
    :param state:
    :return:
    """
    answer = (state.get("answer") or "").strip()
    if not answer:
        return False

    session_id = state.get("session_id") or "anonymous"
    is_stream = state.get("is_stream", False)

    logger.info("Step 1: 发现已有 answer，跳过 LLM 生成")
    if is_stream:
        push_to_session(session_id, SSEEvent.DELTA, {"delta": answer})
    else:
        set_task_result(session_id, "answer", answer)
    return True



def _format_history(history: list[ChatMessage] | None) -> str:
    if not history:
        return "（无历史会话）"
    text = format_history_for_prompt(history)
    return text or "（无历史会话）"

def _build_paper_scope(state: RetrievalGraphState) -> str:
    """替代课程的 item_names。"""
    paper_id = (state.get("paper_id") or "").strip()
    paper_title = (state.get("paper_title") or "").strip()

    if paper_id and paper_title:
        return f"限定文章：{paper_title}（paper_id={paper_id}）"
    if paper_id:
        return f"限定文章 paper_id={paper_id}"
    if paper_title:
        return f"限定文章：{paper_title}"
    return "全库检索（未限定单篇文章）"


def step_2_construct_prompt(state):
    """
    根据reranked_docs拼输出的内容，并加载 answer_out.prompt。
    为了给后面的llm进行整合
    :param state:
    :return:
    """
    original_query = (state.get("original_query") or "").strip()
    rewritten_query = (state.get("rewritten_query") or "").strip()
    question = rewritten_query or original_query

    history = state.get("history") or []
    reranked_docs = state.get("reranked_docs") or []

    docs = []
    used = 0

    for i, doc in enumerate(reranked_docs, start = 1):
        text = (doc.get("text") or "").strip()
        if not text:
            continue

        # 加载现有的数据
        source = doc.get("source") or "milvus"
        chunk_id = doc.get("chunk_id")
        title = (doc.get("title") or "").strip()
        paper_title = (doc.get("paper_title") or "").strip()
        section_path = (doc.get("section_path") or "").strip()
        score = doc.get("score")

        meta_parts = [f"[{i}]", f"[{source}]"]

        # 保底策略
        if chunk_id is not None:
            meta_parts.append(f"[chunk_id={chunk_id}]")
        if paper_title:
            meta_parts.append(f"[paper={paper_title}]")
        if section_path:
            meta_parts.append(f"[section={section_path}]")
        if score is not None:
            meta_parts.append(f"[score={float(score):.4f}]")
        if title:
            meta_parts.append(f"[title={title}]")

        block = " ".join(meta_parts) + "\n" + text
        if used + len(block) > MAX_CONTEXT_CHARS:
            break

        docs.append(block)
        used += len(block) + 2

        context_str = "\n\n".join(docs) if docs else "无参考内容"
        history_str = _format_history(history)
        paper_scope = _build_paper_scope(state)

        prompt = load_prompt(
            "answer_out",
            context = context_str,
            history = history_str,
            paper_scope = paper_scope,
            question = question,
        )

        logger.info(f"Prompt 构建完成 | context_blocks={len(docs)} | prompt_len={len(prompt)}")
        return prompt


def step_3_generate_response(state: RetrievalGraphState, prompt: str) -> str:
    """
    调用 LLM 生成答案。返回 answer 字符串。
    """
    session_id = state.get("session_id") or "anonymous"
    is_stream = state.get("is_stream", False)
    llm = get_llm_client()

    if is_stream:
        logger.info("Step 3: 流式生成 answer")
        final_text = ""
        try:
            for chunk in llm.stream(prompt):
                delta = getattr(chunk, "content", "") or ""
                if delta:
                    final_text += delta
                    push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
        except Exception as e:
            logger.error(f"流式生成失败: {e}", exc_info=True)
            push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})
            if not final_text:
                final_text = "抱歉，生成回答时出现错误。"
        return final_text

    logger.info("Step 3: 非流式生成 answer")
    try:
        response = llm.invoke(prompt)
        content = (response.content or "").strip()
        set_task_result(session_id, "answer", content)
        return content
    except Exception as e:
        logger.error(f"生成回答失败: {e}", exc_info=True)
        return "抱歉，生成回答时出现错误。"


def _extract_images_from_docs(docs: list[dict]) -> list[str]:
    """从 reranked_docs 的 Markdown 正文或 url 字段提取图片链接。"""
    images = []
    seen = set()
    md_img_pattern = re.compile(r"!\[.*?\]\((.*?)\)")

    for doc in docs or []:
        url = (doc.get("url") or "").strip()
        if url and url.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg")):
            if url not in seen:
                seen.add(url)
                images.append(url)

        text = (doc.get("text") or "").strip()
        for img_url in md_img_pattern.findall(text):
            img_url = img_url.strip()
            if img_url and img_url not in seen:
                seen.add(img_url)
                images.append(img_url)

    return images


def node_answer_output(state: RetrievalGraphState) -> dict:
    """
    答案生成节点
    :param state:
    :return:
    """

    node_name = sys._getframe().f_code.co_name
    session_id = state.get("session_id") or "anonymous"
    is_stream = state.get("is_stream", False)

    logger.info("--- node_answer_output 开始 ---")
    add_running_task(session_id, node_name, is_stream)

    prompt = state.get("prompt") or ""
    answer = (state.get("answer") or "").strip()

    try:
        # ====================== 步骤1：检查是否已有 answer ======================
        if step_1_check_answer(state):
            return {"answer": answer, "prompt": prompt}

        # ====================== 步骤2：拼接生成 prompt ======================
        prompt = step_2_construct_prompt(state)

        # ====================== 步骤3：生成答案 ======================
        answer = step_3_generate_response(state, prompt)

        image_urls = _extract_images_from_docs(state.get("reranked_docs") or [])

        if is_stream:
            push_to_session(
                session_id,
                SSEEvent.FINAL,
                {
                    "answer": answer,
                    "status": "completed",
                    "image_urls": image_urls,
                },
            )

        logger.info(f"node_answer_output 完成 | answer_len={len(answer)}")
        return {"prompt": prompt, "answer": answer}

    finally:
        add_done_task(session_id, node_name, is_stream)


if __name__ == "__main__":
    mock_state = {
        "session_id": "test_answer_001",
        "original_query": "REArtGS++ 的核心方法是什么？",
        "rewritten_query": "REArtGS++ 文章中 articulation reconstruction 的核心方法是什么？",
        "paper_title": "REArtGS++",
        "paper_id": "paper-001",
        "history": [
            {"role": "user", "content": "我想了解 REArtGS++"},
            {"role": "assistant", "content": "好的，我可以根据文章内容为你解答。"},
        ],
        "reranked_docs": [
            {
                "text": "We propose planar Gaussian splatting with temporal geometry constraints for articulation reconstruction.",
                "title": "## Method",
                "chunk_id": 101,
                "paper_title": "REArtGS++",
                "section_path": "Method > Overview",
                "score": 0.93,
                "source": "milvus",
            },
            {
                "text": "Related work on 3D Gaussian Splatting baselines.",
                "title": "## Related Work",
                "chunk_id": 102,
                "paper_title": "REArtGS++",
                "section_path": "Related Work",
                "score": 0.61,
                "source": "milvus",
            },
        ],
        "is_stream": False,
    }

    result = node_answer_output(mock_state)
    print("=" * 60)
    print("answer preview:")
    print(result.get("answer", "")[:500])












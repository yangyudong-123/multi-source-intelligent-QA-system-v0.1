import sys
from typing import Any

from RAG_application.logger.logger import logger
from RAG_application.model.reranker_utils import get_reranker_model
from RAG_application.retrieval_paper.agent.state import RetrievalGraphState
from RAG_application.utils.task_utils import add_running_task, add_done_task

# 动态 TopK 参数（与课程一致，也可后续改为从 state 读取）
RERANK_MAX_TOPK = 10
RERANK_MIN_TOPK = 1
RERANK_GAP_RATIO = 0.25
RERANK_GAP_ABS = 0.5


def _pick_source_chunks(state: RetrievalGraphState) -> list:
    """
    选择 Rerank 输入源。
    """
    rrf_chunks = state.get("rrf_chunks") or []
    if rrf_chunks:
        logger.info(f"Rerank 输入源: rrf_chunks={len(rrf_chunks)}")
        return rrf_chunks

    embedding_chunks = state.get("embedding_chunks") or []
    logger.info(f"Rerank 输入源: embedding_chunks={len(embedding_chunks)} ")
    return embedding_chunks


def _normalize_chunk(doc):
    """
        检索结果统一格式化工具函数
        1) Milvus hit: {"id": ..., "distance": ..., "entity": {...}}
        2) RRF 拍平 dict: {"chunk_id": ..., "content": ...}
        3) RetrievedChunk: 已是 flat dict
        """
    if not doc:
        return None

    if isinstance(doc, dict):
        if "entity" in doc and isinstance(doc.get("entity"), dict):
            entity = doc["entity"].copy()
            if "distance" not in entity and doc.get("distance") is not None:
                entity["distance"] = doc.get("distance")
            return entity
        return doc

    # pymilvus Hit 等对象（防守式）
    if hasattr(doc, "entity"):
        entity = doc.entity
        if hasattr(entity, "to_dict"):
            return entity.to_dict()
        if isinstance(entity, dict):
            return entity

    return None


def step_1_merge_docs(state):
    """
    将在Milvus中召回的文档进行合并和标准化
    :param state:
    :return:
    """
    source_docs = _pick_source_chunks(state)
    doc_items = []

    for i,raw in enumerate(source_docs):
        entity = _normalize_chunk(raw)
        if not isinstance(entity,dict):
            logger.warning(f"文档格式异常 (index={i}): {type(raw)}")
            continue

        content = entity.get("content") or ""
        if not content:
            logger.debug(f"跳过无 content 文档 (index={i})")
            continue

        chunk_id = entity.get("chunk_id") or entity.get("id")
        title = (
                entity.get("chunk_title")
                or entity.get("section_path")
                or entity.get("paper_title")
                or ""
        )

        doc_items.append(
            {
                "text": content,
                "title": title,
                "chunk_id": chunk_id,
                "paper_id": entity.get("paper_id") or "",
                "paper_title": entity.get("paper_title") or "",
                "section_path": entity.get("section_path") or "",
                "source": "milvus",
            }
        )

    logger.info(f"Step 1: 文档标准化完成，共 {len(doc_items)} 条")
    return doc_items


def step_2_rerank_docs(state, doc_items):
    """
    阶段二：BGE Reranker 重排序。
    """
    question = (state.get("rewritten_query") or state.get("original_query") or "").strip()
    if not doc_items or not question:
        logger.warning("Step 2: 跳过重排序（无文档或无问题）")
        return []

    logger.info(f"Step 2: 开始 Rerank，文档数={len(doc_items)}")

    texts = [x["text"] for x in doc_items]
    sentence_pairs = [[question, t] for t in texts]

    try:
        reranker = get_reranker_model()
        scores = reranker.compute_score(sentence_pairs)

        # 单条时 compute_score 可能返回 float 而不是 list
        if isinstance(scores, (int, float)):
            scores = [float(scores)]

        scored_docs = []
        for item, text, score in zip(doc_items, texts, scores):
            scored_docs.append(
                {
                    "text": text,
                    "title": item.get("title") or "",
                    "score": float(score),
                    "chunk_id": item.get("chunk_id"),
                    "paper_id": item.get("paper_id") or "",
                    "paper_title": item.get("paper_title") or "",
                    "section_path": item.get("section_path") or "",
                    "source": item.get("source") or "milvus",
                    "url": "",
                }
            )

        scored_docs.sort(key = lambda x: x["score"], reverse = True)
        return scored_docs

    except Exception as e:
        logger.error(f"Step 2: Rerank 异常，降级为原始顺序: {e}", exc_info = True)
        return [
            {
                "text": x["text"],
                "title": x.get("title") or "",
                "score": 0.0,
                "chunk_id": x.get("chunk_id"),
                "paper_id": x.get("paper_id") or "",
                "paper_title": x.get("paper_title") or "",
                "section_path": x.get("section_path") or "",
                "source": x.get("source") or "milvus",
                "url": "",
            }
            for x in doc_items
        ]


def step_3_topk(scored_docs: list[dict], max_topk: int) -> list[dict]:
    """
    阶段三：动态 TopK（课程同款断崖截断）。
    max_topk 来自 state.rerank_top_k。
    """
    if not scored_docs:
        return []

    hard_max = min(max_topk, RERANK_MAX_TOPK, len(scored_docs))
    min_topk = min(RERANK_MIN_TOPK, hard_max)
    topk = hard_max

    if topk > min_topk:
        for i in range(min_topk - 1, topk - 1):
            s1 = scored_docs[i].get("score", 0.0)
            s2 = scored_docs[i + 1].get("score", 0.0)
            gap = s1 - s2
            rel = gap / (abs(s1) + 1e-6)
            if gap >= RERANK_GAP_ABS or rel >= RERANK_GAP_RATIO:
                logger.info(
                    f"Step 3: 断崖截断 @ index={i} "
                    f"(Score {s1:.4f} -> {s2:.4f}, Gap={gap:.4f})"
                )
                topk = i + 1
                break

    topk_docs = scored_docs[:topk]
    logger.info(f"Step 3: 保留 {len(topk_docs)} 条 (max_topk={max_topk})")
    return topk_docs


def node_rerank(state):
    """
    rerank节点，将检索到的文档进行重排序，提高与用户问题的相关性
    :param state:
    :return:
    """

    node_name = sys._getframe().f_code.co_name
    session_id = state.get("session_id") or "anonymous"
    is_stream = state.get("is_stream", False)

    logger.info("--- node_rerank 开始 ---")
    add_running_task(session_id, node_name, is_stream)

    try:
        max_topk = state.get("rerank_top_k")

        # ================== 步骤1、将Milvus中召回的文档进行合并和标准化 ==================
        doc_items = step_1_merge_docs(state)

        # ================== 步骤2、将合并后的文档进行重排序 ==================
        scored_docs = step_2_rerank_docs(state, doc_items)

        # ================== 步骤3、动态保留前 topk 条文档 ==================
        topk_docs = step_3_topk(scored_docs, max_topk = max_topk)

        logger.info(f"node_rerank 完成，输出 {len(topk_docs)} 条")
        return {"reranked_docs": topk_docs}

    finally:
        add_done_task(session_id, node_name, is_stream)



if __name__ == "__main__":
    mock_state = {
        "session_id": "test_rerank_001",
        "rewritten_query": "REArtGS++ 的核心方法是什么？",
        "rerank_top_k": 5,
        "is_stream": False,
        "embedding_chunks": [
            {
                "id": 101,
                "distance": 0.82,
                "entity": {
                    "chunk_id": 101,
                    "content": "We propose a planar Gaussian splatting method for articulation reconstruction.",
                    "chunk_title": "## Method",
                    "section_path": "Method",
                    "paper_id": "paper-001",
                    "paper_title": "REArtGS++",
                },
            },
            {
                "id": 102,
                "distance": 0.75,
                "entity": {
                    "chunk_id": 102,
                    "content": "Related work on 3D Gaussian Splatting baseline methods.",
                    "chunk_title": "## Related Work",
                    "section_path": "Related Work",
                    "paper_id": "paper-001",
                    "paper_title": "REArtGS++",
                },
            },
        ],
    }

    result = node_rerank(mock_state)
    for i, doc in enumerate(result.get("reranked_docs", []), 1):
        print(f"Rank {i} | score={doc['score']:.4f} | title={doc['title']} | text={doc['text'][:60]}...")































import os
import sys

from RAG_application.logger.logger import logger
from RAG_application.config.milvus_config import milvus_config
from RAG_application.model.embedding_utils import generate_embeddings
from RAG_application.clients.milvus_utils import (
    get_milvus_client,
    build_paper_id_filter,
    create_hybrid_search_requests,
    hybrid_search,
    DEFAULT_CHUNK_OUTPUT_FIELDS,
)
from RAG_application.retrieval_paper.agent.state import RetrievalGraphState
from RAG_application.utils.task_utils import add_running_task, add_done_task


def _resolve_query(state: RetrievalGraphState) -> str:
    """
    解析检索用 query。
    课程只读 rewritten_query；文章 MVP 没有 item_name_confirm，
    因此 rewritten_query 为空时 fallback 到 original_query。
    """
    query = (state.get("rewritten_query") or "").strip()
    if not query:
        query = (state.get("original_query") or "").strip()
    return query

def node_search_embedding(state: RetrievalGraphState) -> dict :
    """
       核心节点函数：基于 paper_id（可选）+ 用户问题，执行 Milvus 混合检索。

       流程：
           用户问题向量化
           → 构造混合搜索请求
           → 执行稠密 + 稀疏混合检索
           → 返回 embedding_chunks

       :param state: 会话状态，关键字段：
           {
               "session_id": str,                 # 会话唯一标识
               "rewritten_query": str,            # 改写后问题（优先）
               "original_query": str,             # 原始问题
               "paper_id": str,                   # 可选，限定某篇文章内检索
               "search_limit": int,               # 单路候选数，默认 10
               "final_top_k": int,                # 最终返回数，默认 5
               "hybrid_ranker_weights": tuple,    # (dense, sparse)，默认 (0.8, 0.2)
               "hybrid_norm_score": bool,         # 是否归一化后再融合
               "enable_standard_search": bool,    # 是否启用本路检索
               "is_stream": bool,                 # 是否流式
           }

       :return:
           {
               "embedding_chunks": List[Dict]   # Milvus 检索结果；无结果则为 []
               每个元素格式： {"id": ..., "distance": ..., "entity": {...}}
           }
       """
    node_name = sys._getframe().f_code.co_name
    session_id = state.get("session_id") or "anonymous"
    is_stream = state.get("is_stream", False)

    logger.info("--- node_search_embedding 开始处理 ---")
    add_running_task(session_id, node_name, is_stream)

    try:
        # 检查是否使用便准检索功能
        if not state.get("enable_standard_search", True):
            logger.info("enable_standard_search=False，跳过标准检索")
            return {"embedding_chunks": []}


        # ================================= 1、 提取需要的参数 =================================
        query = _resolve_query(state)      # 用户问题 或者 LLM改写问题
        paper_id = (state.get("paper_id") or "").strip()  # 可选，限定某篇文章内检索
        search_limit = int(state.get("search_limit") or 10)  # 单路候选数，默认 10
        final_top_k = int(state.get("final_top_k") or 5)  # 最终返回数，默认 5
        ranker_weights = state.get("hybrid_ranker_weights") or (0.8, 0.2)  # (dense, sparse)，默认 (0.8, 0.2)
        norm_score = bool(state.get("hybrid_norm_score", True))  # 是否归一化后再融合
        logger.info(
            f"核心入参提取: query='{query}', paper_id={paper_id or '全库'}, "
            f"search_limit={search_limit}, final_top_k={final_top_k}, "
            f"ranker_weights={ranker_weights}, norm_score={norm_score}"
        )

        # 没有问题的兜底
        if not query:
            logger.error("query为空，跳过检索，返回")
            # return {"embedding_chunks": []}
            raise Exception("query为空，跳过检索")


        # ========================== 2、 对（改写后的）用户问题做 BGE-M3 稀疏/稠密向量化 ==========================
        logger.info(
            f"开始为文本获取嵌入值: {query[:50]}..."
            if len(query) > 50
            else f"开始为“{query}”文本获取嵌入值..."
        )
        embeddings = generate_embeddings([query])
        dense_vec = embeddings.get("dense")[0]
        sparse_vec = embeddings.get("sparse")[0]
        logger.debug(f"向量生成成功: dense_dim={len(dense_vec)}, sparse_nnz={len(sparse_vec)}")


        # ========================== 3、准备与Milvus连接  ==========================
        collection_name = milvus_config.chunks_collection or os.environ.get("CHUNKS_COLLECTION")
        logger.info(f"正在连接 Milvus，目标集合 '{collection_name}'...")

        if not collection_name:
            raise RuntimeError("未配置 CHUNKS_COLLECTION")

        milvus_client = get_milvus_client()
        if milvus_client is None:
            raise RuntimeError("Milvus 连接失败，请检查 MILVUS_URL")


        # ========================== 4、构造过滤信息  ==========================
        expr = build_paper_id_filter(paper_id) if paper_id else None
        if expr:
            logger.info(f"创建搜索请求过滤表达式: {expr}")
        else:
            logger.info("未指定 paper_id，将在全库 chunk 中检索")


        # ========================== 5、构造稠密+稀疏 向量混合搜索请求  ==========================
        reqs = create_hybrid_search_requests(
            dense_vector = dense_vec,
            sparse_vector = sparse_vec,
            expr = expr,
            limit = search_limit,
        )


        # ========================== 6、执行Milvus混合检索  ==========================
        logger.info("开始执行Milvus混合检索...")
        res = hybrid_search(
            client = milvus_client,
            collection_name = collection_name,
            reqs = reqs,
            ranker_weights = ranker_weights,
            norm_score = norm_score,
            limit = final_top_k,
            output_fields = DEFAULT_CHUNK_OUTPUT_FIELDS,  # 返回指定字业务段
        )

        return {"embedding_chunks": res[0] if res else []}


    except Exception as e:
        logger.error(f"node_search_embedding 运行时错误：{e}")
    finally:
        add_done_task(session_id, node_name, is_stream)



if __name__ == "__main__":
    from RAG_application.retrieval_paper.agent.state import create_default_state

    test_state = create_default_state(
        session_id="test_search_embedding_001",
        original_query="articulation reconstruction 是怎么做的？",
        rewritten_query="",  # 留空，测试 fallback 到 original_query
        paper_id= "", #"74d0fa88-86ec-42cc-a96c-12762622df1d",
        enable_standard_search=True,
        search_limit=10,
        final_top_k=5,
        hybrid_ranker_weights=(0.8, 0.2),
        hybrid_norm_score=True,
        is_stream=False,
    )

    print("\n>>> 开始测试 node_search_embedding 节点...")
    try:
        result = node_search_embedding(test_state)
        chunks = result.get("embedding_chunks", [])
        print(f"\n>>> 测试完成！检索到 {len(chunks)} 条结果")

        if chunks:
            print("\n>>> Top 1 结果详情:")
            top1 = chunks[0]
            print(f"ID       : {top1.get('id')}")
            print(f"Distance : {top1.get('distance')}")
            entity = top1.get("entity", {})
            print(f"chunk_id : {entity.get('chunk_id')}")
            print(f"paper_id : {entity.get('paper_id')}")
            print(f"paper_title: {entity.get('paper_title')}")
            print(f"chunk_title: {entity.get('chunk_title')}")
            print(f"section  : {entity.get('section_path')}")
            print(f"Content Preview: {(entity.get('content') or '')[:120]}...")
        else:
            print(
                "\n>>> 警告：未检索到任何结果，请检查："
                "1) Milvus 是否有数据  2) paper_id 是否匹配  3) insert 后是否 flush"
            )

    except Exception as e:
        logger.error(f"测试运行失败: {e}", exc_info=True)
















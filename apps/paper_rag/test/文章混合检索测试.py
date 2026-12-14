"""
Milvus 混合检索测试（dense + sparse）

目的：
    验证「用户问题 → BGE-M3 向量化 → Milvus hybrid_search」能否召回文章 chunk。
    这是 query_paper 查询链路的第一步前置验证。

运行前：
    1. Docker 中 Milvus 已启动
    2. 已执行 node_import_milvus，collection 里有数据
    3. 设置 PYTHONPATH

运行示例：
    set PYTHONPATH=E:\AI_Agent_Development\paper_RAG\paper_RAG
    python test\文章混合检索测试.py

可选环境变量：
    TEST_PAPER_ID  限定在某篇文章内检索；留空则全库检索
    TEST_QUERY     测试问题
"""

import os

from RAG_application.project_env import load_project_env

load_project_env()

from RAG_application.logger.logger import logger
from RAG_application.config.milvus_config import milvus_config
from RAG_application.model.embedding_utils import generate_embeddings
from RAG_application.clients.milvus_utils import (
    get_milvus_client,
    create_hybrid_search_requests,
    hybrid_search,
    build_paper_id_filter,
    DEFAULT_CHUNK_OUTPUT_FIELDS,
)

# ===================== 配置区（按本机修改） =====================

# 改成你 Milvus 里真实存在的 paper_id
# 若留空字符串 ""，则不做 paper_id 过滤，在全库检索
TEST_PAPER_ID = os.getenv("TEST_PAPER_ID", "74d0fa88-86ec-42cc-a96c-12762622df1d")

# 测试问题：尽量和你已入库文章内容相关
TEST_QUERY = os.getenv(
    "TEST_QUERY",
    "articulation reconstruction 是怎么做的？",
)


def run_hybrid_search_test():
    """执行一次完整的混合检索测试。"""

    # ---------- 1. 连接 Milvus ----------
    client = get_milvus_client()
    assert client is not None, "Milvus 连接失败，请先 docker compose up milvus"

    collection = milvus_config.chunks_collection
    assert collection, "未配置 CHUNKS_COLLECTION"

    logger.info(f"collection = {collection}")
    logger.info(f"query = {TEST_QUERY}")
    logger.info(f"paper_id filter = {TEST_PAPER_ID or '无（全库检索）'}")

    # ---------- 2. 把用户问题向量化 ----------
    # 必须用和入库相同的 BGE-M3 模型，否则向量空间不一致，检索效果会很差
    logger.info("开始为查询文本生成 dense + sparse 向量...")
    embeddings = generate_embeddings([TEST_QUERY])
    dense_vec = embeddings["dense"][0]    # 1024 维
    sparse_vec = embeddings["sparse"][0]  # dict[int, float]
    logger.info(f"向量生成完成 | dense_dim={len(dense_vec)} | sparse_nnz={len(sparse_vec)}")

    # ---------- 3. 构造 filter（可选） ----------
    # 若指定 paper_id，则只在该文章的 chunk 中检索
    expr = build_paper_id_filter(TEST_PAPER_ID) if TEST_PAPER_ID else None
    if expr:
        logger.info(f"检索过滤表达式：{expr}")

    # ---------- 4. 构造双路检索请求 ----------
    # limit=10 表示 dense 路取 10 条候选，sparse 路也取 10 条候选
    # 最终融合后由 hybrid_search 的 limit=5 决定返回几条
    reqs = create_hybrid_search_requests(
        dense_vector=dense_vec,
        sparse_vector=sparse_vec,
        expr=expr,
        limit=10,
    )

    # ---------- 5. 执行混合检索 ----------
    res = hybrid_search(
        client=client,
        collection_name=collection,
        reqs=reqs,
        ranker_weights=(0.5, 0.5),   # dense / sparse 各 50% 权重
        limit=5,                       # 最终返回 Top 5
        output_fields=DEFAULT_CHUNK_OUTPUT_FIELDS,
    )

    # ---------- 6. 断言与打印结果 ----------
    assert res is not None, "hybrid_search 返回 None，请检查 collection 是否已 load、是否有数据"
    hits = res[0]  # 第一个查询的结果列表
    assert len(hits) > 0, (
        "未检索到任何 chunk。"
        "请确认：1) Milvus 中已有数据 2) TEST_PAPER_ID 是否正确 3) insert 后是否 flush"
    )

    logger.info(f"检索到 {len(hits)} 条结果")
    for i, hit in enumerate(hits, start=1):
        entity = hit.get("entity") or {}
        print("-" * 60)
        print(f"Rank {i} | distance={hit.get('distance')}")
        print(f"chunk_id   : {entity.get('chunk_id')}")
        print(f"paper_id   : {entity.get('paper_id')}")
        print(f"paper_title: {entity.get('paper_title')}")
        print(f"chunk_title: {entity.get('chunk_title')}")
        print(f"section    : {entity.get('section_path')}")
        print(f"content    : {(entity.get('content') or '')[:150]}...")

    logger.info("✅ 混合检索测试通过")


if __name__ == "__main__":
    try:
        run_hybrid_search_test()
    except AssertionError as e:
        logger.error(f"❌ 断言失败: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ 测试异常: {e}")
        raise
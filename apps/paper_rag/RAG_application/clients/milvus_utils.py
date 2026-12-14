import os
from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker
from RAG_application.config.milvus_config import milvus_config
from RAG_application.logger.logger import logger
from RAG_application.utils.escape_milvus_string_utils import escape_milvus_string

DEFAULT_CHUNK_OUTPUT_FIELDS = [
    "chunk_id",          # Milvus 自增主键
    "content",           # chunk 正文
    "chunk_title",       # 当前小节标题，如 "## Introduction"
    "parent_title",      # MD 上一级标题
    "section_path",      # 层级路径，如 "Introduction > Background"
    "section_level",     # 标题级别 1~6
    "part",              # 同章节二次切分序号
    "paper_id",          # 文章唯一 ID（幂等删除 / 检索过滤用）
    "paper_title",       # 文章标题
    "source_file_name",  # 原始 PDF 文件名
]

# 全局Milvus客户端实例，实现单例复用
_milvus_client = None


def get_milvus_client():
    """
    Milvus客户端单例获取方法
    实现客户端连接复用，避免重复创建连接消耗资源
    :return: MilvusClient实例，连接失败返回None
    """
    try:
        global _milvus_client
        # 单例判断：未初始化则创建新连接
        if _milvus_client is None:
            milvus_uri = milvus_config.milvus_url
            # 校验Milvus连接地址配置
            if not milvus_uri:
                logger.error("Milvus客户端连接失败：缺少MILVUS_URL环境变量配置")
                return None
            # 初始化Milvus客户端
            _milvus_client = MilvusClient(uri=milvus_uri)
            logger.info("Milvus客户端连接成功")
        return _milvus_client
    except Exception as e:
        logger.error(f"Milvus客户端连接异常：{str(e)}", exc_info=True)
        return None

def build_paper_id_filter(paper_id: str) -> str:
    """
    构造 Milvus 标量过滤表达式，用于「只在某一篇文章内检索」。
    示例：
        paper_id = "test-paper-001"
        expr = build_paper_id_filter(paper_id)
        # 结果：paper_id == "test-paper-001"

    为什么要 escape：
        paper_id 若含引号等特殊字符，直接拼 filter 会语法报错

    :param paper_id: 文章 ID
    :return: Milvus filter 表达式字符串
    """
    safe_id = escape_milvus_string((paper_id or "").strip())
    return f'paper_id == "{safe_id}"'


def _coerce_int64_ids(ids):
    """
    把 chunk_id 列表转为 Milvus 要求的 int64 主键。

    :param ids: 任意类型的 id 列表
    :return: (有效 id 列表, 无效 id 列表)
    """
    ok, bad = [], []
    for x in ids or []:
        if x is None:
            continue
        try:
            ok.append(int(x))
        except Exception:
            bad.append(x)
    return ok, bad


def fetch_chunks_by_chunk_ids(
    client,
    collection_name: str,
    chunk_ids,
    *,
    output_fields=None,
    batch_size: int = 100,
):
    """
    通过 chunk_id 主键批量回查 Milvus 中的 chunk。

    使用场景：
    - 检索阶段只拿到 chunk_id，后续要补全 content / chunk_title 等字段
    - Rerank 或 LLM 引用时需要完整正文

    查询策略：
    1. 优先 client.get(ids=...)     主键直查，性能最好
    2. 失败则回退 client.query(filter=chunk_id in [...])

    :param client: MilvusClient
    :param collection_name: collection 名称
    :param chunk_ids: 主键列表
    :param output_fields: 需要返回的字段；默认 DEFAULT_CHUNK_OUTPUT_FIELDS
    :param batch_size: 分批大小，避免一次查太多
    :return: List[dict]，每个元素是一条 chunk 记录
    """
    if client is None or not collection_name:
        return []

    if output_fields is None:
        output_fields = DEFAULT_CHUNK_OUTPUT_FIELDS

    ok_ids, bad_ids = _coerce_int64_ids(chunk_ids)
    if bad_ids:
        logger.warning(f"存在无法转换为 INT64 的 chunk_id，已跳过：{bad_ids}")
    if not ok_ids:
        return []

    results = []
    for i in range(0, len(ok_ids), batch_size):
        batch = ok_ids[i: i + batch_size]

        # 方式 1：主键 get
        if hasattr(client, "get"):
            try:
                got = client.get(
                    collection_name=collection_name,
                    ids=batch,
                    output_fields=output_fields,
                )
                if got:
                    results.extend(got)
                continue
            except Exception as e:
                logger.warning(f"Milvus get 查询失败，回退 query：{e}")

        # 方式 2：filter query 兜底
        try:
            expr = f"chunk_id in [{', '.join(str(x) for x in batch)}]"
            q = client.query(
                collection_name=collection_name,
                filter=expr,
                output_fields=output_fields,
            )
            if q:
                results.extend(q)
        except Exception as e:
            logger.error(f"Milvus query 批量查询 chunk_id 失败：{e}", exc_info=True)

    return results


def create_hybrid_search_requests(
    dense_vector,
    sparse_vector,
    dense_params=None,
    sparse_params=None,
    expr=None,
    limit=10,
):
    """
    构建 Milvus 混合检索所需的两个 AnnSearchRequest。

    BGE-M3 同时产出：
    - dense_vector  : 1024 维语义向量 → 适合语义相似度
    - sparse_vector : 稀疏关键词向量   → 适合关键词匹配

    混合检索 = 两路分别搜 TopK，再用 WeightedRanker 融合。

    :param dense_vector: 查询文本的稠密向量，list[float]
    :param sparse_vector: 查询文本的稀疏向量，dict[int, float]
    :param dense_params: 稠密检索参数，默认 COSINE（与建库索引一致）
    :param sparse_params: 稀疏检索参数，默认 IP
    :param expr: 标量过滤表达式，如 paper_id == "xxx"；None 表示不过滤
    :param limit: 单路检索各自返回的候选数量（不是最终融合数量）
    :return: [dense_req, sparse_req]
    """
    if dense_params is None:
        dense_params = {"metric_type": "COSINE"}
    if sparse_params is None:
        sparse_params = {"metric_type": "IP"}

    # 稠密向量检索请求
    dense_req = AnnSearchRequest(
        data=[dense_vector],           # 查询向量，必须是「列表包一层」
        anns_field="dense_vector",     # collection 里稠密向量字段名
        param=dense_params,
        expr=expr,                     # 两路检索共用同一个 filter
        limit=limit,
    )

    # 稀疏向量检索请求
    sparse_req = AnnSearchRequest(
        data=[sparse_vector],
        anns_field="sparse_vector",
        param=sparse_params,
        expr=expr,
        limit=limit,
    )

    return [dense_req, sparse_req]


def hybrid_search(
    client,
    collection_name,
    reqs,
    ranker_weights=(0.5, 0.5),
    norm_score=False,
    limit=5,
    output_fields=None,
    search_params=None,
):
    """
    执行 Milvus 稠密 + 稀疏混合检索。

    流程：
    1. 用 WeightedRanker 融合 dense / sparse 两路结果
    2. 返回最终 Top limit 条

    返回结构（MilvusClient 标准格式）：
        [
            [
                {
                    "id": 468234623060578130,
                    "distance": 0.83,
                    "entity": {
                        "chunk_id": ...,
                        "content": ...,
                        ...
                    }
                },
                ...
            ]
        ]

    注意：
    - 第一层 list 对应 batch query 数；我们每次只查 1 个问题，所以取 res[0]
    - search 前会尝试 load_collection，否则可能搜不到刚入库的数据

    :param client: MilvusClient
    :param collection_name: collection 名，如 paper_RAG_chunks
    :param reqs: create_hybrid_search_requests 的返回值
    :param ranker_weights: (dense权重, sparse权重)，默认各 0.5
    :param norm_score: 融合前是否先归一化分数
    :param limit: 最终返回条数
    :param output_fields: 返回哪些标量字段
    :param search_params: 额外搜索参数，如 HNSW 的 ef
    :return: 检索结果；失败返回 None
    """
    try:
        # 加权融合器：把 dense 路和 sparse 路的分数按权重合并
        rerank = WeightedRanker(
            ranker_weights[0],
            ranker_weights[1],
            norm_score=norm_score,
        )

        if output_fields is None:
            output_fields = DEFAULT_CHUNK_OUTPUT_FIELDS

        # 检索前加载 collection（未 load 时 hybrid_search 可能失败或结果为空）
        if hasattr(client, "load_collection"):
            try:
                client.load_collection(collection_name=collection_name)
            except Exception as e:
                logger.warning(f"load_collection 失败（可能已加载）：{e}")

        res = client.hybrid_search(
            collection_name=collection_name,
            reqs=reqs,
            ranker=rerank,
            limit=limit,
            output_fields=output_fields,
            search_params=search_params,
        )

        hit_count = len(res[0]) if res and res[0] else 0
        logger.info(f"Milvus 混合检索完成 | collection={collection_name} | hits={hit_count}")
        return res

    except Exception as e:
        logger.error(f"Milvus 混合检索失败 | collection={collection_name} | {e}", exc_info=True)
        return None

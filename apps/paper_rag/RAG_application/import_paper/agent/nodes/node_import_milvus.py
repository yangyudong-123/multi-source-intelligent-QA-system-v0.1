import sys
from typing import Any, Dict, List

from pymilvus import DataType
from RAG_application.import_paper.agent.state import ImportGraphState
from RAG_application.clients.milvus_utils import get_milvus_client
from RAG_application.config.milvus_config import milvus_config
from RAG_application.logger.logger import logger
from RAG_application.utils.task_utils import add_running_task, add_done_task
from RAG_application.utils.escape_milvus_string_utils import escape_milvus_string

CHUNKS_COLLECTION_NAME = milvus_config.chunks_collection


# ==========================================
# Milvus切片数据入库核心节点
# 核心能力：将上游向量化后的文本切片批量存入Milvus，实现幂等性写入
# 核心设计：
#   1. 幂等性：插入前删除同item_name旧数据，避免重复存储
#   2. 自动建表：集合不存在时自动创建Schema和向量索引，无需手动初始化
#   3. 数据校验：前置校验切片有效性、向量字段完整性，避免脏数据入库
#   4. 主键回填：将Milvus自增的chunk_id回填到切片，供下游业务使用
# 依赖上游：BGE-M3向量化节点（提供dense_vector/sparse_vector字段）
# ==========================================

def step_1_validate_inputs(state):
    """
    核心校验项：
        1. chunks非空且为列表类型
        2. 切片包含dense_vector核心字段（上游向量化节点必输）
        3. 提取向量维度，为集合创建/索引构建提供依据
    :param state:
    :return:
    """
    chunks_json_data = state["chunks"]

    # 检验chunks非空
    if not isinstance(chunks_json_data, list) or not chunks_json_data:
        raise ValueError("输入数据无效，请检查输入数据")
    # 校验：切片包含dense_vector字段
    first_chunk = chunks_json_data[0]
    if "dense_vector" not in first_chunk:
        logger.error("Milvus入库校验失败：切片缺失dense_vector字段，上游向量化节点可能执行失败")
        raise ValueError("Milvus入库校验失败：切片缺失dense_vector字段，上游向量化节点可能执行失败")

    vector_dimension = len(first_chunk["dense_vector"])
    paper_id = first_chunk.get("paper_id", "无")
    logger.info(f"Milvus 入库校验通过 | 切片数={len(first_chunk)} | dim={vector_dimension} | paper_id={paper_id}")
    return chunks_json_data, vector_dimension


def create_collection(client, collection_name: str, vector_dimension: int):
    # 创建数据表 Schema（表结构定义）
    schema = client.create_schema(auto_id = True, enable_dynamic_fields = True)
    schema.add_field(field_name = "chunk_id", datatype = DataType.INT64, is_primary = True, auto_id = True)
    schema.add_field(field_name = "content", datatype = DataType.VARCHAR, max_length = 65535)
    schema.add_field(field_name = "chunk_title", datatype = DataType.VARCHAR, max_length = 65535)
    schema.add_field(field_name = "parent_title", datatype = DataType.VARCHAR, max_length = 65535)
    schema.add_field(field_name = "section_path", datatype = DataType.VARCHAR, max_length = 65535)
    schema.add_field(field_name = "section_level", datatype = DataType.INT32)
    schema.add_field(field_name = "part", datatype = DataType.INT8)
    schema.add_field(field_name = "paper_id", datatype = DataType.VARCHAR, max_length = 512)
    schema.add_field(field_name = "paper_title", datatype = DataType.VARCHAR, max_length = 65535)
    schema.add_field(field_name = "source_file_name", datatype = DataType.VARCHAR, max_length = 65535)
    schema.add_field(field_name = "sparse_vector", datatype = DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name = "dense_vector", datatype = DataType.FLOAT_VECTOR, dim = vector_dimension)

    # 构建索引参数：为向量字段创建索引，提升检索性能
    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name = "dense_vector",
        index_name = "dense_vector_index",
        index_type = "HNSW",
        metric_type = "COSINE",
        params = {"M": 16, "efConstruction": 200},
    )
    index_params.add_index(
        field_name = "sparse_vector",
        index_name = "sparse_vector_index",
        index_type = "SPARSE_INVERTED_INDEX",
        metric_type = "IP",  # 内积
        params = {"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
    )
    client.create_collection(
        collection_name = collection_name,
        schema = schema, index_params = index_params,
    )


def step_2_prepare_collection(vector_dimension):
    """
    核心逻辑：
        1. 获取Milvus单例客户端，验证连接有效性
        2. 集合不存在则自动创建（Schema+索引），存在则直接复用
    :param vector_dimension:
    :return:
    """
    logger.info(f"开始准备Milvus环境，目标集合：{CHUNKS_COLLECTION_NAME}")

    milvus_client = get_milvus_client()
    if not milvus_client:
        logger.error("Milvus 连接失败，请检查配置")
        raise ValueError("Milvus 连接失败，请检查配置")

    # 验证集合名称配置
    if not CHUNKS_COLLECTION_NAME:
        logger.error("Milvus集合名称未配置：CHUNKS_COLLECTION_NAME为空")
        raise ValueError("未配置CHUNKS_COLLECTION集合名称")

    # 集合不存在则自动创建
    if not milvus_client.has_collection(collection_name = CHUNKS_COLLECTION_NAME):
        logger.info(f"Milvus集合{CHUNKS_COLLECTION_NAME}不存在，开始自动创建Schema和索引")
        create_collection(milvus_client, CHUNKS_COLLECTION_NAME, vector_dimension)
    else:
        logger.info(f"Milvus集合{CHUNKS_COLLECTION_NAME}已存在，直接复用")

    return milvus_client


def _clear_chunks_by_paper_id(milvus_client, collection_name, paper_id):
    """
    根据 paper_id 删除Milvus中的旧切片数据
    :param milvus_client:
    :param collection_name:
    :param paper_id:
    :return:
    """
    pid = (paper_id or "").strip()
    if not pid or not collection_name:
        return
    if not milvus_client.has_collection(collection_name = collection_name): # 检测数据表是否存在，表不存在无需删除，直接返回
        return

    try:
        safe_id = escape_milvus_string(pid) # 字符串转义函数，规避paper_id包含引号、斜杠等特殊字符，防止 SQL 注入、过滤表达式语法报错；
        filter_expr = f'paper_id == "{safe_id}"'
        logger.info(f"删除旧数据：collection={collection_name}, paper_id={pid}")
        milvus_client.delete(collection_name = collection_name, filter = filter_expr)

        if hasattr(milvus_client, "flush"): # 强制刷盘
            try:
                milvus_client.flush(collection_name = collection_name)
            except Exception as e:
                logger.warning(f"flush 失败：{e}")

    except Exception as e:
        logger.error(f"Milvus幂等性清理失败：paper_id={pid} | 错误：{str(e)}", exc_info = True)
        raise ValueError(f"幂等清理失败（paper_id={pid}）: {e}")

def step_3_clean_old_data(milvus_client, chunks_json_data):
    """
    步骤3：幂等性处理 - 基于paper_id 清理旧数据
    核心设计：
        插入新数据前删除同paper_id的所有旧切片，确保多次执行仅保留最新数据
        支持多item_name批量清理，自动去重避免重复操作
    :param milvus_client:
    :param chunks_json_data:
    :return:
    """
    paper_ids = sorted(
        {
            pid
            for x in chunks_json_data or []
            if (pid := str(x.get("paper_id", "")).strip())
        },
    )

    if not paper_ids:
        logger.warning("幂等清理跳过：chunks 中无有效 paper_id")
        return

    for paper_id in paper_ids:
        _clear_chunks_by_paper_id(milvus_client, CHUNKS_COLLECTION_NAME, paper_id)


def step_4_insert_data(milvus_client, chunks_json_data):
    """
    核心逻辑：
        1. 移除手动chunk_id：Milvus自动生成主键，避免冲突
        2. 批量插入数据：提升入库效率，减少Milvus连接次数
        3. 回填chunk_id：将Milvus生成的自增主键回填到切片，供下游业务使用
    :param milvus_client:
    :param chunks_json_data:
    :return:
    """
    data_to_insert = []
    for item in chunks_json_data:
        item_copy = item.copy()
        item_copy.pop("chunk_id", None)  # 去掉切分时的临时序号
        data_to_insert.append(item_copy)

    insert_result = milvus_client.insert(collection_name = CHUNKS_COLLECTION_NAME,data = data_to_insert)
    if hasattr(milvus_client, "flush"):
        milvus_client.flush(collection_name = CHUNKS_COLLECTION_NAME)

    # 主键回填：将Milvus生成的chunk_id回填到原始切片
    inserted_ids = insert_result.get("ids", [])

    if inserted_ids and len(inserted_ids) == len(chunks_json_data):
        for idx, item in enumerate(chunks_json_data):
            item["chunk_id"] = inserted_ids[idx]  # Milvus 真实主键
    else:
        logger.warning("chunk_id 回填数量不一致")

    return chunks_json_data



def node_import_milvus(state: ImportGraphState) -> ImportGraphState:
    current_node = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行节点：{current_node}")
    add_running_task(state["task_id"], current_node)

    try:
        # =================== 步骤1、输入数据有效性校验 ===================
        chunks_json_data, vector_dimension = step_1_validate_inputs(state)

        # =================== 步骤2、Milvus客户端连接+集合准备 ===================
        milvus_client = step_2_prepare_collection(vector_dimension)

        # =================== 步骤3、做幂等性处理；同一篇文章导入时，先删除旧chunk，再插入新的chunk===================
        step_3_clean_old_data(milvus_client, chunks_json_data)

        # =================== 步骤4、Milvus批量插入新数据+主键chunk_id回填 ===================
        updated_chunks = step_4_insert_data(milvus_client, chunks_json_data)

        state["chunks"] = updated_chunks

        add_done_task(state["task_id"], current_node)
        logger.info("Milvus 入库完成")

    except Exception as e:
        logger.error(f"Milvus 入库失败：{e}", exc_info = True)
        raise ValueError(f"Milvus 导入过程中发生错误: {e}")

    return state



if __name__ == "__main__":
    from RAG_application.project_env import load_project_env

    load_project_env()
    dim = 1024
    test_state = {
        "task_id": "test_milvus_001",
        "chunks": [
            {
                "content": "Milvus 测试文本 1",
                "chunk_title": "## Introduction",
                "parent_title": "",
                "section_level": 2,
                "section_path": "Introduction",
                "part": 0,
                "paper_id": "test-paper-001",
                "paper_title": "REArtGS++",
                "source_file_name": "test.pdf",
                "chunk_id": 1,
                "dense_vector": [0.01] * dim,
                "sparse_vector": {1: 0.5, 10: 0.8},
            },
            {
                "content": "Milvus 测试文本 2",
                "chunk_title": "## Method",
                "parent_title": "",
                "section_level": 2,
                "section_path": "Method",
                "part": 0,
                "paper_id": "test-paper-001",
                "paper_title": "REArtGS++",
                "source_file_name": "test.pdf",
                "chunk_id": 2,
                "dense_vector": [0.02] * dim,
                "sparse_vector": {2: 0.6, 20: 0.7},
            },
        ],
    }
    result = node_import_milvus(test_state)
    print("入库后 chunks 数量:", len(result["chunks"]))
    print("第一个 chunk_id:", result["chunks"][0].get("chunk_id"))















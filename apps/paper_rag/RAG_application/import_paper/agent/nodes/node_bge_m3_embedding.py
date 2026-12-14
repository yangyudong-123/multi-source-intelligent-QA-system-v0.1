import os
import sys
from typing import Any, Dict, List

from RAG_application.import_paper.agent.state import ImportGraphState
from RAG_application.model.embedding_utils import get_bge_m3_ef, generate_embeddings
from RAG_application.utils.task_utils import add_running_task, add_done_task
from RAG_application.logger.logger import logger

DEFAULT_BATCH_SIZE = 5

def build_embedding_text(chunk: Dict[str, Any]) -> str:
    """
    该函数专门格式化拼接文本，为 BGE-M3 嵌入模型整理规范输入文本，
    把切块的章节路径、文章标题、段落标题和正文内容有序组合，让向量更贴合语义、检索更精准；
    遇到空正文直接返回空字符串，适配上层向量化代码的空文本校验规则
    :param chunk:
    :return:
    """
    content = (chunk.get("content") or "").strip()
    if not content:
        return ""

    paper_title = chunk.get("paper_title") or ""
    section_path = chunk.get("section_path") or ""
    chunk_title = chunk.get("chunk_title") or ""

    parts = []
    if paper_title:
        parts.append(f"文章：{paper_title}")
    if section_path:
        parts.append(f"章节：{section_path}")
    elif chunk_title:
        parts.append(f"标题：{chunk_title}")
    parts.append(f"内容：{content}")
    return "，".join(parts)

def step_1_validate_inputs(state : ImportGraphState) -> List[Dict[str, Any]]:
    """
    1. 从全局状态提取待向量化的chunks切片列表
    2. 严格校验chunks类型和非空性，无有效数据则终止向量化
    :param state:
    :return:
    """
    chunks_to_embedding = state.get("chunks", "")
    if not isinstance(chunks_to_embedding, list) or not chunks_to_embedding:
        raise ValueError("无效的chunks列表，无法向量化")
    logger.info(f"向量化 {len(chunks_to_embedding)} 个切片")
    return chunks_to_embedding

def step_2_init_model():
    try:
        bge_m3_model = get_bge_m3_ef()
        if bge_m3_model is None:
            logger.error("BGE-M3 模型初始化失败")
        logger.success("BGE-M3 模型初始化成功")
        return bge_m3_model
    except Exception as e:
        logger.error(f"BGE-M3 模型初始化失败：{e}")
        raise e

def step_3_generate_embeddings(
        chunks_to_embedding,
        bge_m3_model, batch_size: int = DEFAULT_BATCH_SIZE) -> List[Dict[str, Any]] :
    output_data = []
    total = len(chunks_to_embedding)
    for i in range(0, total, batch_size):
        batch = chunks_to_embedding[i:i + batch_size]
        start_idx, end_idx = i + 1, min(i + len(batch), total)

        try:
            input_texts = [build_embedding_text(doc) for doc in batch]
            if any(not doc for doc in input_texts):
                raise ValueError("存在空 embedding 输入文本")

            docs_embeddings = generate_embeddings(input_texts)  # 对 input_texts 中的5条内容，分别生成双向量
            if not docs_embeddings:
                logger.warning(f"第 {start_idx}-{end_idx} 条：向量返回空，保留原 chunk")
                output_data.extend(batch)
                continue

            # 给每条 chunk 绑定向量，存入结果列表
            for j, doc in enumerate(batch):
                item = doc.copy()
                item["dense_vector"] = docs_embeddings["dense"][j]
                item["sparse_vector"] = docs_embeddings["sparse"][j]
                output_data.append(item) # 向量化完成后、准备写回 state["chunks"] 的完整 chunk 列表。

            logger.info(f"第 {start_idx}-{end_idx} 条：双向量生成成功")

        except Exception as e:
            logger.error(
                f"第 {start_idx}-{end_idx} 条：向量生成失败，保留原 chunk | {e}",
                exc_info=True,
            )
            output_data.extend(batch)

    return output_data



"""
BGE-M3向量化节点
将MD文本切片转为稠密/稀疏向量，为Milvus向量检索提供数据基础
1. 稠密向量：1024维固定长度，记录文本深层语义信息，用于语义相似度匹配
2. 稀疏向量：变长键值对，记录文本关键词/特征位置，用于关键词精准匹配
核心设计：
  - 单例模型：避免重复加载模型，节省显存/时间
  - 批量处理：分批生成向量，防止大批次导致的显存溢出
  - 文本增强：拼接商品名+切片内容，强化核心特征，提升检索准确性
"""



def node_bge_m3_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    1、输入校验，验证chunks的有效性
    2、初始化BGE-M3模型，获取其单例模型，避免重复加载
    3、批量向量化：分批拼接文本、生成双向量，为切片绑定向量字段
    4、更新state状态
    :param state:
    :return: state
    """
    # 获取当前节点名称，用于日志和任务状态记录
    current_node = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行LangGraph节点：{current_node}")

    # 标记任务运行状态，用于任务监控/前端进度展示
    add_running_task(state.get("task_id", ""), current_node)
    logger.info("--- BGE-M3 文本向量化处理启动 ---")
    try:
        # =================== 步骤1、输入校验，验证chunks的有效性 ===================
        # 从 state 取出的、待向量化的 chunk 列表
        chunks_to_embedding = step_1_validate_inputs(state)

        # =================== 步骤2、初始化BGE-M3模型（单例，仅加载一次） ===================
        bge_m3_model = step_2_init_model()

        # =================== 步骤3、批量生成稠密/稀疏向量，为切片绑定向量字段 ===================
        output_data = step_3_generate_embeddings(chunks_to_embedding, bge_m3_model)

        # =================== 步骤4、更新全局状态state ===================
        state['chunks'] = output_data
        add_done_task(state["task_id"], current_node)

    except Exception as e:
        logger.error(f"BGE-M3 模型向量化处理失败：{e}")

    return state


if __name__ == "__main__":
    from RAG_application.import_paper.agent.state import create_default_state

    state = create_default_state(task_id="embedding_test_001")
    state["paper_meta"] = {
        "paper_id": "test-paper-001",
        "paper_title": "REArtGS++",
        "source_file_name": "REArtGS++.pdf",
    }
    state["chunks"] = [
        {
            "content": "We propose a generalizable articulation reconstruction method...",
            "chunk_title": "## 1 Introduction",
            "parent_title": "",
            "section_level": 2,
            "section_path": "Introduction",
            "part": 0,
            "paper_id": "test-paper-001",
            "paper_title": "REArtGS++",
            "source_file_name": "REArtGS++.pdf",
            "chunk_id": 1,
        }
    ]

    result = node_bge_m3_embedding(state)
    chunk = result["chunks"][0]
    print("dense dim:", len(chunk["dense_vector"]))
    print("sparse nnz:", len(chunk["sparse_vector"]))















"""
node_import_milvus 单独测试

运行前准备：
1. docker compose up -d milvus etcd milvus-minio
2. .env 配置 MILVUS_URL、CHUNKS_COLLECTION
3. 项目根目录执行，并设置 PYTHONPATH

运行示例：
  set PYTHONPATH=E:\AI_Agent_Development\paper_RAG\paper_RAG
  python test\文章导入流程测试_to__node_import_milvus.py

模式（环境变量 RUN_MODE）：
  mock       - 假向量快速测入库（默认）
  real       - split → embed → milvus 真实链路
  idempotent - 幂等性：同一 paper_id 连跑两次，条数不变
  query      - 只查询 Milvus，不写入
"""

import os
import uuid
from pathlib import Path

from RAG_application.project_env import load_project_env

load_project_env()

from RAG_application.logger.logger import logger
from RAG_application.clients.milvus_utils import get_milvus_client
from RAG_application.config.milvus_config import milvus_config
from RAG_application.import_paper.agent.state import create_default_state
from RAG_application.import_paper.agent.nodes.node_import_milvus import node_import_milvus
from RAG_application.import_paper.agent.nodes.node_bge_m3_embedding import node_bge_m3_embedding
from RAG_application.import_paper.agent.nodes.node_paper_md_split import node_paper_md_split

# ===================== 配置区 =====================
PROJECT_ROOT = Path(r"E:\AI_Agent_Development\paper_RAG\paper_RAG")
TEST_PAPER_ID = os.getenv("TEST_PAPER_ID", "test-paper-milvus-001")
DENSE_DIM = 1024

TEST_MD_PATH = PROJECT_ROOT / "temp-files" / "test-paper-001" / "mineru_output" / (
    "REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.md"
)

RUN_MODE = os.getenv("RUN_MODE", "mock").lower()


def assert_milvus_connected():
    client = get_milvus_client()
    assert client is not None, "Milvus 连接失败，请先启动 Docker 中的 milvus"
    assert milvus_config.chunks_collection, "未配置 CHUNKS_COLLECTION"
    logger.info(f"Milvus 连接 OK | collection={milvus_config.chunks_collection}")
    return client


def build_mock_chunk(content: str, chunk_title: str, section_path: str, idx: int) -> dict:
    return {
        "content": content,
        "chunk_title": chunk_title,
        "parent_title": "",
        "section_level": 2,
        "section_path": section_path,
        "part": 0,
        "paper_id": TEST_PAPER_ID,
        "paper_title": "Test Paper",
        "source_file_name": "test.pdf",
        "chunk_id": idx,
        "dense_vector": [0.01 * idx] * DENSE_DIM,
        "sparse_vector": {idx: 0.5, idx + 10: 0.8},
    }


def build_mock_state() -> dict:
    return {
        "task_id": f"milvus_mock_{uuid.uuid4().hex[:8]}",
        "chunks": [
            build_mock_chunk("Milvus mock chunk 1", "## Introduction", "Introduction", 1),
            build_mock_chunk("Milvus mock chunk 2", "## Method", "Method", 2),
        ],
    }


def query_by_paper_id(client, paper_id: str) -> list:
    return client.query(
        collection_name=milvus_config.chunks_collection,
        filter=f'paper_id == "{paper_id}"',
        output_fields=[
            "chunk_id", "chunk_title", "section_path",
            "paper_id", "paper_title", "content",
        ],
        limit=1000,
    )


def assert_import_result(result: dict, expected_count: int):
    assert result is not None, "node_import_milvus 应 return state"
    chunks = result.get("chunks") or []
    assert len(chunks) == expected_count, f"chunks 数量应为 {expected_count}"

    for i, chunk in enumerate(chunks):
        assert chunk.get("chunk_id") is not None, f"第 {i} 个 chunk 缺少 Milvus 回填的 chunk_id"
        assert "dense_vector" in chunk, f"第 {i} 个 chunk 缺少 dense_vector"
        assert "sparse_vector" in chunk, f"第 {i} 个 chunk 缺少 sparse_vector"

    logger.info(f"   入库 chunks 数量: {len(chunks)}")
    logger.info(f"   首个 chunk_id: {chunks[0]['chunk_id']}")
    logger.info(f"   首个标题: {chunks[0].get('chunk_title')}")


def assert_milvus_rows(client, paper_id: str, expected_count: int):
    rows = query_by_paper_id(client, paper_id)
    assert len(rows) == expected_count, (
        f"Milvus 中 paper_id={paper_id} 应有 {expected_count} 条，实际 {len(rows)} 条"
    )
    for row in rows:
        assert row.get("paper_id") == paper_id
        assert row.get("chunk_title")
    logger.info(f"   Milvus 查询 OK | paper_id={paper_id} | 条数={len(rows)}")
    return rows


def test_mock_import():
    """假向量快速测试：不跑 BGE"""
    logger.info("===== 测试：mock 向量入库 =====")
    client = assert_milvus_connected()

    state = build_mock_state()
    result = node_import_milvus(state)

    assert_import_result(result, expected_count=2)
    assert_milvus_rows(client, TEST_PAPER_ID, expected_count=2)

    logger.info("✅ mock 入库测试通过")
    return result


def test_idempotent_import():
    """幂等性：同一 paper_id 连跑两次，条数仍为 2"""
    logger.info("===== 测试：幂等性 =====")
    client = assert_milvus_connected()

    state1 = build_mock_state()
    node_import_milvus(state1)

    state2 = build_mock_state()
    node_import_milvus(state2)

    rows = assert_milvus_rows(client, TEST_PAPER_ID, expected_count=2)
    logger.info("✅ 幂等性测试通过")
    return rows


def test_real_pipeline_import():
    """真实链路：md_split → embedding → milvus"""
    logger.info("===== 测试：真实 split + embed + milvus =====")

    if not TEST_MD_PATH.exists():
        raise FileNotFoundError(
            f"MD 文件不存在: {TEST_MD_PATH}\n"
            "请先跑完整 PDF 导入，或修改 TEST_MD_PATH"
        )

    client = assert_milvus_connected()

    state = create_default_state(
        task_id=f"milvus_real_{uuid.uuid4().hex[:8]}",
        local_dir=str(PROJECT_ROOT / "temp-files"),
        file_title="REArtGS++",
    )
    state["paper_meta"] = {
        "paper_id": TEST_PAPER_ID,
        "paper_title": "REArtGS++",
        "source_file_name": "REArtGS++.pdf",
    }
    state["md_content"] = TEST_MD_PATH.read_text(encoding="utf-8")

    state = node_paper_md_split(state)
    split_count = len(state.get("chunks") or [])
    assert split_count > 0, "切分后 chunks 不应为空"
    logger.info(f"   切分完成 | chunks={split_count}")

    state = node_bge_m3_embedding(state)
    assert "dense_vector" in state["chunks"][0], "应先完成向量化"
    logger.info("   向量化完成")

    result = node_import_milvus(state)
    assert_import_result(result, expected_count=split_count)
    assert_milvus_rows(client, TEST_PAPER_ID, expected_count=split_count)

    logger.info("✅ 真实链路入库测试通过")
    return result


def test_query_only():
    """只查 Milvus，不写入"""
    logger.info("===== 测试：仅查询 Milvus =====")
    client = assert_milvus_connected()

    rows = query_by_paper_id(client, TEST_PAPER_ID)
    logger.info(f"   paper_id={TEST_PAPER_ID} | 查到 {len(rows)} 条")
    for row in rows[:5]:
        logger.info(
            f"   chunk_id={row.get('chunk_id')} | "
            f"title={row.get('chunk_title')} | "
            f"path={row.get('section_path')}"
        )

    logger.info("✅ 查询测试完成（不断言条数）")
    return rows


if __name__ == "__main__":
    logger.info(f"RUN_MODE = {RUN_MODE}")
    logger.info(f"TEST_PAPER_ID = {TEST_PAPER_ID}")
    logger.info(f"CHUNKS_COLLECTION = {milvus_config.chunks_collection}")

    try:
        if RUN_MODE == "mock":
            test_mock_import()
        elif RUN_MODE == "idempotent":
            test_idempotent_import()
        elif RUN_MODE == "real":
            test_real_pipeline_import()
        elif RUN_MODE == "query":
            test_query_only()
        else:
            raise ValueError(f"未知 RUN_MODE: {RUN_MODE}，可选 mock/real/idempotent/query")

        logger.info("===== 全部测试通过 =====")

    except AssertionError as e:
        logger.error(f"❌ 断言失败: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ 测试异常: {e}")
        raise
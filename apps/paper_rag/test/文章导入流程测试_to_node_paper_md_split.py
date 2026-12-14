import os
from pathlib import Path

from RAG_application.logger.logger import logger
from RAG_application.utils.format_utils import format_state
from RAG_application.import_paper.agent.state import create_default_state
from RAG_application.import_paper.agent.main_graph import paper_import_app
from RAG_application.import_paper.agent.nodes.node_paper_md_split import node_paper_md_split

# ===================== 配置区（按本机修改） =====================
PROJECT_ROOT = Path(r"E:\AI_Agent_Development\paper_RAG\paper_RAG")

TEST_PDF_PATH = r"D:\桌面\3DGS物品重建论文\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf"

# 建议用项目内 temp-files，和 node_pdf_to_md 的 paper_id 子目录一致
TEST_LOCAL_DIR = str(PROJECT_ROOT / "temp-files")

# 若已跑过 node_pdf_to_md，可直接用这个 MD 做快速切分测试
TEST_MD_PATH = PROJECT_ROOT / "temp-files" / "test-paper-001" / "mineru_output" / (
    "REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.md"
)

# full | split | stream
RUN_MODE = os.getenv("RUN_MODE", "split")


def print_state(state: dict, title: str = "state", preview_len: int = 300):
    """打印 state，md_content 过长则截断"""
    display = dict(state)
    if display.get("md_content") and len(display["md_content"]) > preview_len:
        n = len(display["md_content"])
        display["md_content"] = display["md_content"][:preview_len] + f"\n... [全文共 {n} 字符]"

    chunks = display.get("chunks")
    if isinstance(chunks, list) and len(chunks) > 3:
        display["chunks"] = chunks[:3] + [{"_note": f"... 共 {len(chunks)} 个 chunk，仅展示前 3 个"}]

    print(f"\n===== {title} =====")
    print(format_state(display))


def assert_common_entry_fields(result: dict, pdf_path: str):
    assert result["is_pdf_read_enabled"] is True
    assert result["pdf_path"] == pdf_path
    assert result["file_title"]
    assert result["paper_meta"]["paper_id"]
    assert result["paper_meta"]["source_file_name"].endswith(".pdf")


def assert_pdf_to_md_fields(result: dict):
    assert result.get("md_path"), "md_path 不应为空"
    assert Path(result["md_path"]).exists(), f"MD 文件不存在: {result['md_path']}"
    assert result.get("md_content"), "md_content 不应为空"
    assert len(result["md_content"]) > 100, "md_content 太短，可能解析失败"


def assert_split_fields(result: dict):
    chunks = result.get("chunks") or []
    assert len(chunks) > 0, "chunks 不应为空"

    first = chunks[0]
    required_keys = ["content", "chunk_title", "parent_title"]
    for key in required_keys:
        assert key in first, f"chunk 缺少字段: {key}"

    assert result.get("split_path"), "split_path 不应为空"
    assert Path(result["split_path"]).exists(), f"chunks.json 不存在: {result['split_path']}"

    logger.info(f"   chunks 数量: {len(chunks)}")
    logger.info(f"   首个 chunk: {first['chunk_title']}")
    logger.info(f"   split_path: {result['split_path']}")


def build_initial_state(task_id: str = "paper_test_001") -> dict:
    return create_default_state(
        task_id=task_id,
        local_file_path=TEST_PDF_PATH,
        local_dir=TEST_LOCAL_DIR,
        is_section_split_enabled=True,
        is_abstract_first_enabled=True,
    )


def test_full_import_pipeline():
    """完整流程：entry → pdf_to_md → md_split（会调 MinerU，较慢）"""
    logger.info("===== 测试：完整导入流程 =====")

    if not Path(TEST_PDF_PATH).exists():
        raise FileNotFoundError(f"PDF 不存在，请修改 TEST_PDF_PATH: {TEST_PDF_PATH}")

    initial_state = build_initial_state("paper_full_001")
    result = paper_import_app.invoke(initial_state)

    assert_common_entry_fields(result, TEST_PDF_PATH)
    assert_pdf_to_md_fields(result)
    assert_split_fields(result)

    print_state(result, "完整流程最终 state")
    logger.info("✅ 完整导入流程测试通过")
    return result


def test_split_only():
    """快速测试：跳过 MinerU，只测 node_paper_md_split"""
    logger.info("===== 测试：仅 MD 切分 =====")

    if not TEST_MD_PATH.exists():
        raise FileNotFoundError(
            f"MD 文件不存在: {TEST_MD_PATH}\n"
            "请先跑完整流程，或把 TEST_MD_PATH 改成你本机已有的 .md"
        )

    state = create_default_state(
        task_id="paper_split_001",
        local_dir=TEST_LOCAL_DIR,
        file_title="REArtGS++",
        is_section_split_enabled=True,
        is_abstract_first_enabled=True,
    )
    state["paper_meta"] = {
        "paper_id": "test-paper-001",
        "paper_title": "REArtGS++",
        "source_file_name": "REArtGS++.pdf",
    }
    state["md_content"] = TEST_MD_PATH.read_text(encoding="utf-8")

    print_state(state, "切分前 state")

    result = node_paper_md_split(state)

    assert_split_fields(result)
    print_state(result, "切分后 state")

    logger.info("✅ MD 切分测试通过")
    return result


def test_stream_pipeline():
    """流式测试：观察每个节点执行"""
    logger.info("===== 测试：stream 模式 =====")

    if not Path(TEST_PDF_PATH).exists():
        raise FileNotFoundError(f"PDF 不存在: {TEST_PDF_PATH}")

    initial_state = build_initial_state("paper_stream_001")
    final_state = None

    for step in paper_import_app.stream(initial_state):
        node_name = list(step.keys())[0]
        node_state = step[node_name]
        final_state = node_state
        logger.info(f"   节点完成: [{node_name}]")

        if node_name == "node_entry":
            assert node_state.get("paper_meta", {}).get("paper_id")
        elif node_name == "node_pdf_to_md":
            assert node_state.get("md_path")
        elif node_name == "node_paper_md_split":
            assert node_state.get("chunks")

    assert final_state is not None
    print_state(final_state, "stream 最终 state")
    logger.info("✅ stream 测试通过")
    return final_state


def test_empty_path():
    """边界测试：空路径"""
    logger.info("===== 测试：空路径 =====")

    state = create_default_state(task_id="paper_empty_001", local_file_path="")
    result = paper_import_app.invoke(state)

    assert not result.get("is_pdf_read_enabled")
    assert not result.get("chunks")

    logger.info("✅ 空路径测试通过")


if __name__ == "__main__":
    print(f"当前 RUN_MODE = {RUN_MODE}")
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")

    try:
        if RUN_MODE == "full":
            test_full_import_pipeline()
            test_empty_path()
        elif RUN_MODE == "stream":
            test_stream_pipeline()
        elif RUN_MODE == "split":
            test_split_only()
        else:
            raise ValueError(f"未知 RUN_MODE: {RUN_MODE}")

        logger.info("===== 全部测试通过 =====")

    except AssertionError as e:
        logger.error(f"❌ 断言失败: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ 测试异常: {e}")
        raise
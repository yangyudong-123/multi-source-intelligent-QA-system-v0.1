from RAG_application.import_paper.agent.main_graph import paper_import_app
from RAG_application.import_paper.agent.state import create_default_state
from RAG_application.logger.logger import logger

# ========== 改成你本机真实存在的 PDF 路径 ==========
TEST_PDF_PATH = r"D:\桌面\3DGS物品重建论文\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf"
TEST_LOCAL_DIR = r"D:\桌面\3DGS物品重建论文"


def test_pdf_import_entry():
    """测试：PDF 文件 → node_entry 初始化成功"""
    logger.info("===== 测试1：PDF 导入 entry =====")

    initial_state = create_default_state(
        task_id="paper_001",
        local_file_path=TEST_PDF_PATH,
        local_dir=TEST_LOCAL_DIR,
    )

    result = paper_import_app.invoke(initial_state)

    # 断言
    assert result["is_pdf_read_enabled"] is True, "应开启 PDF 解析"
    assert result["is_md_read_enabled"] is False, "不应走 MD 路径"
    assert result["pdf_path"] == TEST_PDF_PATH
    assert result["file_title"], "file_title 不应为空"
    assert result["paper_meta"]["paper_id"], "paper_id 不应为空"
    assert result["paper_meta"]["paper_title"], "paper_title 不应为空"
    assert result["paper_meta"]["source_file_name"].endswith(".pdf")

    logger.info(f"✅ 测试1通过")
    logger.info(f"   paper_id: {result['paper_meta']['paper_id']}")
    logger.info(f"   paper_title: {result['paper_meta']['paper_title']}")
    logger.info(f"   file_title: {result['file_title']}")
    return result


def test_empty_path():
    """测试：空路径 → 不应开启任何解析开关"""
    logger.info("===== 测试2：空路径 =====")

    initial_state = create_default_state(
        task_id="paper_002",
        local_file_path="",
    )

    result = paper_import_app.invoke(initial_state)

    assert not result.get("is_pdf_read_enabled")
    assert not result.get("is_md_read_enabled")

    logger.info("✅ 测试2通过")





def test_stream_mode():
    """测试：stream 模式，查看每个节点输出（可选）"""
    logger.info("===== 测试4：stream 模式 =====")

    initial_state = create_default_state(
        task_id="paper_004",
        local_file_path=TEST_PDF_PATH,
        local_dir=TEST_LOCAL_DIR,
    )

    for step in paper_import_app.stream(initial_state):
        node_name = list(step.keys())[0]
        node_state = step[node_name]
        logger.info(f"   节点 [{node_name}] 执行完成")
        if node_name == "node_entry":
            assert node_state.get("paper_meta", {}).get("paper_id")

    logger.info("✅ 测试4通过")


if __name__ == "__main__":
    try:
        test_pdf_import_entry()
        test_empty_path()
        test_stream_mode()
        logger.info("===== 全部测试通过 =====")
    except AssertionError as e:
        logger.error(f"❌ 断言失败: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ 测试异常: {e}")
        raise
import json
import os
from pathlib import Path

from RAG_application.logger.logger import logger
from RAG_application.import_paper.agent.state import create_default_state
from RAG_application.import_paper.agent.nodes.node_paper_md_split import (
    step_1_get_inputs,
    md_split_by_title,
    node_paper_md_split,
    DEFAULT_MAX_CONTENT_LENGTH,
)

# ========== 路径配置（按你本机改） ==========
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 你已有的 MinerU 输出 MD
REAL_MD_PATH = PROJECT_ROOT / (
    "temp-files/test-paper-001/mineru_output/"
    "REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.md"
)

TEST_LOCAL_DIR = PROJECT_ROOT / "temp-files/test-paper-001"


# ========== 测试用 MD 样本（小文件，便于快速验证） ==========
SAMPLE_MD = """# Attention Is All You Need

## Abstract
The dominant sequence transduction models are based on complex recurrent or convolutional neural networks.

## 1 Introduction
Recurrent neural networks have been the established state-of-the-art in sequence modeling.

## 3 Model Architecture
### 3.1 Encoder and Decoder Stacks
The encoder is composed of a stack of N=6 identical layers.

### 3.2 Attention
An attention function can be described as mapping a query and a set of key-value pairs to an output.
""" + ("This is padding text for long section. " * 80)  # 制造超长段落，测二次切分


def _load_md_content(md_path: Path) -> str:
    with open(md_path, "r", encoding="utf-8") as f:
        return f.read()


def test_step_1_with_content():
    """测试 step_1：正常 MD 内容"""
    logger.info("===== 测试1：step_1_get_inputs（有内容） =====")

    state = create_default_state(
        task_id="split_test_001",
        file_title="Attention_Is_All_You_Need",
        md_content=SAMPLE_MD,
    )

    md_content, file_title, max_len = step_1_get_inputs(state)

    assert md_content is not None, "md_content 不应为 None"
    assert file_title == "Attention_Is_All_You_Need"
    assert max_len == DEFAULT_MAX_CONTENT_LENGTH
    assert "\r\n" not in md_content, "换行符应已标准化"

    logger.info("✅ 测试1通过")


def test_step_1_empty_content():
    """测试 step_1：空 MD 内容"""
    logger.info("===== 测试2：step_1_get_inputs（空内容） =====")

    state = create_default_state(task_id="split_test_002", md_content="")
    md_content, file_title, max_len = step_1_get_inputs(state)

    assert md_content is None
    assert file_title is None
    assert max_len is None

    logger.info("✅ 测试2通过")


def test_md_split_by_title():
    """测试 md_split_by_title：按标题切分"""
    logger.info("===== 测试3：md_split_by_title =====")

    sections, title_count, line_count = md_split_by_title(SAMPLE_MD, "Attention_Is_All_You_Need")

    assert sections is not None, "md_split_by_title 尚未实现（当前是 pass）"
    assert len(sections) > 0, "至少应切出 1 个 section"
    assert title_count >= 3, f"应识别多个标题，实际 title_count={title_count}"
    assert line_count > 0

    for sec in sections:
        assert "content" in sec, "section 应包含 content"
        assert sec["content"].strip(), "content 不应为空"

    logger.info(f"   切分 section 数: {len(sections)}")
    logger.info(f"   识别标题数: {title_count}")
    logger.info("✅ 测试3通过")


def test_node_with_sample_md():
    """测试完整节点：使用内存中的小 MD"""
    logger.info("===== 测试4：node_paper_md_split（样本 MD） =====")

    state = create_default_state(
        task_id="split_test_004",
        file_title="Attention_Is_All_You_Need",
        local_dir=str(TEST_LOCAL_DIR),
        md_content=SAMPLE_MD,
        paper_meta={
            "paper_id": "test_paper_001",
            "paper_title": "Attention Is All You Need",
            "source_file_name": "attention.pdf",
        },
    )

    result = node_paper_md_split(state)

    chunks = result.get("chunks", [])
    assert len(chunks) > 0, "chunks 不应为空"

    for i, chunk in enumerate(chunks):
        assert chunk.get("content"), f"chunk[{i}] 缺少 content"
        logger.info(
            f"   chunk[{i}] title={chunk.get('chunk_title', chunk.get('title', ''))[:40]} "
            f"len={len(chunk['content'])}"
        )

    # 可选：备份到 local_dir 便于人工检查
    backup_path = TEST_LOCAL_DIR / "chunks_sample.json"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"   chunks 已备份到: {backup_path}")

    logger.info(f"✅ 测试4通过，共 {len(chunks)} 个 chunk")
    return result


def test_node_with_real_md_file():
    """测试完整节点：读取 MinerU 真实输出 MD"""
    logger.info("===== 测试5：node_paper_md_split（真实 MD 文件） =====")

    if not REAL_MD_PATH.exists():
        logger.warning(f"跳过测试5：文件不存在 -> {REAL_MD_PATH}")
        return

    md_content = _load_md_content(REAL_MD_PATH)
    file_title = REAL_MD_PATH.stem

    state = create_default_state(
        task_id="split_test_005",
        file_title=file_title,
        md_path=str(REAL_MD_PATH),
        local_dir=str(TEST_LOCAL_DIR),
        md_content=md_content,
        paper_meta={
            "paper_id": file_title,
            "paper_title": file_title,
            "source_file_name": REAL_MD_PATH.name,
        },
    )

    result = node_paper_md_split(state)
    chunks = result.get("chunks", [])

    assert len(chunks) > 0, "真实文章应切出多个 chunk"
    logger.info(f"   真实 MD 切分 chunk 数: {len(chunks)}")

    # 检查是否切到了 Abstract
    all_text = " ".join(c.get("content", "") for c in chunks).lower()
    assert "abstract" in all_text or "introduction" in all_text

    backup_path = TEST_LOCAL_DIR / "chunks_real.json"
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"   chunks 已备份到: {backup_path}")

    logger.info("✅ 测试5通过")
    return result


if __name__ == "__main__":
    try:
        test_step_1_with_content()
        test_step_1_empty_content()

        # 下面两个测试需要你先实现 md_split_by_title 和 node_paper_md_split
        test_md_split_by_title()
        test_node_with_sample_md()
        test_node_with_real_md_file()

        logger.info("===== 全部测试通过 =====")
    except AssertionError as e:
        logger.error(f"❌ 断言失败: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ 测试异常: {e}")
        raise
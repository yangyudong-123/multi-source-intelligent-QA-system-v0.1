import os
import sys
import uuid
from os.path import splitext
from pathlib import Path

from RAG_application.logger.logger import logger
from RAG_application.import_paper.agent.state import ImportGraphState, create_default_state
from RAG_application.utils.format_utils import format_state
from RAG_application.utils.task_utils import add_running_task, add_done_task

def node_entry(state: ImportGraphState) -> ImportGraphState:
    """
    处理单个节点的导入
    :param state: 导入状态对象
    :return: 导出状态对象
    """
    # 动态获取函数名避免硬编码
    func_name = sys._getframe().f_code.co_name

    # 开启日志，打印当前的工作流
    logger.debug(f"{func_name}节点启动，\n当前状态：{format_state(state)}")

    # 1、 开始：记录节点运行状态
    add_running_task(state["task_id"], func_name)

    # 2、检索文件路径
    document_path = (state.get("local_file_path") or "").strip()
    if not document_path:
        logger.error(f"【{func_name}】核心参数缺失：工作流状态中未配置local_file_path，文件路径为空")
        return state

    # 3、PDF文件转成md文件
    if document_path.endswith(".pdf"):
        logger.info(f"【{func_name}】文件类型校验通过：{document_path} → PDF格式，开启PDF解析流程")
        state["is_pdf_read_enabled"] = True
        state["is_md_read_enabled"] = False
        state["pdf_path"] = document_path
    else:
        logger.warning(f"【{func_name}】不支持{splitext(document_path)[1].lower()}格式，，仅支持 .pdf / .md")
        state["is_pdf_read_enabled"] = False
        state["is_md_read_enabled"] = False

    # 4、提取 file_title + 预填 paper_meta
    state["file_title"] = os.path.splitext(os.path.basename(document_path))[0]
    paper_meta = state.get("paper_meta") or {}
    paper_meta["paper_title"] = state["file_title"]
    paper_meta["paper_id"] = paper_meta.get("paper_id") or str(uuid.uuid4())
    paper_meta["source_file_name"] = Path(document_path).name
    state["paper_meta"] = paper_meta

    logger.info(f"【{func_name}】初始化完成 | paper_id={paper_meta['paper_id']} "
                f"| paper_title={paper_meta['paper_title']} | "
                f"source_file_name = {paper_meta['source_file_name']}"
                f"| local_dir = {state['local_dir']}")

    add_done_task(state["task_id"], func_name)
    logger.debug(f"【{func_name}】节点完成，\n更新后状态：{format_state(state)}")
    return state

if __name__ == "__main__":
    logger.info("===== node_entry 单元测试 =====")

    s1 = create_default_state(
        task_id="paper_001",
        local_file_path=r"D:\桌面\3DGS物品重建论文\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf",
        local_dir=r"D:\桌面\3DGS物品重建论文",
    )
    r1 = node_entry(s1)
    assert r1["is_pdf_read_enabled"] is True
    assert r1["local_dir"] == r"D:\桌面\3DGS物品重建论文"
    assert r1["paper_meta"]["source_file_name"] == "REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf"

    logger.info("===== 测试结束 =====")

































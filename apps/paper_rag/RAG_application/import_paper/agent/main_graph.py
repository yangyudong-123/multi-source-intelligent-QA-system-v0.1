# 导入LangGraph核心依赖：StateGraph(状态图)、START/END(内置起始/结束节点常量)
from langgraph.graph import StateGraph, END, START
from RAG_application.logger.logger import logger
# 导入自定义状态类：统一管理工作流全程的所有数据
from RAG_application.import_paper.agent.state import ImportGraphState, create_default_state

# 导入所有自定义业务节点
from RAG_application.import_paper.agent.nodes.node_entry import node_entry
from RAG_application.import_paper.agent.nodes.node_pdf_to_md  import node_pdf_to_md
from RAG_application.import_paper.agent.nodes.node_paper_md_split import node_paper_md_split
from RAG_application.import_paper.agent.nodes.node_bge_m3_embedding import node_bge_m3_embedding
from RAG_application.import_paper.agent.nodes.node_import_milvus import node_import_milvus


# ===================== 1. 初始化LangGraph状态图 =====================
workflow = StateGraph(ImportGraphState)


# ===================== 2. 注册所有业务节点 =====================
workflow.add_node("node_entry", node_entry)
workflow.add_node("node_pdf_to_md", node_pdf_to_md)
workflow.add_node("node_paper_md_split", node_paper_md_split)
workflow.add_node("node_bge_m3_embedding", node_bge_m3_embedding)
workflow.add_node("node_import_milvus", node_import_milvus)


# ===================== 3. 注册静态顺序边（分支合并后的统一流程） =====================
workflow.add_edge(START, "node_entry")
workflow.add_edge("node_entry", "node_pdf_to_md")
workflow.add_edge("node_pdf_to_md", "node_paper_md_split")
workflow.add_edge("node_paper_md_split", "node_bge_m3_embedding")
workflow.add_edge("node_bge_m3_embedding", "node_import_milvus")
workflow.add_edge("node_import_milvus", END)


# ===================== 4. 编译工作流为可执行对象 =====================
# 语法：compile() → 将StateGraph构建的流程编译为LangGraph的可执行应用
paper_import_app = workflow.compile()



if __name__ == "__main__":
    from RAG_application.import_paper.agent.state import create_default_state
    from RAG_application.utils.format_utils import format_state

    initial_state = create_default_state(
        task_id="paper_001",
        local_file_path=r"D:\桌面\3DGS物品重建论文\REArtGS++：GeneralizableArticulationReconstructionwithTemporalGeometryConstraintviaPlanarGaussianSplatting.pdf",
        local_dir=r"E:\AI_Agent_Development\paper_RAG\paper_RAG\temp-files",
    )

    logger.info("===== 开始文章导入 =====")
    result = paper_import_app.invoke(initial_state)
    logger.info(f"完成 | chunks={len(result.get('chunks', []))}")
    print(format_state(result))




"""
一、查看milvus
1、 docker compose up 查看正在跑的对象是否有milvus
2、启动浏览器UI ：docker run -d --name attu -p 8000:3000 -e MILVUS_URL=host.docker.internal:19530 zilliz/attu:v2.4.6
"""












from typing import Any, TypedDict
import copy
from RAG_application.logger.logger import  logger

#  单篇文章的结构化数据，
class PaperMeta(TypedDict,total=False):
	paper_id: str
	paper_title: str
	abstract: str
	source_file_name: str

#  文章切分后的单个chunk
class PaperChunk(TypedDict, total=False):
	"""切分后的文本块，最终写入 Milvus。"""
	content: str                  # 切分的内容
	chunk_title: str              # 当前 chunk 标题，如 "### 1.1 Background"
	parent_title: str             # MD 上一级章节标题，如 "## 1 Introduction"
	section_level: int            # 标题级别 1~6（# 的数量）
	section_path: str             # 层级路径，如 "Paper > Introduction > Background"
	source_file_name: str         # 原始文件名称
	paper_id: str                 # 文章 ID
	paper_title: str              # 文章标题
	part: int                     # 同章节长度二次切分序号，默认 0
	# 稠密/稀疏 向量
	dense_vector: list[float]
	sparse_vector: dict[int, float]
	chunk_id: int


# 主 State
class ImportGraphState(TypedDict,total=False):
	"""文章导入 LangGraph 全流程状态。"""
	# --- 任务追踪 ---
	task_id: str
	# user_id: str

	# --- 流程控制 ---
	is_pdf_read_enabled: bool   # 是否启用 PDF 读取路径
	is_md_read_enabled: bool    # 是否启用 Markdown 读取路径

	# 文章切分策略
	is_section_split_enabled: bool  # 是否按文章章节切分
	is_abstract_first_enabled: bool  # 是否优先单独处理摘要

	# --- 路径相关 ---
	local_dir: str  # 当前工作目录或输出目录
	local_file_path: str  # 原始输入文件路径
	file_title: str  # 文件标题（文件名去后缀）
	pdf_path: str  # PDF 文件路径 (如果输入是PDF)
	md_path: str  # Markdown 文件路径 (转换后或直接输入的)
	split_path: str  # 分块后的文件路径
	embeddings_path: str  # 向量数据库文件路径

	# --- 内容数据 ---
	md_content: str  # Markdown格式的全文内容
	chunks: list[PaperChunk]  # 切片后的文本列表，包含 metadata
	paper_meta: PaperMeta # 文章基础信息，用于增强检索

	# --- 兼容/冗余（可选） ---
	embeddings_content: list[dict[str, Any]] # 包含向量数据的列表，准备写入 Milvus

# 定一个初始化图对象，方便后续使用
graph_default_state: ImportGraphState = {
    "task_id": "",
    "is_pdf_read_enabled": False,
    "is_md_read_enabled": False,
    "is_section_split_enabled": True,
    "is_abstract_first_enabled": True,
    "local_dir": "",
    "local_file_path": "",
    "file_title": "",
    "pdf_path": "",
    "md_path": "",
    "split_path": "",
    "embeddings_path": "",
    "md_content": "",
    "chunks": [],
    "paper_meta": {
        "paper_id": "",
        "paper_title": "",
        "abstract": "",
        "source_file_name": "",
    },
    "embeddings_content": [],
}

def create_default_state(**overrides) -> ImportGraphState:
	state = copy.deepcopy(graph_default_state)
	state.update(overrides)
	return state


def get_default_state() -> ImportGraphState:
	return copy.deepcopy(graph_default_state)


if __name__ == "__main__":
	state = create_default_state(
        task_id="paper_001",
        local_file_path="papers/demo.pdf",
    )
	logger.info(state)
















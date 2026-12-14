from typing import Literal
from typing_extensions import TypedDict
import copy

from RAG_application.logger.logger import logger


# ---------------------------------------------------------------------------
# 检索模式（方便后续 main_graph 做条件路由）
# ---------------------------------------------------------------------------
RetrievalProfile = Literal[
    "standard_only",     # 只跑 node_search_embedding
    "hyde_only",         # 只跑 node_search_embedding_hyde
    "standard_and_hyde", # 课程默认：两路都跑，再 RRF
]


# ---------------------------------------------------------------------------
# 1. Milvus 检索回来的单个 chunk
# ---------------------------------------------------------------------------
class RetrievedChunk(TypedDict, total=False):
    """
    任意检索节点产出的单条 chunk（统一格式）。

    各 search 节点应把 Milvus 原始 hit 拍平成此结构，例如：

        {
            "chunk_id": 123,
            "content": "...",
            "chunk_title": "## Introduction",
            "paper_id": "test-paper-001",
            "distance": 0.83,
            "retrieval_type": "standard_hybrid",
            "retrieval_source": "node_search_embedding",
        }

    下游 RRF / Rerank / LLM 只依赖此结构，不再关心 Milvus 原始格式。
    """
    chunk_id: int | str           # Milvus 主键
    content: str                  # chunk 正文
    chunk_title: str              # 小节标题
    parent_title: str             # MD 上一级标题
    section_path: str             # 层级路径
    section_level: int            # 标题级别 1~6
    part: int                     # 同章节二次切分序号

    paper_id: str                 # 文章 ID
    paper_title: str              # 文章标题
    source_file_name: str         # 原始 PDF 文件名

    distance: float               # Milvus 检索分数（用于调试/RRF 参考）
    retrieval_type: str           # "standard_hybrid" | "hyde_hybrid"
    retrieval_source: str         # "node_search_embedding" | "node_search_embedding_hyde"
    source: str                   # 固定 "milvus"，兼容 Rerank 节点


# ---------------------------------------------------------------------------
# 2. Rerank 后的文档
# ---------------------------------------------------------------------------
class RerankedDoc(TypedDict, total=False):
    """
    重排序后的文档，专门给 LLM 拼 prompt 用。
    """
    text: str                     # 正文，一般等于 content
    title: str                    # 展示标题，可用 chunk_title / section_path
    chunk_id: int | str
    paper_id: str
    paper_title: str
    section_path: str

    score: float                  # rerank 分数，越高越相关
    source: str                   # 一般 "milvus" / "rrf"


# ---------------------------------------------------------------------------
# 3. 对话历史
# ---------------------------------------------------------------------------
class ChatMessage(TypedDict, total=False):
    """单条对话记录。"""
    role: str                     # "user" | "assistant"
    content: str


# ---------------------------------------------------------------------------
# 4. 检索图主 State
# ---------------------------------------------------------------------------
class RetrievalGraphState(TypedDict, total=False):
    """
    文章检索 + 问答 LangGraph 主状态。

    节点读写关系（课程同款）：

        node_search_embedding :
            读  rewritten_query / original_query, paper_id,
                search_limit, final_top_k, hybrid_ranker_weights, hybrid_norm_score
            写  embedding_chunks

        node_search_embedding_hyde :
            读  rewritten_query / original_query, paper_id, ...
            写  hyde_doc, hyde_embedding_chunks

        node_rrf :
            读  embedding_chunks, hyde_embedding_chunks
            写  rrf_chunks

        node_rerank :
            读  rewritten_query / original_query, rrf_chunks
            写  reranked_docs

        node_answer_output :
            读  original_query, reranked_docs, history
            写  prompt, answer
    """

    # ==================== 会话 / 输入 ====================
    session_id: str               # 会话 ID，对应 task_utils / SSE / Mongo
    user_id: str                  # 可选

    original_query: str           # 用户原始问题（必填）
    rewritten_query: str          # 改写后问题；节点内优先用它，空则 fallback 到 original_query

    paper_id: str                 # 可选：限定在某一篇文章内检索；空则全库
    paper_title: str              # 可选，展示用

    history: list[ChatMessage]    # 多轮对话历史，MVP 可先 []
    is_stream: bool               # 是否 SSE 流式返回

    # ==================== 检索策略配置 ====================
    retrieval_profile: RetrievalProfile
    enable_standard_search: bool  # 是否启用普通检索路（node_search_embedding）
    enable_hyde_search: bool      # 是否启用 HyDE 检索路（node_search_embedding_hyde）

    search_limit: int             # 单路 Milvus 候选召回数，如 10
    final_top_k: int              # 单路检索最终返回数（RRF 前），如 5
    rerank_top_k: int             # Rerank 后保留条数，如 5

    hybrid_ranker_weights: tuple[float, float]  # 混合检索权重 (dense, sparse)，如 (0.5, 0.5) 或 (0.8, 0.2)
    hybrid_norm_score: bool       # 混合检索融合前是否归一化分数

    # ==================== 检索阶段 ====================
    embedding_chunks: list[RetrievedChunk]        # 普通检索路结果（课程注释：普通向量检索）
    hyde_doc: str                                 # HyDE 节点生成的假设文档
    hyde_embedding_chunks: list[RetrievedChunk]   # HyDE 检索路结果

    # ==================== 融合 / 重排 / 生成 ====================
    rrf_chunks: list[RetrievedChunk]              # RRF 融合后的 chunk 列表
    reranked_docs: list[RerankedDoc]              # Rerank 后 Top-K
    prompt: str                                   # 拼好的 LLM prompt（调试用）
    answer: str                                   # 最终回答


# ---------------------------------------------------------------------------
# 5. 默认 state
# ---------------------------------------------------------------------------
graph_default_state: RetrievalGraphState = {
    # 会话 / 输入
    "session_id": "",
    "user_id": "",
    "original_query": "",
    "rewritten_query": "",
    "paper_id": "",
    "paper_title": "",
    "history": [],
    "is_stream": False,

    # 检索策略：MVP 先只开普通检索路
    "retrieval_profile": "standard_only",
    "enable_standard_search": True,
    "enable_hyde_search": False,

    # 检索参数
    "search_limit": 10,
    "final_top_k": 5,
    "rerank_top_k": 5,
    "hybrid_ranker_weights": (0.5, 0.5),
    "hybrid_norm_score": True,

    # 检索结果
    "embedding_chunks": [],
    "hyde_doc": "",
    "hyde_embedding_chunks": [],
    "rrf_chunks": [],

    # 重排 / 生成
    "reranked_docs": [],
    "prompt": "",
    "answer": "",
}


def create_default_state(**overrides) -> RetrievalGraphState:
    """
    创建检索图初始 state。

    示例 1：只跑普通混合检索
        state = create_default_state(
            session_id="sess_001",
            original_query="REArtGS++ 如何做 articulation reconstruction？",
            paper_id="test-paper-001",
        )
    """
    state = copy.deepcopy(graph_default_state)
    state.update(overrides)
    return state


def get_default_state() -> RetrievalGraphState:
    """返回一份默认 state 副本。"""
    return copy.deepcopy(graph_default_state)


if __name__ == "__main__":
    demo = create_default_state(
        session_id="demo_001",
        original_query="这篇文章的方法是什么？",
        paper_id="test-paper-001",
    )
    logger.info(demo)
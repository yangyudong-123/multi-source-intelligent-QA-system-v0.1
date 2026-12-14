from langgraph.graph import StateGraph, END, START
from RAG_application.logger.logger import logger
from RAG_application.retrieval_paper.agent.state import (
    RetrievalGraphState,
    create_default_state,
)

from RAG_application.retrieval_paper.agent.nodes.node_search_embedding import node_search_embedding
from RAG_application.retrieval_paper.agent.nodes.node_query_rewritten import node_query_rewritten
from RAG_application.retrieval_paper.agent.nodes.node_rerank import node_rerank
from RAG_application.retrieval_paper.agent.nodes.node_answer_output import node_answer_output

builder = StateGraph(RetrievalGraphState)

# 虚拟节点
builder.add_node("node_multi_search", lambda state: state)
builder.add_node("node_query_rewritten", node_query_rewritten)
builder.add_node("node_search_embedding", node_search_embedding)
builder.add_node("node_rerank", node_rerank)
builder.add_node("node_answer_output", node_answer_output)

# 检索节点
builder.add_edge(START, "node_query_rewritten")
builder.add_edge("node_query_rewritten", "node_search_embedding")
builder.add_edge("node_search_embedding", "node_rerank")
builder.add_edge("node_rerank", "node_answer_output")
builder.add_edge("node_answer_output", END)

retrieval_paper_app = builder.compile()


def _should_exit(user_input: str) -> bool:
    return not user_input or user_input.lower() in ("quit", "exit", "q")


if __name__ == "__main__":
    session_id = "interactive_001"
    print(" RAG已就绪，输入问题（quit / exit / 空行退出）")

    while True:
        query = input("\n请输入问题: ").strip()
        if _should_exit(query):
            break

        paper_id = input("文章 ID（直接回车表示全库检索）: ").strip()

        state = create_default_state(
            session_id=session_id,
            original_query=query,
            paper_id=paper_id,
            rerank_top_k=5,
        )
        try:
            result = retrieval_paper_app.invoke(state)
            print("rewritten:", result.get("rewritten_query"))
            print("chunks:", len(result.get("embedding_chunks", [])))
            print("reranked:", len(result.get("reranked_docs", [])))
            print("answer:", result.get("answer"))
        except Exception as e:
            logger.error(f"执行失败: {e}")
            print(f"执行失败: {e}")


































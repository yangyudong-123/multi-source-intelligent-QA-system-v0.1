from __future__ import annotations

import logging
import time

from router.path_setup import setup_paths

setup_paths()

from RAG_application.retrieval_paper.agent.main_graph import retrieval_paper_app
from RAG_application.retrieval_paper.agent.state import create_default_state

logger = logging.getLogger(__name__)


class PaperRagAdapter:
    def query(
        self,
        question: str,
        paper_id: str = "",
        session_id: str = "router",
        history: list[dict] | None = None,
    ) -> dict:
        state = create_default_state(
            session_id=session_id,
            original_query=question.strip(),
            paper_id=(paper_id or "").strip(),
            rerank_top_k=5,
        )
        if history:
            state["history"] = history

        logger.info("paper_rag_invoke_begin session_id=%s paper_id=%r", session_id, paper_id or "")
        t0 = time.monotonic()
        result = retrieval_paper_app.invoke(state)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        chunk_count = len(result.get("embedding_chunks", []))
        reranked_count = len(result.get("reranked_docs", []))
        answer_len = len(result.get("answer", "") or "")
        logger.info(
            "paper_rag_invoke_done chunk_count=%d reranked_count=%d answer_len=%d elapsed_ms=%d",
            chunk_count,
            reranked_count,
            answer_len,
            elapsed_ms,
        )
        return {
            "answer": result.get("answer", ""),
            "rewritten_query": result.get("rewritten_query", ""),
            "chunk_count": len(result.get("embedding_chunks", [])),
            "reranked_count": len(result.get("reranked_docs", [])),
        }
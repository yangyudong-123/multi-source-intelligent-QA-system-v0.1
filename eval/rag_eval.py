from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

_EVAL_ROOT = Path(__file__).resolve().parent
_PROJECT_ROOT = _EVAL_ROOT.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from eval.common import DATASETS_DIR, load_jsonl, write_report
from router.adapters.paper_rag_adapter import PaperRagAdapter


def _answer_has_keywords(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    text = (answer or "").lower()
    return any(kw.lower() in text for kw in keywords)


def run_rag_eval(
    dataset_path: Path | None = None,
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = dataset_path or (DATASETS_DIR / "rag.jsonl")
    cases = load_jsonl(path)
    if limit is not None:
        cases = cases[:limit]

    adapter = PaperRagAdapter()
    details: list[dict[str, Any]] = []
    retrieve_ok = 0
    answer_ok = 0
    keyword_ok = 0
    latencies: list[float] = []

    for case in cases:
        question = case["question"].strip()
        case_id = case.get("id", question[:20])
        min_chunks = int(case.get("min_chunks", 1))
        keywords = case.get("answer_keywords") or []

        t0 = time.perf_counter()
        try:
            result = adapter.query(
                question,
                paper_id=(case.get("paper_id") or "").strip(),
            )
            error = None
        except Exception as exc:
            result = {}
            error = str(exc)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        chunk_count = int(result.get("chunk_count", 0))
        reranked_count = int(result.get("reranked_count", 0))
        answer = result.get("answer", "")

        retrieved = chunk_count >= min_chunks or reranked_count >= min_chunks
        answered = bool((answer or "").strip())
        kw_hit = _answer_has_keywords(answer, keywords)

        if retrieved:
            retrieve_ok += 1
        if answered:
            answer_ok += 1
        if kw_hit:
            keyword_ok += 1

        passed = retrieved and answered and kw_hit

        details.append(
            {
                "id": case_id,
                "pass": passed,
                "question": question,
                "retrieved": retrieved,
                "chunk_count": chunk_count,
                "reranked_count": reranked_count,
                "answered": answered,
                "keyword_hit": kw_hit,
                "answer_preview": (answer or "")[:200],
                "latency_s": round(elapsed, 3),
                "error": error,
                "note": case.get("note", ""),
            }
        )

    total = len(cases)
    summary = {
        "total": total,
        "retrieval_hit": retrieve_ok,
        "retrieval_rate": f"{(retrieve_ok / total * 100):.1f}%" if total else "N/A",
        "answer_rate": f"{(answer_ok / total * 100):.1f}%" if total else "N/A",
        "keyword_hit_rate": f"{(keyword_ok / total * 100):.1f}%" if total else "N/A",
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0,
        "dataset": str(path),
    }
    return summary, details


def main(limit: int | None = None) -> None:
    from eval.common import setup_project_paths

    setup_project_paths()
    summary, details = run_rag_eval(limit=limit)
    json_path, md_path = write_report("rag", summary, details)
    print("RAG 评测完成")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  report_json: {json_path}")
    print(f"  report_md: {md_path}")


if __name__ == "__main__":
    main()
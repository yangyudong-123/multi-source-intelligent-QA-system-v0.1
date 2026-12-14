from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Any

_EVAL_ROOT = Path(__file__).resolve().parent
_PROJECT_ROOT = _EVAL_ROOT.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from eval.common import DATASETS_DIR, load_jsonl, rows_match, write_report
from router import QuestionRouter
from router.types import RouteTarget


async def run_e2e_eval(
    dataset_path: Path | None = None,
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = dataset_path or (DATASETS_DIR / "e2e.jsonl")
    cases = load_jsonl(path)
    if limit is not None:
        cases = cases[:limit]

    router = QuestionRouter()
    details: list[dict[str, Any]] = []
    route_ok = 0
    answer_ok = 0
    full_ok = 0
    reroute_rescued = 0
    latencies: list[float] = []

    try:
        for case in cases:
            question = case["question"].strip()
            case_id = case.get("id", question[:20])
            gold_target = RouteTarget(case["gold_target"])
            gold_result = case.get("gold_result")
            tolerance = float(case.get("tolerance", 0))
            keywords = case.get("answer_keywords") or []

            t0 = time.perf_counter()
            try:
                response = await router.route_and_answer(question, auto_reroute=True)
                error = None
            except Exception as exc:
                response = None
                error = str(exc)
            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)

            if error or response is None:
                details.append(
                    {
                        "id": case_id,
                        "pass": False,
                        "question": question,
                        "error": error,
                        "latency_s": round(elapsed, 3),
                    }
                )
                continue

            target_correct = response.target == gold_target
            if target_correct:
                route_ok += 1

            rescued = response.rerouted and response.target == gold_target
            if rescued:
                reroute_rescued += 1

            content_ok = False
            if gold_target == RouteTarget.WENSHU and gold_result is not None:
                content_ok = rows_match((response.metadata or {}).get("data"), gold_result, tolerance=tolerance)
            elif gold_target == RouteTarget.PAPER_RAG:
                answer = response.answer or ""
                content_ok = bool(answer.strip()) and (
                    not keywords or any(kw.lower() in answer.lower() for kw in keywords)
                )
            else:
                content_ok = bool((response.answer or "").strip()) and not response.unroutable

            if content_ok:
                answer_ok += 1

            passed = target_correct and content_ok and not response.unroutable
            if passed:
                full_ok += 1

            details.append(
                {
                    "id": case_id,
                    "pass": passed,
                    "question": question,
                    "gold_target": gold_target.value,
                    "final_target": response.target.value,
                    "route_correct": target_correct,
                    "rerouted": response.rerouted,
                    "unroutable": response.unroutable,
                    "content_ok": content_ok,
                    "latency_s": round(elapsed, 3),
                    "route_reason": response.route_reason,
                    "error": error,
                    "note": case.get("note", ""),
                }
            )
    finally:
        await router.close()

    total = len(cases)
    summary = {
        "total": total,
        "route_accuracy": route_ok,
        "route_rate": f"{(route_ok / total * 100):.1f}%" if total else "N/A",
        "answer_accuracy": answer_ok,
        "answer_rate": f"{(answer_ok / total * 100):.1f}%" if total else "N/A",
        "e2e_pass": full_ok,
        "e2e_rate": f"{(full_ok / total * 100):.1f}%" if total else "N/A",
        "reroute_rescued": reroute_rescued,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0,
        "dataset": str(path),
    }
    return summary, details


def main(limit: int | None = None) -> None:
    from eval.common import setup_project_paths

    setup_project_paths()
    summary, details = asyncio.run(run_e2e_eval(limit=limit))
    json_path, md_path = write_report("e2e", summary, details)
    print("端到端评测完成")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  report_json: {json_path}")
    print(f"  report_md: {md_path}")


if __name__ == "__main__":
    main()
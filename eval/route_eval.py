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
from router import QuestionRouter
from router.config import RouterConfig
from router.types import RouteTarget


def run_route_eval(
    dataset_path: Path | None = None,
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = dataset_path or (DATASETS_DIR / "route.jsonl")
    cases = load_jsonl(path)
    if limit is not None:
        cases = cases[:limit]

    config = RouterConfig.from_env()
    router = QuestionRouter(config=config)

    details: list[dict[str, Any]] = []
    correct = 0
    clarify = 0
    latencies: list[float] = []

    for case in cases:
        question = case["question"].strip()
        expect_clarify = bool(case.get("expect_clarify", False))
        gold_raw = case.get("gold_target", "")
        case_id = case.get("id", question[:20])
        gold: RouteTarget | None = None
        if not expect_clarify and gold_raw:
            gold = RouteTarget(gold_raw)

        t0 = time.perf_counter()
        decision = router.classify(question)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        predicted = decision.target
        is_clarify = (
            decision.target != RouteTarget.GENERAL_CHAT
            and decision.confidence < config.min_confidence_domain
        )

        if expect_clarify:
            is_correct = is_clarify
        else:
            is_correct = (not is_clarify) and gold is not None and predicted == gold

        if is_clarify:
            clarify += 1
        if is_correct:
            correct += 1

        details.append(
            {
                "id": case_id,
                "pass": is_correct,
                "question": question,
                "gold_target": gold_raw or "(clarify)",
                "predicted_target": predicted.value,
                "confidence": round(decision.confidence, 4),
                "clarify": is_clarify,
                "expect_clarify": expect_clarify,
                "decision_source": decision.source,
                "difficulty": case.get("difficulty", ""),
                "latency_s": round(elapsed, 3),
                "reason": decision.reason,
                "note": case.get("note", ""),
            }
        )

    total = len(cases)
    summary = {
        "total": total,
        "correct": correct,
        "accuracy": f"{(correct / total * 100):.1f}%" if total else "N/A",
        "clarify": clarify,
        "clarify_rate": f"{(clarify / total * 100):.1f}%" if total else "N/A",
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0,
        "min_confidence_domain": config.min_confidence_domain,
        "min_confidence_chat": config.min_confidence_chat,
        "dataset": str(path),
    }
    return summary, details


def main(limit: int | None = None) -> None:
    from eval.common import setup_project_paths

    setup_project_paths()
    summary, details = run_route_eval(limit=limit)
    json_path, md_path = write_report("route", summary, details)
    print("路由评测完成")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  report_json: {json_path}")
    print(f"  report_md: {md_path}")


if __name__ == "__main__":
    main()
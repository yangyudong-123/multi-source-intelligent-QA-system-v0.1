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
from router.adapters.wenshu_adapter import WenshuAdapter


def _tables_match(predicted: list[str], expected: list[str]) -> bool:
    if not expected:
        return True
    return set(predicted or []) == set(expected)


async def run_wenshu_eval(
    dataset_path: Path | None = None,
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = dataset_path or (DATASETS_DIR / "wenshu.jsonl")
    cases = load_jsonl(path)
    if limit is not None:
        cases = cases[:limit]

    adapter = WenshuAdapter()
    details: list[dict[str, Any]] = []
    exec_ok = 0
    ex_ok = 0
    table_ok = 0
    latencies: list[float] = []

    try:
        for case in cases:
            question = case["question"].strip()
            case_id = case.get("id", question[:20])
            gold_result = case.get("gold_result")
            gold_tables = case.get("gold_tables") or []
            tolerance = float(case.get("tolerance", 0))

            t0 = time.perf_counter()
            try:
                result = await adapter.query(question)
                error = None
            except Exception as exc:
                result = {}
                error = str(exc)
            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)

            data = result.get("data")
            sql = result.get("sql", "")
            allowed_tables = result.get("allowed_tables") or []

            executed = data is not None and error is None
            if executed:
                exec_ok += 1

            tables_hit = _tables_match(allowed_tables, gold_tables)
            if tables_hit:
                table_ok += 1

            ex_hit = rows_match(data, gold_result, tolerance=tolerance) if gold_result is not None else executed
            if ex_hit:
                ex_ok += 1

            passed = executed and ex_hit and tables_hit

            details.append(
                {
                    "id": case_id,
                    "pass": passed,
                    "question": question,
                    "executed": executed,
                    "ex_match": ex_hit,
                    "tables_match": tables_hit,
                    "gold_tables": gold_tables,
                    "allowed_tables": allowed_tables,
                    "sql": sql,
                    "data": data,
                    "latency_s": round(elapsed, 3),
                    "error": error,
                    "note": case.get("note", ""),
                }
            )
    finally:
        await adapter.close()

    total = len(cases)
    summary = {
        "total": total,
        "execution_success": exec_ok,
        "execution_rate": f"{(exec_ok / total * 100):.1f}%" if total else "N/A",
        "ex_accuracy": ex_ok,
        "ex_rate": f"{(ex_ok / total * 100):.1f}%" if total else "N/A",
        "schema_linking_table_match": table_ok,
        "table_match_rate": f"{(table_ok / total * 100):.1f}%" if total else "N/A",
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0,
        "dataset": str(path),
    }
    return summary, details


def main(limit: int | None = None) -> None:
    from eval.common import setup_project_paths

    setup_project_paths()
    summary, details = asyncio.run(run_wenshu_eval(limit=limit))
    json_path, md_path = write_report("wenshu", summary, details)
    print("Wenshu 评测完成")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  report_json: {json_path}")
    print(f"  report_md: {md_path}")


if __name__ == "__main__":
    main()
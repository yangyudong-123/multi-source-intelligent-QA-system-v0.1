"""
多源问答智能体 — 评测入口

用法（在项目根目录）：
  python eval/run_eval.py route
  python eval/run_eval.py wenshu --limit 5
  python eval/run_eval.py rag
  python eval/run_eval.py e2e
  python eval/run_eval.py all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="多源问答智能体评测")
    parser.add_argument(
        "suite",
        choices=["route", "wenshu", "rag", "e2e", "all"],
        help="评测套件",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="自定义数据集路径（默认 eval/datasets/{suite}.jsonl）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅跑前 N 条（调试）",
    )
    return parser


def main() -> None:
    from eval.common import setup_project_paths

    setup_project_paths()

    args = _build_parser().parse_args()
    dataset = args.dataset if args.suite != "all" else None

    if args.suite in ("route", "all"):
        from eval.route_eval import run_route_eval
        from eval.common import write_report

        summary, details = run_route_eval(dataset, limit=args.limit)
        paths = write_report("route", summary, details)
        print("[route]", summary, "->", paths[0])

    if args.suite in ("wenshu", "all"):
        import asyncio
        from eval.wenshu_eval import run_wenshu_eval
        from eval.common import write_report

        summary, details = asyncio.run(run_wenshu_eval(dataset, limit=args.limit))
        paths = write_report("wenshu", summary, details)
        print("[wenshu]", summary, "->", paths[0])

    if args.suite in ("rag", "all"):
        from eval.rag_eval import run_rag_eval
        from eval.common import write_report

        summary, details = run_rag_eval(dataset, limit=args.limit)
        paths = write_report("rag", summary, details)
        print("[rag]", summary, "->", paths[0])

    if args.suite in ("e2e", "all"):
        import asyncio
        from eval.e2e_eval import run_e2e_eval
        from eval.common import write_report

        summary, details = asyncio.run(run_e2e_eval(dataset, limit=args.limit))
        paths = write_report("e2e", summary, details)
        print("[e2e]", summary, "->", paths[0])


if __name__ == "__main__":
    main()
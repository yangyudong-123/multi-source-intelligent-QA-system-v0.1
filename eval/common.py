from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

EVAL_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = EVAL_ROOT / "datasets"
REPORTS_DIR = EVAL_ROOT / "reports"


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"数据集不存在: {path}")

    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                items.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 解析失败: {exc}") from exc
    return items


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    yield from load_jsonl(path)


def normalize_rows(rows: Any) -> list[dict[str, Any]] | None:
    if rows is None:
        return None
    if not isinstance(rows, list):
        return [{"value": rows}]
    return [dict(row) if isinstance(row, dict) else {"value": row} for row in rows]


def _numeric_close(a: Any, b: Any, tolerance: float) -> bool:
    try:
        fa = float(a)
        fb = float(b)
    except (TypeError, ValueError):
        return a == b
    return abs(fa - fb) <= tolerance


def rows_match(
    predicted: Any,
    expected: Any,
    *,
    tolerance: float = 0.0,
) -> bool:
    pred_rows = normalize_rows(predicted)
    gold_rows = normalize_rows(expected)
    if pred_rows is None or gold_rows is None:
        return pred_rows == gold_rows
    if len(pred_rows) != len(gold_rows):
        return False

    for pred, gold in zip(pred_rows, gold_rows, strict=True):
        if set(pred.keys()) != set(gold.keys()):
            return False
        for key in gold:
            if not _numeric_close(pred.get(key), gold.get(key), tolerance):
                return False
    return True


def write_report(
    suite: str,
    summary: dict[str, Any],
    details: list[dict[str, Any]],
) -> tuple[Path, Path]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = REPORTS_DIR / f"{suite}_{stamp}"

    payload = {
        "suite": suite,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
        "details": details,
    }

    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# 评测报告：{suite}",
        "",
        f"- 生成时间：{payload['generated_at']}",
        "",
        "## 汇总",
        "",
    ]
    for key, value in summary.items():
        md_lines.append(f"- **{key}**：{value}")
    md_lines.extend(["", "## 明细", ""])
    md_lines.append("| id | pass | note |")
    md_lines.append("| --- | --- | --- |")
    for row in details:
        note = (row.get("note") or row.get("error") or "")[:80]
        md_lines.append(f"| {row.get('id', '')} | {row.get('pass', '')} | {note} |")

    md_path = base.with_suffix(".md")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path


def setup_project_paths() -> None:
    from router.path_setup import load_env, setup_paths

    setup_paths()
    load_env()
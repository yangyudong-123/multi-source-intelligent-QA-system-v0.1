"""从 meta_config.yaml 加载增强表元数据，供 Schema Linking 使用。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_META_PATH = Path(__file__).resolve().parents[2] / "conf" / "meta_config.yaml"


@lru_cache(maxsize=1)
def load_enhanced_table_metadata() -> dict[str, dict[str, Any]]:
    """返回 table_name -> 元数据字典。"""
    if not _META_PATH.exists():
        return {}
    with _META_PATH.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    result: dict[str, dict[str, Any]] = {}
    for table in data.get("tables", []) or []:
        name = table.get("name")
        if name:
            result[name] = table
    return result


@lru_cache(maxsize=1)
def load_metric_definitions() -> dict[str, dict[str, Any]]:
    with _META_PATH.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    result: dict[str, dict[str, Any]] = {}
    for metric in data.get("metrics", []) or []:
        name = metric.get("name")
        if name:
            result[name] = metric
    return result


def get_table_metadata(table_name: str) -> dict[str, Any]:
    return load_enhanced_table_metadata().get(table_name, {})


def build_schema_context_for_tables(table_names: list[str]) -> str:
    """为 LLM 拼接增强元数据说明。"""
    meta = load_enhanced_table_metadata()
    lines: list[str] = []
    for name in table_names:
        t = meta.get(name, {})
        if not t:
            lines.append(f"- {name}: (无扩展元数据)")
            continue
        lines.append(
            f"- {name} | 业务域={t.get('business_domain', '未知')} | "
            f"粒度={t.get('data_granularity', '未知')} | "
            f"权威={t.get('is_authoritative', True)} | "
            f"适用={t.get('applicable_scenarios', [])} | "
            f"不适用={t.get('not_applicable_scenarios', [])} | "
            f"关联表={t.get('related_tables', [])} | "
            f"同义词={t.get('synonyms', [])} | "
            f"描述={t.get('description', '')}"
        )
    return "\n".join(lines)
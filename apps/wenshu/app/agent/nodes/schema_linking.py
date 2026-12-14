"""Schema Linking 节点：独立表/字段选择阶段（P0 核心）。"""
from __future__ import annotations

import json
import re

import yaml
from langchain_core.prompts import PromptTemplate
from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.llm import llm
from app.agent.state import DataAgentState, MetricInfoState, TableInfoState
from app.conf.schema_linking_config import schema_linking_config
from app.core.log import logger
from app.prompt.prompt_loader import load_prompt
from app.services.schema_metadata_loader import build_schema_context_for_tables


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Schema Linking 未找到 JSON: {text[:200]}")
    return json.loads(match.group())


def _apply_table_whitelist(
    table_infos: list[TableInfoState],
    selected_tables: list[str],
    required_columns: list[str],
) -> list[TableInfoState]:
    """按 Schema Linking 结果裁剪表与字段。"""
    selected_set = {t.lower() for t in selected_tables}
    required_by_table: dict[str, set[str]] = {}
    for ref in required_columns:
        if "." not in ref:
            continue
        table, col = ref.split(".", 1)
        required_by_table.setdefault(table.lower(), set()).add(col.lower())

    filtered: list[TableInfoState] = []
    for table in table_infos:
        if table["name"].lower() not in selected_set:
            continue
        req_cols = required_by_table.get(table["name"].lower())
        columns = table.get("columns", [])
        if req_cols:
            columns = [
                col for col in columns
                if col["name"].lower() in req_cols
                or col.get("role") in ("primary_key", "foreign_key")
            ]
            if not columns:
                columns = table.get("columns", [])
        filtered.append({
            "name": table["name"],
            "role": table["role"],
            "description": table["description"],
            "columns": columns,
        })
    return filtered


def _rule_based_linking(
    query: str,
    table_infos: list[TableInfoState],
    metric_infos: list[MetricInfoState],
) -> dict:
    """LLM 失败时的规则兜底。"""
    selected = [t["name"] for t in table_infos]
    excluded: list[dict] = []
    q = query.lower()

    measure_keywords = ("销售额", "gmv", "订单", "销量", "成交", "金额", "收入")
    if any(k in q for k in measure_keywords):
        if "fact_order" in {t.lower() for t in selected}:
            selected = ["fact_order"] + [
                t["name"] for t in table_infos
                if t["name"].lower() in ("dim_region", "dim_customer", "dim_product", "dim_date")
            ]
            for t in table_infos:
                if t["name"] not in selected and t.get("role") == "dim":
                    excluded.append({"table": t["name"], "reason": "规则兜底：指标查询优先 fact_order + 必要维度"})

    required_columns: list[str] = []
    for m in metric_infos:
        required_columns.extend(m.get("relevant_columns", []))

    return {
        "user_intent": query,
        "business_domain": "交易域",
        "metrics": [m["name"] for m in metric_infos],
        "dimensions": [],
        "candidate_tables": [t["name"] for t in table_infos],
        "selected_tables": list(dict.fromkeys(selected)),
        "excluded_tables": excluded,
        "required_columns": required_columns,
        "join_relationships": [],
        "selection_reason": "规则兜底 Schema Linking",
        "confidence_score": 0.5,
        "need_clarification": False,
        "clarification_question": "",
    }


async def schema_linking(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    writer = runtime.stream_writer
    writer({"type": "progress", "step": "Schema Linking", "status": "running"})

    query = state["query"]
    table_infos = state.get("table_infos") or []
    metric_infos = state.get("metric_infos") or []
    linking_retry = state.get("linking_retry_count", 0)

    if not table_infos:
        writer({"type": "progress", "step": "Schema Linking", "status": "error"})
        return {
            "schema_linking": {"need_clarification": True, "clarification_question": "未召回任何候选表"},
            "error": "[schema_linking] 未召回候选表",
        }

    candidate_names = [t["name"] for t in table_infos]
    enhanced_metadata = build_schema_context_for_tables(candidate_names)
    prior_error = state.get("error") or ""
    prior_hint = f"\n【上次校验失败原因，请修正选表】\n{prior_error}" if prior_error and linking_retry > 0 else ""

    try:
        prompt = PromptTemplate(
            template=load_prompt("schema_linking") + prior_hint,
            input_variables=["query", "table_infos", "metric_infos", "enhanced_metadata"],
        )
        chain = prompt | llm
        response = await chain.ainvoke({
            "query": query,
            "table_infos": yaml.dump(table_infos, allow_unicode=True, sort_keys=False),
            "metric_infos": yaml.dump(metric_infos, allow_unicode=True, sort_keys=False),
            "enhanced_metadata": enhanced_metadata,
        })
        content = getattr(response, "content", str(response)).strip()
        linking = _parse_json(content)
    except Exception as exc:
        logger.warning(f"Schema Linking LLM 失败，使用规则兜底: {exc}")
        linking = _rule_based_linking(query, table_infos, metric_infos)

    selected_tables: list[str] = linking.get("selected_tables") or []
    required_columns: list[str] = linking.get("required_columns") or []
    confidence = float(linking.get("confidence_score", 0.5))

    if confidence < schema_linking_config.schema_linking.min_confidence and not selected_tables:
        linking["need_clarification"] = True
        linking.setdefault("clarification_question", "无法确定应使用哪些表，请补充业务场景")

    filtered_tables = _apply_table_whitelist(table_infos, selected_tables, required_columns)
    if not filtered_tables and selected_tables:
        filtered_tables = [t for t in table_infos if t["name"] in selected_tables]
    if not filtered_tables:
        filtered_tables = table_infos

    allowed_tables = [t["name"] for t in filtered_tables]

    writer({"type": "progress", "step": "Schema Linking", "status": "success"})
    writer({
        "type": "schema_linking",
        "selected_tables": allowed_tables,
        "excluded_tables": linking.get("excluded_tables", []),
        "selection_reason": linking.get("selection_reason", ""),
        "confidence": confidence,
    })
    logger.info(
        f"Schema Linking | selected={allowed_tables} | excluded={linking.get('excluded_tables')} "
        f"| confidence={confidence} | reason={linking.get('selection_reason')}"
    )

    new_linking_retry = linking_retry + (1 if prior_error else 0)

    return {
        "schema_linking": linking,
        "table_infos": filtered_tables,
        "allowed_tables": allowed_tables,
        "linking_retry_count": new_linking_retry,
        "error": None if not linking.get("need_clarification") else "[schema_linking] 需要用户澄清",
    }
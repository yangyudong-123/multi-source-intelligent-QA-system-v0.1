"""SQL AST 与业务语义确定性校验。"""
from __future__ import annotations

import re
from typing import Any

from app.agent.state import MetricInfoState, TableInfoState
from app.conf.schema_linking_config import schema_linking_config
from app.services.schema_metadata_loader import load_metric_definitions

_WRITE_PATTERN = re.compile(
    r"\b(insert|update|delete|drop|truncate|alter|create|replace|grant|revoke)\b",
    re.IGNORECASE,
)


def _normalize_table_name(name: str) -> str:
    return name.strip().strip("`").strip('"').lower()


def extract_tables_from_sql(sql: str) -> set[str]:
    """使用 sqlglot 解析 SQL 中的物理表名；失败时回退正则。"""
    tables: set[str] = set()
    dialect = schema_linking_config.sql_validation.dialect
    try:
        import sqlglot
        from sqlglot import exp

        for node in sqlglot.parse(sql, read=dialect):
            if node is None:
                continue
            for table in node.find_all(exp.Table):
                raw = table.name
                if raw:
                    tables.add(_normalize_table_name(raw))
    except Exception:
        for m in re.finditer(r"\bfrom\s+[`\"]?(\w+)[`\"]?", sql, re.IGNORECASE):
            tables.add(_normalize_table_name(m.group(1)))
        for m in re.finditer(r"\bjoin\s+[`\"]?(\w+)[`\"]?", sql, re.IGNORECASE):
            tables.add(_normalize_table_name(m.group(1)))
    return tables


def _build_allowed_columns(table_infos: list[TableInfoState]) -> dict[str, set[str]]:
    allowed: dict[str, set[str]] = {}
    for table in table_infos:
        name = _normalize_table_name(table["name"])
        allowed[name] = {col["name"].lower() for col in table.get("columns", [])}
    return allowed


def validate_sql_ast(sql: str, allowed_tables: list[str]) -> str | None:
    """语法 + 表白名单 + 禁写操作。"""
    if not sql or not sql.strip():
        return "[ast] SQL 为空"

    if schema_linking_config.sql_validation.block_write_operations and _WRITE_PATTERN.search(sql):
        return "[ast] SQL 包含写操作，已拒绝执行"

    if not allowed_tables:
        return "[ast] 未设置允许访问的表白名单"

    allowed_set = {_normalize_table_name(t) for t in allowed_tables}
    used_tables = extract_tables_from_sql(sql)
    if not used_tables:
        return "[ast] 未能从 SQL 中解析出表名"

    illegal = used_tables - allowed_set
    if illegal:
        return f"[ast] SQL 使用了未授权的表: {sorted(illegal)}；允许表: {sorted(allowed_set)}"

    dialect = schema_linking_config.sql_validation.dialect
    try:
        import sqlglot

        sqlglot.parse(sql, read=dialect)
    except Exception as exc:
        return f"[ast] SQL 语法解析失败: {exc}"

    return None


def validate_sql_semantic(
    sql: str,
    query: str,
    table_infos: list[TableInfoState],
    metric_infos: list[MetricInfoState],
    schema_linking: dict[str, Any] | None,
) -> str | None:
    """基于 Schema Linking 结果与指标定义的语义校验。"""
    used_tables = extract_tables_from_sql(sql)
    allowed_columns = _build_allowed_columns(table_infos)

    if schema_linking:
        selected = {_normalize_table_name(t) for t in schema_linking.get("selected_tables", [])}
        if selected:
            extra = used_tables - selected
            if extra:
                excluded = schema_linking.get("excluded_tables", [])
                hint = f"已排除相似表: {excluded}" if excluded else ""
                return (
                    f"[semantic] SQL 使用了非 Schema Linking 选定表 {sorted(extra)}；"
                    f"应使用 {sorted(selected)}。{hint}"
                )

    metric_defs = load_metric_definitions()
    query_lower = query.lower()

    for metric_info in metric_infos:
        m_name = metric_info["name"]
        aliases = [m_name.lower()] + [a.lower() for a in metric_info.get("alias", [])]
        if not any(a in query_lower for a in aliases):
            continue

        metric_def = metric_defs.get(m_name, {})
        auth_tables = set()
        for col_ref in metric_info.get("relevant_columns", []):
            if "." in col_ref:
                auth_tables.add(_normalize_table_name(col_ref.split(".", 1)[0]))

        for col_ref in metric_def.get("relevant_columns", []):
            if isinstance(col_ref, str) and "." in col_ref:
                auth_tables.add(_normalize_table_name(col_ref.split(".", 1)[0]))

        if auth_tables and schema_linking_config.sql_validation.require_fact_for_measures:
            if not used_tables & auth_tables:
                return (
                    f"[semantic] 问题涉及指标 {m_name}，SQL 必须使用权威表 "
                    f"{sorted(auth_tables)}，当前使用 {sorted(used_tables)}"
                )

    if schema_linking and schema_linking.get("required_columns"):
        sql_lower = sql.lower()
        missing = []
        for col_ref in schema_linking["required_columns"]:
            if "." in col_ref:
                _, col = col_ref.split(".", 1)
            else:
                col = col_ref
            if col.lower() not in sql_lower:
                missing.append(col_ref)
        if missing and len(missing) == len(schema_linking["required_columns"]):
            return f"[semantic] SQL 未包含必要字段: {missing}"

    for table in used_tables:
        if table not in allowed_columns:
            return f"[semantic] 表 {table} 不在当前 schema 白名单中"

    return None
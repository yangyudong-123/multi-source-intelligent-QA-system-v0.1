from langgraph.runtime import Runtime

from app.agent.context import DataAgentContext
from app.agent.state import DataAgentState
from app.core.log import logger
from app.services.sql_validation import validate_sql_ast, validate_sql_semantic


async def validate_sql(state: DataAgentState, runtime: Runtime[DataAgentContext]):
    writer = runtime.stream_writer
    writer({"type": "progress", "step": "验证SQL", "status": "running"})

    dw_mysql_repository = runtime.context["dw_mysql_repository"]
    sql = state["sql"]
    allowed_tables = state.get("allowed_tables") or [t["name"] for t in state.get("table_infos", [])]

    ast_error = validate_sql_ast(sql, allowed_tables)
    if ast_error:
        writer({"type": "progress", "step": "验证SQL", "status": "error"})
        logger.error(f"SQL AST 校验失败: {ast_error}")
        return {"error": ast_error, "sql_retry_count": state.get("sql_retry_count", 0) + 1}

    semantic_error = validate_sql_semantic(
        sql=sql,
        query=state["query"],
        table_infos=state.get("table_infos", []),
        metric_infos=state.get("metric_infos", []),
        schema_linking=state.get("schema_linking"),
    )
    if semantic_error:
        writer({"type": "progress", "step": "验证SQL", "status": "error"})
        logger.error(f"SQL 语义校验失败: {semantic_error}")
        return {"error": semantic_error, "sql_retry_count": state.get("sql_retry_count", 0) + 1}

    try:
        await dw_mysql_repository.validate_sql(sql)
        writer({"type": "progress", "step": "验证SQL", "status": "success"})
        logger.info(f"SQL 校验通过: {sql}")
        return {"error": None}
    except Exception as e:
        writer({"type": "progress", "step": "验证SQL", "status": "error"})
        logger.error(f"SQL EXPLAIN 失败: {sql}")
        return {"error": f"[syntax] {e}", "sql_retry_count": state.get("sql_retry_count", 0) + 1}
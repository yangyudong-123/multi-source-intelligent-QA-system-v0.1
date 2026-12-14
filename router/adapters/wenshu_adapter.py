from __future__ import annotations

import json
import logging
import time
from typing import Any

from ShortTermMemory import format_history_with_header
from router.path_setup import setup_paths

setup_paths()

from app.agent.context import DataAgentContext
from app.agent.graph import graph
from app.agent.state import DataAgentState
from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.es_client_manager import es_client_manager
from app.clients.mysql_client_manager import dw_mysql_client_manager, meta_mysql_client_manager
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.repositories.es.value_es_repository import ValueESRepository
from app.repositories.mysql.dw.dw_mysql_repository import DWMySQLRepository
from app.repositories.mysql.meta.meta_mysql_repository import MetaMySQLRepository
from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository
from app.utils.json_safe import to_json_safe
from ShortTermMemory.types import ChatMessage

logger = logging.getLogger(__name__)


class WenshuAdapter:
    def __init__(self) -> None:
        self._context: DataAgentContext | None = None
        self._session_cm = None
        self._dw_session_cm = None
        self._initialized = False

    async def _ensure_initialized(self) -> DataAgentContext:
        if self._initialized and self._context is not None:
            return self._context

        embedding_client_manager.init()
        qdrant_client_manager.init()
        es_client_manager.init()
        meta_mysql_client_manager.init()
        dw_mysql_client_manager.init()

        self._session_cm = meta_mysql_client_manager.session_factory()
        self._dw_session_cm = dw_mysql_client_manager.session_factory()
        meta_session = await self._session_cm.__aenter__()
        dw_session = await self._dw_session_cm.__aenter__()

        meta_mysql_repository = MetaMySQLRepository(meta_session)
        dw_mysql_repository = DWMySQLRepository(dw_session)
        column_qdrant_repository = ColumnQdrantRepository(qdrant_client_manager.client)
        value_es_repository = ValueESRepository(es_client_manager.client)
        metric_qdrant_repository = MetricQdrantRepository(qdrant_client_manager.client)

        self._context = DataAgentContext(
            embedding_client=embedding_client_manager.client,
            column_qdrant_repository=column_qdrant_repository,
            value_es_repository=value_es_repository,
            metric_qdrant_repository=metric_qdrant_repository,
            meta_mysql_repository=meta_mysql_repository,
            dw_mysql_repository=dw_mysql_repository,
        )
        self._initialized = True
        return self._context

    async def close(self) -> None:
        if self._session_cm is not None:
            await self._session_cm.__aexit__(None, None, None)
            self._session_cm = None
        if self._dw_session_cm is not None:
            await self._dw_session_cm.__aexit__(None, None, None)
            self._dw_session_cm = None
        if self._initialized:
            await qdrant_client_manager.close()
            await es_client_manager.close()
            await meta_mysql_client_manager.close()
            await dw_mysql_client_manager.close()
        self._initialized = False
        self._context = None

    @staticmethod
    def _format_history_prefix(history: list[ChatMessage] | None) -> str:
        return format_history_with_header(history, header = "【会话历史】")


    @staticmethod
    def _merge_history_into_query(question: str, history: list[ChatMessage] | None) -> str:
        prefix = WenshuAdapter._format_history_prefix(history)
        if not prefix:
            return question.strip()
        return f"{prefix}\n\n【当前问题】\n{question.strip()}"


    async def query(self,
                    question: str,
                    history: list[ChatMessage] | None = None,
                    ) -> dict:
        logger.info("wenshu_query_begin")
        t0 = time.monotonic()
        context = await self._ensure_initialized()
        merged_query = self._merge_history_into_query(question, history)
        state = DataAgentState(query=question.strip())

        final_state = await graph.ainvoke(state, context=context)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        sql = final_state.get("sql", "") or ""
        sql_result = to_json_safe(final_state.get("sql_result"))

        answer = self._format_answer(sql_result, sql)
        row_count = len(sql_result) if isinstance(sql_result, list) else 0
        logger.info(
            "wenshu_query_done has_sql=%s row_count=%s answer_len=%d elapsed_ms=%d",
            bool(sql),
            row_count,
            len(answer),
            elapsed_ms,
        )
        schema_linking = final_state.get("schema_linking") or {}
        allowed_tables = final_state.get("allowed_tables") or []
        return {
            "answer": answer,
            "sql": sql,
            "data": sql_result,
            "progress_steps": [],
            "schema_linking": schema_linking,
            "allowed_tables": allowed_tables,
        }


    @staticmethod
    def _format_answer(data: Any, sql: str) -> str:
        if data is None:
            if sql:
                return f"已生成 SQL，但执行未返回数据。\n\nSQL:\n{sql}"
            return "未能从数据库获得查询结果。"

        if isinstance(data, list):
            if not data:
                return f"查询成功，但结果为空。\n\nSQL:\n{sql}"
            preview = json.dumps(data[:20], ensure_ascii=False, indent=2)
            suffix = f"\n\n（共 {len(data)} 条，仅展示前 20 条）" if len(data) > 20 else ""
            return f"查询结果：\n{preview}{suffix}\n\nSQL:\n{sql}"

        return f"查询结果：{data}\n\nSQL:\n{sql}"
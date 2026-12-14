"""
多源问答智能体 — HTTP API 服务

启动：uvicorn api_server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from router.path_setup import load_env, setup_paths

setup_paths()
load_env()

from logging_setup import configure_logging, preview  # noqa: E402

configure_logging()

import logging  # noqa: E402
import time  # noqa: E402

from ShortTermMemory.session_memory import SessionMemory  # noqa: E402
from router import QuestionRouter, RouteTarget  # noqa: E402

logger = logging.getLogger(__name__)

_router: QuestionRouter | None = None
_session_memory: SessionMemory | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _router, _session_memory
    _session_memory = SessionMemory()
    _router = QuestionRouter(session_memory=_session_memory)
    yield
    if _router is not None:
        await _router.close()
        _router = None
    _session_memory = None


app = FastAPI(title="多源问答智能体", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        if obj == obj.to_integral_value():
            return int(obj)
        return float(obj)
    if isinstance(obj, (datetime, date, time)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=_json_default)}\n\n"


def _target_label(target: RouteTarget) -> str:
    labels = {
        RouteTarget.PAPER_RAG: "文章 RAG",
        RouteTarget.WENSHU: "业务数据",
        RouteTarget.GENERAL_CHAT: "通用对话",
    }
    return labels.get(target, target.value)

async def _query_events(
    question: str,
    session_id: str,
    user_id: str,
) -> AsyncIterator[str]:
    if _router is None or _session_memory is None:
        yield _sse({"type": "error", "message": "服务未就绪"})
        return

    question = (question or "").strip()
    if not question:
        yield _sse({"type": "error", "message": "问题不能为空"})
        return

    sid = _session_memory.resolve_session_id(session_id)
    yield _sse({"type": "session", "session_id": sid})

    logger.info(
        "query_start session_id=%s user_id=%s q_len=%d q_preview=%r",
        sid,
        user_id or "",
        len(question),
        preview(question),
    )

    yield _sse({"type": "progress", "step": "正在分析问题并路由", "status": "running"})

    t0 = time.monotonic()
    try:
        response = await _router.route_and_answer(
            question,
            session_id=sid,
            user_id=user_id,
            persist_session=True,
        )
    except Exception as exc:
        logger.exception(
            "query_failed session_id=%s elapsed_ms=%d",
            sid,
            int((time.monotonic() - t0) * 1000),
        )
        yield _sse({"type": "progress", "step": "正在分析问题并路由", "status": "error"})
        yield _sse({"type": "error", "message": str(exc)})
        return

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    logger.info(
        "query_route_done session_id=%s target=%s unroutable=%s rerouted=%s degraded=%s "
        "answer_len=%d elapsed_ms=%d",
        sid,
        response.target.value,
        response.unroutable,
        response.rerouted,
        response.degraded,
        len(response.answer or ""),
        elapsed_ms,
    )

    yield _sse({"type": "progress", "step": "正在分析问题并路由", "status": "success"})

    if response.unroutable:
        yield _sse(
            {
                "type": "route",
                "target": response.target.value,
                "target_label": _target_label(response.target),
                "route_reason": response.route_reason,
                "unroutable": True,
                "degraded": False,
                "rerouted": False,
                "original_target": None,
                "original_target_label": None,
            }
        )
        yield _sse({"type": "result", "answer": response.answer, "unroutable": True})
        return

    dispatch_step = f"正在执行 {_target_label(response.target)} 问答"
    yield _sse({"type": "progress", "step": dispatch_step, "status": "running"})
    yield _sse({"type": "progress", "step": dispatch_step, "status": "success"})

    yield _sse(
        {
            "type": "route",
            "target": response.target.value,
            "target_label": _target_label(response.target),
            "route_reason": response.route_reason,
            "unroutable": False,
            "degraded": response.degraded,
            "rerouted": response.rerouted,
            "original_target": (
                response.original_target.value if response.original_target else None
            ),
            "original_target_label": (
                _target_label(response.original_target) if response.original_target else None
            ),
        }
    )

    metadata = response.metadata or {}
    data = metadata.get("data")
    payload: dict[str, Any] = {
        "type": "result",
        "answer": response.answer,
        "sql": metadata.get("sql", ""),
    }
    if isinstance(data, list) and data and isinstance(data[0], dict):
        payload["data"] = data
    yield _sse(payload)



class QuerySchema(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str | None = None
    user_id: str | None = None


class FeedbackSchema(BaseModel):
    question: str
    wrong_target: str
    correct_target: str | None = None
    reason: str = ""


class SessionResetSchema(BaseModel):
    session_id: str | None = None


class MemoryCreateSchema(BaseModel):
    user_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    namespace: str = "fact"


@app.get("/api/health")
async def health():
    return {"status": "ok", "name": "多源问答智能体"}


@app.post("/api/query")
async def query(body: QuerySchema):
    from starlette.responses import StreamingResponse

    return StreamingResponse(
        _query_events(body.query, body.session_id or "", body.user_id or ""),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/session/reset")
async def reset_session(body: SessionResetSchema):
    if _session_memory is None:
        return {"ok": False, "message": "服务未就绪"}
    if body.session_id:
        _session_memory.clear(body.session_id)
        return {"ok": True, "session_id": body.session_id, "message": "会话已清空"}
    new_id = _session_memory.new_session()
    return {"ok": True, "session_id": new_id, "message": "已创建新会话"}


@app.post("/api/feedback")
async def feedback(body: FeedbackSchema):
    if _router is None:
        return {"ok": False, "message": "服务未就绪"}

    try:
        wrong = RouteTarget(body.wrong_target)
    except ValueError:
        return {"ok": False, "message": f"无效的错误路由: {body.wrong_target}"}

    correct_target = None
    if body.correct_target:
        try:
            correct_target = RouteTarget(body.correct_target)
        except ValueError:
            return {"ok": False, "message": f"无效的正确路由: {body.correct_target}"}

    _router.record_route_error(
        body.question,
        wrong,
        correct_target=correct_target,
        reason=body.reason or "用户反馈路由错误",
    )
    return {"ok": True, "message": "已记录路由反馈"}


@app.get("/api/memory")
async def list_memory(user_id: str):
    if _router is None:
        return {"ok": False, "message": "服务未就绪"}
    records = _router.long_term_memory.list_memories(user_id)
    return {
        "ok": True,
        "items": [record.to_mongo() for record in records],
    }


@app.post("/api/memory")
async def create_memory(body: MemoryCreateSchema):
    if _router is None:
        return {"ok": False, "message": "服务未就绪"}
    record = _router.long_term_memory.create_memory(
        body.user_id,
        body.content,
        namespace=body.namespace,
    )
    return {"ok": True, "item": record.to_mongo()}


@app.delete("/api/memory/{memory_id}")
async def delete_memory(memory_id: str, user_id: str):
    if _router is None:
        return {"ok": False, "message": "服务未就绪"}
    deleted = _router.long_term_memory.delete_memory(user_id, memory_id)
    return {"ok": deleted}
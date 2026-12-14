from __future__ import annotations

from router.types import RouteTarget

_DOMAIN_TARGETS = {RouteTarget.WENSHU, RouteTarget.PAPER_RAG}


def is_domain_target(target: RouteTarget) -> bool:
    return target in _DOMAIN_TARGETS

def detect_route_mismatch(target: RouteTarget, metadata: dict | None) -> tuple[bool, str]:
    if not metadata or not is_domain_target(target):
        return False, ""

    if target == RouteTarget.WENSHU:
        return _detect_wenshu_mismatch(metadata)
    if target == RouteTarget.PAPER_RAG:
        return _detect_paper_rag_mismatch(metadata)
    return False, ""


def alternate_domain_target(target: RouteTarget) -> RouteTarget | None:
    """仅在 wenshu ↔ paper_rag 间切换。"""
    if target == RouteTarget.WENSHU:
        return RouteTarget.PAPER_RAG
    if target == RouteTarget.PAPER_RAG:
        return RouteTarget.WENSHU
    return None

def _detect_wenshu_mismatch(metadata: dict) -> tuple[bool, str]:
    if metadata.get("route_mismatch"):
        return True, str(metadata.get("route_mismatch_reason") or "业务库无法处理该问题")

    allowed_tables = metadata.get("allowed_tables") or []
    if not allowed_tables:
        linking = metadata.get("schema_linking") or {}
        confidence = linking.get("confidence_score")
        if confidence is not None and confidence < 0.3:
            return True, f"Schema Linking 置信度过低（{confidence:.2f}），可能不是业务数据问题"
        if not metadata.get("sql"):
            return True, "未能关联到任何业务表，可能不属于数据问答"

    return False, ""


def _detect_paper_rag_mismatch(metadata: dict) -> tuple[bool, str]:
    if metadata.get("route_mismatch"):
        return True, str(metadata.get("route_mismatch_reason") or "文章库无法回答该问题")

    reranked_count = metadata.get("reranked_count", 0)
    chunk_count = metadata.get("chunk_count", 0)
    if reranked_count == 0 and chunk_count == 0:
        return True, "未检索到相关文章片段，可能不是学术问题"

    return False, ""


# 兼容旧调用（如有其他地方 import alternate_target）
def alternate_target(target: RouteTarget) -> RouteTarget:
    alt = alternate_domain_target(target)
    if alt is None:
        return target
    return alt
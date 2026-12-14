
from __future__ import annotations

import re

from router.types import RouteDecision, RouteTarget


# ---------- 强 domain 信号：命中则不走闲聊快捷路由 ----------
_WENSHU_HINTS = re.compile(
    r"(销售|订单|营收|收入|利润|客单价|复购|报表|统计|同比|环比|/database|sql"
    r"|多少|几个|排名|top\d*|用户数|库存|金额|quantity|amount|gmv)",
    re.I,
)

_PAPER_HINTS = re.compile(
    r"(论文|文章|实验|算法|模型|方法|原理|结论|摘要|消融|数据集|baseline"
    r"|nerf|transformer|loss|gradient|训练|推理|论文里|这篇文章)",
    re.I,
)


# ---------- 闲聊 / 元对话：短句且无 domain 强信号时可规则直达 ----------
_CHAT_EXACT = {
    "你好", "您好", "hi", "hello", "hey",
    "谢谢", "多谢", "感谢", "辛苦了",
    "再见", "拜拜", "bye",
    "在吗", "你在吗",
}

_CHAT_PATTERNS = re.compile(
    r"^(你是谁|你是什么|你能做什么|你会什么|怎么用|如何使用|帮助|使用说明"
    r"|介绍一下你自己|你会干嘛).*$",
    re.I,
)


def _has_domain_signal(text: str) -> bool:
    return bool(
        _WENSHU_HINTS.search(text)
        or _PAPER_HINTS.search(text)
    )


def _looks_like_followup_domain(text: str) -> bool:
    """多轮跟进：上一轮若在查数/查文，当前短追问不判闲聊。"""
    # 指代/省略型追问，交给 LLM + session_history
    return bool(
        re.search(
            r"^(那|这|它|上面|刚才|继续|还有|多少|呢|吗)\??$",
            text,
        )
    )


def prescreen_route(question: str) -> RouteDecision | None:
    """
    规则预筛：高置信快捷路由。
    返回 None 表示交给 LLM 三分类。
    """
    q = (question or "").strip()

    if not q:
        return RouteDecision(
            target=RouteTarget.GENERAL_CHAT,
            confidence=0.0,
            reason="问题为空",
            source="rule",
        )

    lower = q.lower()
    compact = re.sub(r"\s+", "", lower)

    # 1) 强 wenshu 词 + 数值/统计意图（无学术强词）
    if _WENSHU_HINTS.search(q) and not _PAPER_HINTS.search(q):
        if len(q) <= 80:
            return RouteDecision(
                target=RouteTarget.WENSHU,
                confidence=0.92,
                reason="规则预筛：检测到业务统计/SQL 类关键词",
                source="rule",
            )

    # 2) 强 paper 词 + 无业务强词
    if _PAPER_HINTS.search(q) and not _WENSHU_HINTS.search(q):
        if len(q) <= 120:
            return RouteDecision(
                target=RouteTarget.PAPER_RAG,
                confidence=0.92,
                reason="规则预筛：检测到文章类关键词",
                source="rule",
            )

    # 3) 明显闲聊 / 系统元对话（必须无 domain 信号）
    if not _has_domain_signal(q):
        if compact in _CHAT_EXACT or _CHAT_PATTERNS.match(q):
            if len(q) <= 40 and not _looks_like_followup_domain(q):
                return RouteDecision(
                    target=RouteTarget.GENERAL_CHAT,
                    confidence=0.95,
                    reason="规则预筛：寒暄或系统能力问询",
                    source="rule",
                )

    return None

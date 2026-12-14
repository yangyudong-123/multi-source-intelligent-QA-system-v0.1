from __future__ import annotations

from LongTermMemory.types import MemoryRecord

NAMESPACE_LABELS = {
    "preference": "偏好",
    "fact": "事实",
    "instruction": "指令",
    "episodic": "经历",
}

LONG_TERM_MEMORY_HEADER = (
    "【用户长期记忆】\n"
    "说明：下列条目按更新时间从新到旧排列；若内容冲突，以时间上最近的一条为准。"
)


def format_memories_for_prompt(
    records: list[MemoryRecord],
    *,
    max_chars: int = 3000,
) -> str:
    if not records:
        return ""

    lines: list[str] = []
    total = 0
    for rec in records:
        label = NAMESPACE_LABELS.get(rec.namespace, rec.namespace)
        line = f"- [{label}] {rec.content.strip()}"
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1

    return "\n".join(lines)


def format_memories_for_extract(
    records: list[MemoryRecord],
    *,
    max_chars: int = 3000,
) -> str:
    """供抽取 prompt 使用：带 memory_id 与 updated_at，便于 update/delete。"""
    if not records:
        return "（无）"

    lines: list[str] = []
    total = 0
    for rec in records:
        label = NAMESPACE_LABELS.get(rec.namespace, rec.namespace)
        line = (
            f"- memory_id={rec.memory_id} | [{label}] {rec.content.strip()} "
            f"| updated_at={rec.updated_at}"
        )
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1

    return "\n".join(lines)









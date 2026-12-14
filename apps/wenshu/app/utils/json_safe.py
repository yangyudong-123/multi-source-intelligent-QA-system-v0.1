from __future__ import annotations

from datetime import date, datetime, time
from decimal import Decimal
from typing import Any


def to_json_safe(value: Any) -> Any:
    """将 MySQL 查询结果中的 Decimal / 日期等转为 JSON 可序列化类型。"""
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    return value
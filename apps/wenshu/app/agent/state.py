from typing import TypedDict

from app.entities.column_info import ColumnInfo
from app.entities.metric_info import MetricInfo
from app.entities.value_info import ValueInfo


class ColumnInfoState(TypedDict):
    name: str
    type: str
    role: str
    examples: list
    description: str
    alias: list[str]


class TableInfoState(TypedDict):
    name: str
    role: str
    description: str
    columns: list[ColumnInfoState]


class MetricInfoState(TypedDict):
    name: str
    description: str
    relevant_columns: list[str]
    alias: list[str]


class DateInfoState(TypedDict):
    date: str
    weekday: str
    quarter: str


class DBInfoState(TypedDict):
    dialect: str
    version: str


class SchemaLinkingResult(TypedDict, total=False):
    user_intent: str
    business_domain: str
    metrics: list[str]
    dimensions: list[str]
    candidate_tables: list[str]
    selected_tables: list[str]
    excluded_tables: list[dict]
    required_columns: list[str]
    join_relationships: list[str]
    selection_reason: str
    confidence_score: float
    need_clarification: bool
    clarification_question: str


class DataAgentState(TypedDict, total=False):
    query: str
    keywords: list[str]

    retrieved_columns: list[ColumnInfo]
    retrieved_values: list[ValueInfo]
    retrieved_metrics: list[MetricInfo]

    table_infos: list[TableInfoState]
    metric_infos: list[MetricInfoState]

    schema_linking: SchemaLinkingResult
    allowed_tables: list[str]

    date_info: DateInfoState
    db_info: DBInfoState

    sql: str
    sql_result: list[dict] | None
    error: str

    sql_retry_count: int
    linking_retry_count: int

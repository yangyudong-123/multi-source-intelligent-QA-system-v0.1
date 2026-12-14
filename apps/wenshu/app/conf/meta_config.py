from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ColumnConfig:
    name: str
    role: str
    description: str
    alias: list[str]
    sync: bool


@dataclass
class TableConfig:
    name: str
    role: str
    description: str
    columns: list[ColumnConfig]
    business_name: str = ""
    business_domain: str = ""
    data_granularity: str = ""
    is_authoritative: bool = True
    is_deprecated: bool = False
    synonyms: list[str] = field(default_factory=list)
    related_tables: list[str] = field(default_factory=list)
    applicable_scenarios: list[str] = field(default_factory=list)
    not_applicable_scenarios: list[str] = field(default_factory=list)


@dataclass
class MetricConfig:
    name: str
    description: str
    relevant_columns: list[str]
    alias: list[str]
    authoritative_table: str = ""


@dataclass
class MetaConfig:
    tables: Optional[list[TableConfig]] = None
    metrics: Optional[list[MetricConfig]] = None
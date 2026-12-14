from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf


@dataclass
class SchemaLinkingOptions:
    min_confidence: float
    max_retry_linking: int
    max_retry_sql: int


@dataclass
class SqlValidationOptions:
    dialect: str
    block_write_operations: bool
    require_fact_for_measures: bool


@dataclass
class SchemaLinkingConfig:
    schema_linking: SchemaLinkingOptions
    sql_validation: SqlValidationOptions


_config_path = Path(__file__).parent / "schema_linking_config.yaml"
_schema = OmegaConf.structured(SchemaLinkingConfig)
_raw = OmegaConf.load(_config_path)
schema_linking_config: SchemaLinkingConfig = OmegaConf.to_object(OmegaConf.merge(_schema, _raw))
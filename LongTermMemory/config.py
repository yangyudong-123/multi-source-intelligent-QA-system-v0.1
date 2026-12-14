from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class LongTermMemoryConfig:
    enabled: bool = True
    mongo_url: str = "mongodb://127.0.0.1:27017"
    mongo_db_name: str = "Multi-source_system_memory"
    collection_name: str = "user_memories"

  # 召回注入
    recall_limit: int = 10
    max_prompt_chars: int = 3000

  # 写入
    keyword_enabled: bool = True
    llm_enabled: bool = True
    llm_model: str = ""
    min_confidence: float = 0.7
    # True：提取 LLM 在后台线程执行，不阻塞主问答；False：与改前一样同步抽取
    async_extract: bool = True

    @classmethod
    def from_env(cls) -> LongTermMemoryConfig:
        return cls(
            enabled=os.getenv("LONG_TERM_MEMORY_ENABLED", "true").lower()
            in ("1", "true", "yes", "on"),
            mongo_url=os.getenv("MONGO_URL", "mongodb://127.0.0.1:27017"),
            mongo_db_name=os.getenv("MONGO_DB_NAME", "Multi-source_system_memory"),
            collection_name=os.getenv("LONG_TERM_MEMORY_COLLECTION", "user_memories"),
            recall_limit=int(os.getenv("LONG_TERM_MEMORY_RECALL_LIMIT", "10")),
            max_prompt_chars=int(os.getenv("LONG_TERM_MEMORY_MAX_PROMPT_CHARS", "1500")),
            keyword_enabled=os.getenv("LONG_TERM_MEMORY_KEYWORD_ENABLED", "true").lower()
            in ("1", "true", "yes", "on"),
            llm_enabled=os.getenv("LONG_TERM_MEMORY_LLM_ENABLED", "true").lower()
            in ("1", "true", "yes", "on"),
            llm_model=os.getenv("LONG_TERM_MEMORY_LLM_MODEL", "").strip()
            or os.getenv("SESSION_SUMMARY_MODEL", "").strip()
            or os.getenv("LLM_DEFAULT_MODEL", "qwen-turbo"),
            min_confidence=float(os.getenv("LONG_TERM_MEMORY_MIN_CONFIDENCE", "0.7")),
            async_extract=os.getenv("LONG_TERM_MEMORY_ASYNC_EXTRACT", "true").lower()
            in ("1", "true", "yes", "on"),
        )
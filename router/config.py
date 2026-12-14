from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class RouterConfig:
    api_key: str
    base_url: str
    model_name: str
    temperature: float = 0.0

    # domain（wenshu / paper_rag）最低置信度，低于则 clarify
    min_confidence_domain: float = 0.6
    # general_chat 最低置信度（一般可略低；规则命中会直接给高分）
    min_confidence_chat: float = 0.5

    # 规则预筛开关
    rule_prescreen_enabled: bool = True

    # 通用对话模型
    chat_model_name: str = ""
    chat_temperature: float = 0.3
    chat_max_tokens: int = 1024

    # 映射到 domain 阈值
    @property
    def min_confidence(self) -> float:
        return self.min_confidence_domain

    @classmethod
    def from_env(cls) -> "RouterConfig":
        domain = float(os.getenv("ROUTER_MIN_CONFIDENCE_DOMAIN", os.getenv("ROUTER_MIN_CONFIDENCE", "0.6")))
        default_model = os.getenv("ROUTER_LLM_MODEL", os.getenv("LLM_DEFAULT_MODEL", "qwen3-max"))
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", os.getenv("DASHSCOPE_API_KEY", "")),
            base_url=os.getenv(
                "OPENAI_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
            model_name=default_model,
            temperature=float(os.getenv("ROUTER_LLM_TEMPERATURE", "0")),
            min_confidence_domain=domain,
            min_confidence_chat=float(os.getenv("ROUTER_MIN_CONFIDENCE_CHAT", "0.5")),
            rule_prescreen_enabled=os.getenv("ROUTER_RULE_PRESCREEN", "true").lower()
            in ("1", "true", "yes", "on"),
            chat_model_name=os.getenv("CHAT_LLM_MODEL", default_model).strip(),
            chat_temperature=float(os.getenv("CHAT_LLM_TEMPERATURE", "0.7")),
            chat_max_tokens=int(os.getenv("CHAT_LLM_MAX_TOKENS", "1024")),
        )
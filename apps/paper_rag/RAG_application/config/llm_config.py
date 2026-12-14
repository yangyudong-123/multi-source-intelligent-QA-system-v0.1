from dataclasses import dataclass
import os

from RAG_application.project_env import load_project_env

load_project_env()


@dataclass
class LLMConfig:
    api_key: str
    base_url: str
    llm_model: str
    llm_temperature: float


llm_config = LLMConfig(
    api_key=os.getenv("OPENAI_API_KEY", ""),
    base_url=os.getenv("OPENAI_BASE_URL", ""),
    llm_model=os.getenv("LLM_DEFAULT_MODEL", "qwen3-max"),
    llm_temperature=float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1")),
)
from typing import Optional

from langchain_core.exceptions import LangChainException
from langchain_openai import ChatOpenAI

from RAG_application.config.llm_config import llm_config
from RAG_application.logger.logger import logger

_llm_client_cache = {}


def get_llm_client(model: Optional[str] = None, json_mode: bool = False) -> ChatOpenAI:
    """
    获取 LangChain ChatOpenAI 客户端（单例缓存）。
    json_mode=True 时强制返回 JSON，供问题重写节点解析。
    """
    target_model = model or llm_config.llm_model or "qwen3-max"
    cache_key = (target_model, json_mode)

    if cache_key in _llm_client_cache:
        return _llm_client_cache[cache_key]

    if not llm_config.api_key:
        raise ValueError("缺少 OPENAI_API_KEY")
    if not llm_config.base_url:
        raise ValueError("缺少 OPENAI_BASE_URL")

    model_kwargs = {}
    if json_mode:
        model_kwargs["response_format"] = {"type": "json_object"}

    try:
        llm_client = ChatOpenAI(
            model=target_model,
            temperature=llm_config.llm_temperature,
            api_key=llm_config.api_key,
            base_url=llm_config.base_url,
            extra_body={"enable_thinking": False},  # 千问：关闭思考链
            model_kwargs=model_kwargs,
        )
    except LangChainException as e:
        raise RuntimeError(f"LLM 初始化失败: {target_model} | {e}") from e

    _llm_client_cache[cache_key] = llm_client
    logger.info(f"LLM 客户端初始化成功 | model={target_model} | json_mode={json_mode}")
    return llm_client
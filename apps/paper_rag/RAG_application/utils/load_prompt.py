from pathlib import Path

from RAG_application.logger.logger import logger

# paper_RAG 项目根目录（RAG_application/utils -> 上两级）
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_prompt(name: str, **kwargs) -> str:
    """
    从 prompts/{name}.prompt 加载提示词，并用 kwargs {占位符}。
    """
    prompt_path = PROJECT_ROOT / "RAG_application" /"prompts" / f"{name}.prompt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"提示词不存在: {prompt_path}")

    raw_prompt = prompt_path.read_text(encoding="utf-8")
    if kwargs:
        rendered = raw_prompt.format(**kwargs)
        logger.debug(f"提示词渲染成功: {name} | vars={list(kwargs.keys())}")
        return rendered
    return raw_prompt
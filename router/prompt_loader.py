from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str, **kwargs) -> str:
    """从 router/prompts/{name}.prompt 加载提示词，支持 {占位符} 渲染。"""
    prompt_path = PROMPTS_DIR / f"{name}.prompt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"提示词不存在: {prompt_path}")

    raw_prompt = prompt_path.read_text(encoding="utf-8")
    if not kwargs:
        return raw_prompt
    return raw_prompt.format(**kwargs)
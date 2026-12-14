"""将两个子应用的根目录加入 sys.path，并加载环境变量。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_RAG_ROOT = PROJECT_ROOT / "apps" / "paper_rag"
WENSHU_ROOT = PROJECT_ROOT / "apps" / "wenshu"


def setup_paths() -> None:
    for root in (PAPER_RAG_ROOT, WENSHU_ROOT, PROJECT_ROOT):
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)


def load_env() -> None:
    from env_loader import load_dotenv_file

    load_dotenv_file()

    if not os.getenv("DASHSCOPE_API_KEY") and os.getenv("OPENAI_API_KEY"):
        os.environ["DASHSCOPE_API_KEY"] = os.environ["OPENAI_API_KEY"]
"""从项目根目录加载 .env（供 paper_rag 子模块 import 时调用）。"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_project_env(*, override: bool = False) -> None:
    root_str = str(_PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from env_loader import load_dotenv_file

    load_dotenv_file(override=override)
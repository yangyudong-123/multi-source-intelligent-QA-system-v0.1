"""全项目唯一 .env 入口：E:\\...\\Multi-source_Intelligent_Question-Answering_System\\.env"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"
_loaded = False


def load_dotenv_file(*, override: bool = False) -> None:
    global _loaded
    from dotenv import load_dotenv

    if ENV_FILE.is_file():
        load_dotenv(ENV_FILE, override=override)
    _loaded = True
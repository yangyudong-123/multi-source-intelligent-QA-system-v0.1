"""集中配置标准库 logging，由 api_server 启动时调用一次。"""
from __future__ import annotations

import logging
import os
import sys
from logging.config import dictConfig

_CONFIGURED = False

# ANSI（Windows 10+ 终端、现代 Conda/PowerShell 一般均支持）
_RESET = "\033[0m"
_GRAY = "\033[90m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_BOLD_RED = "\033[1;31m"
_BLUE = "\033[34m"

_LEVEL_STYLES: dict[int, str] = {
    logging.DEBUG: _CYAN,
    logging.INFO: _GREEN,
    logging.WARNING: _YELLOW,
    logging.ERROR: _RED,
    logging.CRITICAL: _BOLD_RED,
}


class ColoredFormatter(logging.Formatter):
    """为时间、级别、模块名等着色，消息正文保持默认色便于阅读。"""

    def __init__(self, *args, use_color: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        if not self.use_color:
            return super().format(record)

        saved_asctime = record.asctime if hasattr(record, "asctime") else None
        saved_levelname = record.levelname
        saved_name = record.name
        saved_func = record.funcName
        saved_lineno = record.lineno

        level_style = _LEVEL_STYLES.get(record.levelno, _GREEN)
        record.asctime = f"{_GRAY}{self.formatTime(record, self.datefmt)}{_RESET}"
        record.levelname = f"{level_style}{saved_levelname:<8}{_RESET}"
        record.name = f"{_CYAN}{saved_name}{_RESET}"
        record.funcName = f"{_BLUE}{saved_func}{_RESET}"
        record.lineno = saved_lineno  # type: ignore[assignment]

        text = super().format(record)

        record.levelname = saved_levelname
        record.name = saved_name
        record.funcName = saved_func
        record.lineno = saved_lineno
        if saved_asctime is not None:
            record.asctime = saved_asctime

        return text


def _parse_level(name: str, default: str = "INFO") -> str:
    raw = (os.getenv(name) or default).upper()
    if not hasattr(logging, raw):
        return default.upper()
    return raw


def _color_enabled() -> bool:
    env = (os.getenv("MQ_LOG_COLOR") or "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    return sys.stderr.isatty() or sys.stdout.isatty()


def _enable_windows_ansi() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def preview(text: str, max_len: int | None = None) -> str:
    """日志用问题预览，避免刷屏与过长原文。"""
    if max_len is None:
        max_len = int(os.getenv("MQ_LOG_QUERY_PREVIEW", "80"))
    t = (text or "").replace("\n", " ").strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 3] + "..."


def configure_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    use_color = _color_enabled()
    if use_color:
        _enable_windows_ansi()

    root_level = _parse_level("MQ_LOG_LEVEL", "INFO")
    router_level = _parse_level("MQ_LOG_ROUTER_LEVEL", "INFO")
    api_level = _parse_level("MQ_LOG_API_LEVEL", "INFO")
    noisy_level = _parse_level("MQ_LOG_NOISY_LEVEL", "WARNING")

    log_format = (
        "%(asctime)s | %(levelname)s | %(name)s:%(funcName)s:%(lineno)d - %(message)s"
    )

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "()": ColoredFormatter,
                    "fmt": log_format,
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                    "use_color": use_color,
                },
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                },
            },
            "root": {
                "level": root_level,
                "handlers": ["console"],
            },
            "loggers": {
                "api_server": {"level": api_level, "propagate": True},
                "router": {"level": router_level, "propagate": True},
                "LongTermMemory": {"level": router_level, "propagate": True},
                "uvicorn": {"level": noisy_level, "propagate": True},
                "uvicorn.access": {"level": "INFO", "propagate": True},
                "httpx": {"level": noisy_level, "propagate": True},
                "httpcore": {"level": noisy_level, "propagate": True},
                "openai": {"level": noisy_level, "propagate": True},
            },
        }
    )
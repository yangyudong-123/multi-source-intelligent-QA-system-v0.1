from router.path_setup import load_env, setup_paths

setup_paths()
load_env()

from router.dispatcher import QuestionRouter
from router.route_memory import RouteErrorMemory
from router.types import QueryResponse, RouteErrorRecord, RouteTarget

__all__ = [
    "QuestionRouter",
    "QueryResponse",
    "RouteErrorMemory",
    "RouteErrorRecord",
    "RouteTarget",
]


def __getattr__(name: str):
    if name == "QuestionRouter":
        from router.dispatcher import QuestionRouter

        return QuestionRouter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
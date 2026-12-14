"""
多源智能问答系统 — 统一入口

根据问题内容，自动路由到：
  - paper_rag：文章 RAG 问答
  - wenshu：业务数据 Text-to-SQL 问答
  - general_chat：通用对话
"""
from __future__ import annotations

import asyncio
import sys

from router.path_setup import load_env, setup_paths

setup_paths()
load_env()

from router import QuestionRouter, RouteTarget  # noqa: E402


def _should_exit(user_input: str) -> bool:
    return not user_input or user_input.lower() in ("quit", "exit", "q")


def _print_response(response) -> None:
    print("\n" + "=" * 60)
    if response.unroutable:
        print("路由状态: 需要澄清（领域歧义，置信度过低）")
        print(f"倾向目标: {response.target.value}（未执行）")
    elif response.degraded:
        print("路由状态: 领域问答失败，已降级为通用对话")
        if response.original_target is not None:
            print(f"初始路由: {response.original_target.value}")
        print(f"最终路由: {response.target.value}")
    elif response.rerouted and response.original_target is not None:
        print(f"初始路由: {response.original_target.value}（已自动纠正）")
        print(f"最终路由: {response.target.value}")
    else:
        print(f"路由目标: {response.target.value}")
    print(f"路由原因: {response.route_reason}")
    print("-" * 60)
    print(response.answer)
    if response.unroutable:
        print("（已自动记录路由歧义，供下次分类参考）")
    print("=" * 60)


def _prompt_user_route_feedback(router: QuestionRouter,
                                response) -> None:
    """用户确认路由错误时写入记忆，供下次分类使用。"""
    hint = input("路由是否正确？[回车=是 / n=否并记录]: ").strip().lower()
    if hint not in ("n", "no", "否"):
        return

    print("  1. paper_rag（文章问答）")
    print("  2. wenshu（数据问答）")
    print("  3. general_chat（通用对话）")
    choice = input("正确路由应为（1/2/3，回车跳过）: ").strip()
    correct_target = None
    if choice == "1":
        correct_target = RouteTarget.PAPER_RAG
    elif choice == "2":
        correct_target = RouteTarget.WENSHU
    elif choice == "3":
        correct_target = RouteTarget.GENERAL_CHAT

    reason = input("错误原因（可选）: ").strip()
    wrong_target = response.original_target or response.target
    router.record_route_error(
        response.question,
        wrong_target,
        correct_target=correct_target,
        reason=reason or "用户反馈路由错误",
    )
    print("已记录路由错误，下次提问时会作为提示送给分类模型。")


async def interactive() -> None:
    router = QuestionRouter()
    session_id = router.session_memory.new_session()
    user_id = "test_user_yyd"
    print("多源智能问答系统已就绪")
    print("  - 直接输入问题，由模型自动路由（支持同会话多轮）")
    print("  - 输入 /new 开启新会话")
    print("  - 退出：quit / exit / 空行")
    print(f"  - 当前 session_id: {session_id}")
    print(f"  - 当前 user_id: {user_id}（长期记忆挂载点）")
    print()

    try:
        while True:
            question = input("\n请输入问题: ").strip()
            if _should_exit(question):
                break
            if question.lower() in ("/new", "new", "新会话"):
                session_id = router.session_memory.new_session()
                print(f"已开启新会话: {session_id}")
                continue

            try:
                print("正在路由并处理问题，请稍候...")
                response = await router.route_and_answer(
                    question,
                    session_id=session_id,
                    user_id=user_id,
                    persist_session=True,
                )
                _print_response(response)
                if not response.unroutable:
                    _prompt_user_route_feedback(router, response)
            except Exception as exc:
                print(f"执行失败: {exc}", file=sys.stderr)
    finally:
        await router.close()


if __name__ == "__main__":
    asyncio.run(interactive())
"""``runtime.run_real._build_node_chats`` ——三个 LLM 子智能体 per-node 装配的回归守卫。

验证装配点的两条分支：注入 ``chat_model`` 则三子智能体共用（override 整链路，测试 / CLI
``--model``）；否则按节点规则各建 ``build_node_chat_model(<NODE>)``，节点名映射必须正确
（PARSE / HYPOTHESIS / REWRITE；Evidence Judge 已归 SearchAgent）。
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from domain import SessionContext
from runtime.run_real import _build_node_chats, run_resume_loop


def test_build_node_chats_per_node_when_not_injected(monkeypatch) -> None:
    """``chat_model=None`` → 三子智能体各按节点名调 ``build_node_chat_model``。"""

    import runtime.run_real as rr

    calls: list[str] = []

    def fake_build(node: str, **_: object) -> str:
        calls.append(node)
        return f"chat-{node}"

    monkeypatch.setattr(rr, "build_node_chat_model", fake_build)

    parse_c, hypo_c, rewrite_c = _build_node_chats(None)

    assert calls == ["PARSE", "HYPOTHESIS", "REWRITE"]
    assert (parse_c, hypo_c, rewrite_c) == (
        "chat-PARSE",
        "chat-HYPOTHESIS",
        "chat-REWRITE",
    )


def test_build_node_chats_shares_injected_model(monkeypatch) -> None:
    """注入 ``chat_model`` → 三子智能体共用同一实例。"""

    import runtime.run_real as rr

    sentinel = object()
    # 即便 build_node_chat_model 存在，注入分支也不应调用它
    def fail_build(*_: object, **__: object) -> None:  # noqa: ANN401
        raise AssertionError("注入 chat_model 时不应调用 build_node_chat_model")

    monkeypatch.setattr(rr, "build_node_chat_model", fail_build)

    parse_c, hypo_c, rewrite_c = _build_node_chats(sentinel)

    assert parse_c is hypo_c is rewrite_c is sentinel


@pytest.mark.asyncio
async def test_resume_loop_exposes_thread_id_to_langfuse_metadata() -> None:
    seen_configs: list[dict] = []

    class Graph:
        async def aget_state(self, config):
            seen_configs.append(config)
            return SimpleNamespace(
                values={"final_document": b"done", "errors": []},
                next=(),
            )

    orch = SimpleNamespace(graph=Graph(), _recursion_limit=20)
    result = await run_resume_loop(
        orch,
        b"input",
        session_id="session-1",
        session_context=SessionContext(
            session_id="session-1",
            current_time=datetime(2026, 7, 25),
        ),
        interactive=False,
        session_config={
            "metadata": {
                "langfuse_session_id": "session-1",
                "langfuse_tags": ["real-run"],
            }
        },
    )

    assert result.final_document == b"done"
    assert seen_configs[0]["configurable"]["thread_id"] == "session-1"
    assert seen_configs[0]["metadata"]["thread_id"] == "session-1"
    assert seen_configs[0]["metadata"]["langfuse_session_id"] == "session-1"

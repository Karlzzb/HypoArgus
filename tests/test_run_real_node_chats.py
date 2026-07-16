"""``runtime.run_real._build_node_chats`` ——四 LLM 子智能体 per-node 装配的回归守卫。

验证装配点的两条分支：注入 ``chat_model`` 则四子智能体共用（override 整链路，测试 / CLI
``--model``）；否则按节点规则各建 ``build_node_chat_model(<NODE>)``，节点名映射必须正确
（PARSE / HYPOTHESIS / JUDGMENT / REWRITE，与 .env.example 节对齐）。
"""
from __future__ import annotations

from runtime.run_real import _build_node_chats


def test_build_node_chats_per_node_when_not_injected(monkeypatch) -> None:
    """``chat_model=None`` → 四子智能体各按节点名调 ``build_node_chat_model``，顺序/名称正确。"""

    import runtime.run_real as rr

    calls: list[str] = []

    def fake_build(node: str, **_: object) -> str:
        calls.append(node)
        return f"chat-{node}"

    monkeypatch.setattr(rr, "build_node_chat_model", fake_build)

    parse_c, hypo_c, judge_c, rewrite_c = _build_node_chats(None)

    assert calls == ["PARSE", "HYPOTHESIS", "JUDGMENT", "REWRITE"]
    assert (parse_c, hypo_c, judge_c, rewrite_c) == (
        "chat-PARSE",
        "chat-HYPOTHESIS",
        "chat-JUDGMENT",
        "chat-REWRITE",
    )


def test_build_node_chats_shares_injected_model(monkeypatch) -> None:
    """注入 ``chat_model`` → 四子智能体共用同一实例（不触达节点规则，override 整链路）。"""

    import runtime.run_real as rr

    sentinel = object()
    # 即便 build_node_chat_model 存在，注入分支也不应调用它
    def fail_build(*_: object, **__: object) -> None:  # noqa: ANN401
        raise AssertionError("注入 chat_model 时不应调用 build_node_chat_model")

    monkeypatch.setattr(rr, "build_node_chat_model", fail_build)

    parse_c, hypo_c, judge_c, rewrite_c = _build_node_chats(sentinel)

    assert parse_c is hypo_c is judge_c is rewrite_c is sentinel

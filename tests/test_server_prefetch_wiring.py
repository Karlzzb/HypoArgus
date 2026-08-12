"""回归测试：API spine 必须注入真实 structured_prefetch client。

背景（talent-program trace d71a60c1）：``api_layer.server._real_agents`` 调
``create_real_agents`` 时漏传 ``structured_prefetch_client``，manifest 回退桩，
生产 trace 中 ``prefetch_diagnostics = {"stub": true, "reason": "STUB"}``，
paragraph_planner 拿不到任何预取锚点。``runtime.run_real`` 早已注入，
spine 与 CLI 必须同源。
"""

from __future__ import annotations

import functools

import agents.assembly as assembly
from agents.retrieval.structured_prefetch import DorisStructuredPrefetchClient


def test_spine_real_agents_wires_real_structured_prefetch(monkeypatch):
    """_real_agents() 的 structured_prefetch 必须是 Doris client 驱动的真实实现。"""
    from api_layer import server

    # 离线构造：chat model 只被适配器持有、本测试不触发任何 LLM 调用。
    monkeypatch.setattr(
        server, "build_node_chat_model", lambda node: object()
    )

    agents = server._real_agents()

    prefetch = agents.structured_prefetch
    assert prefetch is not assembly._stub_structured_prefetch, (
        "spine 不得回退到 structured_prefetch 桩（planner 会拿不到预取锚点）"
    )
    assert isinstance(prefetch, functools.partial), (
        f"真实实现应为 partial(_structured_prefetch_fn, client=...)，实为 {type(prefetch)}"
    )
    assert prefetch.func is assembly._structured_prefetch_fn
    assert isinstance(
        prefetch.keywords.get("client"), DorisStructuredPrefetchClient
    ), "structured_prefetch client 必须是 Doris 实现（与 runtime.run_real 同源）"

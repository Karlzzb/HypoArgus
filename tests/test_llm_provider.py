"""``infra.llm_provider`` 节点规则 ——「子智能体 LLM」的回归守卫。

五个带 LLM 的子智能体（parse / hypothesis / judgment / rewrite / search_agent）各用
``<NODE>_LLM_KEY/_LLM_BASE_URL/_LLM_MODEL`` 命名空间覆盖；任一项未配置则该项回退到主智能体
DashScope 配置（``DASHSCOPE_API_KEY`` / DashScope 端点 / ``DASHSCOPE_MODEL``）。统一解析口
:func:`resolve_node_llm`；构造口 :func:`build_node_chat_model`（检索子智能体经
``_ensure_search_agent_llm_env`` populate bare ``LLM_*`` 供 V12 读，不经构造口）。
"""
from __future__ import annotations

import pytest
from langchain_core.language_models import BaseChatModel

from infra.llm_provider import (
    DASHSCOPE_BASE_URL,
    DEFAULT_MODEL,
    build_node_chat_model,
    resolve_node_llm,
)

# 五个 LLM 子智能体节点（与 .env.example 子智能体 LLM 节对齐）。
_NODES = ("PARSE", "HYPOTHESIS", "JUDGMENT", "REWRITE", "SEARCH_AGENT")


def _node_env_keys() -> tuple[str, ...]:
    """所有节点的 <NODE>_LLM_KEY/_BASE_URL/_MODEL + bare LLM_* + 主智能体 DASHSCOPE_*。"""
    keys: list[str] = []
    for node in _NODES:
        keys += [f"{node}_LLM_KEY", f"{node}_LLM_BASE_URL", f"{node}_LLM_MODEL"]
    keys += ["LLM_KEY", "LLM_BASE_URL", "LLM_MODEL", "DASHSCOPE_API_KEY", "DASHSCOPE_MODEL"]
    return tuple(keys)


_NODE_ENV_KEYS = _node_env_keys()


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    """切到空 cwd（无根 .env）并清空所有相关 env 键，确保解析仅受测试 setenv 影响。"""
    monkeypatch.chdir(tmp_path)
    for key in _NODE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_resolve_node_llm_falls_back_to_dashscope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """节点 LLM 未配置（``<NODE>_LLM_*`` 缺）→ 回退主智能体 DashScope 配置。

    五个节点均如此（同一规则、同一解析口）。
    """

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
    monkeypatch.setenv("DASHSCOPE_MODEL", "qwen-max")

    for node in _NODES:
        cfg = resolve_node_llm(node)
        assert cfg.api_key == "sk-dashscope"
        assert cfg.base_url == DASHSCOPE_BASE_URL
        assert cfg.model == "qwen-max"


def test_resolve_node_llm_node_override_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """节点显式 ``<NODE>_LLM_*`` → 覆盖主智能体 DashScope 回退；五节点各自独立取值。"""

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
    monkeypatch.setenv("DASHSCOPE_MODEL", "qwen-max")
    for i, node in enumerate(_NODES):
        monkeypatch.setenv(f"{node}_LLM_KEY", f"sk-{node.lower()}")
        monkeypatch.setenv(f"{node}_LLM_BASE_URL", f"https://{node.lower()}.example/v1")
        monkeypatch.setenv(f"{node}_LLM_MODEL", f"{node.lower()}-model-{i}")

    for i, node in enumerate(_NODES):
        cfg = resolve_node_llm(node)
        assert (cfg.api_key, cfg.base_url, cfg.model) == (
            f"sk-{node.lower()}",
            f"https://{node.lower()}.example/v1",
            f"{node.lower()}-model-{i}",
        )


def test_resolve_node_llm_nodes_are_decoupled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """一节点 override 不影响另一节点——per-node 命名空间解耦（用户要求：节点规则）。"""

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
    monkeypatch.setenv("DASHSCOPE_MODEL", "qwen-max")
    monkeypatch.setenv("HYPOTHESIS_LLM_MODEL", "hypo-only-model")
    monkeypatch.setenv("JUDGMENT_LLM_MODEL", "judge-only-model")

    # 其余三节点无 override → 回退主智能体 model；这两节点走各自 override
    assert resolve_node_llm("HYPOTHESIS").model == "hypo-only-model"
    assert resolve_node_llm("JUDGMENT").model == "judge-only-model"
    for node in ("PARSE", "REWRITE", "SEARCH_AGENT"):
        assert resolve_node_llm(node).model == "qwen-max"


def test_resolve_node_llm_empty_when_nothing_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """无节点 override、无 ``DASHSCOPE_API_KEY`` → ``api_key=""``。

    V12 ``from_env`` 据此返 None → 抛 ``SearchAgentConfigurationError``（Structured Intent 既启用、
    无任何 LLM 可用即应硬失败、非掩盖）；base_url/model 仍有兜底常量，不致 KeyError。
    """

    _isolate(monkeypatch, tmp_path)
    cfg = resolve_node_llm("SEARCH_AGENT")
    assert cfg.api_key == ""
    assert cfg.base_url == DASHSCOPE_BASE_URL
    assert cfg.model == DEFAULT_MODEL
    for node in _NODES:
        assert resolve_node_llm(node).api_key == ""


def test_resolve_node_llm_node_argument_is_case_insensitive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """``node`` 参数大小写不敏感（内部 upper）——防御性。"""

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
    monkeypatch.setenv("HYPOTHESIS_LLM_MODEL", "hypo-model")
    assert resolve_node_llm("hypothesis").model == "hypo-model"
    assert resolve_node_llm("Hypothesis").model == "hypo-model"


# --------------------------------------------------------------------------- #
# build_node_chat_model（四个 langchain 子智能体的构造口；检索不经此）
# --------------------------------------------------------------------------- #


def test_build_node_chat_model_falls_back_to_dashscope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """``<NODE>_LLM_*`` 未配置 → 建出回退 DashScope 的 ChatOpenAI（model=qwen-max）。"""

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
    monkeypatch.setenv("DASHSCOPE_MODEL", "qwen-max")

    chat = build_node_chat_model("HYPOTHESIS")
    assert isinstance(chat, BaseChatModel)
    assert chat.model_name == "qwen-max"
    assert chat.request_timeout == 300.0


def test_build_node_chat_model_node_override_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """节点 ``<NODE>_LLM_MODEL`` → ChatOpenAI 用该模型；其余节点不受影响。"""

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
    monkeypatch.setenv("DASHSCOPE_MODEL", "qwen-max")
    monkeypatch.setenv("JUDGMENT_LLM_MODEL", "judge-qwen")

    assert build_node_chat_model("JUDGMENT").model_name == "judge-qwen"
    # 未 override 的节点仍回退主智能体 model
    assert build_node_chat_model("REWRITE").model_name == "qwen-max"


def test_build_node_chat_model_raises_without_any_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """无 ``<NODE>_LLM_KEY``、无 ``DASHSCOPE_API_KEY`` → 抛 RuntimeError（硬失败、非掩盖）。"""

    _isolate(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
        build_node_chat_model("REWRITE")

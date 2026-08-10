"""DashScope（阿里通义千问）OpenAI-compatible LLM provider 工厂——LLM seam 的第二 adapter。

contract 层（parser / verification / hypothesis 的 ``*LlmClient`` Protocol）provider-free、
不绑任何 provider；本模块是「第二个 adapter」（deep-module 两-adapter 原则）：把
``langchain_openai.ChatOpenAI`` 指向 DashScope 的 OpenAI-compatible 端点，复用其
``with_structured_output`` 满足结构化输出契约（DEVELOPMENT.md §11）。provider 无关——
注入其它 ``BaseChatModel`` 即指向别的网关。

安全红线（见 CLAUDE.md）：API key **只**读环境变量 ``DASHSCOPE_API_KEY``——
绝不硬编码、不进配置、不进日志、不进 commit。

节点规则（子智能体 LLM）：每个带 LLM 的子智能体（parse / hypothesis / judgment /
rewrite / search_agent）用 ``<NODE>_LLM_KEY/_LLM_BASE_URL/_LLM_MODEL`` 命名空间覆盖，
任一项未配置则该项回退到主智能体 DashScope 配置——「子智能体未配置则用主智能体 LLM」。
统一解析口 :func:`resolve_node_llm`；构造口 :func:`build_node_chat_model`（检索子智能体
经 ``_ensure_search_agent_llm_env`` populate bare ``LLM_*`` 供 V12 vendored 包读，不经本构造口）。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

__all__ = [
    "DASHSCOPE_BASE_URL",
    "DEFAULT_MODEL",
    "NodeLlmConfig",
    "build_node_chat_model",
    "build_qwen_chat_model",
    "resolve_node_llm",
]


DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-max"

_logger = logging.getLogger(__name__)

# Compatibility aliases for model IDs that were circulated before the
# corresponding Alibaba Cloud Model Studio snapshot became generally callable.
# Keep this list deliberately small: arbitrary unknown model names must still
# fail fast instead of being silently redirected.
_MODEL_NAME_ALIASES = {
    "deepseek-v4-flash-260425": "deepseek-v4-flash-0731",
}


def _normalize_model_name(model: str) -> str:
    normalized = _MODEL_NAME_ALIASES.get(model.strip(), model.strip())
    if normalized != model.strip():
        _logger.warning(
            "LLM model alias normalized: requested=%s resolved=%s",
            model.strip(),
            normalized,
        )
    return normalized


def _global_base_url() -> str:
    # One shared endpoint remains the default.  A workspace-specific Model
    # Studio endpoint can be supplied once through DASHSCOPE_BASE_URL and is
    # inherited by every node unless that node explicitly overrides it.
    return os.environ.get("DASHSCOPE_BASE_URL") or DASHSCOPE_BASE_URL


def _load_env_file(path: Path) -> None:
    """无依赖的极简 ``.env`` 加载器：只对**未设置**的环境变量 setdefault。

    格式：``KEY=VALUE`` 一行一个；``#`` 注释；值两侧的引号被剥去。仅读 cwd 下 ``.env``
    （已被 ``.gitignore`` 忽略，不会提交）——方便本地填 key 后直接跑，无需 ``export``。
    """

    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def build_qwen_chat_model(
    model: str | None = None,
    *,
    temperature: float = 0.0,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = 120.0,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """返回指向 DashScope 的 ``ChatOpenAI`` 实例（OpenAI-compatible 调用面）。

    :param model: DashScope 模型名；缺省读 ``DASHSCOPE_MODEL`` 环境变量、再缺省
        :data:`DEFAULT_MODEL` ``qwen-max``。
    :param base_url: 默认 :data:`DASHSCOPE_BASE_URL`；可指向自建网关。
    :param api_key: 默认读环境变量 ``DASHSCOPE_API_KEY``（先从 cwd 下 ``.env`` 加载）；
        缺则抛 :class:`RuntimeError`——绝不把字面 key 写进代码 / 配置 / 日志。
    :param timeout: 单次请求超时秒；默认 120。
        结构化输出（function-calling 多步）在多段文档上合法耗时 10–60s，
        60s 不留余量且曾导致冷启动 ``APITimeoutError``，故拉长至 120s。
    :param max_tokens: 输出 token 上限；默认 None 走 provider 默认。
        显式设置时透传给 ``ChatOpenAI``，用于缓解大文档输出截断。
    """

    _load_env_file(Path.cwd() / ".env")
    resolved_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "缺少 DASHSCOPE_API_KEY：请在 .env 或环境变量设置 DASHSCOPE_API_KEY"
            "（绝不硬编码 key）"
        )
    resolved_model = _normalize_model_name(model or os.environ.get("DASHSCOPE_MODEL") or DEFAULT_MODEL)
    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "base_url": base_url or _global_base_url(),
        "api_key": SecretStr(resolved_key),
        "temperature": temperature,
        "timeout": timeout,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return ChatOpenAI(**kwargs)


@dataclass(frozen=True)
class NodeLlmConfig:
    """子节点按「节点规则」解析后的 LLM 身份（api_key / base_url / model）。

    由 :func:`resolve_node_llm` 产出；每个自带 LLM 的子节点拿它构造自己的客户端
   （parse 节点直建 ``ChatOpenAI``；检索节点 populate bare ``LLM_*`` 供 V12 读）。
    """

    api_key: str
    base_url: str
    model: str


def resolve_node_llm(node: str) -> NodeLlmConfig:
    """按「节点规则」解析子节点 LLM：``<NODE>_LLM_KEY/_BASE_URL/_MODEL`` ∨ 主智能体 DashScope。

    每个自带 LLM 的子节点用 ``<NODE>_LLM_*`` 命名空间覆盖（``node`` 大写，如 ``PARSE`` /
    ``SEARCH_AGENT``，对应 ``PARSE_LLM_KEY`` / ``SEARCH_AGENT_LLM_BASE_URL`` 等）；任一项未
    配置则该项回退到主智能体 DashScope 配置——

        api_key   ← <NODE>_LLM_KEY      ∨ DASHSCOPE_API_KEY
        base_url  ← <NODE>_LLM_BASE_URL ∨ DASHSCOPE_BASE_URL（常量）
        model     ← <NODE>_LLM_MODEL    ∨ DASHSCOPE_MODEL ∨ DEFAULT_MODEL

    即「子智能体未配置则用主智能体 LLM」。所有配置在根目录 ``.env``：先 ``_load_env_file``
    加载（亦使 ``VOLCANO_*``/``BISHENG_*`` 等对 V12 ``from_env`` 可见）。

    三者皆空（无节点覆盖、无 ``DASHSCOPE_API_KEY``）→ ``api_key=""``，由调用方决定是否硬失败
    （parse 的 ``make_llm`` 抛；检索经 V12 ``from_env`` 返 None → ``SearchAgentConfigurationError``）。
    """

    _load_env_file(Path.cwd() / ".env")
    prefix = node.upper()
    return NodeLlmConfig(
        api_key=os.environ.get(f"{prefix}_LLM_KEY") or os.environ.get("DASHSCOPE_API_KEY") or "",
        base_url=os.environ.get(f"{prefix}_LLM_BASE_URL") or _global_base_url(),
        model=_normalize_model_name(
            os.environ.get(f"{prefix}_LLM_MODEL")
            or os.environ.get("DASHSCOPE_MODEL")
            or DEFAULT_MODEL
        ),
    )


def build_node_chat_model(
    node: str,
    *,
    temperature: float = 0.0,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float | None = 120.0,
    max_tokens: int | None = None,
    max_retries: int = 2,
) -> BaseChatModel:
    """按节点规则建 :class:`ChatOpenAI`:``<NODE>_LLM_*`` ∨ 主智能体 DashScope。

    五个带 LLM 的子智能体(parse / hypothesis / judgment / rewrite / search_agent)的统一构造口。
    经 :func:`resolve_node_llm` 取 ``<NODE>_LLM_KEY/_BASE_URL/_MODEL``(未配置则回退
    ``DASHSCOPE_API_KEY`` / DashScope 端点 / ``DASHSCOPE_MODEL``);显式 ``api_key``/``base_url``/
    ``model`` 形参再覆盖一层(测试 / 一次性注入用)。``node`` 大小写不敏感。

    三者皆空(无 ``<NODE>_LLM_*``、无 ``DASHSCOPE_API_KEY``)→ 抛 :class:`RuntimeError`(子智能体
    无任何 LLM 可用即应硬失败、非掩盖)。检索子智能体(search_agent)不经本函数——V12 vendored
    包硬读 bare ``LLM_*``,由 ``_ensure_search_agent_llm_env`` 经 ``resolve_node_llm`` populate。
    """

    cfg = resolve_node_llm(node)
    node_name = node.upper()
    resolved_key = api_key or cfg.api_key
    if not resolved_key:
        raise RuntimeError(
            f"{node.upper()}_LLM_KEY / DASHSCOPE_API_KEY 均未设置,请检查 .env"
            f"(子智能体 {node.upper()} 经 resolve_node_llm 回退主智能体 key)"
        )
    resolved_timeout = timeout
    if node_name == "HYPOTHESIS" and timeout == 120.0:
        raw_timeout = os.environ.get("HYPOTHESIS_LLM_TIMEOUT_SECONDS", "300")
        try:
            resolved_timeout = max(300.0, float(raw_timeout))
        except ValueError:
            resolved_timeout = 300.0
    kwargs: dict[str, Any] = {
        "model": _normalize_model_name(model or cfg.model),
        "base_url": base_url or cfg.base_url,
        "api_key": SecretStr(resolved_key),
        "temperature": temperature,
        "timeout": resolved_timeout,
        "max_retries": max_retries,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return ChatOpenAI(**kwargs)

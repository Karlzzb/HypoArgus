"""promptfoo SUT provider — rewrite（重写）节点。

直接调仓库真实的 ``QwenRewriteLlmClient.draft``，把 ``spec_*.md``（新规范）作为
``style_guide_prose`` 喂进去，返回重写段。这样测的是**真实生产重写 prompt + 新规范**，
而不是另写一份假 prompt。

call_api 签名遵循 promptfoo Python provider 约定：
    call_api(prompt, options, context) -> {"output": str}

vars（在 promptfooconfig.yaml 的 tests[].vars 里给）：
    spec_file          : 规范文件名（相对本目录），如 spec_人才培养方案.md
    original_content   : 待重写的原段全文
    paragraph_summary  : 段摘要
    prev_paragraph_text: 上一段全文（可选）
    tier               : 本科 / 高职（默认本科）
    paragraph_id       : 段 id（默认 p_test）
"""
from __future__ import annotations

import os
import pathlib
import sys

# 仓库根 = 本文件上两级（promptfoo/rewrite/provider_rewrite.py → HypoArgus-gl/）
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
# 扁平 src 布局：顶层裸名 domain/agents/infra/runtime 需 src/ 在 path；
# 复用 tests/_real_subagent_fixtures 的 ARGUMENT/CITATION/session_context 需 tests/ 在 path。
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(REPO / ".env")  # DASHSCOPE_API_KEY / DASHSCOPE_MODEL

from infra.llm_provider import build_qwen_chat_model  # noqa: E402
from infra.llm_adapters import QwenRewriteLlmClient  # noqa: E402
from agents.rewrite_loop.loop import RewriteLoopInput  # noqa: E402
import _real_subagent_fixtures as fx  # noqa: E402  ARGUMENT / CITATION / make_session_context / default_query_time_range

_CLIENT: QwenRewriteLlmClient | None = None


def _get_client() -> QwenRewriteLlmClient:
    """模块级单例 chat + client（避免每个用例重建，省冷启开销）。"""
    global _CLIENT
    if _CLIENT is None:
        chat = build_qwen_chat_model()  # 读 .env：DASHSCOPE_API_KEY / DASHSCOPE_MODEL
        _CLIENT = QwenRewriteLlmClient(chat)
    return _CLIENT


def _vars(options: dict, context) -> dict:
    """promptfoo 把测试 vars 放在 call_api 的第 3 个参数 context.vars 里
    （第 2 个参数 options 是 provider config，不含 vars）。多兜底几处兼容旧版本。"""
    ctx = context or {}
    v = ctx.get("vars") or {}
    if not v:
        v = (options or {}).get("vars") or {}
    if not v:
        v = ctx.get("variables") or (options or {}).get("variables") or {}
    return v


def call_api(prompt: str, options: dict, context=None) -> dict:
    v = _vars(options, context)
    spec_path = HERE / v["spec_file"]
    style_guide_prose = spec_path.read_text(encoding="utf-8")

    inp = RewriteLoopInput(
        paragraph_id=v.get("paragraph_id", "p_test"),
        original_content=v["original_content"],
        paragraph_summary=v.get("paragraph_summary", ""),
        arguments=[fx.ARGUMENT],   # 复用 fixture 的假说 + 证据，让 draft prompt 走完整路径
        citations=[fx.CITATION],
        prev_paragraph_text=v.get("prev_paragraph_text"),
        tier=v.get("tier", "本科"),
        domain=None,
        session_context=fx.make_session_context(),
        query_time_range=fx.default_query_time_range(),
    )

    client = _get_client()
    try:
        env = client.draft(inp, style_guide_prose=style_guide_prose)
    except Exception as exc:  # noqa: BLE001 — 把异常回传 promptfoo 记为该用例失败
        return {"output": "", "error": f"{type(exc).__name__}: {exc}"}

    return {"output": env.rewritten_text or ""}


# promptfoo 较老版本调用签名（双参）兼容
def call_prompt(prompt: str, options: dict) -> dict:
    return call_api(prompt, options)

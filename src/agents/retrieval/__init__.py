"""检索 Agent：retrieval seam 真实适配器（PRD §8 / §Q1/Q3/B1）。

ADR-0014 子包拆分：``contract.py`` 放注入 seam ``RetrievalRuntime`` Protocol + 映射纯函数
+ payload 构造纯函数 + 离线 Fake 桩；``agent.py`` 放真实适配器编排 :func:`real_retrieval`
（实现 :class:`agents.assembly.RetrievalFn`）+ daemon worker loop + 延迟单例 proxy。本
``__init__`` re-export 两者的公开符号，保持
``from agents.retrieval import real_retrieval, map_citations, ...`` 的外部 import 路径不变。

把 vendored SearchAgent V12 作真实检索 provider 接入 retrieval seam——填 manifest
的 ``real=None`` 空位、与 judgment 同形管理（``real=`` 工厂 + ``RealDeps.retrieval_runtime``
注入）。Structured Intent 使用共享 LLM、内部 Evidence Judge 保持确定性；丢弃 ``verdict``
后由 judgment 重判（无双倍 Evidence Judge LLM 成本）。loop-affine httpx/LLM client 由 daemon worker loop 承载、同步 ``NodeFn`` 经 ``run_coroutine_threadsafe`` 桥接
（签名不动）。
"""

from agents.retrieval.agent import (
    build_real_retrieval,
    build_real_rewrite_recovery,
    lazy_search_agent_runtime,
    real_retrieval,
    real_rewrite_recovery,
)
from agents.retrieval.contract import (
    FakeSearchAgentRuntime,
    FakeSearchRewriteJudgmentLlmClient,
    RetrievalDiagnostics,
    RetrievalOutcome,
    RetrievalRuntime,
    SearchRewriteJudgmentLlmClient,
    build_search_agent_payload,
    build_single_search_agent_payload,
    map_citations,
    map_decisions,
)

__all__ = [
    "RetrievalRuntime",
    "FakeSearchAgentRuntime",
    "FakeSearchRewriteJudgmentLlmClient",
    "RetrievalDiagnostics",
    "RetrievalOutcome",
    "map_citations",
    "map_decisions",
    "SearchRewriteJudgmentLlmClient",
    "build_search_agent_payload",
    "build_single_search_agent_payload",
    "real_retrieval",
    "build_real_retrieval",
    "real_rewrite_recovery",
    "build_real_rewrite_recovery",
    "lazy_search_agent_runtime",
]

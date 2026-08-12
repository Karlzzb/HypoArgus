"""Hypothesis 域模型 re-export（旧 hypothesis_propose 节点已删除）。

``hypothesis_propose`` 节点及其 LLM seam 已随架构重构删除。
本包仅保留仍被 merge / impact / judgment / rewrite_loop 依赖的域类型，
以及结构化预取符号（从 agents.prefetch 重新导出，保持向后兼容路径）。
"""

from agents.hypothesis.contract import (
    Hypothesis,
    HypothesisGenerationOutcome,
    HypothesisProposal,
    HypothesisRelation,
    HypothesisStatus,
)
from agents.prefetch import (
    FakeStructuredPrefetchClient,
    PrefetchOutcome,
    PrefetchPlan,
    StructuredPrefetchClient,
    StructuredPrefetchSelector,
    build_prefetch_plans,
    build_prefetch_snapshot,
    prefetch_grounding_ids,
    render_anchor_segment,
)

__all__ = [
    "HypothesisRelation",
    "HypothesisStatus",
    "Hypothesis",
    "HypothesisProposal",
    "HypothesisGenerationOutcome",
    "StructuredPrefetchClient",
    "StructuredPrefetchSelector",
    "FakeStructuredPrefetchClient",
    "PrefetchPlan",
    "PrefetchOutcome",
    "build_prefetch_plans",
    "build_prefetch_snapshot",
    "prefetch_grounding_ids",
    "render_anchor_segment",
]

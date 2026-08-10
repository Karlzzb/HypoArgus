"""线路 2 · 开药 Agent：仅投机生成（PRD §5、issue #5、重构）。

ADR-0014 子包拆分：``contract.py`` 放 Protocol + Fake 桩 + proposal 模型，
``agent.py`` 放 propose 纯函数。本 ``__init__`` re-export 两者的公开符号，保持
``from agents.hypothesis import propose_hypotheses, HypothesisLlmClient, Hypothesis, ...``
的外部 import 路径不变（拆分硬约束）。

重构：hypothesis 节点重定义为 hypothesis_propose——仅 propose、不取证、产 pending
假说。原 ``hypothesize``（propose + verify）改名为 ``propose_hypotheses``；取证步模型
（verdict / search / conclude / verify-step）移除（推迟到 judgment seam）。
"""

from agents.hypothesis.agent import HypothesisCoverageError, propose_hypotheses
from agents.hypothesis.contract import (
    FakeHypothesisLlmClient,
    Hypothesis,
    HypothesisGenerationOutcome,
    HypothesisLlmClient,
    HypothesisProposal,
    HypothesisRelation,
    HypothesisStatus,
)
from agents.hypothesis.structured_prefetch import (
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
    "HypothesisCoverageError",
    "HypothesisLlmClient",
    "FakeHypothesisLlmClient",
    "propose_hypotheses",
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

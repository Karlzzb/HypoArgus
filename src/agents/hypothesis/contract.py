"""Domain types for hypothesis-driven workflow (preserved for merge/impact/judgment).

This module retains only the domain types (Hypothesis, HypothesisRelation, etc.)
that are still used by agents/merge.py, agents/impact.py, and agents/judgment/.
The LLM client protocols (HypothesisLlmClient, FakeHypothesisLlmClient) have been
removed as part of the paragraph_planner migration (Issue #28).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from domain import (
    ClaimType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
    RewritePolicy,
)

__all__ = [
    "HypothesisRelation",
    "HypothesisStatus",
    "Hypothesis",
    "HypothesisProposal",
    "HypothesisGenerationOutcome",
]


# --------------------------------------------------------------------------- #
# proposal 模型（投机生成 seam 的产出）
# --------------------------------------------------------------------------- #


class HypothesisProposal(BaseModel):
    """投机生成 seam 的产出：一条待取证假设（status 由 propose 节点置 pending、judgment 落终态）。

    ``relation`` 单一（ADR-0007）；``confidence`` 0-1，仅排序、不裁决（ADR-0008）。
    """

    text: str
    relation: HypothesisRelation
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_claim: str = ""
    verification_query: str = ""
    evidence_requirement: str = ""
    supported_action: str = ""
    refuted_action: str = ""
    conflict_action: str = ""
    inconclusive_action: str = ""
    claim_type_hint: ClaimType = ClaimType.DESCRIPTIVE_CONTENT
    rewrite_risk: str = ""
    expected_policy_if_inconclusive: RewritePolicy = RewritePolicy.PRESERVE_AND_CLARIFY
    # Six-angle generator fields (issue #14):
    # ``refute_condition`` 证伪条件；``web_query`` 具体事实检索串（非假说表述）；
    # ``angle`` 六角度之一；``grounding_result_ids`` 前置数据预取 id。
    # 旧 echo 工厂回填路径产出的 proposal 这四字段留空——结构卫生 parse 据此可区分。
    refute_condition: str = ""
    web_query: str = ""
    angle: str = ""
    grounding_result_ids: list[str] = Field(default_factory=list)
    # ``evidence_retrievable``: six-angle self-assessment of whether public
    # web/literature evidence exists for this hypothesis (issue #14). Default
    # True so legacy proposals (which do not emit this field) are not discarded.
    evidence_retrievable: bool = True

    @field_validator("relation", mode="before")
    @classmethod
    def normalize_relation(cls, value: object) -> object:
        """Accept common model aliases without weakening the domain enum.

        Providers sometimes emit ``support``/``supplement`` even when the tool
        schema lists only ``oppose``/``advance``/``expand``.  Normalise those
        surface forms before Pydantic applies :class:`HypothesisRelation`.
        Unknown values still fail validation.
        """

        if isinstance(value, HypothesisRelation):
            return value
        raw = str(value or "").strip().casefold().replace("-", "_").replace(" ", "_")
        aliases = {
            "oppose": HypothesisRelation.OPPOSE.value,
            "opposition": HypothesisRelation.OPPOSE.value,
            "refute": HypothesisRelation.OPPOSE.value,
            "refuted": HypothesisRelation.OPPOSE.value,
            "contradict": HypothesisRelation.OPPOSE.value,
            "correction": HypothesisRelation.OPPOSE.value,
            "correct": HypothesisRelation.OPPOSE.value,
            "challenge": HypothesisRelation.OPPOSE.value,
            "对立": HypothesisRelation.OPPOSE.value,
            "反驳": HypothesisRelation.OPPOSE.value,
            "纠正": HypothesisRelation.OPPOSE.value,
            "advance": HypothesisRelation.ADVANCE.value,
            "support": HypothesisRelation.ADVANCE.value,
            "supported": HypothesisRelation.ADVANCE.value,
            "reinforce": HypothesisRelation.ADVANCE.value,
            "strengthen": HypothesisRelation.ADVANCE.value,
            "deepen": HypothesisRelation.ADVANCE.value,
            "confirm": HypothesisRelation.ADVANCE.value,
            "递进": HypothesisRelation.ADVANCE.value,
            "支持": HypothesisRelation.ADVANCE.value,
            "深化": HypothesisRelation.ADVANCE.value,
            "expand": HypothesisRelation.EXPAND.value,
            "extension": HypothesisRelation.EXPAND.value,
            "extend": HypothesisRelation.EXPAND.value,
            "supplement": HypothesisRelation.EXPAND.value,
            "supplementary": HypothesisRelation.EXPAND.value,
            "add": HypothesisRelation.EXPAND.value,
            "扩展": HypothesisRelation.EXPAND.value,
            "补充": HypothesisRelation.EXPAND.value,
        }
        return aliases.get(raw, value)


class HypothesisGenerationOutcome(BaseModel):
    """Hypothesis node result plus auditable generation diagnostics."""

    hypotheses: dict[str, list[Hypothesis]] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)

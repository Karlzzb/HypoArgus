"""开药 Agent 契约：投机生成 seam + LLM Protocol + 离线 Fake 桩（PRD §5、issue #5）。

ADR-0014 子包拆分：``contract.py`` 放 Protocol + Fake 桩 + proposal 模型，``agent.py``
放 propose 纯函数。``HypothesisLlmClient`` 为注入 seam：真实适配器用
``with_structured_output(_ProposalsEnvelope)``（DEVELOPMENT.md §11）；本切片提供
``FakeHypothesisLlmClient`` 供离线单测——provider-free、确定、可断言。

重构：hypothesis 节点重定义为 **hypothesis_propose**——仅 ``propose``、不取证，
产 ``list[Hypothesis]``（status=pending）。既有 ``next_verify_step`` 取证职责移出（推迟到
judgment 节点重接），故取证步模型（verdict / search / conclude / verify-step
判别联合）从本 seam 删除。``propose`` 输入从单 ``Argument`` 改为
``(argument, paragraph_summary, original_content)``——逐 argument 调用、读段落聚合根的段原文
（T-02：``ParagraphRecord.original_content``，取代逐节点 ``Argument.content``）+ 段落摘要
（PRD §7 输入压缩铁律）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from pydantic import BaseModel, Field, field_validator

from domain import (
    Argument,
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
    "HypothesisLlmClient",
    "FakeHypothesisLlmClient",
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


# --------------------------------------------------------------------------- #
# LLM seam + 离线桩（provider-free，供单测）
# --------------------------------------------------------------------------- #


class HypothesisLlmClient(Protocol):
    """开药 LLM seam（重构后仅 propose）。

    - :meth:`propose`：``(argument, paragraph_summary, original_content)`` → 0..N 条假设提案
      （投机生成，不读体检结论/检索；段原文取自段落聚合根 ``ParagraphRecord.original_content``，
      ``Argument`` 不存原文字段）。

    真实适配器用 ``with_structured_output(_ProposalsEnvelope)`` 保证结构合法（DEVELOPMENT.md §11）。
    本 seam 不绑任何 provider。取证（吃 citations 判终态）属 judgment seam，
    不在此处。
    """

    def propose(
        self,
        argument: Argument,
        paragraph_summary: str,
        original_content: str,
        *,
        user_prompt: str = "",
        anchor_segment: str = "",
    ) -> list[HypothesisProposal]: ...

    def propose_paragraph(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        *,
        user_prompt: str = "",
        anchor_segment: str = "",
    ) -> list[HypothesisProposal]: ...


class FakeHypothesisLlmClient:
    """离线开药 LLM 桩。provider-free、确定（供单测）。

    生成（``propose``）：
    - ``propose_factory``：``callable(argument, paragraph_summary, original_content)
      -> list[HypothesisProposal]``，可据节点、段落摘要与段原文决策。
    - 无 → 返回 ``[]``（无假设，等价于不生成的最简桩）。
    """

    def __init__(
        self,
        *,
        propose_factory: Callable[[Argument, str, str], list[HypothesisProposal]]
        | None = None,
        paragraph_propose_factory: Callable[[str, str, str], list[HypothesisProposal]]
        | None = None,
    ) -> None:
        self._propose_factory = propose_factory
        self._paragraph_propose_factory = paragraph_propose_factory

    def propose(
        self,
        argument: Argument,
        paragraph_summary: str,
        original_content: str,
        *,
        user_prompt: str = "",
        anchor_segment: str = "",
    ) -> list[HypothesisProposal]:
        if self._propose_factory is not None:
            return self._propose_factory(argument, paragraph_summary, original_content)
        return []

    def propose_paragraph(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        *,
        user_prompt: str = "",
        anchor_segment: str = "",
    ) -> list[HypothesisProposal]:
        if self._paragraph_propose_factory is not None:
            return self._paragraph_propose_factory(
                paragraph_id, paragraph_summary, original_content
            )
        return []

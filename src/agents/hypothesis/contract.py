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

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from domain import (
    Argument,
    ClaimType,
    Hypothesis,
    HypothesisCoverageEntry,
    HypothesisAuthorityPolicy,
    HypothesisContract,
    HypothesisProblemAtom,
    HypothesisQueryPlan,
    HypothesisRelation,
    HypothesisScope,
    HypothesisStatus,
    HypothesisTargetSpan,
    HypothesisVerificationRoute,
    RewritePolicy,
)

__all__ = [
    "BOUNDED_UNRESOLVED_OWNER_REPAIR",
    "HypothesisRelation",
    "HypothesisStatus",
    "Hypothesis",
    "HypothesisProposal",
    "HypothesisContract",
    "CandidateIssue",
    "AtomicCandidate",
    "HypothesisGenerationOutcome",
    "HypothesisLlmClient",
    "FakeHypothesisLlmClient",
]


BOUNDED_UNRESOLVED_OWNER_REPAIR = "BOUNDED_UNRESOLVED_OWNER_REPAIR"
NO_ACTION_RELATION_SENTINEL_NORMALIZED = (
    "NO_ACTION_RELATION_SENTINEL_NORMALIZED"
)
EMPTY_AUTHORITY_POLICY_NORMALIZED = "EMPTY_AUTHORITY_POLICY_NORMALIZED"
EMPTY_FORBIDDEN_SCOPE_NORMALIZED = "EMPTY_FORBIDDEN_SCOPE_NORMALIZED"
RELATION_ROUTE_SENTINEL_NORMALIZED = "RELATION_ROUTE_SENTINEL_NORMALIZED"
NON_EXTERNAL_AUTHORITY_ATOM_NORMALIZED = (
    "NON_EXTERNAL_AUTHORITY_ATOM_NORMALIZED"
)
INTERNAL_CONSISTENCY_ATOM_NORMALIZED = (
    "INTERNAL_CONSISTENCY_ATOM_NORMALIZED"
)


# --------------------------------------------------------------------------- #
# proposal 模型（投机生成 seam 的产出）
# --------------------------------------------------------------------------- #


class CandidateIssue(BaseModel):
    """Raw proposal intent retained before deterministic normalization."""

    candidate_id: str
    paragraph_id: str
    raw_problem: str = ""
    raw_target: str = ""
    raw_verification_intent: str = ""
    raw_query: str = ""
    raw_scope: HypothesisScope = Field(default_factory=HypothesisScope)
    raw_action_hint: str = ""


class AtomicCandidate(BaseModel):
    """One normalized, single-intent candidate consumed by admission."""

    atomic_candidate_id: str
    paragraph_id: str
    problem_atom: HypothesisProblemAtom
    target_span: HypothesisTargetSpan
    raw_fact_atom: str = ""
    target_fact_atom: str
    semantic_subject: str = ""
    semantic_relation: str = ""
    semantic_object: str = ""
    relation_preserved: bool = False
    keyword_only: bool = False
    verification_route: HypothesisVerificationRoute
    selected_angle: str = ""
    verification_question: str = ""
    expected_revision_effect: str = ""
    routing_reason: str = ""
    required_scope: HypothesisScope = Field(default_factory=HypothesisScope)
    authority_policy: HypothesisAuthorityPolicy
    query_terms: HypothesisQueryPlan = Field(default_factory=HypothesisQueryPlan)
    outcome_action_family: str = "STANDARD_EXTERNAL_OUTCOMES"
    normalization_reasons: list[str] = Field(default_factory=list)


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
    verification_route: HypothesisVerificationRoute | None = None
    problem_atoms: list[HypothesisProblemAtom] = Field(default_factory=list)
    selected_angle: str = ""
    verification_question: str = ""
    expected_revision_effect: str = ""
    routing_reason: str = ""
    target_fact_atoms: list[str] = Field(default_factory=list)
    required_scope: HypothesisScope = Field(default_factory=HypothesisScope)
    forbidden_scope: list[str] = Field(default_factory=list)
    authority_policy: HypothesisAuthorityPolicy | None = None
    query_terms: HypothesisQueryPlan = Field(default_factory=HypothesisQueryPlan)
    normalization_reasons: list[str] = Field(default_factory=list)
    semantic_subject: str = ""
    semantic_relation: str = ""
    semantic_object: str = ""
    relation_preserved: bool = False
    keyword_only: bool = False

    @model_validator(mode="before")
    @classmethod
    def normalize_internal_consistency_atom(cls, value: object) -> object:
        """Map Qwen's generic internal-consistency atom to the closed enum."""

        if not isinstance(value, dict):
            return value
        route = str(value.get("verification_route") or "").strip().upper()
        raw_atoms = value.get("problem_atoms")
        if (
            route != HypothesisVerificationRoute.DOCUMENT_INTERNAL.value
            or not isinstance(raw_atoms, list)
            or "INTERNAL_CONSISTENCY" not in raw_atoms
        ):
            return value
        normalized = dict(value)
        normalized["problem_atoms"] = [
            (
                HypothesisProblemAtom.INTERNAL_CONFIGURATION_CONFLICT.value
                if atom == "INTERNAL_CONSISTENCY"
                else atom
            )
            for atom in raw_atoms
        ]
        raw_reasons = normalized.get("normalization_reasons")
        reasons = raw_reasons if isinstance(raw_reasons, list) else []
        normalized["normalization_reasons"] = list(
            dict.fromkeys([*reasons, INTERNAL_CONSISTENCY_ATOM_NORMALIZED])
        )
        return normalized

    @model_validator(mode="before")
    @classmethod
    def normalize_non_external_authority_atom(cls, value: object) -> object:
        """Remove an authority-policy sentinel from non-external problem atoms.

        ``NO_EXTERNAL_AUTHORITY_REQUIRED`` is a valid authority policy, never a
        problem atom. Qwen has emitted it in ``problem_atoms`` for INTERNAL and
        NO_ACTION routes. Remove only that exact misplaced value on those two
        routes. An EXTERNAL proposal with the same malformed atom remains invalid.
        """

        if not isinstance(value, dict):
            return value
        route = str(value.get("verification_route") or "").strip().upper()
        if route not in {
            HypothesisVerificationRoute.DOCUMENT_INTERNAL.value,
            HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT.value,
        }:
            return value
        raw_atoms = value.get("problem_atoms")
        if not isinstance(raw_atoms, list):
            return value
        sentinel = HypothesisAuthorityPolicy.NO_EXTERNAL_AUTHORITY_REQUIRED.value
        if sentinel not in raw_atoms:
            return value
        normalized = dict(value)
        normalized["problem_atoms"] = [
            atom for atom in raw_atoms if atom != sentinel
        ]
        raw_reasons = normalized.get("normalization_reasons")
        reasons = raw_reasons if isinstance(raw_reasons, list) else []
        normalized["normalization_reasons"] = list(
            dict.fromkeys([*reasons, NON_EXTERNAL_AUTHORITY_ATOM_NORMALIZED])
        )
        return normalized

    @model_validator(mode="before")
    @classmethod
    def normalize_empty_forbidden_scope(cls, value: object) -> object:
        """Normalize only Qwen's empty-object spelling of an empty list."""

        if not isinstance(value, dict) or value.get("forbidden_scope") != {}:
            return value
        normalized = dict(value)
        normalized["forbidden_scope"] = []
        raw_reasons = normalized.get("normalization_reasons")
        reasons = raw_reasons if isinstance(raw_reasons, list) else []
        normalized["normalization_reasons"] = list(
            dict.fromkeys([*reasons, EMPTY_FORBIDDEN_SCOPE_NORMALIZED])
        )
        return normalized

    @model_validator(mode="before")
    @classmethod
    def normalize_empty_authority_policy(cls, value: object) -> object:
        """Treat an empty provider enum value as the existing unspecified state.

        Qwen occasionally emits ``authority_policy=""`` even though this field
        is optional.  The existing admission layer already derives the safe
        route-specific policy when the value is ``None``.  Normalize only the
        empty surface form; non-empty unknown enum values remain invalid.
        """

        if not isinstance(value, dict):
            return value
        raw_policy = value.get("authority_policy")
        if raw_policy is None or not isinstance(raw_policy, str):
            return value
        if raw_policy.strip():
            return value
        normalized = dict(value)
        normalized["authority_policy"] = None
        raw_reasons = normalized.get("normalization_reasons")
        reasons = raw_reasons if isinstance(raw_reasons, list) else []
        normalized["normalization_reasons"] = list(
            dict.fromkeys([*reasons, EMPTY_AUTHORITY_POLICY_NORMALIZED])
        )
        return normalized

    @model_validator(mode="before")
    @classmethod
    def normalize_explicit_no_action_relation(cls, value: object) -> object:
        """Repair only the current route sentinel misplaced in ``relation``.

        Qwen can copy the selected route into both the route and relation fields.
        The route is semantically complete, while relation still has to satisfy
        the closed domain enum. Convert only an exact paired shape to the
        prompt-prescribed neutral ``advance`` value. The same sentinel on any
        other route remains invalid.
        """

        if not isinstance(value, dict):
            return value
        route = str(value.get("verification_route") or "").strip().upper()
        relation = str(value.get("relation") or "").strip().upper()
        route_sentinels = {
            HypothesisVerificationRoute.DOCUMENT_INTERNAL.value,
            HypothesisVerificationRoute.EXTERNAL_VERIFICATION.value,
            HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT.value,
        }
        if route in route_sentinels and relation == route:
            normalized = dict(value)
            normalized["relation"] = HypothesisRelation.ADVANCE.value
            raw_reasons = normalized.get("normalization_reasons")
            reasons = raw_reasons if isinstance(raw_reasons, list) else []
            reason = (
                NO_ACTION_RELATION_SENTINEL_NORMALIZED
                if route == HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT.value
                else RELATION_ROUTE_SENTINEL_NORMALIZED
            )
            normalized["normalization_reasons"] = list(
                dict.fromkeys(
                    [*reasons, reason]
                )
            )
            return normalized
        return value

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
            "preserve_and_clarify": HypothesisRelation.ADVANCE.value,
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

    @field_validator("problem_atoms", mode="before")
    @classmethod
    def normalize_explicit_no_action_atoms(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        """Drop only Qwen's redundant no-action sentinel from the atom list.

        ``NO_ACTIONABLE_DEFECT`` is a resolution route, not a problem atom.  A
        real batch response placed that same sentinel in both fields.  Preserve
        the explicit route while keeping the atom enum strict; all other invalid
        atom values continue to fail normal Pydantic validation.
        """

        route = info.data.get("verification_route")
        if (
            route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT
            and value == [HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT.value]
        ):
            return []
        return value


class HypothesisGenerationOutcome(BaseModel):
    """Hypothesis node result plus auditable generation diagnostics."""

    hypotheses: dict[str, list[Hypothesis]] = Field(default_factory=dict)
    contracts: list[HypothesisContract] = Field(default_factory=list)
    candidate_issues: list[CandidateIssue] = Field(default_factory=list)
    atomic_candidates: list[AtomicCandidate] = Field(default_factory=list)
    coverage_ledger: list[HypothesisCoverageEntry] = Field(default_factory=list)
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
    ) -> list[HypothesisProposal]: ...

    def propose_paragraph(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        *,
        user_prompt: str = "",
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
    ) -> list[HypothesisProposal]:
        if self._paragraph_propose_factory is not None:
            return self._paragraph_propose_factory(
                paragraph_id, paragraph_summary, original_content
            )
        return []

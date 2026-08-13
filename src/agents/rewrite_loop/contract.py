"""逐段重写提议 Agent 契约：rewrite_loop seam + LLM Protocol + 离线 Fake 桩
（PRD §12、ADR-0017）。

ADR-0014 子包拆分：``contract.py`` 放 Protocol + Fake 桩 + outcome 模型，``agent.py``
放逐段提议纯函数。``RewriteLlmClient`` 为注入 seam：真实适配器用
``with_structured_output`` 或直 ``str`` 输出（DEVELOPMENT.md §11）；本切片提供
``FakeRewriteLoopLlmClient`` 供离线单测——provider-free、确定、可断言。

ADR-0017：judgment 之后、hitl2 之前新增 ``rewrite_loop`` 节点。对
``rewrite_eligibilities`` 明确批准的段由 LLM 提议一版重写文本；未批准段不进
``proposed_rewrites``（→ hitl2 逐字节拷回）。本 seam 逐段调 ``propose_rewrite``——吃
``paragraph_summary`` + 该段 ``original_content``（段落聚合根 ``ParagraphRecord`` 单份原文，
T-02 取代原先每个节点各拷一份的 ``Argument.content``）+ 段内 ``Argument``（含
``candidate_hypotheses``）+ 段聚合 ``citations`` + 背景；产提议重写文本（``str | None``，
``None`` = 选择不提议）。
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field

from domain import (
    Argument,
    ClaimDirection,
    ClaimType,
    EvidenceVerdict,
    EvidenceOutcome,
    ParagraphRole,
    RewriteCertainty,
    RewriteExecutionKind,
    RewriteMode,
    RewritePolicy,
    RewriteActionType,
    RewriteActionOrigin,
    RewriteActionPriority,
    SemanticRevisionContract,
    SessionContext,
    TimeRange,
)
from infra.retrieval import Source

__all__ = [
    "RewriteLlmClient",
    "FakeRewriteLlmClient",
    "RewriteLlmCall",
    "SafeEditorialLlmCall",
    "RewriteLoopOutcome",
    "RewriteMetadata",
    "ParagraphRewritePlan",
    "RewriteActionUnit",
    "JudgmentActionExecutionEnvelope",
    "EpistemicOperation",
    "RewriteRepairSettings",
    "ValidationRoute",
    "ValidationAffectedSpan",
    "ValidationRouterResult",
    "RewriteRepairRequest",
    "RewritePlanEntry",
    "RewritePlanEnvelope",
    "RewriteWriteEnvelope",
]


# --------------------------------------------------------------------------- #
# outcome 模型（rewrite_loop 节点的产出）
# --------------------------------------------------------------------------- #


class EpistemicOperation(StrEnum):
    """Auditable operation allowed for an INCONCLUSIVE local edit."""

    WEAKEN_ABSOLUTE_CLAIM = "WEAKEN_ABSOLUTE_CLAIM"
    FACT_TO_GOAL = "FACT_TO_GOAL"
    FACT_TO_PLAN = "FACT_TO_PLAN"
    FACT_TO_CONDITION = "FACT_TO_CONDITION"
    ADD_SCOPE_LIMITATION = "ADD_SCOPE_LIMITATION"
    ADD_VERIFICATION_BOUNDARY = "ADD_VERIFICATION_BOUNDARY"
    WEAKEN_CAUSALITY = "WEAKEN_CAUSALITY"
    CLARIFY_STATISTICAL_SCOPE = "CLARIFY_STATISTICAL_SCOPE"
    SEMANTIC_LOCKED_REWRITE = "SEMANTIC_LOCKED_REWRITE"
    NO_SAFE_OPERATION = "NO_SAFE_OPERATION"


class ValidationRoute(StrEnum):
    """Bounded disposition produced by the universal paragraph validator."""

    ACCEPT = "ACCEPT"
    ACCEPT_WITH_WARNING = "ACCEPT_WITH_WARNING"
    REPAIR_REWRITE = "REPAIR_REWRITE"
    REPAIR_EVIDENCE = "REPAIR_EVIDENCE"
    HARD_ERROR = "HARD_ERROR"


class RewriteRepairSettings(BaseModel):
    """Typed, bounded repair budgets; V1 Rewrite/Search are not attempts."""

    rewrite_repair_max_attempts: int = Field(default=1, ge=0, le=2)
    evidence_repair_max_attempts: int = Field(default=1, ge=0, le=2)

    @classmethod
    def from_env(cls) -> RewriteRepairSettings:
        def read_int(name: str, default: int) -> int:
            raw = os.environ.get(name)
            if raw is None or not raw.strip():
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer between 0 and 2") from exc

        return cls(
            rewrite_repair_max_attempts=read_int("REWRITE_REPAIR_MAX_ATTEMPTS", 1),
            evidence_repair_max_attempts=read_int("EVIDENCE_REPAIR_MAX_ATTEMPTS", 1),
        )


class ValidationAffectedSpan(BaseModel):
    original_text: str = ""
    candidate_text: str = ""


class ValidationRouterResult(BaseModel):
    """No-chain-of-thought routing record for one candidate."""

    route: ValidationRoute
    reason_codes: list[str] = Field(default_factory=list)
    failed_action_ids: list[str] = Field(default_factory=list)
    affected_spans: list[ValidationAffectedSpan] = Field(default_factory=list)
    protected_items_to_restore: list[str] = Field(default_factory=list)
    missing_claim_ids: list[str] = Field(default_factory=list)
    evidence_problem: str | None = None
    repair_instruction: str = ""


class RewriteRepairRequest(BaseModel):
    """Exact input sent to the single allowed targeted Rewrite Repair."""

    original_paragraph: str
    action_plan: list[dict[str, object]] = Field(default_factory=list)
    previous_candidate: str = ""
    validation_reason_codes: list[str] = Field(default_factory=list)
    failed_action_ids: list[str] = Field(default_factory=list)
    affected_spans: list[ValidationAffectedSpan] = Field(default_factory=list)
    protected_items_to_restore: list[str] = Field(default_factory=list)
    locked_structure: list[str] = Field(default_factory=list)
    # Claim payloads include typed operation lists and other structured fields;
    # constraining every value to str makes a valid semantic repair unbuildable.
    authorized_claims: list[dict[str, object]] = Field(default_factory=list)
    repair_instruction: str = ""


class RewriteActionUnit(BaseModel):
    """One searched and judged, exact-target rewrite action."""

    item_id: str
    hypothesis_id: str
    target_text: str
    effective_verdict: EvidenceVerdict
    rewrite_mode: RewriteMode
    selected_action: str
    action_type: RewriteActionType | None = None
    origin_task_id: str = ""
    origin_type: RewriteActionOrigin = RewriteActionOrigin.DOCUMENT_INTERNAL
    evidence_outcome: EvidenceOutcome | None = None
    priority: RewriteActionPriority = RewriteActionPriority.SECONDARY
    rewrite_instruction: str = ""
    expected_change: str = ""
    expected_text: str = ""
    completion_test: str = ""
    depends_on_action_ids: list[str] = Field(default_factory=list)
    deterministically_applied: bool = False
    must_preserve: list[str] = Field(default_factory=list)
    selected_claim_ids: list[str] = Field(default_factory=list)
    replacement_fact: str = ""
    allowed_assertions: list[str] = Field(default_factory=list)
    forbidden_assertions: list[str] = Field(default_factory=list)
    supporting_citation_ids: list[str] = Field(default_factory=list)
    refuting_citation_ids: list[str] = Field(default_factory=list)
    conflicting_citation_ids: list[str] = Field(default_factory=list)
    related_citation_ids: list[str] = Field(default_factory=list)
    claim_type: ClaimType = ClaimType.DESCRIPTIVE_CONTENT
    rewrite_policy: RewritePolicy = RewritePolicy.NO_OP
    rewrite_execution_kind: RewriteExecutionKind = RewriteExecutionKind.PRESERVE_EXACT
    internal_check_status: str = ""
    internal_check_reason: str = ""
    internal_check_expression: str = ""
    internal_expected_value: float | None = None
    internal_observed_value: float | None = None
    internal_value_unit: str = ""


class JudgmentActionExecutionEnvelope(BaseModel):
    """Structured result of the exact-target Judgment action executor."""

    hypothesis_id: str
    target_before: str
    epistemic_operation: EpistemicOperation = EpistemicOperation.NO_SAFE_OPERATION
    replacement_text: str = ""
    executed: bool = False
    skip_reason: str = ""
    assertions_added: list[str] = Field(default_factory=list)
    used_citation_ids: list[str] = Field(default_factory=list)


class RewritePlanEntry(BaseModel):
    """One substantive change planned before prose generation.

    The plan describes meaning instead of prescribing an exact replacement
    string.  The writer therefore remains free to produce fluent prose while
    the Action and Evidence ownership stays auditable.
    """

    action_id: str
    target_text: str = ""
    defect: str
    revision_goal: str
    required_content: list[str] = Field(default_factory=list)
    evidence_claim_ids: list[str] = Field(default_factory=list)
    structured_result_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    preserve_points: list[str] = Field(default_factory=list)
    full_paragraph_rewrite: bool = False


class RewritePlanEnvelope(BaseModel):
    """Structured output of the reasoning-heavy Rewrite planning call."""

    paragraph_id: str
    entries: list[RewritePlanEntry] = Field(default_factory=list)
    plan_summary: str = ""
    no_revision_reason: str = ""


class RewriteWriteEnvelope(BaseModel):
    """Complete paragraph emitted by the writing call plus its audit claims."""

    proposed_text: str = ""
    applied_action_ids: list[str] = Field(default_factory=list)
    applied_claim_ids: list[str] = Field(default_factory=list)
    applied_structured_result_ids: list[str] = Field(default_factory=list)
    applied_source_ids: list[str] = Field(default_factory=list)
    change_summary: str = ""


class ParagraphRewritePlan(BaseModel):
    """One paragraph's complete verdict-aware rewrite contract."""

    paragraph_id: str
    paragraph_role: ParagraphRole = ParagraphRole.UNKNOWN
    primary_mode: RewriteMode
    rewrite_modes: list[RewriteMode] = Field(default_factory=list)
    claim_directions: list[ClaimDirection] = Field(default_factory=list)
    forward_item_ids: list[str] = Field(default_factory=list)
    reverse_hypothesis_ids: list[str] = Field(default_factory=list)
    positive_citation_ids: list[str] = Field(default_factory=list)
    negative_citation_ids: list[str] = Field(default_factory=list)
    conflicting_citation_ids: list[str] = Field(default_factory=list)
    related_citation_ids: list[str] = Field(default_factory=list)
    action_units: list[RewriteActionUnit] = Field(default_factory=list)
    action_order: list[str] = Field(default_factory=list)
    preapplied_action_ids: list[str] = Field(default_factory=list)
    preapplied_materializations: list[dict[str, str]] = Field(default_factory=list)
    protected_content: list[str] = Field(default_factory=list)
    structure_locks: list[str] = Field(default_factory=list)
    rejected_hypothesis_ids: list[str] = Field(default_factory=list)
    allowed_assertions: list[str] = Field(default_factory=list)
    forbidden_assertions: list[str] = Field(default_factory=list)
    trigger_reasons: list[str] = Field(default_factory=list)
    certainty_level: RewriteCertainty = RewriteCertainty.LOW
    diagnosis: list[str] = Field(default_factory=list)
    forward_decisions: list[dict[str, object]] = Field(default_factory=list)
    reverse_decisions: list[dict[str, object]] = Field(default_factory=list)
    supported_evidence: list[str] = Field(default_factory=list)
    refuting_evidence: list[str] = Field(default_factory=list)
    conflicting_evidence: list[str] = Field(default_factory=list)
    citation_map: dict[str, dict[str, str]] = Field(default_factory=dict)
    claim_evidence_map: dict[str, dict[str, object]] = Field(default_factory=dict)
    selected_actions: dict[str, str] = Field(default_factory=dict)
    evidence_requirements: dict[str, str] = Field(default_factory=dict)
    protected_assertions: list[dict[str, object]] = Field(default_factory=list)
    authorized_corrections: list[str] = Field(default_factory=list)
    retry_candidate: str = ""
    retry_violations: list[str] = Field(default_factory=list)
    prompt_variant: str = "FULL"
    primary_claim_type: ClaimType = ClaimType.DESCRIPTIVE_CONTENT
    primary_policy: RewritePolicy = RewritePolicy.NO_OP
    primary_execution_kind: RewriteExecutionKind = RewriteExecutionKind.PRESERVE_EXACT


class RewriteMetadata(BaseModel):
    """Product/audit metadata for one generated paragraph rewrite."""

    paragraph_id: str
    rewrite_type: str
    diagnosis_title: str = ""
    diagnosis_content: str = ""
    revision_reason_plan: str = ""
    revision_basis: str = ""
    applied_change_summary: str = ""
    applied_change_summary_fallback: bool = False
    applied_action_ids: list[str] = Field(default_factory=list)
    uncompleted_action_ids: list[str] = Field(default_factory=list)
    action_materializations: list[dict[str, str]] = Field(default_factory=list)
    claim_materializations: list[dict[str, str]] = Field(default_factory=list)
    rewrite_self_check: dict[str, bool] = Field(default_factory=dict)
    validation_route: ValidationRoute = ValidationRoute.ACCEPT
    initial_validation_route: ValidationRoute = ValidationRoute.ACCEPT
    repair_reason_codes: list[str] = Field(default_factory=list)
    repair_action_ids: list[str] = Field(default_factory=list)
    repair_origin_task_ids: list[str] = Field(default_factory=list)
    rewrite_repair_attempt_count: int = 0
    evidence_repair_attempt_count: int = 0
    hypothesis_ids: list[str] = Field(default_factory=list)
    diagnosis_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    structured_result_ids: list[str] = Field(default_factory=list)
    argument_ids: list[str] = Field(default_factory=list)
    decision_reason: str = ""
    rewrite_mode: RewriteMode | None = None
    claim_directions: list[ClaimDirection] = Field(default_factory=list)
    negative_source_ids: list[str] = Field(default_factory=list)
    conflicting_source_ids: list[str] = Field(default_factory=list)
    related_source_ids: list[str] = Field(default_factory=list)
    skipped_hypothesis_ids: list[str] = Field(default_factory=list)
    hypothesis_skip_reasons: dict[str, str] = Field(default_factory=dict)
    rejected_hypothesis_ids: list[str] = Field(default_factory=list)
    quality_status: str = "PASSED"
    quality_grade: str = "SUBSTANTIVE"
    quality_violations: list[str] = Field(default_factory=list)
    assertions_added: list[str] = Field(default_factory=list)
    assertion_citation_map: dict[str, list[str]] = Field(default_factory=dict)
    protected_assertion_ids: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    claim_type: ClaimType = ClaimType.DESCRIPTIVE_CONTENT
    rewrite_policy: RewritePolicy = RewritePolicy.NO_OP
    rewrite_execution_kind: RewriteExecutionKind = RewriteExecutionKind.PRESERVE_EXACT
    search_rewrite_type: str = ""
    source_urls: list[str] = Field(default_factory=list)
    evidence_type: str = ""
    source_confidence: str = ""
    direct_decision_source: str = ""
    semantic_contract: SemanticRevisionContract | None = None
    verified_reason: str = ""
    verified_basis: str = ""
    actual_diff_atoms: list[dict[str, object]] = Field(default_factory=list)
    citation_materializations: list[dict[str, str]] = Field(default_factory=list)


class RewriteLoopOutcome(BaseModel):
    """rewrite_loop 节点写回 state 的产出：提议重写表 + per-段失败日志。

    ``proposed_rewrites`` 仅含**资格通过且 LLM 成功提议**的段（``paragraph_id → 提议文本``），
    写回 ``proposed_rewrites`` channel（单写者=rewrite_loop、读者=hitl2）。``errors`` 为
    per-段 LLM 抛错日志（``[rewrite_loop] {pid}: ExcType: msg``），由 build 闭包并入
    ``errors`` channel——rewrite_loop **不碰 ``argument_tree``**（新流程按段/文本工作，
    与 argument 的 ``status`` / ``merge_decision`` 解耦；``argument_tree`` 在 judgment 之后
    仍是 judgment 唯一写者）。
    """

    proposed_rewrites: dict[str, str] = Field(default_factory=dict)
    rewrite_metadata: dict[str, RewriteMetadata] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    paragraph_count: int = 0
    argument_count: int = 0
    hypothesis_count: int = 0
    reverse_item_count: int = 0
    task_decision_count: int = 0
    hypothesis_decision_count: int = 0
    supported_decision_count: int = 0
    refuted_decision_count: int = 0
    conflict_decision_count: int = 0
    inconclusive_decision_count: int = 0
    supporting_citation_id_count: int = 0
    mapped_source_count: int = 0
    admitted_citation_count: int = 0
    supported_hypothesis_count: int = 0
    supported_hypothesis_count_after_apply: int = 0
    pending_hypothesis_count: int = 0
    pending_hypothesis_count_after_apply: int = 0
    refuted_hypothesis_count: int = 0
    refuted_hypothesis_count_after_apply: int = 0
    doubtful_hypothesis_count: int = 0
    doubtful_hypothesis_count_after_apply: int = 0
    rewritable_merge_action_count: int = 0
    replace_merge_action_count: int = 0
    rewrite_merge_action_count: int = 0
    supplement_merge_action_count: int = 0
    keep_merge_action_count: int = 0
    conflict_merge_action_count: int = 0
    activated_hypothesis_count: int = 0
    eligible_hypothesis_count: int = 0
    eligible_paragraph_count: int = 0
    llm_call_count: int = 0
    rewrite_llm_call_count: int = 0
    generated_rewrite_count: int = 0
    evidence_backed_rewrite_count: int = 0
    safe_editorial_rewrite_count: int = 0
    safe_rewrite_llm_call_count: int = 0
    safe_generated_rewrite_count: int = 0
    direct_rewrite_attempt_count: int = 0
    direct_rewrite_success_count: int = 0
    direct_rewrite_failure_count: int = 0
    unified_rewrite_candidate_count: int = 0
    unified_rewrite_first_pass_success_count: int = 0
    unified_rewrite_repair_call_count: int = 0
    unified_rewrite_repair_success_count: int = 0
    safe_candidate_paragraph_count: int = 0
    skipped_paragraph_count: int = 0
    blocked_reason_counts: dict[str, int] = Field(default_factory=dict)
    empty_generation_paragraph_ids: list[str] = Field(default_factory=list)
    empty_generation_count: int = 0
    retry_attempted_paragraph_ids: list[str] = Field(default_factory=list)
    failed_paragraph_ids: list[str] = Field(default_factory=list)
    fallback_generated_paragraph_ids: list[str] = Field(default_factory=list)
    failure_reasons: dict[str, str] = Field(default_factory=dict)
    evidence_backed_rewrite_ms: int = 0
    safe_editorial_rewrite_ms: int = 0
    chain_failed: bool = False
    chain_failure_reason: str | None = None
    content_paragraph_count: int = 0
    planned_paragraph_count: int = 0
    rewrite_candidate_paragraph_count: int = 0
    substantive_rewrite_count: int = 0
    editorial_minor_count: int = 0
    no_op_rewrite_count: int = 0
    failed_rewrite_count: int = 0
    returned_text_count: int = 0
    quality_retry_count: int = 0
    initial_generation_rejected_count: int = 0
    deterministic_structural_count: int = 0
    deterministic_minor_count: int = 0
    fallback_attempted_count: int = 0
    fallback_substantive_count: int = 0
    fallback_minor_count: int = 0
    audited_skip_count: int = 0
    final_failed_count: int = 0
    quality_failure_counts: dict[str, int] = Field(default_factory=dict)
    rewritten_paragraph_count: int = 0
    paragraph_rewrite_rate: float = 0.0
    rewrite_mode_counts: dict[str, int] = Field(default_factory=dict)
    claim_direction_counts: dict[str, int] = Field(default_factory=dict)
    correction_rewrite_count: int = 0
    balanced_rewrite_count: int = 0
    cautious_rewrite_count: int = 0
    editorial_rewrite_count: int = 0
    rejected_hypothesis_constraint_count: int = 0
    total_paragraph_count: int = 0
    diagnosed_paragraph_count: int = 0
    rewrite_coverage_rate: float = 0.0
    forward_verdict_counts: dict[str, int] = Field(default_factory=dict)
    reverse_verdict_counts: dict[str, int] = Field(default_factory=dict)
    forward_refuted_correction_count: int = 0
    inconclusive_cautious_count: int = 0
    no_evidence_editorial_count: int = 0
    no_rewrite_reasons: dict[str, str] = Field(default_factory=dict)
    generated_external_hypothesis_count: int = 0
    generated_internal_hypothesis_count: int = 0
    generated_hypothesis_count: int = 0
    generated_hypothesis_paragraph_count: int = 0
    searched_hypothesis_count: int = 0
    internally_verified_hypothesis_count: int = 0
    judged_hypothesis_count: int = 0
    actionable_hypothesis_count: int = 0
    decision_actionable_hypothesis_count: int = 0
    decision_action_rate: float = 0.0
    applied_hypothesis_count: int = 0
    applied_external_hypothesis_count: int = 0
    applied_internal_hypothesis_count: int = 0
    hypothesis_action_rate: float = 0.0
    external_hypothesis_action_rate: float = 0.0
    internal_hypothesis_action_rate: float = 0.0
    external_decision_action_rate: float = 0.0
    internal_decision_action_rate: float = 0.0
    hypothesis_driven_rewrite_paragraph_count: int = 0
    hypothesis_paragraph_coverage: float = 0.0
    hypothesis_content_coverage: float = 0.0
    substantive_without_hypothesis_count: int = 0
    action_executor_call_count: int = 0
    action_executor_success_count: int = 0
    primary_external_hypothesis_count: int = 0
    primary_hypothesis_count: int = 0
    alternative_external_hypothesis_count: int = 0
    searched_primary_hypothesis_count: int = 0
    judged_primary_hypothesis_count: int = 0
    inconclusive_hypothesis_count: int = 0
    inconclusive_rewrite_attempt_count: int = 0
    inconclusive_action_executor_call_count: int = 0
    inconclusive_action_executor_success_count: int = 0
    inconclusive_quality_pass_count: int = 0
    inconclusive_quality_reject_count: int = 0
    inconclusive_quality_rejection_reasons: dict[str, int] = Field(default_factory=dict)
    related_citation_count: int = 0
    executed_hypothesis_count: int = 0
    skipped_hypothesis_count: int = 0
    acceptance_target_met: bool = True
    acceptance_failures: list[str] = Field(default_factory=list)
    primary_eligible_paragraph_count: int = 0
    primary_covered_paragraph_count: int = 0
    primary_uncovered_paragraph_count: int = 0
    primary_uncovered_paragraph_ids: list[str] = Field(default_factory=list)
    primary_uncovered_reasons: dict[str, str] = Field(default_factory=dict)
    primary_hypothesis_coverage_rate: float = 0.0
    inconclusive_rewrite_attempt_rate: float = 0.0
    inconclusive_action_executor_success_rate: float = 0.0
    inconclusive_quality_pass_rate: float = 0.0
    epistemic_shift_detected_count: int = 0
    only_degree_word_change_reject_count: int = 0
    target_not_found_count: int = 0
    target_not_unique_count: int = 0
    protected_assertion_violation_count: int = 0
    unsupported_assertion_count: int = 0
    executed_primary_hypothesis_count: int = 0
    executed_primary_hypothesis_rate: float = 0.0
    hypothesis_driven_full_coverage_rate: float = 0.0
    hypothesis_driven_content_coverage_rate: float = 0.0
    claim_type_counts: dict[str, int] = Field(default_factory=dict)
    claim_type_classification_failure_count: int = 0
    policy_counts: dict[str, int] = Field(default_factory=dict)
    policy_attempt_counts: dict[str, int] = Field(default_factory=dict)
    policy_success_counts: dict[str, int] = Field(default_factory=dict)
    policy_rejection_counts: dict[str, int] = Field(default_factory=dict)
    policy_rejection_reasons: dict[str, dict[str, int]] = Field(default_factory=dict)
    normative_strength_weakened_reject_count: int = 0
    configuration_value_changed_reject_count: int = 0
    form_field_changed_reject_count: int = 0
    metadata_changed_reject_count: int = 0
    internal_calculation_count: int = 0
    internal_calculation_consistent_count: int = 0
    internal_calculation_inconsistent_count: int = 0
    internal_calculation_uncomputable_count: int = 0
    paragraph_consistency_check_count: int = 0
    paragraph_consistency_failure_count: int = 0
    grammar_punctuation_reject_count: int = 0
    modality_conflict_reject_count: int = 0
    actionable_primary_hypothesis_count: int = 0
    safe_rewrite_attempt_count: int = 0
    policy_preserve_count: int = 0
    policy_no_op_count: int = 0
    preserve_exact_count: int = 0
    semantic_locked_rewrite_count: int = 0
    external_evidence_rewrite_count: int = 0
    web_citation_grounded_hypothesis_count: int = 0
    web_citation_grounded_rewrite_count: int = 0
    web_citation_to_rewrite_rate: float = 0.0
    document_constrained_rewrite_count: int = 0
    internal_calculation_rewrite_count: int = 0
    safe_rewrite_limit_reached: bool = False
    target_not_reached_reason: str = ""


# --------------------------------------------------------------------------- #
# LLM seam + 离线桩（provider-free，供单测）
# --------------------------------------------------------------------------- #


class RewriteLlmClient(Protocol):
    """逐段重写提议 LLM seam。

    - :meth:`propose_rewrite`：吃单段输入（``paragraph_id`` + ``paragraph_summary`` +
      该段 ``original_content``（段落聚合根单份原文，T-02 取代逐节点 ``Argument.content``）+
      段内 ``Argument``（含 ``candidate_hypotheses``）+ 段聚合 ``citations`` + 贯穿背景
      ``session_context`` / ``query_time_range`` + 链式承接 ``prev_paragraph_text``），
      产该段提议重写文本。返回 ``None`` /
      空串 = 该段不提议（hitl2 见无提议 → 逐字节拷回原文）。

      ``prev_paragraph_text`` 为子智能体契约参数（主图不可见）：链式承接上一段在终稿里的
      真实文本（上一触达段的重写产出 / 上一未触达段的 ``original_content``），首段为 ``None``
      （S1 薄路径恒 ``None``；链式多段承接见 S2）。真实适配器据此构造连贯重写 prompt，
      但参数本身不进主图 / manifest（``partial(propose_rewrites, llm=...)`` 闭包不感知）。

    真实适配器只把 ``paragraph_summary`` + 段 ``original_content`` + argument
    ``argument_type`` + 假说 ``text`` / ``relation`` + citation 片段 + 背景喂 LLM（输入压缩
    铁律，PRD §7）；**不回灌** ``status`` / ``argument_weight`` / ``parent_id`` /
    ``children_ids`` / ``issue_tags`` / ``merge_decision``——这些不进 prompt。本 seam 不绑任何
    provider。T-04：``Argument`` 不存原文字段，段原文取自 ``ParagraphRecord.original_content``。
    """

    def plan_rewrite(
        self,
        *,
        paragraph: object,
        decision: object,
        sources: list[Source],
        session_context: SessionContext,
    ) -> RewritePlanEnvelope | None: ...

    def write_rewrite(
        self,
        *,
        paragraph: object,
        decision: object,
        rewrite_plan: RewritePlanEnvelope,
        sources: list[Source],
        session_context: SessionContext,
    ) -> RewriteWriteEnvelope | None: ...

    def review_rewrite(
        self,
        *,
        paragraph: object,
        decision: object,
        rewrite_plan: RewritePlanEnvelope,
        draft: RewriteWriteEnvelope,
        sources: list[Source],
        session_context: SessionContext,
    ) -> RewriteWriteEnvelope | None: ...

    def propose_rewrite(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str] | None = None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None: ...

    def propose_safe_editorial(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        diagnosis: str,
        decision_reason: str,
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None: ...

    def execute_judgment_action(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str] | None = None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> JudgmentActionExecutionEnvelope | None: ...

    def propose_user_instruction(
        self,
        paragraph_id: str,
        original_content: str,
        comment: str,
        quotes: list[str],
    ) -> str | None: ...

    def rewrite_paragraph(
        self,
        *,
        paragraph: object,
        decision: object,
        sources: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        rewrite_plan: ParagraphRewritePlan | None = None,
        repair_request: RewriteRepairRequest | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class RewriteLlmCall:
    """单次 ``propose_rewrite`` 调用的 spy 快照（``FakeRewriteLlmClient.calls`` 元素）。

    逐字段记录 seam 收到的入参，供链式承接 / 触达判定回归断言（S1：``prev_paragraph_text
    is None``；S2：``prev_paragraph_text`` == 上一段终稿文本）。``arguments`` / ``citations``
    为调用方传入的快照引用（agent 端已 ``model_copy`` / ``list(...)`` 隔离，原样留存即可）。
    """

    paragraph_id: str
    paragraph_summary: str
    original_content: str
    arguments: list[Argument]
    citations: list[Source]
    session_context: SessionContext
    query_time_range: TimeRange
    prev_paragraph_text: str | None
    decision_reasons: dict[str, str]
    rewrite_plan: ParagraphRewritePlan | None


@dataclass(frozen=True)
class SafeEditorialLlmCall:
    paragraph_id: str
    paragraph_summary: str
    original_content: str
    arguments: list[Argument]
    diagnosis: str
    decision_reason: str
    session_context: SessionContext
    query_time_range: TimeRange
    prev_paragraph_text: str | None
    rewrite_plan: ParagraphRewritePlan | None = None


class FakeRewriteLlmClient:
    """离线逐段重写 LLM 桩。provider-free、确定（供单测）。

    - ``propose_factory``：``callable(paragraph_id, paragraph_summary, original_content,
      arguments, citations, session_context, query_time_range) -> str | None``，可据段输入
      动态决策（亦供 T-02 spy 断言「改写 seam 收到该段 original_content」回归锁）。工厂
      不收 ``prev_paragraph_text``——链式承接断言经 ``calls`` spy 落地，与返回值决策解耦。
    - 无 → 返回 ``None``（不提议；桩路径无触达段 → 永不被调 → ``proposed_rewrites={}``
      → 字节一致）。
    - ``calls``：每次 ``propose_rewrite`` 收到的入参快照（含 ``prev_paragraph_text`` 与段
      上下文），按调用顺序追加——供 S1/S2 spy 断言。无调用时为空。
    """

    def __init__(
        self,
        *,
        propose_factory: Callable[
            [str, str, str, list[Argument], list[Source], SessionContext, TimeRange],
            str | None,
        ]
        | None = None,
        safe_propose_factory: Callable[
            [str, str, str, list[Argument], str, str, SessionContext, TimeRange],
            str | None,
        ]
        | None = None,
        user_instruction_factory: Callable[
            [str, str, str, list[str]], str | None
        ]
        | None = None,
    ) -> None:
        self._propose_factory = propose_factory
        self._safe_propose_factory = safe_propose_factory
        self._user_instruction_factory = user_instruction_factory
        self.calls: list[RewriteLlmCall] = []
        self.safe_calls: list[SafeEditorialLlmCall] = []

    def propose_user_instruction(
        self,
        paragraph_id: str,
        original_content: str,
        comment: str,
        quotes: list[str],
    ) -> str | None:
        if self._user_instruction_factory is None:
            return None
        return self._user_instruction_factory(
            paragraph_id,
            original_content,
            comment,
            list(quotes),
        )

    def propose_rewrite(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str] | None = None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None:
        decision_reasons = dict(decision_reasons or {})
        self.calls.append(
            RewriteLlmCall(
                paragraph_id=paragraph_id,
                paragraph_summary=paragraph_summary,
                original_content=original_content,
                arguments=arguments,
                citations=citations,
                session_context=session_context,
                query_time_range=query_time_range,
                prev_paragraph_text=prev_paragraph_text,
                decision_reasons=decision_reasons,
                rewrite_plan=rewrite_plan,
            )
        )
        if self._propose_factory is not None:
            return self._propose_factory(
                paragraph_id,
                paragraph_summary,
                original_content,
                arguments,
                citations,
                session_context,
                query_time_range,
            )
        return None

    def propose_safe_editorial(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        diagnosis: str,
        decision_reason: str,
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None:
        self.safe_calls.append(
            SafeEditorialLlmCall(
                paragraph_id=paragraph_id,
                paragraph_summary=paragraph_summary,
                original_content=original_content,
                arguments=arguments,
                diagnosis=diagnosis,
                decision_reason=decision_reason,
                session_context=session_context,
                query_time_range=query_time_range,
                prev_paragraph_text=prev_paragraph_text,
                rewrite_plan=rewrite_plan,
            )
        )
        if self._safe_propose_factory is not None:
            return self._safe_propose_factory(
                paragraph_id,
                paragraph_summary,
                original_content,
                arguments,
                diagnosis,
                decision_reason,
                session_context,
                query_time_range,
            )
        return None

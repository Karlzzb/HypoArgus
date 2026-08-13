"""Typed public contract for the talent-program revision V1 API.

V10 exposes every parsed paragraph plus complete outline/linkage at the existing
HITL-2 pause as ``RESULT_READY``. The V1 runner never auto-confirms rewrites.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from domain import ProgramContext


class RevisionJobStatus(StrEnum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    RESULT_READY = "RESULT_READY"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RevisionJobType(StrEnum):
    FULL_DOCUMENT_REVISION = "FULL_DOCUMENT_REVISION"
    SINGLE_PARAGRAPH_REVISION = "SINGLE_PARAGRAPH_REVISION"


class BusinessStageCode(StrEnum):
    # Full-document workflow (10 user-facing stages).
    DOCUMENT_PARSE = "DOCUMENT_PARSE"
    CHAPTER_RECOGNITION = "CHAPTER_RECOGNITION"
    SOURCE_LOCATION_CHECK = "SOURCE_LOCATION_CHECK"
    CONTENT_SEGMENTATION = "CONTENT_SEGMENTATION"
    CONTENT_ALIGNMENT = "CONTENT_ALIGNMENT"
    STRUCTURE_VALIDATION = "STRUCTURE_VALIDATION"
    CLAIM_EXTRACTION = "CLAIM_EXTRACTION"
    SOURCE_RETRIEVAL = "SOURCE_RETRIEVAL"
    EVIDENCE_AND_REWRITE = "EVIDENCE_AND_REWRITE"
    RESULT_VALIDATION = "RESULT_VALIDATION"

    # Single-paragraph-only stages.
    PARAGRAPH_LOAD = "PARAGRAPH_LOAD"
    EVIDENCE_JUDGMENT = "EVIDENCE_JUDGMENT"
    PARAGRAPH_REWRITE = "PARAGRAPH_REWRITE"

    # Legacy V10 values retained so historical jobs can still be recovered.
    STRUCTURE_ANALYSIS = "STRUCTURE_ANALYSIS"
    COMPLIANCE_CHECK = "COMPLIANCE_CHECK"
    FULL_DIAGNOSIS = "FULL_DIAGNOSIS"


class DiagnosisStatus(StrEnum):
    PASS = "PASS"
    OPTIMIZE = "OPTIMIZE"
    FIX = "FIX"


class FindingType(StrEnum):
    STRENGTH = "STRENGTH"
    OPTIMIZATION = "OPTIMIZATION"
    PROBLEM = "PROBLEM"


class RevisionAction(StrEnum):
    REPLACE = "REPLACE"
    INSERT = "INSERT"
    DELETE = "DELETE"


class RewriteType(StrEnum):
    EVIDENCE_BACKED = "EVIDENCE_BACKED"
    JUDGMENT_DRIVEN = "JUDGMENT_DRIVEN"
    DOCUMENT_INTERNAL = "DOCUMENT_INTERNAL"
    SAFE_EDITORIAL = "SAFE_EDITORIAL"  # backward-compatible single-paragraph API
    USER_INSTRUCTION = "USER_INSTRUCTION"


class ParagraphType(StrEnum):
    PARAGRAPH = "PARAGRAPH"
    LIST = "LIST"
    TABLE = "TABLE"
    IMAGE = "IMAGE"
    HEADING = "HEADING"
    SECTION_BLOCK = "SECTION_BLOCK"
    OTHER = "OTHER"


class CreateRevisionJobResponse(BaseModel):
    job_id: str
    status: RevisionJobStatus


class RevisionJobStatusResponse(BaseModel):
    job_id: str
    status: RevisionJobStatus
    job_type: RevisionJobType
    workflow_code: str
    current_stage: BusinessStageCode | None = None
    progress: int = Field(default=0, ge=0, le=100)
    warning_count: int = 0
    error_count: int = 0
    created_at: datetime
    completed_at: datetime | None = None


class DiagnosisTag(BaseModel):
    code: str
    name: str = Field(max_length=12)


class OutlineSection(BaseModel):
    section_id: str
    parent_id: str | None = None
    level: int = Field(ge=1, le=6)
    title: str
    order: int = Field(ge=0)
    paragraph_ids: list[str] = Field(default_factory=list)
    status: DiagnosisStatus = DiagnosisStatus.PASS
    diagnosis_count: int = 0


class ResultParagraph(BaseModel):
    """One lossless row for every parsed paragraph in document order."""

    paragraph_id: str
    section_id: str | None = None
    order: int = Field(ge=0)
    paragraph_type: ParagraphType
    original_content: str
    status: DiagnosisStatus = DiagnosisStatus.PASS
    diagnosis_ids: list[str] = Field(default_factory=list)
    revision_id: str | None = None
    proposed_content: str | None = None


class DiagnosisItem(BaseModel):
    diagnosis_id: str
    section_id: str | None = None
    paragraph_id: str
    argument_id: str | None = None
    hypothesis_id: str | None = None
    diagnosis_origin: str = "ARGUMENT"
    target_text: str
    finding_type: FindingType
    tag: DiagnosisTag
    status: DiagnosisStatus
    status_name: str
    title: str = Field(max_length=40)
    content: str = Field(max_length=300)
    effective_verdict: str
    confidence: float = Field(ge=0, le=1)
    source_ids: list[str] = Field(default_factory=list)
    related_source_ids: list[str] = Field(default_factory=list)
    revision_id: str | None = None


class RevisionChange(BaseModel):
    """One user-visible change copied from ``paragraph_rewrite-plan``.

    ``source_ids`` contains only the evidence explicitly bound by this Plan
    entry.  Candidate sources that were merely retrieved are not revisions.
    """

    original_span: str
    proposed_span: str
    defect: str = ""
    action: str = ""
    evidence_kind: str = ""
    delta_fact: str = ""
    source_ids: list[str] = Field(default_factory=list)


class RevisionSuggestion(BaseModel):
    revision_id: str
    section_id: str | None = None
    paragraph_id: str
    hypothesis_id: str | None = None
    rewrite_type: RewriteType
    action: RevisionAction
    target: str
    original_text: str
    proposed_text: str
    reason: str
    basis: str
    source_ids: list[str] = Field(default_factory=list)
    related_source_ids: list[str] = Field(default_factory=list)
    structured_result_ids: list[str] = Field(default_factory=list)
    changes: list[RevisionChange] = Field(default_factory=list)


class EvidenceSource(BaseModel):
    source_id: str
    source_type: str
    admission_status: str
    title: str | None = None
    url: str | None = None
    snippet: str
    file_id: str | None = None
    chunk_id: str | None = None
    structured_result_id: str | None = None


class StructuredSnapshotResult(BaseModel):
    """Redis snapshot created by a successful Structured Query execution."""

    structured_result_id: str
    redis_key: str
    task_id: str | None = None
    paragraph_id: str
    task_ids: list[str] = Field(default_factory=list)
    scenario_key: str
    tool_name: str = ""
    status: str = "SUCCESS"
    query_summary: str = ""
    result_summary: str = ""
    summary: str = ""
    data_type: str
    row_count: int = 0
    column_count: int = 0
    page_size: int = 100
    page_count: int = 0


class ResultWarning(BaseModel):
    code: str
    message: str
    stage: BusinessStageCode = BusinessStageCode.FULL_DIAGNOSIS
    paragraph_ids: list[str] = Field(default_factory=list)
    # Semantic closure failures are grouped by paragraph/action and therefore
    # legitimately contain nested JSON objects, not only flat scalar values.
    details: dict[str, object] = Field(default_factory=dict)


class ResultSummary(BaseModel):
    paragraph_count: int = 0
    diagnosis_count: int = 0
    pass_diagnosis_count: int = 0
    actionable_diagnosis_count: int = 0
    affected_paragraph_count: int = 0
    revision_count: int = 0
    warning_count: int = 0
    generic_diagnosis_fallback_count: int = 0
    generic_revision_reason_fallback_count: int = 0
    generic_revision_basis_fallback_count: int = 0
    internal_claim_count: int = 0
    external_search_task_count: int = 0
    ai_search_call_count: int = 0
    ai_search_success_count: int = 0
    ai_search_failure_count: int = 0
    web_search_call_count: int = 0
    web_search_success_count: int = 0
    structured_scene_llm_call_count: int = 0
    structured_tool_call_count: int = 0
    structured_provisional_count: int = 0
    structured_judgment_selected_count: int = 0
    structured_redis_write_attempt_count: int = 0
    structured_redis_write_success_count: int = 0
    structured_redis_write_failure_count: int = 0
    structured_final_snapshot_count: int = 0
    structured_revision_reference_count: int = 0
    structured_snapshot_count: int = 0
    structured_no_match_count: int = 0
    structured_no_data_count: int = 0
    judgment_decision_count: int = 0
    judgment_keep_count: int = 0
    judgment_rewrite_count: int = 0
    judgment_contract_rejected_count: int = 0
    actionable_internal_item_count: int = 0
    actionable_external_item_count: int = 0
    actionable_item_to_rewrite_paragraph_count: int = 0
    judgment_actionable_item_drop_count: int = 0
    rewrite_call_count: int = 0
    rewrite_success_count: int = 0
    rewrite_validation_rejection_count: int = 0
    title_removed_rejection_count: int = 0
    excessive_deletion_rejection_count: int = 0
    core_content_dropped_rejection_count: int = 0
    protected_value_changed_rejection_count: int = 0
    stricter_local_requirement_weakened_rejection_count: int = 0
    unsupported_numeric_addition_rejection_count: int = 0
    unsupported_external_fact_rejection_count: int = 0
    unsupported_course_content_rejection_count: int = 0
    normative_strength_changed_rejection_count: int = 0
    insubstantive_rewrite_rejection_count: int = 0
    text_mode_job_count: int = 0
    text_mode_missing_scheme_metadata_count: int = 0
    user_prompt_present_count: int = 0
    web_source_count_before_blacklist: int = 0
    web_source_count_after_blacklist: int = 0
    web_source_blacklist_rejection_count: int = 0
    web_source_blacklist_rejection_by_reason: dict[str, int] = Field(default_factory=dict)
    blacklisted_source_rejection_count: int = 0
    source_applicability_rejection_count: int = 0
    source_applicability_rejection_by_reason: dict[str, int] = Field(default_factory=dict)
    internal_claim_rewrite_count: int = 0
    judgment_ms: int = 0
    rewrite_ms: int = 0
    parallel_retrieval_ms: int = 0
    total_ms: int = 0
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
    hypothesis_driven_rewrite_paragraph_count: int = 0
    hypothesis_paragraph_coverage: float = 0.0
    hypothesis_content_coverage: float = 0.0
    substantive_without_hypothesis_count: int = 0
    substantive_rewrite_count: int = 0
    rewrite_coverage_rate: float = 0.0
    claim_type_counts: dict[str, int] = Field(default_factory=dict)
    claim_type_classification_failure_count: int = 0
    policy_counts: dict[str, int] = Field(default_factory=dict)
    policy_attempt_counts: dict[str, int] = Field(default_factory=dict)
    policy_success_counts: dict[str, int] = Field(default_factory=dict)
    policy_rejection_counts: dict[str, int] = Field(default_factory=dict)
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
    actionable_primary_hypothesis_count: int = 0
    primary_hypothesis_count: int = 0
    safe_rewrite_attempt_count: int = 0
    rewrite_llm_call_count: int = 0
    rewrite_plan_call_count: int = 0
    rewrite_write_call_count: int = 0
    rewrite_review_call_count: int = 0
    rewrite_review_change_count: int = 0
    rewrite_review_failure_count: int = 0
    action_executor_call_count: int = 0
    unified_rewrite_candidate_count: int = 0
    unified_rewrite_first_pass_success_count: int = 0
    unified_rewrite_first_pass_success_rate: float = 0.0
    unified_rewrite_repair_call_count: int = 0
    unified_rewrite_repair_success_count: int = 0
    policy_preserve_count: int = 0
    preserve_exact_count: int = 0
    semantic_locked_rewrite_count: int = 0
    external_evidence_rewrite_count: int = 0
    web_citation_grounded_hypothesis_count: int = 0
    web_citation_grounded_rewrite_count: int = 0
    web_citation_to_rewrite_rate: float = 0.0
    planned_revision_count: int = 0
    accepted_revision_count: int = 0
    failed_revision_count: int = 0
    rewrite_result_drop_count: int = 0
    rewrite_zero_drop_invariant_violation_count: int = 0
    external_task_planned_count: int = 0
    external_task_grounded_count: int = 0
    external_task_resolved_count: int = 0
    external_task_drop_count: int = 0
    diagnosis_contract_count: int = 0
    diagnosis_satisfied_count: int = 0
    unplanned_diff_count: int = 0
    citation_obligation_count: int = 0
    citation_materialized_count: int = 0
    claim_materialization_required_count: int = 0
    claim_materialization_success_count: int = 0
    claim_materialization_failure_count: int = 0
    citation_materialization_required_count: int = 0
    citation_materialization_success_count: int = 0
    citation_materialization_failure_count: int = 0
    external_factual_revision_missing_url_after_final: int = 0
    rewrite_v1_call_count: int = 0
    rewrite_v1_accept_count: int = 0
    rewrite_repair_call_count: int = 0
    rewrite_repair_success_count: int = 0
    rewrite_repair_failure_count: int = 0
    validator_pass_count: int = 0
    validator_accept_with_warning_count: int = 0
    validator_hard_failure_count: int = 0
    validator_soft_defect_count: int = 0
    span_overlap_detected_count: int = 0
    span_overlap_merged_count: int = 0
    span_overlap_unresolved_count: int = 0
    required_effect_missing_after_final: int = 0
    hard_protected_fact_violation_after_final: int = 0
    hard_unplanned_fact_diff_after_final: int = 0
    external_claim_required_but_not_materialized_after_final: int = 0
    reason_final_diff_mismatch_count: int = 0
    basis_unused_source_count: int = 0
    exact_fix_revision_count: int = 0
    minor_editorial_revision_count: int = 0
    substantive_internal_revision_count: int = 0
    substantive_evidence_revision_count: int = 0
    substantive_structure_revision_count: int = 0
    preservation_contract_count: int = 0
    preservation_contract_satisfied_count: int = 0
    document_constrained_rewrite_count: int = 0
    internal_calculation_rewrite_count: int = 0
    safe_rewrite_limit_reached: bool = False
    target_not_reached_reason: str = ""


class RevisionJobResult(BaseModel):
    job_id: str
    status: RevisionJobStatus
    scheme: ProgramContext
    diagnosed_at: datetime
    summary: ResultSummary
    timings_ms: dict[str, int] = Field(default_factory=dict)
    outline: list[OutlineSection] = Field(default_factory=list)
    paragraphs: list[ResultParagraph] = Field(default_factory=list)
    diagnoses: list[DiagnosisItem] = Field(default_factory=list)
    revisions: list[RevisionSuggestion] = Field(default_factory=list)
    sources: list[EvidenceSource] = Field(default_factory=list)
    structured_snapshots: list[StructuredSnapshotResult] = Field(default_factory=list)
    warnings: list[ResultWarning] = Field(default_factory=list)


__all__ = [
    "BusinessStageCode",
    "CreateRevisionJobResponse",
    "DiagnosisItem",
    "DiagnosisStatus",
    "DiagnosisTag",
    "EvidenceSource",
    "FindingType",
    "OutlineSection",
    "ParagraphType",
    "ResultParagraph",
    "ResultSummary",
    "ResultWarning",
    "RevisionAction",
    "RevisionChange",
    "RevisionJobResult",
    "RevisionJobStatus",
    "RevisionJobStatusResponse",
    "RevisionJobType",
    "RevisionSuggestion",
    "StructuredSnapshotResult",
    "RewriteType",
]

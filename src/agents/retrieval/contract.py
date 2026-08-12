"""检索 Agent 契约：retrieval 真实适配器 seam + runtime Protocol + 映射纯函数 + 离线 Fake 桩。

PRD §Q1/Q3/B1 把 vendored SearchAgent V12 作为真实检索 provider 接入 retrieval
seam（填 manifest 的 ``real=None`` 空位，与 judgment 同形管理）。本子包拆三模块（ADR-0014）：

- ``contract.py``（本文件）：注入 seam ``RetrievalRuntime`` Protocol + 映射纯函数
  :func:`map_citations` + payload 构造纯函数 :func:`build_search_agent_payload` + 离线
  :class:`FakeSearchAgentRuntime` + source_type→kind 映射表。纯函数 provider-free、确定、
  可独立单测（镜像 :mod:`agents.judgment.contract` 的拆分约定）。
- ``agent.py``：真实适配器编排 :func:`real_retrieval`（实现 :class:`agents.assembly.RetrievalFn`）+
  daemon worker loop + 延迟单例 proxy + :func:`build_real_retrieval`。

映射与 payload 纯函数刻意与 runtime 解耦——给定 ``SearchAgentOutputState`` 直接算
``dict[str, list[Source]]``、给定框架 state 输入直接算 ``SearchAgentInputState``，不触网、
不调 LLM，离线单测即覆盖（PRD §Testing「映射测」「不新增测试 seam」）。
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any, Protocol, cast

from pydantic import BaseModel, Field
from search_agent.evidence_retrieval.public_contracts import (
    CitationRecord,
    SearchAgentInputState,
    SearchAgentOutputState,
)
from search_agent.evidence_retrieval.schemas import (
    ArgumentContext,
    ForwardItem,
    ReverseItem,
)

from domain import (
    AISearchEvidenceBundle,
    Argument,
    ClaimDirection,
    ClaimProvenance,
    EvidenceAtomicClaimDecision,
    EvidenceDecision,
    EvidenceJudgmentMode,
    EvidenceRole,
    EvidenceVerdict,
    Hypothesis,
    HypothesisRelation,
    ParagraphRecord,
    SearchRewriteDecision,
    SearchRewriteType,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.retrieval import (
    RetrievalKind,
    Source,
    StructuredResultReference,
    redact_query,
)

__all__ = [
    "RetrievalRuntime",
    "FakeSearchAgentRuntime",
    "RetrievalDiagnostics",
    "RetrievalOutcome",
    "map_citations",
    "map_decisions",
    "map_retrieval_diagnostics",
    "build_search_agent_payload",
    "build_single_search_agent_payload",
    "SOURCE_TYPE_TO_KIND",
    "SearchRewriteJudgmentLlmClient",
    "FakeSearchRewriteJudgmentLlmClient",
]


# --------------------------------------------------------------------------- #
# 注入 seam：runtime Protocol（真实 = vendored SearchAgentRuntime；测试 = Fake）
# --------------------------------------------------------------------------- #


class RetrievalRuntime(Protocol):
    """真实检索后端的注入 seam（PRD §Q4）。

    生产实现：vendored ``SearchAgentRuntime``（Structured Intent 用 LLM、Evidence Judge
    确定性、loop-affine httpx/LLM client 由 daemon worker loop 承载）。``ainvoke`` 为 **async**——同步 ``RetrievalFn``
    经 :func:`asyncio.run_coroutine_threadsafe` 桥接、``NodeFn`` 同步签名不动。

    测试实现：:class:`FakeSearchAgentRuntime` 返回 canned 输出、不联网。seam 数 = 1
    （``RetrievalFn`` Protocol）；runtime 在该 seam 注入（PRD §Testing「不新增测试 seam」）。
    """

    async def ainvoke(self, payload: Any) -> dict[str, Any]: ...

    async def ainvoke_batch(self, payloads: list[Any]) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


class RetrievalDiagnostics(BaseModel):
    """一次报告级 SearchAgent Batch 的精简可观测数据。"""

    active_paragraph_count: int = 0
    task_count: int = 0
    external_search_task_count: int = 0
    web_search_call_count: int = 0
    ai_search_call_count: int = 0
    ai_search_success_count: int = 0
    ai_search_failure_count: int = 0
    ai_search_answer_only_count: int = 0
    ai_search_source_bundle_count: int = 0
    ai_search_fallback_web_count: int = 0
    ai_search_unbundled_success_count: int = 0
    ai_search_native_include_task_count: int = 0
    ai_search_provider_errors: list[dict[str, Any]] = Field(default_factory=list)
    search_rewrite_bundle_count: int = 0
    retrieval_internal_judgment_call_count: int = 0
    search_rewrite_judgment_attempt_count: int = 0
    search_rewrite_judgment_failure_count: int = 0
    search_rewrite_decision_missing_count: int = 0
    search_rewrite_decision_count: int = 0
    search_rewrite_keep_count: int = 0
    search_rewrite_required_count: int = 0
    web_fetch_call_count: int = 0
    kb_call_count: int = 0
    structured_scene_llm_call_count: int = 0
    structured_intent_call_count: int = 0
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
    web_source_count_before_blacklist: int = 0
    web_source_count_after_blacklist: int = 0
    web_source_blacklist_rejection_count: int = 0
    web_source_blacklist_rejection_by_reason: dict[str, int] = Field(default_factory=dict)
    blacklisted_source_rejection_count: int = 0
    source_applicability_rejection_count: int = 0
    source_applicability_rejection_by_reason: dict[str, int] = Field(default_factory=dict)
    verified_evidence_packet_count: int = 0
    verified_claim_count: int = 0
    writable_claim_count: int = 0
    support_only_claim_count: int = 0
    reference_only_claim_count: int = 0
    rejected_claim_count: int = 0
    source_summary_claim_count: int = 0
    answer_supported_claim_count: int = 0
    query_restatement_rejected_count: int = 0
    query_restatement_used_as_evidence_count: int = 0
    scope_mismatch_used_as_writable_count: int = 0
    scope_mismatch_citation_obligation_count: int = 0
    ungrounded_external_claim_used_count: int = 0
    judgment_problem_pass_conflict_count: int = 0
    evidence_action_conflict_count: int = 0
    external_factual_action_missing_url_count: int = 0
    judge_batch_count: int = 0
    legacy_judge_call_count: int = 0
    gap_retrieval_count: int = 0
    gap_retrieval_reasons: list[str] = Field(default_factory=list)
    web_candidate_count: int = 0
    kb_candidate_count: int = 0
    structured_candidate_count: int = 0
    candidate_count_before_dedup: int = 0
    candidate_count_after_dedup: int = 0
    candidate_count_before_judge: int = 0
    accepted_citation_count: int = 0
    citation_accepted_count: int = 0
    citation_degraded_count: int = 0
    citation_rejection_reason_counts: dict[str, int] = Field(default_factory=dict)
    citation_audit_count: int = 0
    retrieval_candidate_count: int = 0
    raw_citation_record_count: int = 0
    citation_with_task_ids_count: int = 0
    task_to_item_mapping_count: int = 0
    unmatched_citation_task_id_count: int = 0
    unmatched_citation_task_ids: list[str] = Field(default_factory=list)
    decision_supporting_citation_id_count: int = 0
    missing_supporting_source_id_count: int = 0
    missing_supporting_source_ids: list[str] = Field(default_factory=list)
    mapped_source_count: int = 0
    admitted_citation_count: int = 0
    stage_timings_ms: dict[str, int | float] = Field(default_factory=dict)
    source_timings_ms: dict[str, int | float] = Field(default_factory=dict)
    paragraph_timings_ms: dict[str, Any] = Field(default_factory=dict)
    task_timings_ms: dict[str, Any] = Field(default_factory=dict)
    cache_hit_count: int = 0
    singleflight_hit_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    structured_selected_scenarios: list[str] = Field(default_factory=list)
    structured_fallback_reason: str | None = None
    structured_snapshots: list[dict[str, Any]] = Field(default_factory=list)


class RetrievalOutcome(BaseModel):
    """Retrieval 写入主图的三条独立通道。"""

    citations: dict[str, list[Source]] = Field(default_factory=dict)
    decisions: dict[str, EvidenceDecision] = Field(default_factory=dict)
    ai_search_bundles: dict[str, AISearchEvidenceBundle] = Field(default_factory=dict)
    search_rewrite_decisions: dict[str, SearchRewriteDecision] = Field(default_factory=dict)
    diagnostics: RetrievalDiagnostics = Field(default_factory=RetrievalDiagnostics)


class SearchRewriteJudgmentLlmClient(Protocol):
    """Independent AI Search direct-rewrite judgment seam."""

    def judge(
        self,
        bundle: AISearchEvidenceBundle,
        paragraph: ParagraphRecord,
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> SearchRewriteDecision: ...


class FakeSearchRewriteJudgmentLlmClient:
    """Deterministic offline search-rewrite judge."""

    def __init__(
        self,
        *,
        judge_factory: Any | None = None,
    ) -> None:
        self._judge_factory = judge_factory
        self.calls: list[tuple[AISearchEvidenceBundle, str]] = []

    def judge(
        self,
        bundle: AISearchEvidenceBundle,
        paragraph: ParagraphRecord,
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> SearchRewriteDecision:
        self.calls.append((bundle, paragraph.paragraph_id))
        if self._judge_factory is not None:
            return self._judge_factory(bundle, paragraph, session_context, query_time_range)
        has_sources = bool(bundle.source_urls or bundle.sources)
        decision = SearchRewriteDecision(
            item_id=bundle.item_id,
            paragraph_id=bundle.paragraph_id or paragraph.paragraph_id,
            rewrite_required=bool(bundle.answer or has_sources),
            eligible=bool(bundle.answer or has_sources),
            search_rewrite_type=(
                SearchRewriteType.EVIDENCE_AUGMENT if has_sources else SearchRewriteType.CAUTIOUS_REWRITE
            ),
            public_rewrite_type=(
                "EVIDENCE_BACKED" if has_sources else "JUDGMENT_DRIVEN"
            ),
            reason="FAKE_SEARCH_REWRITE_JUDGMENT",
            basis="fake",
            source_ids=list(bundle.source_ids),
            source_urls=list(bundle.source_urls),
            answer=bundle.answer,
            evidence_type=bundle.evidence_type,
            source_confidence=bundle.source_confidence,
            metadata={"fake": True},
        )
        if not decision.rewrite_required:
            decision.search_rewrite_type = SearchRewriteType.KEEP
            decision.public_rewrite_type = "SAFE_EDITORIAL"
        return decision


# --------------------------------------------------------------------------- #
# CitationRecord.source_type → Source.kind 映射（PRD §Q6 表）
# --------------------------------------------------------------------------- #

SOURCE_TYPE_TO_KIND: dict[str, RetrievalKind] = {
    "WEB": RetrievalKind.NETWORK,
    "KNOWLEDGE_BASE": RetrievalKind.KNOWLEDGE_BASE,
    "STRUCTURED_DATA": RetrievalKind.STRUCTURED,
}


def _citation_locator(citation: CitationRecord) -> str | None:
    """Reuse ``Source.locator`` for every source type without adding fields."""
    if citation.url:
        return cast(str, citation.url)
    if citation.source_type == "KNOWLEDGE_BASE":
        parts = [
            value for value in (
                citation.knowledge_id,
                citation.file_id,
                citation.chunk_id,
            ) if value
        ]
        return f"kb://{'/'.join(parts)}" if parts else None
    if citation.source_type == "STRUCTURED_DATA":
        dataset_id = citation.provenance.dataset_id
        execution_id = citation.provenance.query_execution_id
        parts = [value for value in (dataset_id, execution_id) if value]
        return f"structured://{'/'.join(parts)}" if parts else None
    return None


# --------------------------------------------------------------------------- #
# 映射纯函数：SearchAgentOutputState → dict[str, list[Source]]
# --------------------------------------------------------------------------- #


def map_citations(output: SearchAgentOutputState) -> dict[str, list[Source]]:
    """把 V12 ``SearchAgentOutputState.citations`` 映射为框架 ``Source`` 列表（PRD §Q6）。

    key = ``item_id``（forward→``argument_id`` / reverse→``hypothesis_id``），经
    ``citation.task_ids`` → ``result.task_id`` → ``result.item_id`` 反查（``CitationRecord``
    不直载 ``item_id``；:meth:`SearchAgentOutputState.validate_public_references` 保证
    ``result.task_id in citation.task_ids`` 的双向绑定）。一条 citation 被多 task 共享
    （output_adapter 合并去重）则同时落入多个 item_id key——每 item 各得一份证据。

    字段映射：``source_id←citation_id``、``kind←source_type``（WEB→network /
    KNOWLEDGE_BASE→knowledge_base / STRUCTURED_DATA→structured）、``origin←source_name``、
    ``title←title``、``snippet←content``（**非 summary**——``content`` 是 judge 从原文抽的
    真实证据片段 ``" ".join(quoted_spans)[:600]``、本就是 snippet 语义；``summary`` 是关系
    模板句、零证据原文，喂给 judgment 等于没给证据可读）、``locator←url``。

    全映射（ACCEPTED + DEGRADED）用于审计和展示，但 ``Source.admission_status`` 保留准入
    边界；decision_apply / rewrite eligibility 只认 ACCEPTED，DEGRADED 不能解锁自动重写。
    """

    task_id_to_item_id: dict[str, str] = {
        result.task_id: result.item_id for result in output.results
    }
    out: dict[str, list[Source]] = {}
    for citation in output.citations:
        kind = SOURCE_TYPE_TO_KIND[citation.source_type]
        structured_result = (
            StructuredResultReference(
                structured_result_id=citation.provenance.structured_result_id,
                data_type=citation.provenance.structured_data_type,
                row_count=citation.provenance.structured_row_count or 0,
                column_count=citation.provenance.structured_column_count or 0,
                page_size=citation.provenance.structured_page_size or 100,
                page_count=citation.provenance.structured_page_count or 0,
            )
            if citation.provenance.structured_result_id
            and citation.provenance.structured_data_type
            else None
        )
        admission_status = citation.status
        if citation.document_id and citation.document_id == output.document_id:
            admission_status = "SELF_SOURCE"
        if kind is RetrievalKind.STRUCTURED and structured_result is None:
            admission_status = "DEGRADED"
        source = Source(
            source_id=citation.citation_id,
            kind=kind,
            origin=citation.source_name,
            title=citation.title,
            snippet=citation.content,
            locator=_citation_locator(citation),
            admission_status=admission_status,
            structured_result=structured_result,
        )
        for task_id in citation.task_ids:
            item_id = task_id_to_item_id.get(task_id)
            if item_id is None:
                # citation 绑定的 task_id 不在 results（理论不可能——output 校验保证；
                # 防御性跳过，不抛、不卡流水线）。
                continue
            out.setdefault(item_id, []).append(source)
    return out


def map_decisions(output: SearchAgentOutputState) -> dict[str, EvidenceDecision]:
    """把 SearchAgent ``TaskDecision`` 无损投影到领域证据决策。"""

    mapped: dict[str, EvidenceDecision] = {}
    for decision in output.results:
        gap = decision.evidence_gap
        verdict_val = EvidenceVerdict(decision.verdict.casefold())
        mapped[decision.item_id] = EvidenceDecision(
            item_id=decision.item_id,
            claim_direction=(
                ClaimDirection.REVERSE_REVISION_HYPOTHESIS
                if decision.line_type == "reverse"
                else ClaimDirection.FORWARD_ORIGINAL_CLAIM
            ),
            paragraph_id=output.paragraph_id,
            target_text=decision.target_text,
            verdict=verdict_val,
            raw_verdict=verdict_val,
            effective_verdict=verdict_val,
            confidence=decision.confidence,
            citation_ids=list(dict.fromkeys(decision.citation_ids)),
            supporting_citation_ids=list(
                dict.fromkeys(decision.supporting_citation_ids)
            ),
            refuting_citation_ids=list(dict.fromkeys(decision.refuting_citation_ids)),
            supplementary_citation_ids=list(
                dict.fromkeys(decision.supplementary_citation_ids)
            ),
            atomic_claim_results=[
                EvidenceAtomicClaimDecision(
                    claim_id=row.claim_id,
                    claim_text=row.claim_text,
                    verdict=EvidenceVerdict(row.verdict.casefold()),
                    citation_ids=list(dict.fromkeys(row.citation_ids)),
                    missing_slots=list(dict.fromkeys(row.missing_slots)),
                    reason=row.reason,
                )
                for row in decision.atomic_claim_results
            ],
            evidence_gap=bool(gap and not gap.resolved),
            evidence_gap_reasons=(
                [gap.reason] if gap is not None and not gap.resolved else []
            ),
            missing_slots=list(dict.fromkeys(gap.missing_slots if gap else [])),
            warnings=list(dict.fromkeys(decision.warnings)),
            reason=decision.conclusion_summary,
            judgment_mode=EvidenceJudgmentMode(decision.judgment_mode),
            evidence_role=EvidenceRole(decision.evidence_role),
            rationale_sufficient=decision.rationale_sufficient,
        )
    return mapped


def map_retrieval_diagnostics(
    diagnostic: dict[str, Any],
    outputs: list[SearchAgentOutputState],
    *,
    active_paragraph_count: int,
) -> RetrievalDiagnostics:
    """把内部大诊断信封压成主图和 Langfuse 可直接审计的固定字段。"""

    metrics = dict(diagnostic.get("flow_metrics") or {})
    calls = dict(metrics.get("call_counts") or {})
    source_counts = dict(metrics.get("source_candidate_counts") or {})
    cache = dict(metrics.get("cache") or {})
    structured = dict(metrics.get("structured_tool_calling") or {})
    judge_integrity = dict(metrics.get("judge_integrity") or {})
    funnel = dict(metrics.get("candidate_funnel") or {})

    before_dedup = sum(
        int(dict(row or {}).get("retrieved_count", 0)) for row in funnel.values()
    )
    after_dedup = sum(
        int(dict(row or {}).get("deduplicated_count", 0)) for row in funnel.values()
    )
    if after_dedup == 0:
        after_dedup = sum(source_counts.values())

    structured_rows = [
        row
        for row in structured.get("calls", [])
        if isinstance(row, dict)
    ]
    scenarios = [
        str(row.get("scenario_key"))
        for row in structured_rows
        if row.get("scenario_key") and row.get("scenario_key") != "no_structured_query"
    ]
    item_id_by_execution_task = {
        decision.task_id: decision.item_id
        for output in outputs
        for decision in output.results
        if decision.task_id and decision.item_id
    }
    structured_snapshots: list[dict[str, Any]] = []
    for raw_row in structured.get("provisional_results", []):
        if (
            not isinstance(raw_row, dict)
            or raw_row.get("status") != "SUCCESS"
            or not raw_row.get("structured_result_id")
        ):
            continue
        row = dict(raw_row)
        execution_task_ids = row.get("task_ids") or row.get("target_task_ids") or []
        origin_item_ids = [
            item_id_by_execution_task[str(task_id)]
            for task_id in execution_task_ids
            if str(task_id) in item_id_by_execution_task
        ]
        if origin_item_ids:
            row["origin_task_ids"] = list(dict.fromkeys(origin_item_ids))
        structured_snapshots.append(row)
    structured_no_data_count = sum(
        1
        for row in structured_rows
        if str(row.get("status") or "").upper() in {"NO_DATA", "NO_MATCH"}
    )
    structured_warnings = [str(value) for value in structured.get("warnings", [])]
    fallback = next(
        (
            value
            for value in structured_warnings
            if "FALLBACK" in value or "NO_MATCH" in value or "NO_STRUCTURED" in value
        ),
        None,
    )
    warnings = [
        warning.message
        for output in outputs
        for warning in output.warnings
    ]
    errors = [
        str(row.get("reason") or row.get("code") or row)
        for row in diagnostic.get("errors", [])
        if isinstance(row, dict)
    ] + [str(value) for value in metrics.get("errors", [])]
    accepted_citations = {
        citation.citation_id
        for output in outputs
        for citation in output.citations
        if citation.status == "ACCEPTED"
    }
    degraded_citations = {
        citation.citation_id
        for output in outputs
        for citation in output.citations
        if citation.status == "DEGRADED"
    }
    rejection_counts: dict[str, int] = {}
    for output in outputs:
        for audit in output.citation_audits:
            if audit.rejection_reason is not None:
                key = audit.rejection_reason.value
                rejection_counts[key] = rejection_counts.get(key, 0) + 1
    task_ids = {
        decision.task_id for output in outputs for decision in output.results
    }
    citation_task_ids = {
        task_id
        for output in outputs
        for citation in output.citations
        for task_id in citation.task_ids
    }
    unmatched_task_ids = sorted(citation_task_ids - task_ids)
    citation_ids_by_task: dict[str, set[str]] = {}
    for output in outputs:
        for citation in output.citations:
            for task_id in citation.task_ids:
                citation_ids_by_task.setdefault(task_id, set()).add(citation.citation_id)
    supporting_ids = {
        citation_id
        for output in outputs
        for decision in output.results
        for citation_id in decision.supporting_citation_ids
    }
    missing_supporting_ids = sorted(
        {
            citation_id
            for output in outputs
            for decision in output.results
            for citation_id in decision.supporting_citation_ids
            if citation_id not in citation_ids_by_task.get(decision.task_id, set())
        }
    )
    mapped_sources = {
        citation.citation_id
        for output in outputs
        for citation in output.citations
        if any(task_id in task_ids for task_id in citation.task_ids)
    }
    admitted_supporting = supporting_ids.intersection(accepted_citations)
    stage_timings = dict(metrics.get("stage_timings_ms") or {})
    stage_timings["retrieval_total"] = int(metrics.get("total_elapsed_ms", 0))
    stage_timings["critical_path"] = int(metrics.get("critical_path_ms", 0))
    task_timings = dict(metrics.get("task_metrics") or {})

    def max_task_stage(*names: str) -> int:
        return max(
            (
                sum(
                    int(dict(row.get("stage_timings_ms") or {}).get(name, 0))
                    for name in names
                )
                for row in task_timings.values()
                if isinstance(row, dict)
            ),
            default=0,
        )

    source_timings = {
        "web": max_task_stage("web"),
        "knowledge_base": max_task_stage("public_kb", "selected_kb"),
        "structured": max_task_stage("structured"),
        "evidence_judge": int(metrics.get("shared_batch_judge_ms", 0)),
    }
    return RetrievalDiagnostics(
        active_paragraph_count=active_paragraph_count,
        task_count=sum(len(output.results) for output in outputs),
        external_search_task_count=int(
            metrics.get("external_search_task_count", 0)
        ),
        ai_search_call_count=int(calls.get("ai_search", 0)),
        ai_search_success_count=int(metrics.get("ai_search_success_count", 0)),
        ai_search_failure_count=int(metrics.get("ai_search_failure_count", 0)),
        ai_search_answer_only_count=int(
            metrics.get("ai_search_answer_only_count", 0)
        ),
        ai_search_source_bundle_count=int(
            metrics.get("ai_search_source_bundle_count", 0)
        ),
        ai_search_fallback_web_count=int(
            metrics.get("ai_search_fallback_web_count", 0)
        ),
        ai_search_unbundled_success_count=int(
            metrics.get("ai_search_unbundled_success_count", 0)
        ),
        ai_search_provider_errors=[
            dict(row)
            for row in list(metrics.get("ai_search_provider_errors") or [])[:50]
            if isinstance(row, dict)
        ],
        search_rewrite_bundle_count=int(
            metrics.get("search_rewrite_bundle_count", 0)
        ),
        # Public compatibility field: only a real conventional Web provider
        # call may increment it. Bocha AI Search is never projected as Web.
        web_search_call_count=max(
            int(calls.get("web_search", 0)),
            int(metrics.get("web_search_call_count", 0)),
        ),
        web_fetch_call_count=int(calls.get("web_fetch", 0)),
        kb_call_count=int(calls.get("public_kb_retrieve", 0))
        + int(calls.get("selected_kb_retrieve", 0)),
        structured_scene_llm_call_count=max(
            int(structured.get("intent_llm_call_count", 0)),
            int(structured.get("structured_scene_llm_call_count", 0)),
            int(structured.get("structured_intent_call_count", 0)),
        ),
        structured_intent_call_count=int(
            structured.get(
                "structured_intent_call_count",
                structured.get("intent_llm_call_count", 0),
            )
        ),
        structured_tool_call_count=int(
            structured.get("structured_tool_call_count", structured.get("tool_call_count", 0))
        ),
        structured_provisional_count=len(structured_snapshots),
        structured_snapshot_count=0,
        structured_no_match_count=int(structured.get("no_match_count", 0)),
        structured_no_data_count=structured_no_data_count,
        judge_batch_count=len(metrics.get("judge_batches", [])),
        legacy_judge_call_count=int(calls.get("llm_batch_evidence_judge", 0))
        + int(calls.get("deterministic_batch_evidence_judge", 0)),
        gap_retrieval_count=int(
            dict(metrics.get("gap_retrieval") or {}).get("triggered_count", 0)
        ),
        gap_retrieval_reasons=list(
            dict.fromkeys(
                str(value)
                for value in dict(metrics.get("gap_retrieval") or {}).get(
                    "reasons", []
                )
            )
        ),
        web_candidate_count=int(source_counts.get("web", 0)),
        kb_candidate_count=int(source_counts.get("public_kb", 0))
        + int(source_counts.get("selected_kb", 0)),
        structured_candidate_count=int(source_counts.get("structured", 0)),
        candidate_count_before_dedup=before_dedup,
        candidate_count_after_dedup=after_dedup,
        candidate_count_before_judge=int(
            judge_integrity.get("judge_input_candidate_count", 0)
        ),
        accepted_citation_count=len(accepted_citations),
        citation_accepted_count=len(accepted_citations),
        citation_degraded_count=len(degraded_citations),
        citation_rejection_reason_counts=rejection_counts,
        citation_audit_count=sum(len(output.citation_audits) for output in outputs),
        retrieval_candidate_count=after_dedup,
        raw_citation_record_count=sum(len(output.citations) for output in outputs),
        citation_with_task_ids_count=sum(
            bool(citation.task_ids)
            for output in outputs
            for citation in output.citations
        ),
        task_to_item_mapping_count=len(task_ids),
        unmatched_citation_task_id_count=len(unmatched_task_ids),
        unmatched_citation_task_ids=unmatched_task_ids,
        decision_supporting_citation_id_count=len(supporting_ids),
        missing_supporting_source_id_count=len(missing_supporting_ids),
        missing_supporting_source_ids=missing_supporting_ids,
        mapped_source_count=len(mapped_sources),
        admitted_citation_count=len(admitted_supporting),
        stage_timings_ms=stage_timings,
        source_timings_ms=source_timings,
        paragraph_timings_ms=dict(structured.get("timings_ms") or {}),
        task_timings_ms=task_timings,
        cache_hit_count=sum(
            int(value) for key, value in cache.items() if "cache_hit" in key
        ),
        singleflight_hit_count=sum(
            int(value) for key, value in cache.items() if "singleflight" in key
        ),
        warnings=list(dict.fromkeys([*warnings, *structured_warnings])),
        errors=list(dict.fromkeys(errors)),
        structured_selected_scenarios=list(dict.fromkeys(scenarios)),
        structured_fallback_reason=fallback,
        structured_snapshots=structured_snapshots,
    )


# --------------------------------------------------------------------------- #
# payload 构造纯函数（PRD §Q2/Q5/Q7/Q8/Q9）
# --------------------------------------------------------------------------- #

_HYPOTHESIS_RELATION_TO_REVERSE: dict[HypothesisRelation, str] = {
    HypothesisRelation.OPPOSE: "oppose",
    HypothesisRelation.ADVANCE: "advance",
    HypothesisRelation.EXPAND: "expand",
}


def _document_fingerprint(paragraph_list: list[ParagraphRecord]) -> str:
    """内容指纹：``"doc-" + blake2b(段原文拼接, digest_size=12)``（PRD §Q9）。

    确定性、跨段 / 跨 resume 稳定、只 hash 串不外泄原文。``original_doc`` bytes 不在
    ``RetrievalFn`` 5 输入内（锁定 5 输入、未含 ``original_doc``），故从
    ``paragraph_list.original_content`` 拼接派生——paragraph_list 是 original_doc 的分区，
    拼接是其等价内容指纹，满足 §Q9 全部意图（确定性 / 稳定 / 不泄原文）。
    """

    joined = "\n\n".join(record.original_content for record in paragraph_list)
    digest = hashlib.blake2b(joined.encode("utf-8", errors="surrogateescape"), digest_size=12).hexdigest()
    return f"doc-{digest}"


_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?:年|级)?(?!\d)")
_REGION_RE = re.compile(r"[\u4e00-\u9fff]{2,12}(?:省|市|区|县|州|自治区)")
_ORGANIZATION_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9·]{2,32}(?:大学|学院|学校|研究院|公司|集团|企业)"
)
_PROGRAM_REGION_CONTEXT_RE = re.compile(
    r"(?:立足|服务于|面向|具有|适配)([\u4e00-\u9fff]{2,12}?)"
    r"(?:产业|实际|特色|区域|地区|智能制造|工业机器视觉)"
)
_METRIC_WORDS = (
    "数量",
    "比例",
    "占比",
    "增速",
    "增长率",
    "薪资",
    "工资",
    "市场规模",
    "就业率",
    "出货量",
    "人数",
)
# Number+unit PAIR: number NOT preceded by digit or ASCII letter, directly
# followed by a unit. This avoids false positives like:
# - "2025级" → year (handled by _YEAR_RE, "级" not a unit)
# - "OAuth2" → version number ("2" preceded by "h")
# - "第1章" → chapter number ("章" not a unit)
# - "专业负责人" → no number before "人" → no match
# Added education-domain units: 学分/学时/小时/周/门/项/平方米/分/月
_METRIC_PAIR_RE = re.compile(
    r"(?<!\d)(?<![A-Za-z])"
    r"(\d+(?:\.\d+)?)"
    r"\s*"
    r"(%|％|人|家|所|个|元|万元|亿元|美元|倍|个百分点|学分|学时|小时|周|门|项|平方米|分|月)"
)


def _required_slots(text: str) -> list[str]:
    """无额外 LLM 的轻量事实槽识别，供 Query/Judge/Gap Retrieval 共用。

    只在有真实「数字+单位配对」时产「数值」「单位」槽——避免独立检测数字/单位
    造成的假阳性(如"2025级"→数值、"专业负责人"→单位、"OAuth2"→数值)。
    """

    slots: list[str] = []
    if _ORGANIZATION_RE.search(text):
        slots.append("主体")
    if _YEAR_RE.search(text):
        slots.append("时间")
    if _REGION_RE.search(text):
        slots.append("地域")
    if any(word in text for word in _METRIC_WORDS):
        slots.append("指标")
    if _METRIC_PAIR_RE.search(text):
        slots.append("数值")
        slots.append("单位")
    return slots


def _organization_name(paragraph_list: list[ParagraphRecord]) -> str | None:
    joined = "\n".join(record.original_content for record in paragraph_list[:12])
    match = _ORGANIZATION_RE.search(joined)
    return match.group(0) if match else None


def _time_boundary(query_time_range: TimeRange | None) -> str | None:
    if query_time_range is None:
        return None
    parts = [
        f"起始日期={query_time_range.start.isoformat()}" if query_time_range.start else "",
        f"结束日期={query_time_range.end.isoformat()}" if query_time_range.end else "",
        query_time_range.rationale,
    ]
    value = "；".join(part for part in parts if part)
    return value or None



def _forward_target_text(argument: Argument, paragraph: ParagraphRecord) -> str:
    """Return only source-grounded text for forward verification.

    ``Argument.content`` may be an LLM synthesis.  It is usable only when the
    parser proved it is verbatim in the canonical paragraph.  Otherwise the
    immutable ``source_anchor`` is the forward claim; unmapped/low-confidence
    arguments are excluded before this function is reached.
    """

    original_norm = re.sub(r"\s+", "", paragraph.original_content or "")
    content = (argument.content or "").strip()
    content_norm = re.sub(r"\s+", "", content)
    if (
        argument.claim_provenance is ClaimProvenance.VERBATIM
        and content_norm
        and content_norm in original_norm
    ):
        return content
    anchor = (argument.source_anchor or argument.source_text or "").strip()
    anchor_norm = re.sub(r"\s+", "", anchor)
    if anchor_norm and anchor_norm in original_norm:
        return anchor
    return ""

def _external_verification_query(
    hypothesis: Hypothesis,
    session_context: SessionContext | None = None,
) -> str:
    """Build the provider query from the External Hypothesis contract.

    ``source_claim`` remains the proposition Judgment must decide.  It must not
    displace the separately generated verification question at the provider
    boundary, otherwise long paragraphs degrade into truncated keyword lists.
    """

    contract = hypothesis.contract
    question = (
        str(contract.verification_question or "").strip()
        if contract is not None
        else ""
    )
    seed = str(hypothesis.verification_query or "").strip()
    target_region_query = False
    scope_values: list[str] = []
    if contract is not None:
        scope = contract.required_scope
        for field in (
            "region",
            "professional_field",
            "education_level",
            "institution_type",
            "document_type",
        ):
            value = str(getattr(scope, field, "") or "").strip()
            if (
                value
                and value.casefold() != "any"
                and not re.fullmatch(r"[A-Z][A-Z0-9_]+", value)
                and value not in scope_values
            ):
                scope_values.append(value)
    program = session_context.program_context if session_context is not None else None
    if program is not None:
        for value in (program.major_name, program.employment_region):
            cleaned = str(value or "").strip()
            if cleaned and cleaned not in scope_values:
                scope_values.append(cleaned)
    if program is not None and program.employment_region:
        expected_region = str(program.employment_region).strip()
        expected_stem = re.sub(r"(?:省|市|区|县)$", "", expected_region)
        observed_regions = {
            match.group(1).strip()
            for match in _PROGRAM_REGION_CONTEXT_RE.finditer(
                hypothesis.source_claim or hypothesis.text
            )
        }
        if any(
            re.sub(r"(?:省|市|区|县)$", "", value) != expected_stem
            for value in observed_regions
        ):
            target_region_query = True
            major = str(program.major_name or "当前专业").strip()
            if not (
                question
                and expected_region in question
                and major in question
                and len(question) <= 210
            ):
                question = (
                    f"{expected_region}人工智能产业的现行政策、规划或权威岗位资料明确支持"
                    f"哪些应用领域、产业场景和技术能力，可用于修订{major}人才培养方案？"
                )
    measures = list(
        dict.fromkeys(
            re.findall(
                r"\d+(?:\.\d+)?\s*(?:%|学分|学时|课时|小时|周|月|年|人|次)",
                hypothesis.source_claim or hypothesis.text,
                re.I,
            )
        )
    )
    target_facts = (
        list(contract.target_fact_atoms)
        if contract is not None
        else []
    )
    target = re.sub(
        r"\s+",
        " ",
        re.sub(r"<[^>]+>", " ", target_facts[0] if target_facts else ""),
    ).strip(" ，,；;。")
    generic_question = bool(
        re.match(r"^(?:现行)?权威资料对以下原文主张", question)
        or "是否包括像" in question
        or (len(question) > 150 and not target_region_query)
    )
    if (not question or generic_question) and target:
        clauses = [
            value.strip()
            for value in re.split(r"[。；;]", target)
            if value.strip()
        ]
        measured = [
            value
            for value in clauses
            if re.search(r"\d|不少于|不低于|至少|以上|以下|应|须|不得", value)
        ]
        selected = list(dict.fromkeys([*clauses[:2], *measured]))[:4]
        compact_target = "；".join(selected)[:220] or target[:220]
        question = f"现行权威政策、标准或官方资料如何规定：{compact_target}？"
    else:
        compact_target = target[:220]
    if not question:
        question = seed or str(hypothesis.verification_query or hypothesis.text).strip()
    # The natural-language verification question is the provider contract.
    # Do not append the old keyword-plan string: that reintroduced enum tokens
    # and paragraph fragments after the handoff had been fixed.
    details = " ".join([*scope_values, *measures]).strip()
    topic_text = " ".join(
        [hypothesis.source_claim, target, question]
    )
    if re.search(r"(?:教师|课程|教材|实训|人才培养|专业带头人|学分|学时)", topic_text):
        role = next(
            (
                value
                for value in (
                    "兼职教师",
                    "专任教师",
                    "专业带头人",
                    "教材选用",
                    "校外实训基地",
                )
                if value in topic_text
            ),
            "",
        )
        if role and role not in question:
            question = (
                f"职业院校{role}的现行要求如何规定："
                f"{compact_target or target[:180]}？"
            )
        provider_context = (
            "检索范围优先为职业教育主管部门现行管理办法、专业教学标准或官方文件。"
        )
    elif re.search(r"(?:模型|服务器|数据集|OPC|工业数据|人工智能|算法)", topic_text, re.I):
        provider_context = (
            "检索范围优先为国家职业标准、行业标准或官方技术文档。"
        )
    else:
        provider_context = "检索范围优先为主管部门或权威机构的现行公开资料。"
    query = question.rstrip("。！？? ") + "？" + provider_context
    if details:
        query += f" 核验范围与检索线索：{details}。"
    query += " 请直接返回可核验事实和权威来源，不要反问。"
    return re.sub(r"\s+", " ", query).strip()[:420]


def build_search_agent_payload(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    session_context: SessionContext,
    paragraph_list: list[ParagraphRecord],
    query_time_range: TimeRange | None = None,
) -> list[SearchAgentInputState]:
    """构造 per-段 V12 ``SearchAgentInputState`` 列表（PRD §Q2/Q5/Q7/Q8/Q9）。

    V12 ``ainvoke`` 单段输入（``paragraph: ParagraphInput``），故适配器按段展开为多条
    payload、逐段 ainvoke、汇总 citations。每段 payload：

    - ``forward_items``：仅兼容没有 External Hypothesis 的显式正向检索调用。全文修订
      已有 External Hypothesis 时只发送 reverse item，避免段落原文/课程清单再次生成一条
      低质量 Query 并稀释真正的 verification query。
    - ``reverse_items``：该段节点的 ``hypotheses``，每条假说一个 :class:`ReverseItem`。
      ``target_text`` 始终承载待裁决的 ``hypothesis.text``；``retrieval_query`` 仅承载
      检索用 ``verification_query``。Evidence Judge 不得裁决检索问题本身。
    - ``paragraph_text`` = ``redact_query(段原文)``；``argument_context`` = 空
      :class:`ArgumentContext`（§Q8：``Argument`` 无祖先文本字段）。
    - id 映射（§Q9）：``request_id ← session_context.session_id``（空则 mint uuid 兜底）、
      ``document_id ← _document_fingerprint``、``user_id ← session_context.user_id or None``。

    合规重承载（§Q5）：构造 payload 前对 forward/reverse 的 ``target_text`` 与
    ``paragraph_text`` 跑框架 :func:`redact_query`（V12 ``tracing.redact`` 仅 trace、非
    出网查询）；domain whitelist 作废（开放式全网检索、PRD §6 已记录偏差）。
    """

    document_id = _document_fingerprint(paragraph_list)
    request_id = session_context.session_id or str(uuid.uuid4())
    user_id = session_context.user_id or None
    # argument_id → paragraph 反查：每节点恰属一段（ADR-0001），正向存于 paragraph.argument_tree_ids。
    argument_ids_by_para = {
        argument.argument_id: argument for argument in argument_tree
    }
    hypotheses_by_paragraph: dict[str, list[Hypothesis]] = {}
    external_argument_ids: set[str] = set()
    has_external_hypotheses = False
    for _owner_id, rows in hypotheses.items():
        for hypothesis in rows:
            if hypothesis.verification_route is not VerificationRoute.EXTERNAL_SEARCH:
                continue
            has_external_hypotheses = True
            if hypothesis.argument_id:
                external_argument_ids.add(hypothesis.argument_id)
            if not hypothesis.paragraph_id:
                continue
            hypotheses_by_paragraph.setdefault(hypothesis.paragraph_id, []).append(hypothesis)

    payloads: list[SearchAgentInputState] = []
    organization_name = _organization_name(paragraph_list)
    program_context = session_context.program_context
    boundary = _time_boundary(query_time_range)
    for record in paragraph_list:
        redacted_para = redact_query(record.original_content)
        forward_items: list[ForwardItem] = []
        reverse_items: list[ReverseItem] = []
        for argument_id in record.argument_tree_ids:
            # Full-document revision searches the generated External
            # Hypothesis, not the source paragraph a second time.  Keeping a
            # forward item here produced duplicate calls whose query was often
            # a course/table dump and could override the useful verification
            # question.  Forward items remain for the legacy no-hypothesis API.
            if has_external_hypotheses:
                continue
            argument = argument_ids_by_para.get(argument_id)
            if argument is None:
                raise ValueError(
                    f"paragraph {record.paragraph_id} references unknown argument {argument_id}"
                )
            if not argument.paragraph_id or argument.paragraph_id != record.paragraph_id:
                raise ValueError(
                    f"argument {argument.argument_id} paragraph_id={argument.paragraph_id!r} "
                    f"does not match payload paragraph {record.paragraph_id!r}"
                )
            forward_target = _forward_target_text(argument, record)
            if forward_target:
                redacted_forward = redact_query(forward_target)
                forward_items.append(
                    ForwardItem(
                        item_id=argument.argument_id,
                        item_type=(
                            "evidence"
                            if argument.argument_type.value == "evidence"
                            else "claim"
                        ),
                        target_text=redacted_forward,
                        required_slots=_required_slots(redacted_forward),
                    )
                )
            for hypothesis in hypotheses.get(argument.argument_id, []):
                if hypothesis.verification_route is not VerificationRoute.EXTERNAL_SEARCH:
                    continue
                if not hypothesis.argument_id or hypothesis.argument_id != argument.argument_id:
                    raise ValueError(
                        f"hypothesis {hypothesis.hypothesis_id} has invalid argument_id "
                        f"{hypothesis.argument_id!r}"
                    )
                if not hypothesis.paragraph_id or hypothesis.paragraph_id != record.paragraph_id:
                    raise ValueError(
                        f"hypothesis {hypothesis.hypothesis_id} paragraph_id="
                        f"{hypothesis.paragraph_id!r} does not match payload paragraph "
                        f"{record.paragraph_id!r}"
                    )
                adjudication_claim = hypothesis.text
                retrieval_query = _external_verification_query(
                    hypothesis,
                    session_context,
                )
                reverse_items.append(
                    ReverseItem(
                        item_id=hypothesis.hypothesis_id,
                        target_text=redact_query(adjudication_claim),
                        retrieval_query=redact_query(retrieval_query),
                        relation_to_original=_HYPOTHESIS_RELATION_TO_REVERSE[
                            hypothesis.relation
                        ],
                        required_slots=_required_slots(adjudication_claim),
                    )
                )

        # Paragraph-owned external hypotheses are first-class SearchAgent items.
        # They intentionally have no argument_id, but still carry a canonical
        # paragraph_id and must be searched/judged before rewrite.
        existing_reverse_ids = {item.item_id for item in reverse_items}
        for hypothesis in hypotheses_by_paragraph.get(record.paragraph_id, []):
            if hypothesis.hypothesis_id in existing_reverse_ids:
                continue
            if hypothesis.argument_id:
                argument = argument_ids_by_para.get(hypothesis.argument_id)
                if argument is None or argument.paragraph_id != record.paragraph_id:
                    raise ValueError(
                        f"hypothesis {hypothesis.hypothesis_id} references invalid "
                        f"argument_id={hypothesis.argument_id!r}"
                    )
            adjudication_claim = hypothesis.text
            retrieval_query = _external_verification_query(
                hypothesis,
                session_context,
            )
            reverse_items.append(
                ReverseItem(
                    item_id=hypothesis.hypothesis_id,
                    target_text=redact_query(adjudication_claim),
                    retrieval_query=redact_query(retrieval_query),
                    relation_to_original=_HYPOTHESIS_RELATION_TO_REVERSE[
                        hypothesis.relation
                    ],
                    required_slots=_required_slots(adjudication_claim),
                )
            )
            existing_reverse_ids.add(hypothesis.hypothesis_id)
        if not forward_items and not reverse_items:
            continue
        context_path = [
            {
                "level": 1,
                "node_id": argument_id,
                "text": (
                    f"{argument_ids_by_para[argument_id].argument_type.value}: "
                    f"{record.summary or redacted_para[:180]}"
                ),
            }
            for argument_id in record.argument_tree_ids
            if argument_id in argument_ids_by_para
            and (
                not has_external_hypotheses
                or argument_id in external_argument_ids
            )
        ][:3]
        payloads.append(
            SearchAgentInputState(
                request_id=request_id,
                document_id=document_id,
                user_id=user_id,
                paragraph={
                    "paragraph_id": record.paragraph_id,
                    "paragraph_text": redacted_para,
                    "forward_items": forward_items,
                    "reverse_items": reverse_items,
                    "argument_context": ArgumentContext(
                        argument_path=context_path,
                        boundary=boundary,
                    ),
                },
                organization_context=(
                    {
                        **(
                            {"organization_name": organization_name}
                            if organization_name
                            else {}
                        ),
                        **(
                            {"region": program_context.employment_region}
                            if program_context is not None
                            and program_context.employment_region
                            else {}
                        ),
                    }
                    if organization_name
                    or (
                        program_context is not None
                        and program_context.employment_region
                    )
                    else None
                ),
                retrieval_policy={
                    "query_time_range": (
                        query_time_range.model_dump(mode="json")
                        if query_time_range is not None
                        else None
                    ),
                    "document_metadata": {
                        "paragraph_count": len(paragraph_list),
                        "document_fingerprint": document_id,
                    },
                    "program_context": (
                        program_context.model_dump(mode="json", exclude_none=True)
                        if program_context is not None
                        else None
                    ),
                },
            )
        )
    return payloads


def build_single_search_agent_payload(
    *,
    request_id: str,
    document_id: str,
    paragraph_id: str,
    paragraph_text: str,
    original_items: list[dict[str, Any]],
    user_id: str | None = None,
    required_tools: list[str] | None = None,
) -> SearchAgentInputState:
    """Build the same public SearchAgent input for one evidence-only paragraph.

    The upstream evidence extraction API remains responsible for producing
    ``original_items``.  This adapter intentionally does not create a
    hypothesis or a ReverseItem.
    """

    if not original_items:
        raise ValueError("single paragraph requires at least one original_items entry")
    allowed = {"WEB", "KB", "SQ"}
    required = [str(value).upper() for value in (required_tools or []) if str(value).upper() in allowed]
    items = []
    for row in original_items:
        item_id = str(row.get("item_id") or row.get("evidence_id") or "").strip()
        content = str(row.get("content") or row.get("evidence") or "").strip()
        if not item_id or not content:
            raise ValueError("original_items require non-empty item_id/evidence_id and content")
        items.append(
            {
                "item_id": item_id,
                "content": content,
                "paragraph_id": paragraph_id,
                "required_tools": list(required),
            }
        )
    return SearchAgentInputState(
        request_id=request_id,
        document_id=document_id,
        user_id=user_id,
        paragraph={
            "paragraph_id": paragraph_id,
            "paragraph_text": paragraph_text,
            "original_items": items,
        },
    )


# --------------------------------------------------------------------------- #
# 离线 Fake runtime（测试 seam 注入用；不联网、不调 LLM）
# --------------------------------------------------------------------------- #


class FakeSearchAgentRuntime:
    """伪 :class:`RetrievalRuntime`：返回 canned 输出、不联网。

    供离线映射 / 桥接 / 节点测试在该 seam 注入（PRD §Testing「伪 runtime 在该 seam 注入」）。
    ``responder`` 收 payload（``SearchAgentInputState`` 或 dict）、返合法
    ``SearchAgentOutputState``（或其 dict）；默认返空输出（无触达、tracer-bullet 守住）。
    """

    def __init__(
        self,
        responder: Any | None = None,
    ) -> None:
        self._responder = responder
        self.invoked_payloads: list[Any] = []
        self.aclose_calls = 0

    async def ainvoke(self, payload: Any) -> dict[str, Any]:
        self.invoked_payloads.append(payload)
        if self._responder is None:
            return cast(dict[str, Any], _empty_output(payload).model_dump(mode="json"))
        result = self._responder(payload)
        if isinstance(result, dict):
            return result
        return cast(dict[str, Any], result.model_dump(mode="json"))

    async def ainvoke_batch(self, payloads: list[Any]) -> dict[str, Any]:
        outputs = [await self.ainvoke(payload) for payload in payloads]
        return {
            "request_id": _payload_request_id(payloads[0]) if payloads else "req",
            "document_id": _payload_document_id(payloads[0]) if payloads else "doc",
            "outputs": outputs,
            "diagnostic_output": {
                "paragraph_results": [],
                "flow_metrics": {},
                "errors": [],
            },
        }

    async def aclose(self) -> None:
        self.aclose_calls += 1


def _empty_output(payload: Any) -> SearchAgentOutputState:
    """给定 payload 构造合法空输出（无 citations、无触达）——tracer-bullet 兜底。"""

    paragraph_id = _payload_paragraph_id(payload)
    request_id = _payload_request_id(payload)
    document_id = _payload_document_id(payload)
    return SearchAgentOutputState.model_validate(
        {
            "request_id": request_id,
            "document_id": document_id,
            "paragraph_id": paragraph_id,
            "run_status": {
                "status": "SUCCESS",
                "completed_task_count": 0,
                "partial_task_count": 0,
                "error_task_count": 0,
                "message": None,
            },
            "results": [],
            "citations": [],
            "warnings": [],
            "trace": {},
        }
    )


def _payload_paragraph_id(payload: Any) -> str:
    para = _payload_paragraph(payload)
    if isinstance(para, dict):
        return cast(str, para.get("paragraph_id") or "p0")
    return cast(str, getattr(para, "paragraph_id", "p0"))


def _payload_request_id(payload: Any) -> str:
    if isinstance(payload, dict):
        return cast(str, payload.get("request_id") or "req")
    return cast(str, getattr(payload, "request_id", "req"))


def _payload_document_id(payload: Any) -> str:
    if isinstance(payload, dict):
        return cast(str, payload.get("document_id") or "doc")
    return cast(str, getattr(payload, "document_id", "doc"))


def _payload_paragraph(payload: Any) -> Any:
    if isinstance(payload, dict):
        return payload.get("paragraph")
    return getattr(payload, "paragraph", None)


# 静默未使用 import（TimeRange 仅作类型文档出现于 RetrievalFn 签名，本模块不直接调）
_ = TimeRange

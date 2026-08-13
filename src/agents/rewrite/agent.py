"""The only prose-generating stage in the simplified full-document graph."""

from __future__ import annotations

import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field

from agents.rewrite_loop.contract import (
    ParagraphRewritePlan,
    RewriteActionUnit,
    RewriteLlmClient,
    RewriteMap,
    RewriteMetadata,
)
from agents.verification.internal_arithmetic_check import render_arithmetic_error
from domain import (
    AISearchEvidenceBundle,
    Argument,
    ClaimDirection,
    ClaimType,
    EvidenceVerdict,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    RewriteCertainty,
    RewriteExecutionKind,
    RewriteMode,
    RewritePolicy,
    SessionContext,
    TimeRange,
)
from infra.retrieval import RetrievalKind, Source

_VALIDATION_REJECTION_COUNTERS = {
    # provider-failure retries (issue #35: plan/write gate 已删除,仅保留
    # provider 失败与空输出两类可重试原因)
    "PLAN_CALL_FAILED": "plan_call_failed_count",
    "EMPTY_WRITE": "empty_write_rejection_count",
    "WRITE_CALL_FAILED": "write_call_failed_count",
    # legacy single-call fallback
    "EMPTY_REWRITE_CANDIDATE": "empty_rewrite_candidate_rejection_count",
    "REWRITE_LLM_NOT_CONFIGURED": "rewrite_llm_not_configured_count",
    # degrade-to-KEEP outcomes (also counted by rewrite_downgraded_to_keep_count)
    "HONEST_EMPTY_KEEP": "honest_empty_keep_count",
    "PLAN_RETRY_EXHAUSTED_KEEP": "plan_retry_exhausted_keep_count",
    "WRITE_RETRY_EXHAUSTED_KEEP": "write_retry_exhausted_keep_count",
    "REWRITE_DOWNGRADED_TO_KEEP": "rewrite_downgraded_to_keep_count",
    "INSUBSTANTIVE_REWRITE_KEEP": "insubstantive_rewrite_rejection_count",
}
# Programming errors must fail loud, not be mistaken for provider errors and
# silently degraded to KEEP (see tests/test_rewrite_edit_point_path.py for the
# incident: a bad enum member reference raised AttributeError inside the plan
# try-block and every paragraph degraded to KEEP with no visible error).
_PROGRAMMING_ERRORS = (AttributeError, TypeError, NameError, ImportError, KeyError)
_RAW_CITATION_MARKER_RE = re.compile(
    r"(?:[\[【]\s*(?:引用|引文|citation)\s*"
    r"(?:(?:[:：]\s*)?\d+(?:\s*[,，;；]\s*\d+)*)?\s*[\]】]"
    r"|[\[【]\s*(?:来源|source)\s*[:：]\s*[\]】]"
    r"|[（(]\s*(?:来源|source)\s*[:：]\s*[）)]"
    r"|(?:来源|source)\s*[:：]\s*(?=(?:[。；，、！？.!?]|$)))",
    re.I,
)


def _normalized_substantive_text(value: str) -> str:
    """Ignore formatting/punctuation when deciding whether Rewrite changed prose."""

    normalized = unicodedata.normalize("NFKC", value or "")
    return "".join(
        char
        for char in normalized
        if not char.isspace()
        and not unicodedata.category(char).startswith(("P", "S"))
    ).casefold()


def _is_substantive_rewrite(original: str, proposal: str) -> bool:
    return _normalized_substantive_text(original) != _normalized_substantive_text(
        proposal
    )


def _materialize_rewrite_map(
    paragraph: ParagraphRecord,
    rewrite_map: RewriteMap,
) -> tuple[str | None, str]:
    """Deterministically apply a Plan map without a second LLM call.

    ``RewriteMap.entries`` is the authoritative contract. Entries must be in
    source order, target a non-empty span in the untouched original paragraph,
    and provide non-empty replacement text.  Rejecting an ambiguous/broken map
    is safer than allowing a writer model to reinterpret it or silently delete
    content.
    """

    if rewrite_map.paragraph_id != paragraph.paragraph_id:
        return None, "PLAN_PARAGRAPH_ID_MISMATCH"
    if rewrite_map.honest_empty or not rewrite_map.entries:
        return None, "HONEST_EMPTY_KEEP"

    original = paragraph.original_content
    located: list[tuple[int, int, int, object]] = []
    for index, entry in enumerate(rewrite_map.entries):
        original_span = entry.original_span
        new_phrasing = entry.new_phrasing
        if not original_span:
            return None, f"PLAN_EMPTY_ORIGINAL_SPAN:{index}"
        # An empty Plan replacement is not permission to delete source text.
        # Treat it as a no-op and expose neither a revision nor a change row.
        if not new_phrasing:
            continue
        start = original.find(original_span)
        if start < 0:
            return None, f"PLAN_TARGET_NOT_FOUND:{index}"
        if original.find(original_span, start + 1) >= 0:
            return None, f"PLAN_TARGET_AMBIGUOUS:{index}"
        located.append((start, start + len(original_span), index, entry))

    if not located:
        return None, "PLAN_NO_EFFECTIVE_ENTRIES"
    located.sort(key=lambda item: item[0])
    for current, following in zip(located, located[1:], strict=False):
        if current[1] > following[0]:
            return None, f"PLAN_TARGET_OVERLAP:{current[2]}:{following[2]}"

    cursor = 0
    output: list[str] = []
    for start, end, _index, entry in located:
        output.append(original[cursor:start])
        output.append(entry.new_phrasing)
        cursor = end
    output.append(original[cursor:])
    return "".join(output), ""


def _plan_bound_source_ids(rewrite_map: RewriteMap) -> list[str]:
    """Return only evidence IDs actually bound by accepted Plan entries."""

    return list(
        dict.fromkeys(
            entry.bound_evidence_id
            for entry in rewrite_map.entries
            if entry.bound_evidence_id and entry.new_phrasing
        )
    )


def _missing_plan_source_ids(
    rewrite_map: RewriteMap,
    sources: list[Source],
) -> list[str]:
    available = {source.source_id for source in sources}
    return [
        source_id
        for source_id in _plan_bound_source_ids(rewrite_map)
        if source_id not in available
    ]
@dataclass
class ParagraphRewriteOutcome:
    proposed_rewrites: dict[str, str] = field(default_factory=dict)
    rewrite_metadata: dict[str, RewriteMetadata] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)


def _mode(rewrite_type: ParagraphJudgmentRewriteType) -> RewriteMode:
    return {
        ParagraphJudgmentRewriteType.FACT_CORRECTION: RewriteMode.CORRECTION,
        ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT: RewriteMode.EVIDENCE_ENHANCEMENT,
        ParagraphJudgmentRewriteType.EDITORIAL_REWRITE: RewriteMode.EDITORIAL_REWRITE,
    }[rewrite_type]


def _policy(rewrite_type: ParagraphJudgmentRewriteType) -> RewritePolicy:
    return {
        ParagraphJudgmentRewriteType.FACT_CORRECTION: RewritePolicy.EVIDENCE_CORRECTION,
        ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT: RewritePolicy.EVIDENCE_ENHANCEMENT,
        ParagraphJudgmentRewriteType.EDITORIAL_REWRITE: RewritePolicy.PRESERVE_AND_CLARIFY,
    }[rewrite_type]


def _public_rewrite_type(decision: ParagraphJudgmentDecision) -> str:
    if decision.rewrite_type is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE:
        return "DOCUMENT_INTERNAL"
    return (
        "EVIDENCE_BACKED"
        if decision.source_ids or decision.structured_result_ids
        else "JUDGMENT_DRIVEN"
    )


def _explanation_excerpt(value: str, limit: int = 58) -> str:
    text = re.sub(r"\s+", " ", value or "").strip(" ，。；：、")
    if len(text) <= limit:
        return text
    return next(
        (
            row.strip(" ，。；：、")
            for row in re.split(r"[。！？；，,]+", text)
            if 6 <= len(row.strip(" ，。；：、")) <= limit
        ),
        "",
    )


def _final_diff_change_summary(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
) -> str:
    """Describe only operations visible between the original and final text."""

    def normalize(value: str) -> str:
        return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", value or "").casefold()

    def units(value: str) -> list[str]:
        body = re.sub(r"(?m)^\s*#{1,6}\s*[^\n]+\n?", "", value or "", count=1)
        return list(
            dict.fromkeys(
                row.strip(" \r\n，。；：、")
                for row in re.split(r"[。！？；\n]+", body)
                if 6 <= len(row.strip(" \r\n，。；：、")) <= 72
            )
        )

    original_units = units(original)
    final_units = units(proposal)
    original_by_norm = {normalize(value): value for value in original_units}
    final_by_norm = {normalize(value): value for value in final_units}
    removed = [value for key, value in original_by_norm.items() if key not in final_by_norm]
    added = [value for key, value in final_by_norm.items() if key not in original_by_norm]
    original_heading = next(
        (line.strip() for line in original.splitlines() if line.strip().startswith("#")),
        "",
    )
    final_heading = next(
        (line.strip() for line in proposal.splitlines() if line.strip().startswith("#")),
        "",
    )
    topic = re.sub(r"^#{1,6}\s*", "", original_heading).strip() or _explanation_excerpt(original, 32) or "本段"
    issue = re.sub(
        r"SECTION_BLOCK|HEADING|DOCUMENT_INTERNAL|Validator|fallback|fact_closed",
        "",
        decision.diagnosis_title or "",
        flags=re.I,
    ).strip(" ，。；：、")
    lead = f"为处理“{issue or topic}”所指向的具体问题，"
    if original_heading and final_heading and original_heading != final_heading:
        action = f"调整了标题，由“{original_heading.lstrip('# ').strip()}”改为“{final_heading.lstrip('# ').strip()}”"
    elif normalize(original) == normalize(proposal):
        if len(original_units) < len(final_units):
            action = "拆分了原文中的过载句，使各项既有信息分别成句"
        elif len(original_units) > len(final_units):
            action = "合并了语义重复或紧密相连的句子，使段落衔接更紧凑"
        else:
            action = "调整了标点、句界或段内停顿，未改变任何实质表述"
    elif added and removed:
        action = f"将“{removed[0]}”调整为“{added[0]}”"
    elif added:
        action = f"补充了最终文本中可见的完整表述“{added[0]}”"
    elif removed:
        action = f"删除了原文中的完整表述“{removed[0]}”"
    elif [normalize(value) for value in original_units] != [normalize(value) for value in final_units]:
        action = "重新组织了原有句子顺序和衔接关系"
    else:
        action = "调整了原文已有措辞和句间衔接"
    protected = [
        _explanation_excerpt(value, 30)
        for value in decision.protected_constraints[:2]
        if _explanation_excerpt(value, 30)
    ]
    boundary = (
        f"受保护内容“{'、'.join(protected)}”保持不变"
        if protected
        else "原有主体、数值、职责、适用范围和规范强度保持不变"
    )
    return f"{lead}{action}；{boundary}。"


def _fallback_applied_change_summary(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
) -> str:
    """Describe an accepted plain-text Rewrite without inventing a change."""

    return _final_diff_change_summary(original, proposal, decision)


def _sources_for_edit_points(
    paragraph_id: str,
    approved_edit_points: list[tuple[int, dict[str, object], dict[str, object]]],
    bundles: dict[str, AISearchEvidenceBundle],
) -> list[Source]:
    """Extract sources relevant to approved edit_points from ai_search_bundles."""
    rows: list[Source] = []
    for bundle in bundles.values():
        if bundle.paragraph_id != paragraph_id:
            continue
        for source in bundle.sources:
            # 答案文本不是证据(issue #35):snippet/summary 为空即丢弃,不回落 bundle.answer。
            content = source.summary or source.snippet or ""
            if not content.strip():
                continue
            rows.append(
                Source(
                    source_id=source.source_id,
                    kind=RetrievalKind.NETWORK,
                    origin="bocha_ai_search",
                    title=source.title or None,
                    snippet=content,
                    locator=source.url,
                    admission_status="ACCEPTED",
                )
            )
    unique: dict[str, Source] = {}
    for row in rows:
        unique.setdefault(row.source_id, row)
    return list(unique.values())


def _rewrite_one_from_edit_points(
    paragraph: ParagraphRecord,
    paragraph_edit_points: dict[str, list[dict[str, object]]],
    credibility_judgments: dict[str, dict[str, object]] | None,
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    llm: RewriteLlmClient | None,
    arithmetic_errors: dict[str, dict[str, str]] | None = None,
) -> tuple[
    str,
    str | None,
    RewriteMetadata | None,
    str | None,
    bool,
    dict[str, object],
]:
    """Rewrite paragraph based on edit_points + credibility_judgments (issue #27)."""
    paragraph_id = paragraph.paragraph_id
    edit_points = paragraph_edit_points.get(paragraph_id, [])
    judgment = credibility_judgments.get(paragraph_id) if credibility_judgments else None

    # Filter to REWRITE-approved edit_points only
    approved_edit_points: list[tuple[int, dict[str, object], dict[str, object]]] = []
    if judgment:
        for ep_judgment in judgment.get("edit_point_judgments", []):
            if not isinstance(ep_judgment, dict):
                continue
            if ep_judgment.get("rewrite_signal") == "REWRITE":
                idx = ep_judgment["edit_point_index"]
                if idx < len(edit_points):
                    approved_edit_points.append((idx, edit_points[idx], ep_judgment))

    called = False
    provider_error = ""

    def _diag(
        *,
        reason: str = "",
        fallback_applied: bool = False,
    ) -> dict[str, object]:
        return {
            "route": "edit_point",
            "validation_reason": reason,
            "provider_error": provider_error,
            "fallback_applied": fallback_applied,
            "approved_edit_point_count": len(approved_edit_points),
        }

    def _downgrade(reason: str, *, called_flag: bool) -> tuple[
        str, str | None, RewriteMetadata | None, str | None, bool, dict[str, object]
    ]:
        return (
            paragraph_id,
            None,
            None,
            reason,
            called_flag,
            _diag(reason=reason, fallback_applied=True),
        )

    if not approved_edit_points:
        return _downgrade("NO_APPROVED_EDIT_POINTS", called_flag=False)

    if llm is None:
        return _downgrade("REWRITE_LLM_NOT_CONFIGURED", called_flag=False)

    # Build sources from ai_search_bundles
    sources = _sources_for_edit_points(paragraph_id, approved_edit_points, ai_search_bundles)

    if not hasattr(llm, "plan_rewrite"):
        return _downgrade("EDIT_POINT_REQUIRES_PLAN", called_flag=False)

    # ---- plan → deterministic materialization (edit_point path) ----
    approved_map: RewriteMap | None = None
    plan_reason = ""
    for _attempt in range(_plan_retries()):
        called = True
        envelope = None
        try:
            # The plan seam is decision-shaped (issue #16): the decision must
            # carry the real EditPoint rewrite_instructions and original
            # anchors, or they never reach the plan LLM (issue #21).
            envelope = llm.plan_rewrite(
                paragraph=paragraph,
                decision=_decision_from_edit_points(
                    paragraph_id,
                    approved_edit_points,
                    sources,
                    arithmetic_error=(arithmetic_errors or {}).get(paragraph_id),
                ),
                sources=sources,
                session_context=session_context,
            )
        except _PROGRAMMING_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            provider_error = f"{type(exc).__name__}: {exc}"
            envelope = None
        if envelope is None:
            plan_reason = provider_error or "PLAN_CALL_FAILED"
            continue
        rewrite_map = envelope.map
        # ⑦ honest-empty → KEEP, no secret fallback.
        if rewrite_map.honest_empty or not rewrite_map.entries:
            return _downgrade("HONEST_EMPTY_KEEP", called_flag=True)
        # Skip detailed validation for now (edit_point path has different rules)
        approved_map = rewrite_map
        break
    else:
        return _downgrade(
            plan_reason or "PLAN_RETRY_EXHAUSTED_KEEP", called_flag=True
        )

    proposal_text, materialization_error = _materialize_rewrite_map(
        paragraph,
        approved_map,
    )
    if proposal_text is None:
        return _downgrade(materialization_error, called_flag=True)
    if not _is_substantive_rewrite(paragraph.original_content, proposal_text):
        return _downgrade("INSUBSTANTIVE_REWRITE_KEEP", called_flag=True)
    missing_source_ids = _missing_plan_source_ids(approved_map, sources)
    if missing_source_ids:
        return _downgrade(
            f"PLAN_BOUND_SOURCE_NOT_AVAILABLE:{','.join(missing_source_ids)}",
            called_flag=True,
        )
    bound_source_ids = _plan_bound_source_ids(approved_map)
    source_by_id = {source.source_id: source for source in sources}
    metadata = RewriteMetadata(
            paragraph_id=paragraph_id,
            # 公共词表(与 _public_rewrite_type 同规则):有准入来源即
            # EVIDENCE_BACKED,否则 JUDGMENT_DRIVEN。内部身份由
            # search_rewrite_type="EDIT_POINT" / direct_decision_source 携带,
            # 不得把内部标签写进该字段(result_projector 按公共枚举强转)。
            rewrite_type=(
                "EVIDENCE_BACKED" if bound_source_ids else "JUDGMENT_DRIVEN"
            ),
            diagnosis_title="edit_point改写",
            diagnosis_content=f"改写 {len(approved_edit_points)} 处锚点",
            revision_reason_plan="基于edit_point改写",
            revision_basis="edit_point + credibility_judgment",
            applied_change_summary=f"改写 {len(approved_edit_points)} 处锚点",
            applied_change_summary_fallback=False,
            hypothesis_ids=[],
            source_ids=bound_source_ids,
            structured_result_ids=[],
            decision_reason="EDIT_POINT_REWRITE",
            rewrite_mode=RewriteMode.EVIDENCE_ENHANCEMENT,
            quality_status="PASSED",
            quality_grade="SUBSTANTIVE",
            claim_type=ClaimType.DESCRIPTIVE_CONTENT,
            rewrite_policy=RewritePolicy.EVIDENCE_ENHANCEMENT,
            rewrite_execution_kind=RewriteExecutionKind.EVIDENCE_REWRITE,
            search_rewrite_type="EDIT_POINT",
            source_urls=[
                source_by_id[source_id].locator or ""
                for source_id in bound_source_ids
                if source_id in source_by_id
            ],
            evidence_type="",
            source_confidence="MEDIUM",
            direct_decision_source="CREDIBILITY_JUDGE",
            rewrite_map=approved_map,
        )
    return (
        paragraph_id,
        proposal_text,
        metadata,
        None,
        called,
        _diag(reason=""),
    )


def _decision_from_edit_points(
    paragraph_id: str,
    approved_edit_points: list[tuple[int, dict[str, object], dict[str, object]]],
    sources: list[Source],
    arithmetic_error: dict[str, str] | None = None,
) -> ParagraphJudgmentDecision:
    """Build the plan-step decision from the real approved edit_points.

    The ``plan_rewrite`` seam is decision-shaped (issue #16), so the real
    EditPoint Chinese ``rewrite_instruction``s and ``original_anchor``s must
    ride on the decision — instructions aggregated into
    ``rewrite_instruction``, anchors and scope carried in
    ``metadata["edit_point_instructions"]`` (surfaced into the plan prompt by
    ``build_plan_prompt``). A placeholder decision starves the plan LLM and
    forces every paragraph to HONEST_EMPTY_KEEP (issue #21).

    KEEP 被 judge 改判 REWRITE 时语义为「整段改写」（issue #34）：KEEP 点
    契约上没有 anchor / rewrite_instruction，改写范围为整个段落。
    算术核验结果（确定性裁决）经 ``metadata["arithmetic_errors"]`` 注入
    plan prompt，改写时必须采用重算后的正确值（issue #34）。
    """
    from domain import AISearchSourceConfidence

    anchor_instructions: list[dict[str, object]] = []
    instruction_lines: list[str] = []
    for ep_index, edit_point, ep_judgment in approved_edit_points:
        edit_class = str(edit_point.get("edit_class") or "")
        instruction = str(
            ep_judgment.get("refined_rewrite_instruction")
            or edit_point.get("rewrite_instruction")
            or ""
        ).strip()
        anchor = str(edit_point.get("original_anchor") or "").strip()
        if edit_class == "KEEP":
            # KEEP 改判 REWRITE = 整段改写：无任何局部定位依据（issue #34）。
            anchor = ""
            if not instruction:
                instruction = str(ep_judgment.get("rewrite_reason") or "").strip()
        anchor_instructions.append(
            {
                "index": ep_index,
                "original_anchor": anchor,
                "scope_description": str(edit_point.get("scope_description") or ""),
                "edit_class": edit_class,
                "rewrite_instruction": instruction,
                "rewrite_reason": str(ep_judgment.get("rewrite_reason") or ""),
            }
        )
        if instruction:
            target = f"锚点「{anchor}」" if anchor else "整段"
            instruction_lines.append(f"{len(instruction_lines) + 1}. {target}：{instruction}")
    rewrite_instruction = "\n".join(instruction_lines)
    source_ids = [s.source_id for s in sources]
    metadata: dict[str, object] = {"edit_point_instructions": anchor_instructions}
    if arithmetic_error:
        metadata["arithmetic_errors"] = render_arithmetic_error(arithmetic_error)
    return ParagraphJudgmentDecision(
        paragraph_id=paragraph_id,
        rewrite_type=ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
        reason="EDIT_POINT_DRIVEN",
        basis="edit_point改写",
        rewrite_instruction=rewrite_instruction,
        revision_reason_plan="基于edit_point改写",
        revision_basis="edit_point + credibility_judgment",
        source_ids=source_ids,
        source_urls=[s.locator or "" for s in sources if s.locator],
        internal_claim_ids=[],
        external_task_ids=[],
        structured_result_ids=[],
        protected_constraints=[],
        evidence_type=None,
        source_confidence=AISearchSourceConfidence.UNKNOWN,
        diagnosis_title="edit_point改写",
        diagnosis_content=rewrite_instruction,
        metadata=metadata,
    )


def _has_rewrite_approved_edit_points(
    paragraph_id: str,
    paragraph_edit_points: dict[str, list[dict[str, object]]],
    credibility_judgments: dict[str, dict[str, object]] | None,
) -> bool:
    """Check if paragraph has any edit_points with rewrite_signal == "REWRITE"."""
    if not credibility_judgments or paragraph_id not in credibility_judgments:
        return False

    judgment = credibility_judgments[paragraph_id]
    edit_point_judgments = judgment.get("edit_point_judgments", [])

    return any(
        epj.get("rewrite_signal") == "REWRITE"
        for epj in edit_point_judgments
        if isinstance(epj, dict)
    )


def _sources(
    decision: ParagraphJudgmentDecision,
    bundles: dict[str, AISearchEvidenceBundle],
) -> list[Source]:
    wanted = set(decision.source_ids)
    # An empty selection must not silently turn the paragraph's complete source
    # pool into evidence.  Source-to-change alignment starts with the Judgment
    # node explicitly selecting the sources that support its allowed change.
    if not wanted:
        return []
    rows: list[Source] = []
    for bundle in bundles.values():
        if bundle.paragraph_id != decision.paragraph_id:
            continue
        for source in bundle.sources:
            if wanted and source.source_id not in wanted:
                continue
            # 答案文本不是证据(issue #35):snippet/summary 为空即丢弃,不回落 bundle.answer。
            content = source.summary or source.snippet or ""
            if not content.strip():
                continue
            rows.append(
                Source(
                    source_id=source.source_id,
                    kind=RetrievalKind.NETWORK,
                    origin="bocha_ai_search",
                    title=source.title or None,
                    snippet=content,
                    locator=source.url,
                    admission_status="ACCEPTED",
                )
            )
    unique: dict[str, Source] = {}
    for row in rows:
        unique.setdefault(row.source_id, row)
    return list(unique.values())[:5]


def _strip_raw_citation_markers(value: str) -> str:
    """Remove unresolved inline citation placeholders, not source metadata."""

    return _RAW_CITATION_MARKER_RE.sub("", value or "").strip()


def _scope_contract(decision: ParagraphJudgmentDecision) -> dict[str, object]:
    return dict(decision.metadata.get("evidence_scope_contract") or {})


def _max_workers() -> int:
    raw = os.getenv("HYPOARGUS_REWRITE_CONCURRENCY", "8")
    try:
        return max(1, min(32, int(raw)))
    except ValueError:
        return 8


def _plan_retries() -> int:
    """Per-paragraph plan-call / plan-gate retry budget (issue #16)."""

    raw = os.getenv("HYPOARGUS_REWRITE_PLAN_RETRIES", "2")
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def _write_retries() -> int:
    """Per-paragraph write-call / write-gate retry budget (issue #16)."""

    raw = os.getenv("HYPOARGUS_REWRITE_WRITE_RETRIES", "2")
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


# _deterministic_safe_fallback removed (issue #14): empty output → KEEP, no secret punctuation backfill.

def rewrite_paragraphs(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient | None,
    paragraph_edit_points: dict[str, list[dict[str, object]]] | None = None,
    credibility_judgments: dict[str, dict[str, object]] | None = None,
    arithmetic_errors: dict[str, dict[str, str]] | None = None,
) -> ParagraphRewriteOutcome:
    """Generate at most one candidate per non-KEEP paragraph decision.

    Supports two input modes:
    1. Legacy hypothesis-driven: uses decisions dict (ParagraphJudgmentDecision)
    2. New edit_point-driven: uses paragraph_edit_points + credibility_judgments
    """

    outcome = ParagraphRewriteOutcome(
        diagnostics={
            # Compatibility aggregate: after Write removal every Rewrite LLM
            # call is exactly one Plan call.
            "rewrite_llm_call_count": 0,
            "rewrite_plan_call_count": 0,
            "rewrite_write_call_count": 0,
            "rewrite_call_count": 0,
            "generated_rewrite_count": 0,
            "substantive_rewrite_count": 0,
            "rewrite_validation_rejection_count": 0,
            # provider-failure / empty-output counters (issue #35: gate 计数器已删)
            "plan_call_failed_count": 0,
            "empty_write_rejection_count": 0,
            "write_call_failed_count": 0,
            # legacy single-call fallback
            "empty_rewrite_candidate_rejection_count": 0,
            "rewrite_llm_not_configured_count": 0,
            # degrade-to-KEEP outcomes (issue #16 retry strategy)
            "honest_empty_keep_count": 0,
            "plan_retry_exhausted_keep_count": 0,
            "write_retry_exhausted_keep_count": 0,
            "rewrite_downgraded_to_keep_count": 0,
            "rewrite_success_count": 0,
            "rewrite_max_concurrency": _max_workers(),
            "plan_retry_limit": _plan_retries(),
            "write_retry_limit": _write_retries(),
            "generic_revision_reason_fallback_count": 0,
            "internal_instruction_conflict_count": sum(
                len(
                    dict(decision.metadata or {}).get(
                        "internal_instruction_conflict_ids", []
                    )
                )
                for decision in decisions.values()
            ),
            "external_no_safe_allowed_claim_count": sum(
                bool(
                    dict(decision.metadata or {}).get(
                        "external_no_safe_allowed_claim"
                    )
                )
                for decision in decisions.values()
            ),
            "scope_region_false_positive_prevented_count": sum(
                int(
                    dict(
                        dict(decision.metadata or {}).get(
                            "evidence_scope_contract", {}
                        )
                    ).get("region_false_positive_prevented_count", 0)
                )
                for decision in decisions.values()
            ),
            "scope_time_false_positive_prevented_count": sum(
                int(
                    dict(
                        dict(decision.metadata or {}).get(
                            "evidence_scope_contract", {}
                        )
                    ).get("time_false_positive_prevented_count", 0)
                )
                for decision in decisions.values()
            ),
            "validation_rejection_samples": [],
            "rewrite_validator_warning_count": 0,
        }
    )
    arguments_by_paragraph: dict[str, list[Argument]] = {}
    for argument in argument_tree:
        arguments_by_paragraph.setdefault(argument.paragraph_id, []).append(argument)

    # Select work based on input mode: edit_point-driven or legacy hypothesis-driven
    if paragraph_edit_points is not None:
        # NEW: edit_point-driven path (issue #27)
        work = [
            paragraph
            for paragraph in paragraph_list
            if paragraph.paragraph_id in paragraph_edit_points
            and _has_rewrite_approved_edit_points(
                paragraph.paragraph_id,
                paragraph_edit_points,
                credibility_judgments,
            )
        ]
    else:
        # LEGACY: hypothesis-driven path
        work = [
            paragraph
            for paragraph in paragraph_list
            if (
                (decision := decisions.get(paragraph.paragraph_id)) is not None
                and decision.rewrite_type is not None
            )
        ]

    def rewrite_one(
        paragraph: ParagraphRecord,
    ) -> tuple[
        str,
        str | None,
        RewriteMetadata | None,
        str | None,
        bool,
        dict[str, object],
    ]:
        # Detect input mode: edit_point-driven or legacy hypothesis-driven
        if paragraph_edit_points is not None and paragraph.paragraph_id in paragraph_edit_points:
            return _rewrite_one_from_edit_points(
                paragraph,
                paragraph_edit_points,
                credibility_judgments,
                ai_search_bundles,
                session_context,
                llm,
                arithmetic_errors,
            )

        # LEGACY hypothesis-driven path
        decision = decisions.get(paragraph.paragraph_id)
        assert decision is not None and decision.rewrite_type is not None
        rewrite_type = decision.rewrite_type
        sources = _sources(decision, ai_search_bundles)
        mode = _mode(rewrite_type)
        policy = _policy(rewrite_type)
        scope_contract = _scope_contract(decision)
        has_external_evidence = bool(
            (sources or decision.structured_result_ids)
            and (
                scope_contract.get("has_safe_allowed_claim")
                if scope_contract
                else True
            )
        )
        allowed_assertions = [
            str(value)
            for value in scope_contract.get("allowed_evidence_claims", [])
            if value
        ]
        forbidden_assertions = list(
            dict.fromkeys(
                [
                    *decision.protected_constraints,
                    *(
                        str(value)
                        for value in scope_contract.get("forbidden_transfers", [])
                        if value
                    ),
                ]
            )
        )
        action = RewriteActionUnit(
            item_id=(decision.external_task_ids or decision.internal_claim_ids or [paragraph.paragraph_id])[0],
            hypothesis_id=(decision.external_task_ids or decision.internal_claim_ids or [paragraph.paragraph_id])[0],
            target_text="",
            effective_verdict=(
                EvidenceVerdict.SUPPORTED
                if rewrite_type is not ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                else EvidenceVerdict.INCONCLUSIVE
            ),
            rewrite_mode=mode,
            selected_action=rewrite_type.value,
            rewrite_instruction=decision.rewrite_instruction,
            supporting_citation_ids=list(decision.source_ids),
            allowed_assertions=allowed_assertions,
            forbidden_assertions=forbidden_assertions,
            claim_type=ClaimType.DESCRIPTIVE_CONTENT,
            rewrite_policy=policy,
            rewrite_execution_kind=(
                RewriteExecutionKind.EVIDENCE_REWRITE
                if has_external_evidence
                else RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
            ),
        )
        plan = ParagraphRewritePlan(
            paragraph_id=paragraph.paragraph_id,
            primary_mode=mode,
            rewrite_modes=[mode],
            claim_directions=[ClaimDirection.REVERSE_REVISION_HYPOTHESIS],
            reverse_hypothesis_ids=[*decision.internal_claim_ids, *decision.external_task_ids],
            positive_citation_ids=list(decision.source_ids),
            action_units=[action],
            allowed_assertions=allowed_assertions,
            forbidden_assertions=forbidden_assertions,
            trigger_reasons=[decision.reason],
            certainty_level=RewriteCertainty.MEDIUM,
            diagnosis=[decision.reason],
            selected_actions={action.item_id: rewrite_type.value},
            primary_policy=policy,
            primary_execution_kind=action.rewrite_execution_kind,
        )
        called = False
        provider_error = ""

        def _diag(
            *,
            reason: str = "",
            fallback_applied: bool = False,
        ) -> dict[str, object]:
            return {
                "lexical_only_atoms_ignored": [],
                "fact_closed": bool(scope_contract.get("fact_closed")),
                "has_safe_allowed_claim": bool(
                    scope_contract.get("has_safe_allowed_claim")
                ),
                "route": "internal"
                if rewrite_type is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                else "external",
                "rewrite_type": rewrite_type.value,
                "validation_reason": reason,
                "provider_error": provider_error,
                "fallback_applied": fallback_applied,
                "candidate_corrected": False,
                "candidate_preserved_after_warning": False,
            }

        def _success_metadata(
            final_text: str,
            applied_change_summary: str,
            *,
            rewrite_map: RewriteMap | None = None,
        ) -> RewriteMetadata:
            applied_change_summary_fallback = not bool(applied_change_summary)
            if applied_change_summary_fallback:
                applied_change_summary = _fallback_applied_change_summary(
                    paragraph.original_content,
                    final_text,
                    decision,
                )
            bound_source_ids = (
                _plan_bound_source_ids(rewrite_map) if rewrite_map is not None else []
            )
            source_by_id = {source.source_id: source for source in sources}
            return RewriteMetadata(
                paragraph_id=paragraph.paragraph_id,
                rewrite_type=(
                    "EVIDENCE_BACKED"
                    if bound_source_ids
                    else "JUDGMENT_DRIVEN"
                    if rewrite_map is not None
                    else _public_rewrite_type(decision)
                ),
                diagnosis_title=decision.diagnosis_title,
                diagnosis_content=decision.diagnosis_content,
                revision_reason_plan=decision.revision_reason_plan or decision.reason,
                revision_basis=decision.revision_basis or decision.basis,
                applied_change_summary=applied_change_summary,
                applied_change_summary_fallback=applied_change_summary_fallback,
                hypothesis_ids=list(dict.fromkeys([*decision.internal_claim_ids, *decision.external_task_ids])),
                source_ids=(bound_source_ids if rewrite_map is not None else list(decision.source_ids)),
                structured_result_ids=list(decision.structured_result_ids),
                decision_reason=decision.reason,
                rewrite_mode=mode,
                quality_status="PASSED",
                quality_grade="SUBSTANTIVE",
                claim_type=ClaimType.DESCRIPTIVE_CONTENT,
                rewrite_policy=policy,
                rewrite_execution_kind=action.rewrite_execution_kind,
                search_rewrite_type=rewrite_type.value,
                source_urls=(
                    [
                        source_by_id[source_id].locator or ""
                        for source_id in bound_source_ids
                        if source_id in source_by_id
                    ]
                    if rewrite_map is not None
                    else list(decision.source_urls)
                ),
                evidence_type=decision.evidence_type.value if decision.evidence_type else "",
                source_confidence=decision.source_confidence.value,
                direct_decision_source="PARAGRAPH_JUDGMENT",
                rewrite_map=rewrite_map,
            )

        def _downgrade(reason: str, *, called_flag: bool) -> tuple[
            str, str | None, RewriteMetadata | None, str | None, bool, dict[str, object]
        ]:
            return (
                paragraph.paragraph_id,
                None,
                None,
                reason,
                called_flag,
                _diag(reason=reason, fallback_applied=True),
            )

        if llm is None:
            return _downgrade("REWRITE_LLM_NOT_CONFIGURED", called_flag=False)

        use_plan_write = hasattr(llm, "plan_rewrite")

        if use_plan_write:
            # ---- plan → deterministic materialization ----
            approved_map: RewriteMap | None = None
            plan_reason = ""
            for _attempt in range(_plan_retries()):
                called = True
                envelope = None
                try:
                    envelope = llm.plan_rewrite(
                        paragraph=paragraph,
                        decision=decision,
                        sources=sources,
                        session_context=session_context,
                    )
                except _PROGRAMMING_ERRORS:
                    raise
                except Exception as exc:  # noqa: BLE001
                    provider_error = f"{type(exc).__name__}: {exc}"
                    envelope = None
                if envelope is None:
                    plan_reason = provider_error or "PLAN_CALL_FAILED"
                    continue
                rewrite_map = envelope.map
                # ⑦ honest-empty → KEEP, no secret fallback.
                if rewrite_map.honest_empty or not rewrite_map.entries:
                    return _downgrade("HONEST_EMPTY_KEEP", called_flag=True)
                # issue #35: plan-gate 已删除;map 由 plan prompt 的构造式指令
                # 约束(空 allowed set 时不得产生 [[id]] 指令),此处直接批准。
                approved_map = rewrite_map
                break
            else:
                # plan-gate exhausted → KEEP.
                return _downgrade(
                    plan_reason or "PLAN_RETRY_EXHAUSTED_KEEP", called_flag=True
                )

            proposal_text, materialization_error = _materialize_rewrite_map(
                paragraph,
                approved_map,
            )
            if proposal_text is None:
                return _downgrade(materialization_error, called_flag=True)
            if not _is_substantive_rewrite(
                paragraph.original_content, proposal_text
            ):
                return _downgrade("INSUBSTANTIVE_REWRITE_KEEP", called_flag=True)
            missing_source_ids = _missing_plan_source_ids(approved_map, sources)
            if missing_source_ids:
                return _downgrade(
                    f"PLAN_BOUND_SOURCE_NOT_AVAILABLE:{','.join(missing_source_ids)}",
                    called_flag=True,
                )
            metadata = _success_metadata(
                proposal_text,
                "",
                rewrite_map=approved_map,
            )
            return (
                paragraph.paragraph_id,
                proposal_text,
                metadata,
                None,
                called,
                _diag(),
            )

        # ---- legacy single-call fallback (propose_rewrite / rewrite_paragraph) ----
        # For adapters that have not migrated to the plan/write seam. Empty output
        # degrades to KEEP with no secret fallback (issue #14 invariant preserved);
        # issue #35 removed the write-gate, non-empty output is accepted directly.
        called = True
        proposal_obj = ""
        try:
            if hasattr(llm, "rewrite_paragraph"):
                proposal_obj = llm.rewrite_paragraph(
                    paragraph=paragraph,
                    decision=decision,
                    sources=sources,
                    session_context=session_context,
                    query_time_range=query_time_range,
                )
            else:
                proposal_obj = llm.propose_rewrite(
                    paragraph.paragraph_id,
                    paragraph.summary,
                    paragraph.original_content,
                    list(arguments_by_paragraph.get(paragraph.paragraph_id, [])),
                    sources,
                    session_context,
                    query_time_range,
                    None,
                    {paragraph.paragraph_id: decision.rewrite_instruction or decision.reason},
                    plan,
                )
        except Exception as exc:  # noqa: BLE001
            provider_error = f"{type(exc).__name__}: {exc}"
        proposal_text = _strip_raw_citation_markers(str(proposal_obj or ""))
        if not proposal_text:
            return _downgrade(
                provider_error or "EMPTY_REWRITE_CANDIDATE", called_flag=True
            )
        if not _is_substantive_rewrite(paragraph.original_content, proposal_text):
            return _downgrade("INSUBSTANTIVE_REWRITE_KEEP", called_flag=True)
        applied_change_summary = str(
            getattr(proposal_obj, "applied_change_summary", "") or ""
        ).strip()
        metadata = _success_metadata(proposal_text, applied_change_summary)
        return (
            paragraph.paragraph_id,
            proposal_text,
            metadata,
            None,
            called,
            _diag(),
        )

    if len(work) <= 1 or _max_workers() == 1:
        results = [rewrite_one(paragraph) for paragraph in work]
    else:
        workers = min(_max_workers(), len(work))
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="paragraph-rewrite",
        ) as executor:
            futures = [
                executor.submit(copy_context().run, rewrite_one, paragraph)
                for paragraph in work
            ]
            # Resolve in submission order so result projection stays stable.
            results = [future.result() for future in futures]

    for paragraph_id, proposal, metadata, error, called, validation_diagnostic in results:
        outcome.diagnostics["rewrite_call_count"] = (
            int(outcome.diagnostics["rewrite_call_count"]) + 1
        )
        if called:
            outcome.diagnostics["rewrite_llm_call_count"] = (
                int(outcome.diagnostics["rewrite_llm_call_count"]) + 1
            )
            outcome.diagnostics["rewrite_plan_call_count"] = (
                int(outcome.diagnostics["rewrite_plan_call_count"]) + 1
            )
        if error is not None:
            outcome.diagnostics["rewrite_validator_warning_count"] = int(
                outcome.diagnostics["rewrite_validator_warning_count"]
            ) + 1
            outcome.diagnostics["rewrite_validation_rejection_count"] = (
                int(outcome.diagnostics["rewrite_validation_rejection_count"]) + 1
            )
            rejection_counter = _VALIDATION_REJECTION_COUNTERS.get(error)
            if rejection_counter is not None:
                outcome.diagnostics[rejection_counter] = (
                    int(outcome.diagnostics.get(rejection_counter, 0)) + 1
                )
            samples = list(
                outcome.diagnostics.get("validation_rejection_samples", [])
            )
            if len(samples) < 20:
                samples.append(
                    {
                        "paragraph_id": paragraph_id,
                        "validation_reason": error,
                        **validation_diagnostic,
                    }
                )
                outcome.diagnostics["validation_rejection_samples"] = samples
        if proposal is None:
            # Degrade to KEEP (issue #14/#16): no proposal, no metadata, no secret
            # fallback. hitl2 copies the original bytes for this paragraph.
            outcome.diagnostics["rewrite_downgraded_to_keep_count"] = int(
                outcome.diagnostics.get("rewrite_downgraded_to_keep_count", 0)
            ) + 1
            continue
        outcome.proposed_rewrites[paragraph_id] = proposal
        outcome.rewrite_metadata[paragraph_id] = metadata
        if metadata.applied_change_summary_fallback:
            outcome.diagnostics["generic_revision_reason_fallback_count"] = (
                int(outcome.diagnostics["generic_revision_reason_fallback_count"])
                + 1
            )
        outcome.diagnostics["generated_rewrite_count"] = (
            int(outcome.diagnostics["generated_rewrite_count"]) + 1
        )
        outcome.diagnostics["substantive_rewrite_count"] = (
            int(outcome.diagnostics["substantive_rewrite_count"]) + 1
        )
        outcome.diagnostics["rewrite_success_count"] = (
            int(outcome.diagnostics["rewrite_success_count"]) + 1
        )
    return outcome


__all__ = [
    "ParagraphRewriteOutcome",
    "rewrite_paragraphs",
]

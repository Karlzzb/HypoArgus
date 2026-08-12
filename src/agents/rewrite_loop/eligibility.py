"""Verdict-to-rewrite planning.

Evidence verdicts describe what the evidence establishes.  They do not decide
whether a paragraph may be edited.  This module is the single source of truth
for translating a forward original claim or reverse revision hypothesis into
an auditable rewrite mode.
"""

from __future__ import annotations

import re
from collections import Counter
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from agents.judgment.claim_type import classify_claim_type
from agents.judgment.rewrite_policy import (
    inconclusive_action_for_policy,
    policy_execution_kind,
    policy_is_rewrite_attempt,
    select_rewrite_policy,
)
from agents.rewrite_loop.quality import (
    classify_paragraph_role,
    content_paragraph,
)
from agents.verification.internal_calculator import calculate_internal_claim
from domain import (
    Argument,
    ClaimDirection,
    ClaimProvenance,
    ClaimType,
    EvidenceDecision,
    EvidenceJudgmentMode,
    EvidenceRole,
    EvidenceVerdict,
    Hypothesis,
    HypothesisOrigin,
    HypothesisRelation,
    MergeAction,
    ParagraphRecord,
    ParagraphRole,
    ProgramContext,
    RewriteBlockReason,
    RewriteCertainty,
    RewriteEligibility,
    RewriteEligibilitySummary,
    RewriteExecutionKind,
    RewriteMode,
    RewritePolicy,
    VerificationRoute,
)
from infra.retrieval import Source

REWRITE_ACTIONS = frozenset(
    {MergeAction.REPLACE, MergeAction.REWRITE, MergeAction.SUPPLEMENT}
)

_HEADING_ONLY_RE = re.compile(r"^\s*#{1,6}\s+[^\n]+\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$")
_PURE_NUMBER_RE = re.compile(r"^\s*[（(]?[一二三四五六七八九十百\d]+[)）.、]?\s*$")
_TOC_RE = re.compile(r"^\s*.+(?:\.{3,}|…{2,})\s*\d+\s*$")
_METADATA_RE = re.compile(
    r"^\s*(?:目\s*录|编制单位|发布日期|版本号|文档编号)\s*(?:[:：].*)?$"
)
_SAFE_INCONCLUSIVE_ACTION_RE = re.compile(
    r"(?:降低|弱化|限定|改为|调整为|删除.{0,10}(?:归因|确定性)|标注.{0,8}(?:待核验|证据不足)|说明.{0,8}(?:待核验|证据不足))"
)
_ACTION_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:%|％|学分|学时|小时|周|门|项|人)?")
_ACTION_TECH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9+.#_/-]{1,}(?![A-Za-z0-9])")
_ACTION_DOC_RE = re.compile(r"《[^》]+》")


def _is_non_content_paragraph(text: str) -> bool:
    """Protect headings, table separators and standalone media/metadata rows."""

    return not content_paragraph(text)


def _accepted_sources(sources: list[Source]) -> dict[str, Source]:
    return {
        source.source_id: source
        for source in sources
        if source.admission_status == "ACCEPTED"
    }


# ---------------------------------------------------------------------------
# #18: 确定性错域过滤
# 只丢冲突型错域；不要求"必须提及实体"（防饿死）。
# 三类：教育层次冲突（本科 query 撞明显中职/专科口径）、
#        地区冲突（employment_region 有值且结果明确属他地）、
#        法律咨询/民事诉讼站点。
# ---------------------------------------------------------------------------

# 明显中职/专科关键词（仅当本段文档为本科且结果以这些词开头/主讲时才丢）
_LOWER_EDU_LEVEL_TOKENS: frozenset[str] = frozenset(
    {
        "中职", "中等职业", "职业技术学校", "技工学校", "技工院校",
        "高职", "高等职业", "专科", "专科学校",
    }
)

# 法律咨询/民事诉讼站点（hostname 关键词，精确匹配，不误杀法学院）
_LEGAL_CONSULT_HOSTS: frozenset[str] = frozenset(
    {
        "64365.com", "law110.com", "lawtime.cn", "110.com",
        "lawyers.com.cn", "chinacourt.org",
        "itslaw.com", "lawyee.com",
    }
)

# 法律咨询 URL path 关键词（宽松止损：只丢明确的咨询/律所路径）
_LEGAL_CONSULT_PATH_TOKENS: frozenset[str] = frozenset(
    {"zixun", "律师", "法律咨询", "民事诉讼"}
)

# 已知的"本科"文档标识词；presence in snippet/title 视为本科口径结果
_UG_LEVEL_TOKENS: frozenset[str] = frozenset({"本科", "普通本科", "学士"})


def _text_has_any(text: str, tokens: frozenset[str]) -> bool:
    return any(tok in text for tok in tokens)


def _is_conflicting_domain_source(
    source: Source,
    *,
    program_context: ProgramContext | None,
) -> bool:
    """Return True when the source conflicts with the document's domain context.

    Rules (all deterministic, no LLM):

    1. **Legal-consult sites** — hostname or path contains a legal-consult
       marker.  These never belong in curriculum-revision evidence.

    2. **Education-level clash** — if the document is a undergraduate programme
       (``program_context`` present and ``major_name`` / ``scheme_name`` does
       NOT explicitly say 中职/专科), and the source snippet/title *primarily*
       describes 中职/专科/技工 content (i.e., the token appears at the very
       start or dominates the title), discard it.
       Guard: if the token also co-occurs with 本科/普通本科, assume the source
       is comparing the two tiers and keep it (比较语境).

    3. **Region clash** — if ``program_context.employment_region`` is set and
       the snippet/title's first clause explicitly names a *different* province
       or city (exact token match), discard it.
       Guard: keep sources that do NOT mention any region (region-neutral).
    """
    snippet = (source.snippet or "").strip()
    title = (source.title or "").strip()
    locator = (source.locator or "").strip()
    combined_text = f"{title} {snippet}"

    # ── Rule 1: legal-consult hostname / path ─────────────────────────────
    host = (urlparse(locator).hostname or "").casefold()
    path = (urlparse(locator).path or "").casefold()
    if any(lh in host for lh in _LEGAL_CONSULT_HOSTS):
        return True
    # Path-token check only applies to non-authoritative hosts: edu.cn / gov.cn
    # sites may legitimately contain legal-topic paths (e.g., law school courses).
    _is_edu_gov = host.endswith(".edu.cn") or host.endswith(".gov.cn")
    if not _is_edu_gov and _text_has_any(path, _LEGAL_CONSULT_PATH_TOKENS):
        return True
    if "法律咨询" in combined_text and "律师" in combined_text and not _is_edu_gov:
        return True

    # ── Rule 2: education-level clash ─────────────────────────────────────
    # Only apply when the document is plausibly undergraduate.
    is_ug_doc = program_context is not None and not _text_has_any(
        (program_context.scheme_name or "") + (program_context.major_name or ""),
        _LOWER_EDU_LEVEL_TOKENS,
    )
    if is_ug_doc:
        for tok in _LOWER_EDU_LEVEL_TOKENS:
            if tok in combined_text:
                # Guard: comparative context — result also mentions 本科
                if _text_has_any(combined_text, _UG_LEVEL_TOKENS):
                    break  # keep — it's comparing tiers
                # The token must be prominent (title or first 80 chars of snippet)
                prominent_text = title + " " + snippet[:80]
                if tok in prominent_text:
                    return True

    # ── Rule 3: region clash ──────────────────────────────────────────────
    region = (
        (program_context.employment_region or "").strip()
        if program_context is not None
        else ""
    )
    if region:
        # Extract first 100 chars of snippet for region signal
        lead = snippet[:100]
        lead_title = title
        # Known province/city abbreviations to check against
        # Only discard when region tokens from *another* region appear prominently
        # and our own region is NOT present.
        # Simple heuristic: pick single-char province abbreviations from the
        # region string vs the snippet — too fragile.  Instead: if the snippet
        # clearly starts with "XX省" / "XX市" and that province/city is NOT
        # a substring of `region`, mark conflicting.
        import re as _re
        region_lead_match = _re.match(r"^([^\s，、。：:（(]{2,4}(?:省|市|自治区|特别行政区))", lead)
        title_region_match = _re.match(r"^([^\s，、。：:（(]{2,4}(?:省|市|自治区|特别行政区))", lead_title)
        for rm in (region_lead_match, title_region_match):
            if rm:
                found_region = rm.group(1)
                # If found region is not a substring of our employment_region, it's foreign
                if found_region not in region and region not in found_region:
                    return True

    return False


def _apply_domain_filter(
    sources: list[Source],
    *,
    program_context: ProgramContext | None,
) -> tuple[list[Source], int]:
    """Return (kept_sources, filtered_count).

    Filtered sources are those identified as conflicting-domain by
    ``_is_conflicting_domain_source``.  They are excluded from the returned
    list; their count is reported for trace/audit purposes.
    """
    if program_context is None and True:
        # Still apply Rule 1 (legal-consult) even without program_context.
        pass
    kept: list[Source] = []
    filtered = 0
    for src in sources:
        if _is_conflicting_domain_source(src, program_context=program_context):
            filtered += 1
        else:
            kept.append(src)
    return kept, filtered


def _authoritative_source(source: Source) -> bool:
    """Return whether a source may establish policy/configuration obligations."""

    if source.kind.value in {"knowledge_base", "structured"}:
        return True
    host = (urlparse(source.locator or "").hostname or "").casefold()
    origin = (source.origin or "").casefold()
    return (
        host.endswith(".gov.cn")
        or host == "gov.cn"
        or host.endswith(".edu.cn")
        or host == "edu.cn"
        or "moe.gov.cn" in host
        or origin.endswith(".gov.cn")
        or origin.endswith(".edu.cn")
    )


def _expand_semantic_rewrite_target(
    target: str,
    paragraph_text: str,
    *,
    policy: RewritePolicy,
    verdict: EvidenceVerdict | None,
) -> str:
    """Use the full prose paragraph when the requested operation is structural.

    Previously a long paragraph-level hypothesis was executed against one short
    source sentence. A few synonym substitutions then passed the local action
    gate while the API exposed the whole paragraph as a successful rewrite.
    """

    if verdict is not EvidenceVerdict.INCONCLUSIVE:
        return target
    if policy not in {
        RewritePolicy.PRESERVE_AND_CLARIFY,
        RewritePolicy.PRESERVE_NORMATIVE_STRENGTH,
    }:
        return target
    paragraph = (paragraph_text or "").strip()
    if (
        len(re.sub(r"\s+", "", paragraph)) < 300
        or len(paragraph) > 5000
        or "|" in paragraph
    ):
        return target
    if len(re.sub(r"\s+", "", target)) >= len(re.sub(r"\s+", "", paragraph)) * 0.7:
        return target
    return paragraph


def _citation_groups(
    decision: EvidenceDecision | None,
    sources: list[Source],
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    admitted = _accepted_sources(sources)
    admitted_ids = list(admitted)
    if decision is None:
        return admitted_ids, [], [], [], []
    positive = [
        value
        for value in dict.fromkeys(decision.supporting_citation_ids)
        if value in admitted
    ]
    negative = [
        value
        for value in dict.fromkeys(decision.refuting_citation_ids)
        if value in admitted
    ]
    conflict = list(dict.fromkeys([*positive, *negative]))
    related = [
        value
        for value in dict.fromkeys(
            [*decision.supplementary_citation_ids, *decision.citation_ids]
        )
        if value in admitted and value not in set(conflict)
    ]
    return admitted_ids, positive, negative, conflict, related


def _mode_for(
    direction: ClaimDirection,
    verdict: EvidenceVerdict | None,
    *,
    positive: list[str],
    negative: list[str],
) -> tuple[RewriteMode, RewriteCertainty, str]:
    """Translate evidence semantics without reclassifying the verdict."""

    if verdict is None:
        return (
            RewriteMode.EDITORIAL_REWRITE,
            RewriteCertainty.EDITORIAL,
            "NO_EVIDENCE_DECISION",
        )
    if direction is ClaimDirection.FORWARD_ORIGINAL_CLAIM:
        if verdict is EvidenceVerdict.SUPPORTED:
            return (
                RewriteMode.KEEP_OR_ENHANCE if positive else RewriteMode.CAUTIOUS_REWRITE,
                RewriteCertainty.HIGH if positive else RewriteCertainty.LOW,
                "FORWARD_CLAIM_SUPPORTED"
                if positive
                else "FORWARD_SUPPORTED_WITHOUT_ADMITTED_SUPPORT",
            )
        if verdict is EvidenceVerdict.REFUTED:
            return (
                RewriteMode.CORRECTION if negative else RewriteMode.CAUTIOUS_REWRITE,
                RewriteCertainty.HIGH if negative else RewriteCertainty.LOW,
                "FORWARD_CLAIM_REFUTED",
            )
        if verdict is EvidenceVerdict.CONFLICT:
            return (
                RewriteMode.BALANCED_REWRITE,
                RewriteCertainty.MEDIUM,
                "FORWARD_CLAIM_CONFLICTING_EVIDENCE",
            )
        return (
            RewriteMode.CAUTIOUS_REWRITE,
            RewriteCertainty.LOW,
            "FORWARD_CLAIM_INCONCLUSIVE",
        )

    if verdict is EvidenceVerdict.SUPPORTED:
        return (
            RewriteMode.EVIDENCE_ENHANCEMENT
            if positive
            else RewriteMode.CAUTIOUS_REWRITE,
            RewriteCertainty.HIGH if positive else RewriteCertainty.LOW,
            "REVISION_HYPOTHESIS_SUPPORTED"
            if positive
            else "REVISION_SUPPORTED_WITHOUT_ADMITTED_SUPPORT",
        )
    if verdict is EvidenceVerdict.REFUTED:
        return (
            RewriteMode.REJECTED_HYPOTHESIS_CONSTRAINT,
            RewriteCertainty.HIGH if negative else RewriteCertainty.MEDIUM,
            "REVISION_HYPOTHESIS_REFUTED",
        )
    if verdict is EvidenceVerdict.CONFLICT:
        return (
            RewriteMode.BALANCED_REWRITE,
            RewriteCertainty.MEDIUM,
            "REVISION_HYPOTHESIS_CONFLICTING_EVIDENCE",
        )
    return (
        RewriteMode.CAUTIOUS_REWRITE,
        RewriteCertainty.LOW,
        "REVISION_HYPOTHESIS_INCONCLUSIVE",
    )


def _mode_for_policy(policy: RewritePolicy) -> RewriteMode:
    return {
        RewritePolicy.EVIDENCE_ENHANCEMENT: RewriteMode.EVIDENCE_ENHANCEMENT,
        RewritePolicy.EVIDENCE_CORRECTION: RewriteMode.CORRECTION,
        RewritePolicy.BALANCED_REWRITE: RewriteMode.BALANCED_REWRITE,
        RewritePolicy.CAUTIOUS_OUTCOME_REWRITE: RewriteMode.CAUTIOUS_REWRITE,
        RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE: RewriteMode.CAUTIOUS_REWRITE,
        RewritePolicy.WEAKEN_CAUSALITY: RewriteMode.CAUTIOUS_REWRITE,
        RewritePolicy.CLARIFY_QUANTIFIED_SCOPE: RewriteMode.CAUTIOUS_REWRITE,
        RewritePolicy.INTERNAL_CALCULATION_CORRECTION: RewriteMode.CORRECTION,
        RewritePolicy.INTERNAL_CONSISTENCY_CORRECTION: RewriteMode.CORRECTION,
        RewritePolicy.PRESERVE_NORMATIVE_STRENGTH: RewriteMode.KEEP_OR_ENHANCE,
        RewritePolicy.PRESERVE_CONFIGURATION: RewriteMode.KEEP_OR_ENHANCE,
        RewritePolicy.PRESERVE_METADATA: RewriteMode.KEEP_OR_ENHANCE,
        RewritePolicy.PRESERVE_FORM_FIELD: RewriteMode.KEEP_OR_ENHANCE,
        RewritePolicy.PRESERVE_AND_CLARIFY: RewriteMode.KEEP_OR_ENHANCE,
        RewritePolicy.KEEP_OR_ENHANCE: RewriteMode.KEEP_OR_ENHANCE,
        RewritePolicy.NO_OP: RewriteMode.KEEP_OR_ENHANCE,
    }[policy]


def _assertion_boundaries(
    direction: ClaimDirection,
    verdict: EvidenceVerdict | None,
    target_text: str,
) -> tuple[list[str], list[str]]:
    target = target_text.strip()
    if not target:
        return [], []
    if verdict is None:
        return [], [f"缺少证据裁决，不得新增或采用：{target}"]
    if verdict is EvidenceVerdict.SUPPORTED:
        return [target], []
    if verdict is EvidenceVerdict.REFUTED:
        # A refuted original claim must be corrected; a refuted revision idea
        # must not be smuggled into the paragraph.
        return [], [target]
    if verdict is EvidenceVerdict.CONFLICT:
        return [f"仅可将以下内容写成有条件或存在分歧的表述：{target}"], [
            f"不得把以下内容写成单一确定结论：{target}"
        ]
    if direction is ClaimDirection.REVERSE_REVISION_HYPOTHESIS:
        return [f"仅可审慎考虑，不得写成已证实事实：{target}"], []
    return [], [f"不得新增对以下内容的确定性事实断言：{target}"]


class SingleRewriteEligibility(BaseModel):
    """Auditable rewrite planning result for one explicit paragraph request."""

    paragraph_id: str
    item_id: str
    claim_direction: ClaimDirection = ClaimDirection.FORWARD_ORIGINAL_CLAIM
    effective_verdict: EvidenceVerdict | None = None
    rewrite_mode: RewriteMode = RewriteMode.EDITORIAL_REWRITE
    trigger_reason: str = ""
    supporting_citation_ids: list[str] = Field(default_factory=list)
    refuting_citation_ids: list[str] = Field(default_factory=list)
    admitted_citation_ids: list[str] = Field(default_factory=list)
    allowed_assertions: list[str] = Field(default_factory=list)
    forbidden_assertions: list[str] = Field(default_factory=list)
    certainty_level: RewriteCertainty = RewriteCertainty.EDITORIAL
    eligible: bool = True
    blocked_reason: RewriteBlockReason | None = None


def compute_single_rewrite_eligibility(
    paragraph_id: str,
    item_id: str,
    decision: EvidenceDecision | None,
    citations: list[Source],
    *,
    original_content: str = "",
    explicit_revision_request: bool = True,
) -> SingleRewriteEligibility:
    """Plan an explicit single-paragraph revision.

    Single-paragraph callers asked for a revision.  Missing or inconclusive
    evidence therefore selects a bounded editorial/cautious mode instead of
    returning the original text unchanged.
    """

    admitted, positive, negative, _, _ = _citation_groups(decision, citations)
    direction = (
        decision.claim_direction
        if decision is not None
        else ClaimDirection.FORWARD_ORIGINAL_CLAIM
    )
    verdict = decision.effective_verdict if decision is not None else None
    mode, certainty, reason = _mode_for(
        direction, verdict, positive=positive, negative=negative
    )
    target = decision.target_text if decision is not None else original_content
    allowed, forbidden = _assertion_boundaries(direction, verdict, target)
    blocked = (
        RewriteBlockReason.NO_REWRITE_SIGNAL
        if not explicit_revision_request
        else None
    )
    return SingleRewriteEligibility(
        paragraph_id=paragraph_id,
        item_id=item_id,
        claim_direction=direction,
        effective_verdict=verdict,
        rewrite_mode=mode,
        trigger_reason=reason,
        supporting_citation_ids=positive,
        refuting_citation_ids=negative,
        admitted_citation_ids=admitted,
        allowed_assertions=allowed,
        forbidden_assertions=forbidden,
        certainty_level=certainty,
        eligible=blocked is None,
        blocked_reason=blocked,
    )


def _trusted_argument(argument: Argument | None) -> bool:
    return bool(
        argument is not None
        and argument.claim_provenance is not ClaimProvenance.UNMAPPED
        and argument.paragraph_id
        and argument.alignment_confidence >= 0.72
    )


def _forward_row(
    *,
    paragraph_id: str,
    argument: Argument,
    decision: EvidenceDecision,
    sources: list[Source],
    paragraph_text: str,
) -> RewriteEligibility:
    admitted, positive, negative, conflict, related = _citation_groups(
        decision, sources
    )
    verdict = decision.effective_verdict
    mode, certainty, trigger = _mode_for(
        ClaimDirection.FORWARD_ORIGINAL_CLAIM,
        verdict,
        positive=positive,
        negative=negative,
    )
    target = decision.target_text or argument.source_anchor or argument.source_text
    allowed, forbidden = _assertion_boundaries(
        ClaimDirection.FORWARD_ORIGINAL_CLAIM, verdict, target
    )
    blocked = None
    if _is_non_content_paragraph(paragraph_text):
        blocked = RewriteBlockReason.NON_CONTENT_PARAGRAPH
    elif not _trusted_argument(argument):
        blocked = RewriteBlockReason.UNMAPPED_ARGUMENT
    return RewriteEligibility(
        paragraph_id=paragraph_id,
        item_id=argument.argument_id,
        argument_id=argument.argument_id,
        claim_direction=ClaimDirection.FORWARD_ORIGINAL_CLAIM,
        rewrite_mode=mode,
        trigger_reason=trigger,
        effective_verdict=verdict,
        supporting_citation_ids=positive,
        refuting_citation_ids=negative,
        admitted_citation_ids=admitted,
        positive_citation_ids=positive,
        negative_citation_ids=negative,
        conflicting_citation_ids=conflict if verdict is EvidenceVerdict.CONFLICT else [],
        related_citation_ids=related,
        allowed_assertions=allowed,
        forbidden_assertions=forbidden,
        certainty_level=certainty,
        # A forward claim may constrain or contextualise a rewrite, but it may
        # never authorise a substantive paragraph edit without a hypothesis.
        eligible=False,
        blocked_reason=blocked or RewriteBlockReason.NO_CANDIDATE_HYPOTHESIS,
        no_rewrite_reason=(blocked or RewriteBlockReason.NO_CANDIDATE_HYPOTHESIS).value,
        judgment_mode=decision.judgment_mode,
        evidence_role=decision.evidence_role,
        rationale_sufficient=decision.rationale_sufficient,
        verification_route=decision.verification_route,
    )


def _selected_hypothesis_action(
    hypothesis: Hypothesis,
    verdict: EvidenceVerdict | None,
) -> str:
    if verdict is EvidenceVerdict.SUPPORTED:
        return hypothesis.supported_action.strip()
    if verdict is EvidenceVerdict.REFUTED:
        return hypothesis.refuted_action.strip()
    if verdict is EvidenceVerdict.CONFLICT:
        return hypothesis.conflict_action.strip()
    if verdict is EvidenceVerdict.INCONCLUSIVE:
        return hypothesis.inconclusive_action.strip()
    return ""


def _safe_inconclusive_action(action: str, paragraph_text: str) -> bool:
    """Allow only source-closed uncertainty edits for an inconclusive hypothesis."""

    if not action or not _SAFE_INCONCLUSIVE_ACTION_RE.search(action):
        return False
    original_numbers = set(_ACTION_NUMBER_RE.findall(paragraph_text or ""))
    original_tech = {value.casefold() for value in _ACTION_TECH_RE.findall(paragraph_text or "")}
    if set(_ACTION_NUMBER_RE.findall(action)) - original_numbers:
        return False
    if {value.casefold() for value in _ACTION_TECH_RE.findall(action)} - original_tech:
        return False
    if _ACTION_DOC_RE.search(action) and not all(
        value in (paragraph_text or "") for value in _ACTION_DOC_RE.findall(action)
    ):
        return False
    return True


def _normalized_inconclusive_action(
    action: str,
    *,
    target_text: str,
    paragraph_text: str,
) -> str:
    """Return an executable, source-closed action bound to an exact target.

    Planner wording is advisory.  Once SearchAgent and Judgment have completed,
    a vague or unsafe wording must not silently discard an otherwise valid
    INCONCLUSIVE primary hypothesis.  The fallback authorises only uncertainty
    reduction inside the original target and does not authorise the hypothesis's
    unverified new facts.
    """

    if _safe_inconclusive_action(action, paragraph_text):
        return action.strip()
    target = target_text.strip()
    if not target:
        return ""
    return (
        f"只修改原文中的“{target}”：保留该句已有主体、对象、数字、单位、"
        "机构、技术名词、课程名、证书名和适用范围；删除或弱化其中未经证实的"
        "绝对化、既成成效、强因果、外部归因或无口径结论，将其调整为目标性、"
        "条件性、限定性或待核验表述；不得引入原文不存在的新事实。"
    )


def _hypothesis_row(
    *,
    hypothesis: Hypothesis,
    argument: Argument | None,
    decision: EvidenceDecision | None,
    sources: list[Source],
    paragraph_text: str,
    heading_path: str = "",
) -> RewriteEligibility:
    paragraph_id = hypothesis.paragraph_id or (argument.paragraph_id if argument else "")
    admitted, positive, negative, conflict, related = _citation_groups(
        decision, sources
    )
    admitted_source_by_id = _accepted_sources(sources)
    verdict = decision.effective_verdict if decision is not None else None
    target = (
        hypothesis.source_claim.strip()
        or (decision.target_text if decision is not None and decision.target_text else "")
        or hypothesis.text
    )
    claim_type_decision = classify_claim_type(
        target,
        paragraph_text=paragraph_text,
        hypothesis_text=hypothesis.text,
        heading_path=heading_path,
        item_id=hypothesis.hypothesis_id,
        hypothesis_id=hypothesis.hypothesis_id,
        paragraph_id=paragraph_id,
    )
    internal_check = (
        calculate_internal_claim(paragraph_id, target, paragraph_text)
        if claim_type_decision.claim_type is ClaimType.INTERNAL_ARITHMETIC
        else None
    )
    policy = select_rewrite_policy(
        verdict or EvidenceVerdict.INCONCLUSIVE,
        claim_type_decision.claim_type,
        internal_check,
    )
    if claim_type_decision.claim_type in {
        ClaimType.NORMATIVE_REQUIREMENT,
        ClaimType.METADATA_FACT,
        ClaimType.PROGRAM_CONFIGURATION,
    }:
        authoritative_ids = {
            source_id
            for source_id, source in admitted_source_by_id.items()
            if _authoritative_source(source)
        }
        positive = [value for value in positive if value in authoritative_ids]
        negative = [value for value in negative if value in authoritative_ids]
        conflict = list(dict.fromkeys([*positive, *negative]))
    target = _expand_semantic_rewrite_target(
        target,
        paragraph_text,
        policy=policy,
        verdict=verdict,
    )
    execution_kind = policy_execution_kind(policy, internal_check)
    selected_action = _selected_hypothesis_action(hypothesis, verdict)
    allowed, forbidden = _assertion_boundaries(
        ClaimDirection.REVERSE_REVISION_HYPOTHESIS, verdict, target
    )
    internal = hypothesis.verification_route is VerificationRoute.DOCUMENT_INTERNAL
    missing_search_decision = (
        decision is None
        or (
            not internal
            and "MISSING_SEARCH_AGENT_DECISION" in set(decision.warnings)
        )
    )
    role = classify_paragraph_role(paragraph_text)
    blocked: RewriteBlockReason | None = None
    mode: RewriteMode
    certainty: RewriteCertainty
    trigger: str
    eligible = False
    decision_actionable = bool(selected_action)

    if _is_non_content_paragraph(paragraph_text):
        blocked = RewriteBlockReason.NON_CONTENT_PARAGRAPH
    elif not paragraph_id:
        blocked = RewriteBlockReason.UNMAPPED_ARGUMENT
    elif (
        hypothesis.origin is HypothesisOrigin.ARGUMENT
        and not _trusted_argument(argument)
    ):
        blocked = RewriteBlockReason.UNMAPPED_ARGUMENT
    elif missing_search_decision:
        blocked = RewriteBlockReason.HYPOTHESIS_NOT_SUPPORTED
        decision_actionable = False
    elif (
        role is ParagraphRole.METADATA
        and execution_kind is not RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
    ):
        blocked = RewriteBlockReason.PARAGRAPH_ROLE_MISMATCH

    if hypothesis.verification_route in {
        VerificationRoute.EXTERNAL_SEARCH,
        VerificationRoute.DOCUMENT_INTERNAL,
    }:
        mode, certainty, trigger = _mode_for(
            ClaimDirection.REVERSE_REVISION_HYPOTHESIS,
            verdict,
            positive=positive,
            negative=negative,
        )
        mode = _mode_for_policy(policy)
        trigger = f"{(verdict or EvidenceVerdict.INCONCLUSIVE).value.upper()}_{policy.value}"
        if verdict is EvidenceVerdict.INCONCLUSIVE and blocked is None:
            target_occurrences = paragraph_text.count(target) if target else 0
            if target_occurrences == 0:
                blocked = RewriteBlockReason.TARGET_NOT_FOUND
            elif target_occurrences > 1:
                blocked = RewriteBlockReason.TARGET_NOT_UNIQUE
        policy_attempt = policy_is_rewrite_attempt(policy)
        if not policy_attempt:
            selected_action = (
                inconclusive_action_for_policy(policy, target)
                if verdict is EvidenceVerdict.INCONCLUSIVE
                else selected_action
            )
            decision_actionable = False
            eligible = False
            blocked = blocked or RewriteBlockReason.POLICY_PRESERVE
            allowed = []
            forbidden = []
        elif (
            internal
            and policy is RewritePolicy.INTERNAL_CALCULATION_CORRECTION
            and internal_check is not None
            and internal_check.status.value == "INCONSISTENT"
        ):
            mode = RewriteMode.CORRECTION
            certainty = RewriteCertainty.HIGH
            trigger = "DOCUMENT_INTERNAL_CALCULATION_CORRECTION"
            selected_action = (
                f"依据文内计算 {internal_check.expression}，将列示值"
                f"{internal_check.observed_value:g}纠正为"
                f"{internal_check.expected_value:g}；不得修改其他内容。"
            )
            occurrences = paragraph_text.count(target) if target else 0
            if occurrences == 0:
                blocked = blocked or RewriteBlockReason.TARGET_NOT_FOUND
            elif occurrences > 1:
                blocked = blocked or RewriteBlockReason.TARGET_NOT_UNIQUE
            decision_actionable = bool(selected_action)
            eligible = decision_actionable and blocked is None
            allowed = [selected_action] if eligible else []
            forbidden = []
        elif verdict is EvidenceVerdict.SUPPORTED:
            decision_actionable = bool(selected_action and positive)
            eligible = decision_actionable and blocked is None
            if not positive and blocked is None:
                blocked = RewriteBlockReason.NO_SUPPORTING_CITATION
            elif not selected_action and blocked is None:
                blocked = RewriteBlockReason.NO_REWRITE_SIGNAL
            if eligible:
                allowed = list(dict.fromkeys([target, selected_action]))
        elif verdict is EvidenceVerdict.CONFLICT:
            decision_actionable = bool(selected_action and positive and negative)
            eligible = decision_actionable and blocked is None
            if not (positive and negative) and blocked is None:
                blocked = RewriteBlockReason.NO_SUPPORTING_CITATION
            elif not selected_action and blocked is None:
                blocked = RewriteBlockReason.NO_REWRITE_SIGNAL
            if eligible:
                allowed = [selected_action]
                forbidden = [f"不得把以下内容写成单一确定结论：{target}"]
        elif verdict is EvidenceVerdict.INCONCLUSIVE:
            mode = (
                RewriteMode.CORRECTION
                if policy is RewritePolicy.INTERNAL_CALCULATION_CORRECTION
                else RewriteMode.CAUTIOUS_REWRITE
            )
            certainty = (
                RewriteCertainty.HIGH
                if policy is RewritePolicy.INTERNAL_CALCULATION_CORRECTION
                else RewriteCertainty.LOW
            )
            selected_action = inconclusive_action_for_policy(policy, target)
            if policy is RewritePolicy.INTERNAL_CALCULATION_CORRECTION:
                selected_action = (
                    f"只修改原文中的“{target}”：依据文内计算"
                    f" {internal_check.expression if internal_check else ''}，"
                    f"将列示值纠正为"
                    f"{internal_check.expected_value if internal_check else ''}；"
                    "不得修改其他数字、字段或课程配置。"
                )
            decision_actionable = bool(selected_action)
            eligible = decision_actionable and blocked is None
            # INCONCLUSIVE describes the whole hypothesis.  It does not mean
            # that an admitted local fact is unusable.  CONTEXT_ONLY material,
            # however, remains background and must not be promoted into a
            # rewrite merely because it was returned by Search.
            usable_related = bool(
                related
                and (
                    decision.evidence_role
                    in {
                        EvidenceRole.DIRECT_SUPPORT,
                        EvidenceRole.RATIONALE_SUPPORT,
                    }
                    or decision.rationale_sufficient
                )
            )
            evidence_constrained = bool(positive or negative or usable_related)
            if evidence_constrained and not internal:
                # The overall hypothesis can remain INCONCLUSIVE while one or
                # more atomic/local facts have admitted body citations.  Those
                # citations may constrain a cautious rewrite; they do not turn
                # the whole hypothesis into SUPPORTED.
                execution_kind = RewriteExecutionKind.EVIDENCE_REWRITE
                if (
                    hypothesis.relation
                    in {
                        HypothesisRelation.ADVANCE,
                        HypothesisRelation.EXPAND,
                    }
                    and decision.evidence_role is EvidenceRole.RATIONALE_SUPPORT
                ):
                    selected_action = (
                        f"围绕原文中的“{target}”，仅采纳准入引文能够直接论证的"
                        f"必要性、趋势、问题或改进价值，对建议“{hypothesis.text}”"
                        "作局部、条件化表达，并将 Citation 紧邻证据增量句；"
                        "不得宣称学校已经实施或完整建议已经被证明。"
                    )
                elif positive:
                    selected_action = (
                        f"{selected_action} 同时把准入引文直接支持、且原文尚未表达的"
                        "一条局部事实或适用边界写入对应句并紧邻标注 Citation；"
                        "不得只给原文已有内容挂引用。"
                    )
                elif negative:
                    selected_action = (
                        f"{selected_action} 依据准入反驳引文纠正对应局部命题并紧邻"
                        "标注 Citation；不得改动无关事实。"
                    )
            elif not internal:
                # CONTEXT_ONLY citations are retained for audit, but the
                # executable rewrite remains source-closed.
                execution_kind = RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
            allowed = (
                [
                    selected_action,
                    (
                        "仅可写入准入引用直接支持的局部事实，并在对应句后标注该引用；"
                        "不得据此宣称整个假说已经获得证明。"
                    ),
                ]
                if eligible and evidence_constrained
                else [selected_action]
                if eligible
                else []
            )
            forbidden = (
                [
                    f"不得将以下原文主张原样保留为未经限定的确定性结论：{target}",
                    "不得把局部证据外推为当前学校已经实施、已经达成或必须执行的结论。",
                ]
                if target
                else []
            )
            # Do not clear accepted SUPPORT/REFUTE citations here.  Doing so
            # severed Search/Judge from Rewrite and made every INCONCLUSIVE
            # edit appear citation-free even when atomic evidence was admitted.
            conflict = []
        elif verdict is EvidenceVerdict.REFUTED:
            # An OPPOSE/fact-check hypothesis being refuted means the original
            # claim needs correction.  ADVANCE/EXPAND hypotheses are simply
            # rejected and become negative constraints.
            # SearchAgent uses ``verification_query`` only for retrieval and
            # judges ``hypothesis.text``/its atomic proposition. A refuted
            # ADVANCE/EXPAND proposal therefore must not be inserted.
            correction_authorised = bool(
                hypothesis.relation is HypothesisRelation.OPPOSE
                and selected_action
                and negative
            )
            if correction_authorised:
                mode = RewriteMode.CORRECTION
                certainty = RewriteCertainty.HIGH
                trigger = "REFUTED_FACT_CHECK_CORRECTION"
                decision_actionable = True
                eligible = blocked is None
                allowed = [selected_action] if eligible else []
                forbidden = [target] if target else []
            else:
                mode = RewriteMode.REJECTED_HYPOTHESIS_CONSTRAINT
                decision_actionable = bool(selected_action)
                eligible = False
                blocked = blocked or RewriteBlockReason.HYPOTHESIS_NOT_SUPPORTED
                allowed = []
                forbidden = [target] if target else []
        else:
            decision_actionable = False
            blocked = blocked or RewriteBlockReason.HYPOTHESIS_NOT_SUPPORTED

    if missing_search_decision:
        # Do not let the verdict branch make a synthesized missing-decision row
        # look actionable in funnel metrics. It is neither searched nor eligible.
        decision_actionable = False
        eligible = False
        allowed = []

    merge = argument.merge_decision if argument is not None else None
    return RewriteEligibility(
        paragraph_id=paragraph_id,
        item_id=hypothesis.hypothesis_id,
        argument_id=argument.argument_id if argument is not None else "",
        hypothesis_id=hypothesis.hypothesis_id,
        claim_direction=ClaimDirection.REVERSE_REVISION_HYPOTHESIS,
        rewrite_mode=mode,
        trigger_reason=trigger,
        merge_action=merge.action if merge is not None else None,
        hypothesis_status=hypothesis.status,
        effective_verdict=verdict,
        activated=eligible,
        supporting_citation_ids=positive,
        refuting_citation_ids=negative,
        admitted_citation_ids=admitted,
        positive_citation_ids=positive,
        negative_citation_ids=negative,
        conflicting_citation_ids=conflict if verdict is EvidenceVerdict.CONFLICT else [],
        related_citation_ids=related,
        allowed_assertions=allowed,
        forbidden_assertions=forbidden,
        certainty_level=certainty,
        eligible=eligible,
        blocked_reason=blocked,
        no_rewrite_reason=blocked.value if blocked is not None else "",
        judgment_mode=(
            decision.judgment_mode
            if decision is not None
            else EvidenceJudgmentMode.FACT_VERIFICATION
        ),
        evidence_role=(
            decision.evidence_role if decision is not None else EvidenceRole.CONTEXT_ONLY
        ),
        rationale_sufficient=(
            decision.rationale_sufficient if decision is not None else False
        ),
        verification_route=hypothesis.verification_route,
        target_text=target,
        evidence_requirement=hypothesis.evidence_requirement,
        selected_action=selected_action,
        decision_actionable=decision_actionable,
        claim_type=claim_type_decision.claim_type,
        rewrite_policy=policy,
        rewrite_execution_kind=execution_kind,
        claim_type_confidence=claim_type_decision.confidence,
        claim_type_rationale=claim_type_decision.rationale,
        claim_type_matched_signals=claim_type_decision.matched_signals,
        internal_check_status=(
            internal_check.status.value if internal_check is not None else ""
        ),
        internal_check_reason=(
            internal_check.reason if internal_check is not None else ""
        ),
        internal_check_expression=(
            internal_check.expression if internal_check is not None else ""
        ),
        internal_expected_value=(
            internal_check.expected_value if internal_check is not None else None
        ),
        internal_observed_value=(
            internal_check.observed_value if internal_check is not None else None
        ),
        internal_value_unit=(
            internal_check.unit if internal_check is not None else ""
        ),
    )


def compute_rewrite_eligibilities(
    argument_tree: list[Argument],
    citations: dict[str, list[Source]],
    decisions: dict[str, EvidenceDecision],
    paragraph_list: list[ParagraphRecord],
    *,
    all_hypotheses: dict[str, list[Hypothesis]] | None = None,
    program_context: ProgramContext | None = None,
) -> tuple[list[RewriteEligibility], RewriteEligibilitySummary]:
    """Build the single hypothesis-driven rewrite plan.

    Every generated hypothesis receives one auditable row.  Forward decisions
    are included as constraints.  A reverse hypothesis may authorise text when
    it is supported/conflicting with the required citations, or when an
    inconclusive verdict selects a pre-declared source-closed cautious action.
    Refuted hypotheses remain auditable negative constraints.  No synthetic
    editorial rows or post-hoc coverage quota are created here.

    ``program_context`` is used by the #18 conflicting-domain filter to
    deterministically remove sources whose education level or region is
    incompatible with the document being edited.  The filtered count is
    reported in ``RewriteEligibilitySummary.domain_filtered_source_count``
    for trace-level auditing.
    """

    # ── #18: pre-filter citations for conflicting domain ──────────────────
    total_domain_filtered = 0
    if citations:
        filtered_citations: dict[str, list[Source]] = {}
        for key, srcs in citations.items():
            kept, n_filtered = _apply_domain_filter(
                srcs, program_context=program_context
            )
            filtered_citations[key] = kept
            total_domain_filtered += n_filtered
        citations = filtered_citations
    # ──────────────────────────────────────────────────────────────────────

    paragraph_by_id = {row.paragraph_id: row for row in paragraph_list}
    heading_paths: dict[str, str] = {}
    heading_stack: list[tuple[int, str]] = []
    for paragraph in paragraph_list:
        headings = re.findall(
            r"(?m)^\s*(#{1,6})\s+(.+?)\s*$",
            paragraph.original_content,
        )
        if headings:
            for marks, title in headings:
                level = len(marks)
                heading_stack = [
                    (existing_level, existing_title)
                    for existing_level, existing_title in heading_stack
                    if existing_level < level
                ]
                heading_stack.append((level, title.strip()))
        heading_paths[paragraph.paragraph_id] = " / ".join(
            title for _, title in heading_stack
        )
    argument_by_id = {row.argument_id: row for row in argument_tree}
    hypotheses = all_hypotheses or {
        row.argument_id: list(row.candidate_hypotheses) for row in argument_tree
    }
    rows: list[RewriteEligibility] = []

    for argument in argument_tree:
        decision = decisions.get(argument.argument_id)
        paragraph = paragraph_by_id.get(argument.paragraph_id)
        if decision is None or paragraph is None:
            continue
        rows.append(
            _forward_row(
                paragraph_id=paragraph.paragraph_id,
                argument=argument,
                decision=decision,
                sources=citations.get(argument.argument_id, []),
                paragraph_text=paragraph.original_content,
            )
        )

    for owner_key, owner_hypotheses in hypotheses.items():
        for hypothesis in owner_hypotheses:
            paragraph = paragraph_by_id.get(hypothesis.paragraph_id)
            argument = argument_by_id.get(hypothesis.argument_id or owner_key)
            paragraph_text = paragraph.original_content if paragraph is not None else ""
            rows.append(
                _hypothesis_row(
                    hypothesis=hypothesis,
                    argument=argument,
                    decision=decisions.get(hypothesis.hypothesis_id),
                    sources=citations.get(hypothesis.hypothesis_id, []),
                    paragraph_text=paragraph_text,
                    heading_path=heading_paths.get(hypothesis.paragraph_id, ""),
                )
            )

    blocked_counts: Counter[str] = Counter(
        row.blocked_reason.value for row in rows if row.blocked_reason is not None
    )
    hypothesis_rows = [row for row in rows if row.hypothesis_id]
    eligible_hypotheses = [row for row in hypothesis_rows if row.eligible]
    hypothesis_paragraphs = {row.paragraph_id for row in hypothesis_rows if row.paragraph_id}
    paragraphs_without_candidates = sum(
        paragraph.paragraph_id not in hypothesis_paragraphs
        for paragraph in paragraph_list
        if content_paragraph(paragraph.original_content)
    )
    if paragraphs_without_candidates:
        blocked_counts[RewriteBlockReason.NO_CANDIDATE_HYPOTHESIS.value] += (
            paragraphs_without_candidates
        )
    mode_counts = Counter(
        row.rewrite_mode.value
        for row in eligible_hypotheses
        if row.rewrite_mode is not None
    )
    direction_counts = Counter(row.claim_direction.value for row in rows)
    return rows, RewriteEligibilitySummary(
        total_hypotheses=len(hypothesis_rows),
        total_paragraphs=len(paragraph_list),
        paragraphs_without_candidate_hypothesis=paragraphs_without_candidates,
        eligible_hypotheses=len(eligible_hypotheses),
        decision_actionable_hypotheses=sum(
            row.decision_actionable for row in hypothesis_rows
        ),
        eligible_paragraphs=len({row.paragraph_id for row in eligible_hypotheses}),
        blocked_reason_counts=dict(blocked_counts),
        rewrite_mode_counts=dict(mode_counts),
        claim_direction_counts=dict(direction_counts),
        domain_filtered_source_count=total_domain_filtered,
    )


__all__ = [
    "REWRITE_ACTIONS",
    "SingleRewriteEligibility",
    "content_paragraph",
    "compute_rewrite_eligibilities",
    "compute_single_rewrite_eligibility",
]

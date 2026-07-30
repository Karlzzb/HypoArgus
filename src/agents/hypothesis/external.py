"""Externally verified paragraph-level revision hypotheses.

This module never rewrites source text. It selects the paragraphs that must be
covered by the Search -> Judgment -> Rewrite chain and can create conservative
search candidates from exact source claims when the hypothesis LLM returns no
usable proposal.

Every eligible content paragraph receives one primary external hypothesis.
The 60-80% target applies to quality-passing rewrites, not to candidate
generation; shrinking the candidate denominator hides Search/Judgment failures.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from agents.judgment.claim_type import (
    classify_claim_type,
    select_verification_route,
)
from agents.judgment.rewrite_policy import (
    inconclusive_action_for_policy,
    select_rewrite_policy,
)
from agents.rewrite_loop.quality import content_paragraph
from domain import (
    ClaimType,
    EvidenceVerdict,
    Hypothesis,
    HypothesisOrigin,
    HypothesisRelation,
    HypothesisStatus,
    HypothesisType,
    ParagraphRecord,
    VerificationRoute,
)

PARAGRAPH_OWNER_PREFIX = "paragraph-external:"

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:%|％|学分|学时|周|年|人|门|项|个|万元?|亿元?)?")
_DOC_RE = re.compile(r"《[^》]{2,80}》")
_ORG_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9（）()·-]{2,48}(?:部|厅|局|委|会|院|校|大学|学院|协会|公司|集团)"
)
_CERT_RE = re.compile(r"(?:认证|证书|资格|标准|规范|办法|细则|指南|大典|分类)")
_ABSOLUTE_RE = re.compile(
    r"(?:全部|唯一|100%|完全|必须|不得|不少于|不低于|国家级|省级|市级|每年|合计)"
)
_SPLIT_RE = re.compile(r"(?<=[。！？；])|\r?\n|(?=<br\s*/?>)", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def paragraph_owner_key(paragraph_id: str) -> str:
    return f"{PARAGRAPH_OWNER_PREFIX}{paragraph_id}"


def is_paragraph_owner_key(value: str) -> bool:
    return str(value or "").startswith(PARAGRAPH_OWNER_PREFIX)


def content_records(paragraph_list: list[ParagraphRecord]) -> list[ParagraphRecord]:
    return [row for row in paragraph_list if content_paragraph(row.original_content)]


def target_bounds(paragraph_list: list[ParagraphRecord]) -> tuple[int, int, int]:
    """Return the mandatory primary-hypothesis target for eligible content."""

    content_count = len(content_records(paragraph_list))
    return content_count, content_count, content_count


def paragraph_verifiability_score(text: str) -> int:
    value = text or ""
    score = 0
    score += min(8, len(_NUMBER_RE.findall(value))) * 3
    score += min(5, len(_ORG_RE.findall(value))) * 3
    score += min(4, len(_DOC_RE.findall(value))) * 4
    score += min(5, len(_CERT_RE.findall(value))) * 2
    score += min(5, len(_ABSOLUTE_RE.findall(value))) * 3
    if "|" in value:
        score += 4
    if len(value) >= 160:
        score += 2
    if len(value) >= 400:
        score += 2
    return score


def select_paragraph_candidates(
    paragraph_list: list[ParagraphRecord],
    *,
    covered_paragraph_ids: set[str],
    needed: int,
) -> list[ParagraphRecord]:
    candidates = [
        row
        for row in content_records(paragraph_list)
        if row.paragraph_id not in covered_paragraph_ids
    ]
    candidates.sort(
        key=lambda row: (
            -paragraph_verifiability_score(row.original_content),
            row.paragraph_id,
        )
    )
    return candidates[: max(0, needed)]


def claim_anchors(text: str, *, limit: int = 2) -> list[str]:
    """Extract distinct, exact source claims ranked for external verifiability."""

    value = (text or "").strip()
    raw_parts = [part.strip() for part in _SPLIT_RE.split(value) if part.strip()]
    if not raw_parts and value:
        raw_parts = [value]

    candidates: list[str] = []
    seen: set[str] = set()
    def anchor_score(part: str) -> tuple[int, int, int]:
        compact = _SPACE_RE.sub("", part)
        total_signal = int(
            any(
                marker in compact
                for marker in (
                    "合计", "总计", "总学分", "总学时", "总周数",
                    "总教学周", "占比", "比例",
                )
            )
        )
        table_row_penalty = int(part.lstrip().startswith("|") and not total_signal)
        return (
            paragraph_verifiability_score(part) + total_signal * 20,
            -table_row_penalty,
            min(len(part), 300),
        )

    for part in sorted(
        raw_parts,
        key=anchor_score,
        reverse=True,
    ):
        anchor = part[:300].strip()
        key = _SPACE_RE.sub("", anchor).casefold()
        if len(key) < 8 or key in seen:
            continue
        seen.add(key)
        candidates.append(anchor)
        if len(candidates) >= max(1, limit):
            break
    return candidates


def _hypothesis_id(paragraph_id: str, query: str) -> str:
    digest = hashlib.blake2b(
        f"paragraph-external|{paragraph_id}|{query}".encode(),
        digest_size=6,
    ).hexdigest()
    return f"peh-{digest}"


def _rule_relation(claim_type: ClaimType, anchor: str) -> HypothesisRelation:
    """Choose a conservative revision relation instead of defaulting to OPPOSE."""

    if claim_type in {
        ClaimType.EMPIRICAL_OUTCOME,
        ClaimType.EXTERNAL_COMPLIANCE,
        ClaimType.CAUSAL_CLAIM,
        ClaimType.EXTERNAL_QUANTIFIED_CLAIM,
    }:
        return HypothesisRelation.OPPOSE
    if claim_type in {
        ClaimType.NORMATIVE_REQUIREMENT,
        ClaimType.PROGRAM_CONFIGURATION,
        ClaimType.METADATA_FACT,
        ClaimType.FORM_FIELD,
        ClaimType.INTERNAL_ARITHMETIC,
        ClaimType.INTERNAL_CONSISTENCY,
    }:
        return HypothesisRelation.ADVANCE
    if re.search(r"(?:缺少|未说明|未明确|范围|口径|条件|适用)", anchor or ""):
        return HypothesisRelation.EXPAND
    return HypothesisRelation.ADVANCE


def _rule_candidate(record: ParagraphRecord, anchor: str) -> Hypothesis:
    query = anchor or record.summary or record.original_content[:300]
    # ``Hypothesis.text`` is the proposition decided by Evidence Judge, never
    # a search instruction.  The retrieval-oriented wording belongs solely in
    # ``verification_query``.
    preliminary_text = anchor
    claim_type_decision = classify_claim_type(
        anchor,
        paragraph_text=record.original_content,
        hypothesis_text=preliminary_text,
        paragraph_id=record.paragraph_id,
    )
    relation = _rule_relation(claim_type_decision.claim_type, anchor)
    route = select_verification_route(
        claim_type_decision.claim_type,
        relation=relation,
    )
    internal_hypotheses = {
        ClaimType.INTERNAL_ARITHMETIC: (
            f"原文“{anchor}”中的分项、合计或占比应与当前文档可复算结果一致。"
        ),
        ClaimType.NORMATIVE_REQUIREMENT: (
            f"原文“{anchor}”可在保持义务主体、动作和规范强度不变的前提下优化表达结构。"
        ),
        ClaimType.PROGRAM_CONFIGURATION: (
            f"原文“{anchor}”可在锁定学制、学位、学分、学时、周数和课程属性后规范表述。"
        ),
        ClaimType.METADATA_FACT: (
            f"原文“{anchor}”可在锁定字段和值后进行等义格式规范。"
        ),
        ClaimType.FORM_FIELD: (
            f"原文“{anchor}”可在锁定表单字段和办理要求后进行等义格式规范。"
        ),
        ClaimType.DESCRIPTIVE_CONTENT: (
            f"原文“{anchor}”可在不增加事实的前提下拆分长句、压缩重复并改善逻辑衔接。"
        ),
    }
    text = (
        internal_hypotheses.get(claim_type_decision.claim_type, preliminary_text)
        if route is VerificationRoute.DOCUMENT_INTERNAL
        else preliminary_text
    )
    expected_policy = select_rewrite_policy(
        EvidenceVerdict.INCONCLUSIVE,
        claim_type_decision.claim_type,
    )
    supported_action = (
        f"定位原文主张‘{anchor}’，在不改变主体、数字和制度强度的前提下优化结构与限定口径。"
        if relation is HypothesisRelation.ADVANCE
        else f"定位原文主张‘{anchor}’，仅补充检索证据能够直接证明的缺失背景或适用边界，并绑定真实Citation。"
        if relation is HypothesisRelation.EXPAND
        else f"定位原文主张‘{anchor}’并完成证据增强：保留证据能够直接支持的事实，在对应句紧贴真实准入Citation；证据给出时间、范围或统计口径时同步补充限定。不得只原样返回原文。"
    )
    return Hypothesis(
        hypothesis_id=_hypothesis_id(record.paragraph_id, query),
        argument_id="",
        paragraph_id=record.paragraph_id,
        text=text,
        relation=relation,
        status=HypothesisStatus.PENDING,
        confidence=0.65,
        hypothesis_type=HypothesisType.PARAGRAPH_EVIDENCE_REVISION,
        origin=HypothesisOrigin.PARAGRAPH,
        verification_route=route,
        source_claim=anchor,
        verification_query=query,
        evidence_requirement=(
            "能够直接对应原文主体、对象、数值、时间或制度口径的官方文件、专业标准、"
            "学校公开材料、合作主体公开信息或其他可追溯一手来源。"
        ),
        supported_action=supported_action,
        refuted_action=(
            f"定位并纠正原文主张“{anchor}”：仅采用反驳证据能够直接证明的主体、对象、"
            "关系、范围和口径，删除被证据否定的内容并紧贴真实Citation。"
        ),
        conflict_action=(
            f"定位原文主张“{anchor}”，改写为分口径、分条件或存在证据差异的平衡表述，"
            "分别绑定支持与反驳Citation，不作唯一确定结论。"
        ),
        inconclusive_action=inconclusive_action_for_policy(expected_policy, anchor),
        generation_method="RULE_BASED_EXTERNAL_CANDIDATE",
        claim_type_hint=claim_type_decision.claim_type,
        rewrite_risk=claim_type_decision.rationale,
        expected_policy_if_inconclusive=expected_policy,
    )


def rule_based_external_hypotheses(
    record: ParagraphRecord,
    *,
    limit: int = 2,
    exclude_queries: set[str] | None = None,
) -> list[Hypothesis]:
    """Create search candidates only; never create rewrite authorization."""

    excluded = {
        _SPACE_RE.sub("", value or "").casefold() for value in (exclude_queries or set())
    }
    rows: list[Hypothesis] = []
    for anchor in claim_anchors(record.original_content, limit=max(limit * 2, 2)):
        key = _SPACE_RE.sub("", anchor).casefold()
        if key in excluded:
            continue
        rows.append(_rule_candidate(record, anchor))
        excluded.add(key)
        if len(rows) >= max(0, limit):
            break
    return rows


def rule_based_external_hypothesis(record: ParagraphRecord) -> Hypothesis:
    """Backward-compatible single-candidate wrapper."""

    rows = rule_based_external_hypotheses(record, limit=1)
    if not rows:
        # content_records should already exclude empty/non-content rows, but keep
        # this wrapper total for isolated unit tests.
        return _rule_candidate(record, (record.summary or record.original_content)[:300])
    return rows[0]


@dataclass(frozen=True)
class ParagraphCandidateSelection:
    target_min: int
    target_max: int
    target: int
    selected: list[ParagraphRecord]


def select_for_target(
    paragraph_list: list[ParagraphRecord],
    *,
    covered_paragraph_ids: set[str],
) -> ParagraphCandidateSelection:
    target_min, target_max, target = target_bounds(paragraph_list)
    needed = max(0, target - len(covered_paragraph_ids))
    selected = select_paragraph_candidates(
        paragraph_list,
        covered_paragraph_ids=covered_paragraph_ids,
        needed=needed,
    )
    return ParagraphCandidateSelection(target_min, target_max, target, selected)


__all__ = [
    "PARAGRAPH_OWNER_PREFIX",
    "ParagraphCandidateSelection",
    "claim_anchors",
    "content_records",
    "is_paragraph_owner_key",
    "paragraph_owner_key",
    "paragraph_verifiability_score",
    "rule_based_external_hypothesis",
    "rule_based_external_hypotheses",
    "select_for_target",
    "target_bounds",
]

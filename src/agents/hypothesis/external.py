"""Externally verified paragraph-level revision hypotheses.

This module never rewrites source text. It selects the paragraphs that must be
covered by the Search -> Judgment -> Rewrite chain and can create conservative
search candidates from exact source claims when the hypothesis LLM returns no
usable proposal.

The planning model deliberately separates two targets:

* rewritten paragraph coverage: 60-80% of the full document and of content;
* hypothesis application rate: 60-80% of generated external candidates.

To make those targets mathematically compatible, a selected paragraph may own
up to two independent external hypotheses, while Rewrite Loop applies at most
one primary hypothesis to each paragraph. For the 48/40 reference document the
default plan is 29 paragraphs and 42 external candidates; 29 applied candidates
would yield 60.42% full-document coverage, 72.50% content coverage and 69.05%
hypothesis application.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass

from agents.rewrite_loop.quality import content_paragraph
from domain import (
    Hypothesis,
    HypothesisOrigin,
    HypothesisRelation,
    HypothesisStatus,
    HypothesisType,
    ParagraphRecord,
    VerificationRoute,
)

PARAGRAPH_OWNER_PREFIX = "paragraph-external:"
_DEFAULT_PARAGRAPH_TARGET_RATIO = 0.70
_DEFAULT_APPLICATION_TARGET_RATIO = 0.70
_MAX_HYPOTHESES_PER_PARAGRAPH = 2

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


def _bounded_ratio(env_name: str, default: float) -> float:
    try:
        value = float(os.environ.get(env_name, str(default)))
    except (TypeError, ValueError):
        value = default
    return min(0.80, max(0.60, value))


def target_bounds(paragraph_list: list[ParagraphRecord]) -> tuple[int, int, int]:
    """Return compatible min/max/default distinct paragraph targets.

    The lower bound must satisfy both full-document and content coverage. The
    upper bound must remain within 80% of content and full-document paragraphs.
    If the document contains too little substantive content for both contracts
    to hold, generation fails honestly instead of padding headings/metadata.
    """

    total_count = len(paragraph_list)
    content_count = len(content_records(paragraph_list))
    if total_count < 5:
        target_min = 1 if content_count else 0
        target_max = content_count
        return target_min, target_max, target_min
    target_min = max(
        math.ceil(total_count * 0.60),
        math.ceil(content_count * 0.60),
    )
    target_max = min(
        content_count,
        math.floor(total_count * 0.80),
        math.floor(content_count * 0.80),
    )
    if target_min > target_max:
        raise ValueError(
            "incompatible rewrite coverage targets: "
            f"total={total_count}, content={content_count}, "
            f"minimum={target_min}, maximum={target_max}"
        )
    ratio = _bounded_ratio(
        "HYPOARGUS_EXTERNAL_HYPOTHESIS_PARAGRAPH_TARGET_RATIO",
        _DEFAULT_PARAGRAPH_TARGET_RATIO,
    )
    target = min(
        target_max,
        max(
            target_min,
            math.ceil(content_count * ratio),
        ),
    )
    return target_min, target_max, target


def application_target_ratio() -> float:
    return _bounded_ratio(
        "HYPOARGUS_EXTERNAL_HYPOTHESIS_APPLICATION_TARGET_RATIO",
        _DEFAULT_APPLICATION_TARGET_RATIO,
    )


def candidate_target_count(paragraph_target: int) -> int:
    """Candidate count that makes one applied hypothesis per paragraph 60-80%."""

    ratio = application_target_ratio()
    if paragraph_target < 3:
        return paragraph_target
    target = math.ceil(paragraph_target / ratio) if paragraph_target else 0
    return min(
        paragraph_target * _MAX_HYPOTHESES_PER_PARAGRAPH,
        max(paragraph_target, target),
    )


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
    for part in sorted(
        raw_parts,
        key=lambda row: (paragraph_verifiability_score(row), min(len(row), 300)),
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
        f"paragraph-external|{paragraph_id}|{query}".encode("utf-8"),
        digest_size=6,
    ).hexdigest()
    return f"peh-{digest}"


def _rule_candidate(record: ParagraphRecord, anchor: str) -> Hypothesis:
    query = anchor or record.summary or record.original_content[:300]
    text = (
        f"核验原文主张“{anchor}”的准确性、适用范围与时效性，并据外部证据决定正文应"
        "保留增强、纠正、条件化还是降低确定性。"
    )
    return Hypothesis(
        hypothesis_id=_hypothesis_id(record.paragraph_id, query),
        argument_id="",
        paragraph_id=record.paragraph_id,
        text=text,
        relation=HypothesisRelation.OPPOSE,
        status=HypothesisStatus.PENDING,
        confidence=0.65,
        hypothesis_type=HypothesisType.PARAGRAPH_EVIDENCE_REVISION,
        origin=HypothesisOrigin.PARAGRAPH,
        verification_route=VerificationRoute.EXTERNAL_SEARCH,
        source_claim=anchor,
        verification_query=query,
        evidence_requirement=(
            "能够直接对应原文主体、对象、数值、时间或制度口径的官方文件、专业标准、"
            "学校公开材料、合作主体公开信息或其他可追溯一手来源。"
        ),
        supported_action=(
            f"定位原文主张“{anchor}”并完成证据增强：保留证据能够直接支持的事实，"
            "在对应句紧贴真实准入Citation；证据给出时间、范围或统计口径时同步补充限定。"
            "不得只原样返回原文。"
        ),
        refuted_action=(
            f"定位并纠正原文主张“{anchor}”：仅采用反驳证据能够直接证明的主体、对象、"
            "关系、范围和口径，删除被证据否定的内容并紧贴真实Citation。"
        ),
        conflict_action=(
            f"定位原文主张“{anchor}”，改写为分口径、分条件或存在证据差异的平衡表述，"
            "分别绑定支持与反驳Citation，不作唯一确定结论。"
        ),
        inconclusive_action=(
            f"不引入新事实；定位原文主张“{anchor}”，将其中的实际成效、强归因、绝对化"
            "或缺少适用口径的确定性表述改为计划性、规范性、限定性或待核验表达。"
            "若原句已是规范性要求，则只校准其中无证据的实际结果或外部归因；不得原样返回。"
        ),
        generation_method="RULE_BASED_EXTERNAL_CANDIDATE",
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
    "application_target_ratio",
    "candidate_target_count",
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

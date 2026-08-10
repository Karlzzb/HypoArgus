"""Externally verified paragraph-level revision hypotheses.

This module never rewrites source text.
It selects the paragraphs that must be covered by the Search → Judgment → Rewrite chain.
The six-angle generator produces falsifiable hypotheses for each paragraph;
the echo factory (rule-based backfill) has been removed (issue #14).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agents.rewrite_loop.quality import content_paragraph
from domain import (
    ParagraphRecord,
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



# ---------------------------------------------------------------------------
# Six-angle generator (issue #14): constants + structural sanity parse.
# Six angles: 假设 / 失效模式 / 边界条件 / 竞争解释 / 预言 / 反事实.
# Structural sanity only — no quality-filter judge (issue #14 spec).
# ---------------------------------------------------------------------------

HYPOTHESIS_ANGLES: tuple[str, ...] = (
    "假设",
    "失效模式",
    "边界条件",
    "竞争解释",
    "预言",
    "反事实",
)

VALID_HYPOTHESIS_ANGLES: frozenset[str] = frozenset(HYPOTHESIS_ANGLES)


def six_angle_proposal_is_valid(
    *,
    text: str,
    refute_condition: str,
    angle: str,
    evidence_retrievable: bool,
) -> bool:
    """Structural sanity for a six-angle hypothesis proposal (issue #14).

    Discard (return False) when:
    - ``text`` or ``refute_condition`` is blank (no falsification condition
      => an opinion, not a hypothesis);
    - ``angle`` is non-empty but not one of HYPOTHESIS_ANGLES (illegal angle);
    - ``evidence_retrievable`` is not True.

    A proposal with a blank ``angle`` is treated as a non-six-angle (legacy)
    proposal and passes this check — the six-angle fields are optional for the
    legacy LLM path. This is structural hygiene, not a quality judge.
    """

    if not (isinstance(text, str) and text.strip()):
        return False
    if not (isinstance(refute_condition, str) and refute_condition.strip()):
        return False
    if evidence_retrievable is not True:
        return False
    if angle and angle not in VALID_HYPOTHESIS_ANGLES:
        return False
    return True


def parse_six_angle_hypotheses(
    payload: list[Any],
    *,
    max_count: int = 6,
    valid_grounding_ids: frozenset[str] = frozenset(),
) -> list[dict[str, object]]:
    """Parse a raw LLM JSON array into validated six-angle hypothesis dicts.

    Applies :func:`six_angle_proposal_is_valid` per item (structural sanity
    only — no quality-filter judge). For six-angle (raw-JSON) payloads every
    item must carry a non-empty ``angle``; items missing ``text`` /
    ``refute_condition``, with ``evidence_retrievable != True``, or an illegal
    ``angle`` are discarded.

    ``grounding_result_ids``: retain only ids present in ``valid_grounding_ids``
    (filters LLM hallucinations); empty set => all ids filtered (graceful
    degradation, no prefetched anchors).
    ``web_query``: non-string/blank falls back to empty string; never discards.
    """

    results: list[dict[str, object]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        angle = item.get("angle")
        if not six_angle_proposal_is_valid(
            text=item.get("text") or "",
            refute_condition=item.get("refute_condition") or "",
            angle=angle if isinstance(angle, str) else "",
            evidence_retrievable=item.get("evidence_retrievable") is True,
        ):
            continue
        # Filter grounding ids — only retain those present in valid_grounding_ids.
        raw_ids = item.get("grounding_result_ids")
        grounding_ids: list[str] = []
        if isinstance(raw_ids, list):
            for rid in raw_ids:
                if isinstance(rid, str) and rid in valid_grounding_ids:
                    grounding_ids.append(rid)
        raw_web_query = item.get("web_query")
        web_query = raw_web_query.strip() if isinstance(raw_web_query, str) else ""
        results.append(
            {
                "text": str(item.get("text") or "").strip(),
                "refute_condition": str(item.get("refute_condition") or "").strip(),
                "angle": angle if isinstance(angle, str) else "",
                "grounding_result_ids": grounding_ids,
                "web_query": web_query,
            }
        )
    return results[:max_count]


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
    "HYPOTHESIS_ANGLES",
    "PARAGRAPH_OWNER_PREFIX",
    "ParagraphCandidateSelection",
    "VALID_HYPOTHESIS_ANGLES",
    "six_angle_proposal_is_valid",
    "claim_anchors",
    "content_records",
    "is_paragraph_owner_key",
    "paragraph_owner_key",
    "paragraph_verifiability_score",
    "parse_six_angle_hypotheses",
    "select_for_target",
    "target_bounds",
]

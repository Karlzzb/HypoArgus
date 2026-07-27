"""Deprecated document-internal hypothesis compatibility layer.

Production V11 no longer generates or executes DOCUMENT_INTERNAL hypotheses.
The symbols remain so old imports/checkpoints fail explicitly instead of silently
re-entering the former deterministic coverage-filling path.
"""

from __future__ import annotations

from domain import EvidenceDecision, Hypothesis, ParagraphRecord

PARAGRAPH_OWNER_PREFIX = "paragraph:"


def paragraph_owner_key(paragraph_id: str) -> str:
    return f"{PARAGRAPH_OWNER_PREFIX}{paragraph_id}"


def is_paragraph_owner_key(value: str) -> bool:
    return str(value or "").startswith(PARAGRAPH_OWNER_PREFIX)


def generate_paragraph_hypotheses(
    paragraph_list: list[ParagraphRecord],
    *,
    covered_paragraph_ids: set[str] | None = None,
) -> dict[str, list[Hypothesis]]:
    """Return no candidates; internal coverage filling is disabled."""

    return {}


def internal_hypothesis_decision(
    hypothesis: Hypothesis,
    paragraph: ParagraphRecord,
) -> EvidenceDecision:
    raise RuntimeError(
        "DOCUMENT_INTERNAL hypothesis execution is disabled; regenerate the "
        "candidate with VerificationRoute.EXTERNAL_SEARCH"
    )


__all__ = [
    "PARAGRAPH_OWNER_PREFIX",
    "generate_paragraph_hypotheses",
    "internal_hypothesis_decision",
    "is_paragraph_owner_key",
    "paragraph_owner_key",
]

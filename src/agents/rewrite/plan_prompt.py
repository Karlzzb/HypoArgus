"""Prompt builders for the Rewrite plan→write split (issue #16).

The rewrite stage is split into two LLM calls:

* ``build_plan_prompt`` — the **plan** call. Carries the reasoning load and
  emits a structured ``RewriteMap`` (one entry per changed original span).
  thinking may be enabled on this call (ADR-0006 cost escape hatch).
* ``build_write_prompt`` (in ``write_prompt.py``) — the **write** call.
  Mechanically substitutes each approved map entry into the original paragraph
  and preserves every other sentence verbatim. thinking is always off.

The map is the load-bearing contract for both the writer and the validator.
The judgment-side ``rewrite_instruction`` / ``revision_reason_plan`` /
``revision_basis`` fields are fed to the plan call as advisory soft hints only;
they no longer drive the rewrite (issue #16 demotes them).
"""

from __future__ import annotations

import json
from typing import Any

from domain import (
    ParagraphJudgmentDecision,
    ParagraphRecord,
    SessionContext,
)
from infra.retrieval import Source

from agents.rewrite_loop.contract import RewriteMapEntry, RewriteMapEvidenceKind


def _allowed_citation_payload(
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
) -> tuple[list[dict[str, Any]], list[str], list[str], bool]:
    """Build the eligibility-boundary payload for the plan prompt.

    Returns ``(evidence_sources, forbidden_transfers, allowed_claims, fact_closed)``
    where ``evidence_sources`` is the list of admissible citations the plan may
    bind (``bound_evidence_id`` must be one of their ``source_id``s) together
    with each source's ``snippet`` (the provenance scope for ``delta_fact``).
    """

    contract = dict(decision.metadata.get("evidence_scope_contract") or {})
    admitted_by_source: dict[str, list[str]] = {}
    for row in contract.get("admitted_claims", []) or []:
        if not isinstance(row, dict):
            continue
        if not row.get("claim") or not row.get("writable", True):
            continue
        source_id = str(row.get("source_id") or "")
        if source_id:
            admitted_by_source.setdefault(source_id, []).append(
                str(row.get("claim") or "")
            )
    allowed_ids = set(decision.source_ids)
    allowed_ids.update(admitted_by_source)
    evidence_sources = [
        {
            "source_id": source.source_id,
            "title": source.title or "",
            "snippet": source.snippet or "",
            "admitted_claims": admitted_by_source.get(source.source_id, []),
            "reference_only": not bool(admitted_by_source.get(source.source_id)),
            "url": source.locator or "",
        }
        for source in sources
        if source.source_id in allowed_ids
    ]
    forbidden_transfers = [
        str(value)
        for value in contract.get("forbidden_transfers", []) or []
        if value
    ]
    allowed_claims = [
        str(value)
        for value in contract.get("allowed_evidence_claims", []) or []
        if value
    ]
    fact_closed = bool(contract.get("fact_closed"))
    return evidence_sources, forbidden_transfers, allowed_claims, fact_closed


def build_plan_prompt(
    *,
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
    session_context: SessionContext,
) -> str:
    """Emit the plan-call prompt producing a strict ``RewriteMapEnvelope`` JSON.

    The plan call reasons over the original paragraph plus the eligibility
    boundary and emits one ``RewriteMapEntry`` per original span that ought to
    change. It must not emit prose; the writer does that.
    """

    evidence_sources, forbidden_transfers, allowed_claims, fact_closed = (
        _allowed_citation_payload(decision, sources)
    )
    allowed_ids = sorted({row["source_id"] for row in evidence_sources})
    payload: dict[str, Any] = {
        "paragraph_id": paragraph.paragraph_id,
        "original_paragraph": paragraph.original_content,
        "rewrite_type": decision.rewrite_type.value if decision.rewrite_type else "KEEP",
        "eligibility_boundary": {
            "allowed_citation_ids": allowed_ids,
            "evidence_sources": evidence_sources,
            "allowed_evidence_claims": allowed_claims,
            "forbidden_transfers": forbidden_transfers,
            "fact_closed": fact_closed,
        },
        "advisory_soft_hints": {
            "note": (
                "These judgment-side hints are advisory context only; they are "
                "NOT load-bearing. The rewrite_map entries you emit are the "
                "authoritative contract (issue #16)."
            ),
            "rewrite_instruction": decision.rewrite_instruction,
            "revision_reason_plan": decision.revision_reason_plan,
            "revision_basis": decision.revision_basis,
        },
        "protected_constraints": list(decision.protected_constraints),
        "session_context": session_context.model_dump(mode="json"),
    }
    return _PLAN_INSTRUCTIONS + "\n\n" + json.dumps(payload, ensure_ascii=False)


_PLAN_INSTRUCTIONS = """You are the Rewrite PLAN node. Produce a structured rewrite_map for this paragraph. Do NOT emit prose; the writer node does that.

Emit one RewriteMapEntry per original span that ought to change. Each entry has exactly these fields:
- original_span: a verbatim substring of the original paragraph that you are changing.
- defect: a statement of the defect in that original span (NOT an action description), e.g. "未给出来源", "把规范要求写成已达成", "长句嵌套三层".
- action: your revision intent for that span.
- evidence_kind: "external_citation" or "internal_arithmetic".
- bound_evidence_id: a source_id from eligibility_boundary.allowed_citation_ids (external_citation); the literal string "none" / null for internal_arithmetic.
- delta_fact: the new increment relative to the original span. For external_citation it MUST be a substring of that evidence source's snippet. For internal_arithmetic it MUST equal the deterministic recomputed value.
- new_phrasing: the replacement text for that span. For external_citation it MUST contain the inline marker [[bound_evidence_id]] exactly. internal_arithmetic carries no marker.

Hard rules:
1. bound_evidence_id must be in eligibility_boundary.allowed_citation_ids for every external_citation entry. Never cite a source outside the boundary.
2. The [[id]] marker in new_phrasing must equal the entry's bound_evidence_id (external_citation only).
3. delta_fact must be supportable by the bound source's snippet (external_citation).
4. Invariant 1: entries cover ONLY the spans you change. Every other original sentence is preserved byte-for-byte by the writer; do not list unchanged sentences.
5. forbidden_transfers are hard constraints: do not bind evidence that would transfer another subject's fact to this programme.
6. fact_closed=true means no external increment is admissible; emit honest_empty instead of fabricating.
7. If no safe, evidence-backed change exists, emit an empty entries list with honest_empty=true (the honest no-op escape valve). Never fabricate, never do a synonym swap with no delta.

Return one strict JSON object: {"map": {"paragraph_id": "...", "entries": [...], "honest_empty": false}, "plan_reasoning": "..."}. Do not use a Markdown code block."""


def entries_from_dicts(payload: list[dict[str, Any]]) -> list[RewriteMapEntry]:
    """Coerce a raw list of entry dicts into typed ``RewriteMapEntry`` objects.

    The plan-call envelope is validated by pydantic on the happy path; this
    helper is the tolerance path for gate tests and JSON-fallback payloads that
    hand ``dict`` literals.
    """

    rows: list[RewriteMapEntry] = []
    for raw in payload or []:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("evidence_kind") or "external_citation")
        try:
            evidence_kind = RewriteMapEvidenceKind(kind)
        except ValueError:
            evidence_kind = RewriteMapEvidenceKind.EXTERNAL_CITATION
        bound = raw.get("bound_evidence_id")
        if isinstance(bound, str) and bound.strip().lower() in {"none", "null", ""}:
            bound = None
        rows.append(
            RewriteMapEntry(
                original_span=str(raw.get("original_span") or ""),
                defect=str(raw.get("defect") or ""),
                action=str(raw.get("action") or ""),
                evidence_kind=evidence_kind,
                bound_evidence_id=bound if isinstance(bound, str) else None,
                delta_fact=str(raw.get("delta_fact") or ""),
                new_phrasing=str(raw.get("new_phrasing") or ""),
            )
        )
    return rows

"""The write-call prompt for the Rewrite plan→write split (issue #16).

The write call is mechanical: it substitutes each approved ``RewriteMapEntry``'s
``original_span`` with its ``new_phrasing`` inside the original paragraph and
preserves every other sentence byte-for-byte (invariant ①). thinking is always
off on this call (ADR-0006 cost escape hatch). The writer obeys ONLY the
approved map — the judgment-side soft-hint fields are not passed here.
"""

from __future__ import annotations

import json
from typing import Any

from domain import ParagraphRecord
from infra.retrieval import Source

from agents.rewrite_loop.contract import RewriteMap, RewriteMapEntry


def _entry_view(entry: RewriteMapEntry) -> dict[str, Any]:
    return {
        "original_span": entry.original_span,
        "new_phrasing": entry.new_phrasing,
        "bound_evidence_id": entry.bound_evidence_id,
        "evidence_kind": entry.evidence_kind.value,
    }


def build_write_prompt(
    *,
    paragraph: ParagraphRecord,
    approved_map: RewriteMap,
    sources: list[Source],
) -> str:
    """Emit the write-call prompt producing one complete revised paragraph.

    The writer returns strict JSON ``{proposed_text, applied_change_summary}``;
    inline ``[[id]]`` citation markers in ``new_phrasing`` are load-bearing and
    must be kept verbatim.
    """

    payload: dict[str, Any] = {
        "paragraph_id": paragraph.paragraph_id,
        "original_paragraph": paragraph.original_content,
        "approved_rewrite_map": [_entry_view(entry) for entry in approved_map.entries],
        "evidence_sources": [
            {
                "source_id": source.source_id,
                "title": source.title or "",
                "snippet": source.snippet or "",
                "url": source.locator or "",
            }
            for source in sources
        ],
    }
    return _WRITE_INSTRUCTIONS + "\n\n" + json.dumps(payload, ensure_ascii=False)


_WRITE_INSTRUCTIONS = """You are the Rewrite WRITE node. Execute the approved rewrite_map mechanically. Produce one complete revised Markdown paragraph, not a fragment, commentary, citations, or analysis.

Rules:
1. For each entry in approved_rewrite_map, substitute its original_span with its new_phrasing, in place, preserving position and order.
2. Invariant 1: every original sentence NOT covered by an entry's original_span MUST appear byte-for-byte in the output. Do not rephrase, drop, split, merge, or reorder them.
3. Preserve the original Markdown heading exactly (its # markers, numbering, text, line break) unless an entry's span covers the heading.
4. Preserve list, table, and section structure unless an entry explicitly changes it.
5. The [[id]] markers inside new_phrasing are load-bearing citation tags. Keep them verbatim in the output; do not strip, escape, renumber, or rewrite them.
6. Emit no raw or empty citation placeholders such as [引用:1], 【引用2】, [Source: ], （来源： ）, or 来源：.
7. Do not invent facts beyond the approved map; do not add commentary or future-tense plans.

After forming the complete proposed_text, write a short applied_change_summary in Simplified Chinese (80-180 chars) describing only the changes visible in proposed_text. Do not expose internal ids, scenario names, or validator/fallback labels.

Return one strict JSON object: {"proposed_text": "...", "applied_change_summary": "..."}. Do not use a Markdown code block."""

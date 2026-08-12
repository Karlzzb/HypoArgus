"""Export a compact, offline Rewrite replay fixture from a Langfuse trace.

The trace root output already contains the post-Judgment graph state.  Keeping
only paragraphs with semantic revision contracts lets Plan 3 replay Rewrite
without calling Parse, Hypothesis, Search, Structured, Judgment, or Langfuse.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _decode_json(value: Any) -> Any:
    while isinstance(value, str):
        value = json.loads(value)
    return value


def export_fixture(trace_path: Path, output_path: Path) -> None:
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    # Langfuse SDK exports have appeared in both wrapped
    # {"trace": {...}} and direct trace-object shapes.
    trace_row = trace.get("trace", trace)
    state = _decode_json(trace_row["output"])
    paragraph_ids = list(state["semantic_revision_contracts"])
    paragraphs = {
        row["paragraph_id"]: row
        for row in state["paragraph_list"]
        if row.get("paragraph_id") in paragraph_ids
    }
    payload = {
        "source_trace_id": trace_row["id"],
        "session_context": state["session_context"],
        "query_time_range": state["query_time_range"],
        "paragraph_ids": paragraph_ids,
        "paragraphs": paragraphs,
        "argument_tree": state.get("argument_tree", []),
        "ai_search_bundles": state.get("ai_search_bundles", {}),
        "judgment_decisions": {
            paragraph_id: state["judgment_decisions"][paragraph_id]
            for paragraph_id in paragraph_ids
        },
        "baseline": {
            "proposed_rewrites": state["proposed_rewrites"],
            "rewrite_route": state["rewrite_route"],
            "repair_reason_codes": state["repair_reason_codes"],
            "rewrite_diagnostics": state["rewrite_diagnostics"],
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_fixture(args.trace, args.output)


if __name__ == "__main__":
    main()

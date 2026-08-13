"""Replay Retrieval from cached Parse input and Hypothesis output.

Document parsing and Hypothesis generation are not executed.  The real
SearchAgent runtime still calls configured Bocha/Structured providers and
emits its normal Langfuse observations.  The serialized output is reusable by
Judgment/Rewrite replays.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agents.hypothesis.agent import (  # noqa: E402
    _PERSONAL_ROSTER_OR_APPROVAL_TABLE_RE,
)
from agents.retrieval.agent import (  # noqa: E402
    lazy_search_agent_runtime,
    real_retrieval,
)
from domain import (  # noqa: E402
    Argument,
    Hypothesis,
    ParagraphRecord,
    SessionContext,
    TimeRange,
    VerificationRoute,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("parse_snapshot", type=Path)
    parser.add_argument("hypothesis_snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--paragraph-id",
        dest="paragraph_ids",
        action="append",
        default=[],
        help="Replay only this paragraph id; may be supplied more than once.",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env", override=False)
    parsed = json.loads(args.parse_snapshot.read_text(encoding="utf-8"))
    generated = json.loads(args.hypothesis_snapshot.read_text(encoding="utf-8"))
    state = parsed["captured_input"]
    paragraphs = [
        ParagraphRecord.model_validate(row) for row in state["paragraph_list"]
    ]
    paragraph_by_id = {row.paragraph_id: row for row in paragraphs}
    selected_paragraph_ids = {str(value) for value in args.paragraph_ids if str(value)}
    hypotheses: dict[str, list[Hypothesis]] = {}
    excluded_ids: list[str] = []
    for owner_id, values in dict(generated.get("hypotheses") or {}).items():
        retained: list[Hypothesis] = []
        for value in values:
            row = Hypothesis.model_validate(value)
            if selected_paragraph_ids and row.paragraph_id not in selected_paragraph_ids:
                continue
            paragraph = paragraph_by_id.get(row.paragraph_id)
            if (
                row.verification_route is VerificationRoute.EXTERNAL_SEARCH
                and paragraph is not None
                and (
                    _PERSONAL_ROSTER_OR_APPROVAL_TABLE_RE.search(
                        paragraph.original_content or ""
                    )
                    or (
                        row.contract is not None
                        and "LOCAL_CONFIGURATION_IS_DOCUMENT_AUTHORITATIVE"
                        in row.contract.admission_reasons
                    )
                )
            ):
                excluded_ids.append(row.hypothesis_id)
                continue
            retained.append(row)
        if retained:
            hypotheses[str(owner_id)] = retained

    context = SessionContext.model_validate(state["session_context"])
    replay_id = f"retrieval-replay-{uuid.uuid4().hex}"
    context = context.model_copy(update={"session_id": replay_id})
    started = time.perf_counter()
    outcome = real_retrieval(
        [
            argument
            for row in state["argument_tree"]
            if not selected_paragraph_ids
            or (argument := Argument.model_validate(row)).paragraph_id
            in selected_paragraph_ids
        ]
        if selected_paragraph_ids
        else [Argument.model_validate(row) for row in state["argument_tree"]],
        hypotheses,
        TimeRange.model_validate(state["query_time_range"]),
        context,
        [
            paragraph
            for paragraph in paragraphs
            if not selected_paragraph_ids
            or paragraph.paragraph_id in selected_paragraph_ids
        ],
        runtime=lazy_search_agent_runtime(),
    )
    elapsed = time.perf_counter() - started
    payload = {
        "source_trace_id": generated.get("trace_id", ""),
        "replay_session_id": replay_id,
        "elapsed_seconds": round(elapsed, 3),
        "excluded_hypothesis_ids": excluded_ids,
        "parse_input": state,
        "hypotheses": {
            key: [row.model_dump(mode="json") for row in values]
            for key, values in hypotheses.items()
        },
        "retrieval": outcome.model_dump(mode="json"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    diagnostics = outcome.diagnostics
    summary = {
        "replay_session_id": replay_id,
        "external_search_task_count": diagnostics.external_search_task_count,
        "ai_search_success_count": diagnostics.ai_search_success_count,
        "ai_search_failure_count": diagnostics.ai_search_failure_count,
        "ai_search_source_bundle_count": diagnostics.ai_search_source_bundle_count,
        "structured_tool_call_count": diagnostics.structured_tool_call_count,
        "structured_no_data_count": diagnostics.structured_no_data_count,
        "verified_claim_count": diagnostics.verified_claim_count,
        "writable_claim_count": diagnostics.writable_claim_count,
        "excluded_non_search_task_count": len(excluded_ids),
        "elapsed_seconds": round(elapsed, 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

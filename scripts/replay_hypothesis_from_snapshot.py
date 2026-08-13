"""Replay only Hypothesis generation from a saved node-input snapshot.

Parse, document conversion, Search, Structured, Judgment and Rewrite are not
executed.  The output is a reusable post-Hypothesis fixture for later stage
replays and a compact quality/latency report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agents.hypothesis.agent import propose_hypotheses  # noqa: E402
from domain import Argument, ParagraphRecord, SessionContext  # noqa: E402
from infra.llm_adapters import QwenHypothesisLlmClient  # noqa: E402
from infra.llm_provider import build_node_chat_model  # noqa: E402
from infra.observability import build_langfuse_callback  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--paragraph-id",
        action="append",
        dest="paragraph_ids",
        help="Replay only this paragraph id; may be supplied more than once.",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env", override=False)
    os.environ["HYPOARGUS_HYPOTHESIS_BATCH_SIZE"] = str(
        max(2, min(6, args.batch_size))
    )
    saved = json.loads(args.snapshot.read_text(encoding="utf-8"))
    state = saved["captured_input"]
    arguments = [Argument.model_validate(row) for row in state["argument_tree"]]
    paragraphs = [
        ParagraphRecord.model_validate(row) for row in state["paragraph_list"]
    ]
    if args.paragraph_ids:
        selected_paragraph_ids = set(args.paragraph_ids)
        arguments = [
            row for row in arguments if row.paragraph_id in selected_paragraph_ids
        ]
        paragraphs = [
            row for row in paragraphs if row.paragraph_id in selected_paragraph_ids
        ]
    trace_id = uuid.uuid4().hex
    callback = build_langfuse_callback(trace_id=trace_id)
    llm = QwenHypothesisLlmClient(
        build_node_chat_model("HYPOTHESIS"),
        max_attempts=1,
        callbacks=[callback] if callback is not None else None,
        metadata={
            "langfuse_tags": ["hypothesis-stage-replay"],
            "source_trace_id": saved.get("source_trace_id", ""),
        },
        run_name="hypothesis_from_parse_replay",
    )
    started = time.perf_counter()
    outcome = propose_hypotheses(
        arguments,
        paragraphs,
        llm,
        max_concurrency=max(1, min(12, args.concurrency)),
        session_context=SessionContext.model_validate(state["session_context"]),
    )
    elapsed = time.perf_counter() - started
    rows = [
        hypothesis
        for values in outcome.hypotheses.values()
        for hypothesis in values
        if hypothesis.is_primary
    ]
    external = [
        row
        for row in rows
        if row.verification_route.value.casefold() == "external_search"
    ]
    internal = [
        row
        for row in rows
        if row.verification_route.value.casefold() != "external_search"
    ]
    payload = {
        "source_trace_id": saved.get("source_trace_id", ""),
        "trace_id": trace_id,
        "elapsed_seconds": round(elapsed, 3),
        "hypotheses": {
            key: [row.model_dump(mode="json") for row in values]
            for key, values in outcome.hypotheses.items()
        },
        "diagnostics": outcome.diagnostics,
        "summary": {
            "primary_count": len(rows),
            "primary_covered_paragraph_count": len(
                {row.paragraph_id for row in rows}
            ),
            "external_count": len(external),
            "internal_count": len(internal),
            "external_paragraph_ids": list(
                dict.fromkeys(row.paragraph_id for row in external)
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"trace_id": trace_id, **payload["summary"], "elapsed_seconds": payload["elapsed_seconds"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Replay Judgment from a cached Retrieval stage and export Rewrite fixture.

Parse, Hypothesis, Bocha and Structured providers are not executed.  Judgment
uses the cached real evidence packets and emits a post-Judgment fixture that can
be passed directly to ``replay_plan3_rewrite_from_fixture.py``.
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

from agents.judgment.paragraph import judge_paragraphs  # noqa: E402
from domain import (  # noqa: E402
    AISearchEvidenceBundle,
    Argument,
    Hypothesis,
    HypothesisAdmissionStatus,
    HypothesisVerificationRoute,
    ParagraphRecord,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.llm_adapters import QwenParagraphJudgmentLlmClient  # noqa: E402
from infra.llm_provider import build_node_chat_model  # noqa: E402
from infra.observability import build_langfuse_callback  # noqa: E402


def _split(
    hypotheses: dict[str, list[Hypothesis]],
) -> tuple[dict[str, list[Hypothesis]], dict[str, list[Hypothesis]]]:
    internal: dict[str, list[Hypothesis]] = {}
    external: dict[str, list[Hypothesis]] = {}
    for owner_id, values in hypotheses.items():
        internal_values = [
            value
            for value in values
            if value.verification_route is not VerificationRoute.EXTERNAL_SEARCH
            and value.contract is not None
            and value.contract.admission_status
            in {
                HypothesisAdmissionStatus.ADMITTED,
                HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
            }
        ]
        external_values = [
            value
            for value in values
            if value.verification_route is VerificationRoute.EXTERNAL_SEARCH
            and value.contract is not None
            and value.contract.verification_route
            is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
            and value.contract.admission_status is HypothesisAdmissionStatus.ADMITTED
            and not value.contract.conflicts
        ]
        if internal_values:
            internal[owner_id] = internal_values
        if external_values:
            external[owner_id] = external_values
    return internal, external


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("retrieval_snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decisions-output", type=Path)
    parser.add_argument("--rewrite-fixture", type=Path)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--paragraph-id",
        action="append",
        dest="paragraph_ids",
        help="Replay only this paragraph id; may be supplied more than once.",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env", override=False)
    os.environ["HYPOARGUS_JUDGMENT_CONCURRENCY"] = str(
        max(1, min(16, args.concurrency))
    )
    saved = json.loads(args.retrieval_snapshot.read_text(encoding="utf-8"))
    state = saved["parse_input"]
    paragraphs = [
        ParagraphRecord.model_validate(row) for row in state["paragraph_list"]
    ]
    if args.paragraph_ids:
        selected_paragraph_ids = set(args.paragraph_ids)
        paragraphs = [
            row for row in paragraphs if row.paragraph_id in selected_paragraph_ids
        ]
    hypotheses = {
        key: [Hypothesis.model_validate(row) for row in values]
        for key, values in dict(saved["hypotheses"]).items()
    }
    internal, external = _split(hypotheses)
    retrieval = dict(saved["retrieval"])
    bundles = {
        key: AISearchEvidenceBundle.model_validate(value)
        for key, value in dict(retrieval.get("ai_search_bundles") or {}).items()
    }
    structured = list(
        dict(retrieval.get("diagnostics") or {}).get("structured_snapshots") or []
    )
    trace_id = uuid.uuid4().hex
    callback = build_langfuse_callback(trace_id=trace_id)
    started = time.perf_counter()
    decisions = judge_paragraphs(
        paragraph_list=paragraphs,
        internal_claims=internal,
        external_search_tasks=external,
        ai_search_bundles=bundles,
        structured_snapshots=structured,
        session_context=SessionContext.model_validate(state["session_context"]),
        query_time_range=TimeRange.model_validate(state["query_time_range"]),
        llm=QwenParagraphJudgmentLlmClient(
            build_node_chat_model("JUDGMENT"),
            callbacks=[callback] if callback is not None else None,
            metadata={
                "langfuse_tags": ["judgment-from-retrieval-replay"],
                "source_trace_id": saved.get("source_trace_id", ""),
            },
            run_name="paragraph_judgment_from_retrieval_replay",
        ),
    )
    elapsed = time.perf_counter() - started
    structured_by_id = {
        str(row.get("structured_result_id")): row
        for row in structured
        if row.get("structured_result_id")
    }
    decisions = {
        paragraph_id: decision.model_copy(
            update={
                "metadata": {
                    **decision.metadata,
                    "structured_evidence": [
                        structured_by_id[result_id]
                        for result_id in decision.structured_result_ids
                        if result_id in structured_by_id
                    ],
                }
            }
        )
        for paragraph_id, decision in decisions.items()
    }
    decision_rows = {
        key: value.model_dump(mode="json") for key, value in decisions.items()
    }
    summary = {
        "trace_id": trace_id,
        "paragraph_count": len(decisions),
        "keep_count": sum(not row.rewrite_required for row in decisions.values()),
        "rewrite_count": sum(row.rewrite_required for row in decisions.values()),
        "external_rewrite_count": sum(
            row.rewrite_required and bool(row.external_task_ids)
            for row in decisions.values()
        ),
        "contract_rejected_count": sum(
            bool(row.metadata.get("judgment_contract_rejected"))
            for row in decisions.values()
        ),
        "elapsed_seconds": round(elapsed, 3),
    }
    payload = {"summary": summary, "decisions": decision_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.decisions_output is not None:
        args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
        args.decisions_output.write_text(
            json.dumps(decision_rows, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.rewrite_fixture is not None:
        selected_ids = [
            key
            for key, value in decisions.items()
            if value.rewrite_required and value.semantic_contract is not None
        ]
        paragraph_rows = {
            row.paragraph_id: row.model_dump(mode="json")
            for row in paragraphs
            if row.paragraph_id in selected_ids
        }
        fixture = {
            "source_trace_id": trace_id,
            "session_context": state["session_context"],
            "query_time_range": state["query_time_range"],
            "paragraph_ids": selected_ids,
            "paragraphs": paragraph_rows,
            "argument_tree": [
                Argument.model_validate(row).model_dump(mode="json")
                for row in state["argument_tree"]
            ],
            "ai_search_bundles": {
                key: value.model_dump(mode="json") for key, value in bundles.items()
            },
            "judgment_decisions": {
                key: decision_rows[key] for key in selected_ids
            },
            "baseline": {},
        }
        args.rewrite_fixture.parent.mkdir(parents=True, exist_ok=True)
        args.rewrite_fixture.write_text(
            json.dumps(fixture, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(summary["contract_rejected_count"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())

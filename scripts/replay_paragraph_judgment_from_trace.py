"""Replay selected production Paragraph Judgment inputs from a saved root trace.

This diagnostic intentionally calls only the real Judgment node capability.  It
does not run Hypothesis, Search, Rewrite, API, persistence, or a second/repair
Judgment call.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agents.judgment.paragraph import judge_paragraphs  # noqa: E402
from agents.retrieval.evidence_packet import build_verified_evidence_packet  # noqa: E402
from domain import (  # noqa: E402
    AISearchEvidenceBundle,
    Hypothesis,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)
from infra.llm_adapters import QwenParagraphJudgmentLlmClient  # noqa: E402
from infra.llm_provider import build_node_chat_model  # noqa: E402
from infra.observability import build_langfuse_callback  # noqa: E402


def _load_state(path: Path) -> dict[str, object]:
    trace = json.loads(path.read_text(encoding="utf-8"))
    output = trace.get("output", {})
    return json.loads(output) if isinstance(output, str) else dict(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("paragraph_ids", nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--decisions-output", type=Path)
    parser.add_argument(
        "--refresh-evidence-packets",
        action="store_true",
        help="Rebuild cached verified packets from saved Search sources.",
    )
    args = parser.parse_args()

    state = _load_state(args.trace)
    selected_ids = set(args.paragraph_ids)
    paragraphs = [
        ParagraphRecord.model_validate(row)
        for row in state.get("paragraph_list", [])
        if str(row.get("paragraph_id")) in selected_ids
    ]
    if {row.paragraph_id for row in paragraphs} != selected_ids:
        raise ValueError("one or more requested paragraph IDs are absent from trace")

    def hypothesis_map(key: str) -> dict[str, list[Hypothesis]]:
        selected: dict[str, list[Hypothesis]] = {}
        for owner_key, rows in dict(state.get(key, {})).items():
            values = [
                value
                for row in rows
                if (value := Hypothesis.model_validate(row)).paragraph_id
                in selected_ids
            ]
            if values:
                selected[owner_key] = values
        return selected

    internal_claims = hypothesis_map("internal_claims")
    external_search_tasks = hypothesis_map("external_search_tasks")
    bundles = {
        bundle_id: AISearchEvidenceBundle.model_validate(row)
        for bundle_id, row in dict(state.get("ai_search_bundles", {})).items()
        if str(row.get("paragraph_id")) in selected_ids
    }
    if args.refresh_evidence_packets:
        task_by_id = {
            task.hypothesis_id: task
            for tasks in external_search_tasks.values()
            for task in tasks
        }
        bundles = {
            bundle_id: bundle.model_copy(
                update={
                    "verified_packet": build_verified_evidence_packet(
                        bundle.model_copy(update={"verified_packet": None}),
                        task_by_id[bundle.item_id],
                    )
                }
            )
            if bundle.item_id in task_by_id
            else bundle
            for bundle_id, bundle in bundles.items()
        }
    snapshots = [
        dict(row)
        for row in state.get("structured_snapshots", [])
        if str(row.get("paragraph_id")) in selected_ids
    ]
    replay_trace_id = uuid.uuid4().hex
    callback = build_langfuse_callback(trace_id=replay_trace_id)
    decisions = judge_paragraphs(
        paragraph_list=paragraphs,
        internal_claims=internal_claims,
        external_search_tasks=external_search_tasks,
        ai_search_bundles=bundles,
        structured_snapshots=snapshots,
        session_context=SessionContext.model_validate(state["session_context"]),
        query_time_range=TimeRange.model_validate(state["query_time_range"]),
        llm=QwenParagraphJudgmentLlmClient(
            build_node_chat_model("JUDGMENT"),
            callbacks=[callback] if callback is not None else None,
            metadata={
                "langfuse_tags": ["paragraph-judgment-replay"],
                "source_trace_id": str(args.trace.stem).removeprefix("trace-"),
            },
            run_name="paragraph_judgment_replay",
        ),
    )
    report = {
        paragraph_id: {
            "decision": decision.decision.value,
            "rewrite_type": decision.rewrite_type.value
            if decision.rewrite_type is not None
            else None,
            "contract_rejected": bool(
                decision.metadata.get("judgment_contract_rejected")
            ),
            "error_code": decision.metadata.get("judgment_contract_error_code"),
            "actions": [
                {
                    "type": item.action.type.value if item.action else None,
                    "supporting_claim_refs": list(item.supporting_claim_refs),
                    "used_claim_refs": list(item.action.used_claim_refs)
                    if item.action
                    else [],
                }
                for item in decision.item_decisions
            ],
        }
        for paragraph_id, decision in decisions.items()
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.decisions_output is not None:
        args.decisions_output.parent.mkdir(parents=True, exist_ok=True)
        args.decisions_output.write_text(
            json.dumps(
                {
                    paragraph_id: decision.model_dump(mode="json")
                    for paragraph_id, decision in decisions.items()
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(rendered)
    if callback is not None:
        try:
            from langfuse import get_client

            get_client().flush()
        except Exception:
            pass
        print(f"langfuse_replay_trace_id={replay_trace_id}", file=sys.stderr)
    return int(any(row["contract_rejected"] for row in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())

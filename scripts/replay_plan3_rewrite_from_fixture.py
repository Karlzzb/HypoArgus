"""Replay only Plan 3 Rewrite from a saved post-Judgment fixture.

This script performs no document parsing, Hypothesis generation, Search,
Structured query, Judgment, API, WebSocket, or server call.  It may call the
configured Rewrite model and Langfuse when those services are configured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agents.judgment.paragraph import _semantic_contract_for_decision
from agents.rewrite.agent import rewrite_paragraphs
from agents.rewrite_loop.contract import RewriteRepairSettings
from domain import (
    AISearchEvidenceBundle,
    Argument,
    ParagraphJudgmentDecision,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)
from infra.llm_adapters import QwenParagraphRewriteLlmClient
from infra.llm_provider import build_node_chat_model
from infra.observability import build_langfuse_callback


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def replay(
    fixture_path: Path,
    output_path: Path,
    *,
    paragraph_ids: list[str] | None = None,
    decisions_paths: list[Path] | None = None,
) -> dict[str, Any]:
    from langfuse import get_client, observe

    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    if "captured_input" in fixture:
        state = dict(fixture["captured_input"])
        paragraphs = {
            row["paragraph_id"]: row for row in state.get("paragraph_list", [])
        }
        judgment_decisions = dict(state.get("judgment_decisions") or {})
        fixture = {
            "source_trace_id": fixture.get("source_trace_id", ""),
            "session_context": state["session_context"],
            "query_time_range": state["query_time_range"],
            "paragraph_ids": [
                paragraph_id
                for paragraph_id, row in judgment_decisions.items()
                if row.get("rewrite_required")
            ],
            "paragraphs": paragraphs,
            "argument_tree": state.get("argument_tree", []),
            "ai_search_bundles": state.get("ai_search_bundles", {}),
            "judgment_decisions": judgment_decisions,
            "baseline": {},
        }
    decision_rows = dict(fixture["judgment_decisions"])
    for decisions_path in decisions_paths or []:
        decision_rows.update(json.loads(decisions_path.read_text(encoding="utf-8")))
    selected_ids = list(paragraph_ids or fixture["paragraph_ids"])
    unknown_ids = [
        paragraph_id
        for paragraph_id in selected_ids
        if paragraph_id not in fixture["paragraphs"]
    ]
    if unknown_ids:
        raise ValueError(f"unknown fixture paragraph_ids: {unknown_ids}")
    paragraphs = [
        ParagraphRecord.model_validate(fixture["paragraphs"][paragraph_id])
        for paragraph_id in selected_ids
    ]
    decisions: dict[str, ParagraphJudgmentDecision] = {}
    for paragraph in paragraphs:
        decision = ParagraphJudgmentDecision.model_validate(
            decision_rows[paragraph.paragraph_id]
        )
        contract = _semantic_contract_for_decision(
            paragraph,
            decision=decision,
            actions=list(decision.actions),
            evidence_claims=list(decision.evidence_claims),
            task_outcomes=dict(decision.external_task_outcomes),
        )
        if contract is None:
            raise ValueError(
                f"saved Judgment has no executable contract: {paragraph.paragraph_id}"
            )
        decisions[paragraph.paragraph_id] = decision.model_copy(
            update={"semantic_contract": contract}
        )

    handler = build_langfuse_callback()
    callbacks = [handler] if handler is not None else []
    llm = QwenParagraphRewriteLlmClient(
        build_node_chat_model("REWRITE"),
        callbacks=callbacks,
        metadata={
            "source_trace_id": fixture["source_trace_id"],
            "replay_stage": "PLAN3_REWRITE_ONLY",
        },
    )
    trace_id_box: dict[str, str] = {}

    @observe(name="plan3-rewrite-only-replay")
    def execute() -> Any:
        outcome = rewrite_paragraphs(
            decisions=decisions,
            paragraph_list=paragraphs,
            argument_tree=[
                Argument.model_validate(row)
                for row in fixture.get("argument_tree", [])
            ],
            ai_search_bundles={
                key: AISearchEvidenceBundle.model_validate(value)
                for key, value in fixture.get("ai_search_bundles", {}).items()
            },
            session_context=SessionContext.model_validate(
                fixture["session_context"]
            ),
            query_time_range=TimeRange.model_validate(
                fixture["query_time_range"]
            ),
            llm=llm,
            settings=RewriteRepairSettings(
                rewrite_repair_max_attempts=1,
                evidence_repair_max_attempts=1,
            ),
        )
        trace_id_box["trace_id"] = get_client().get_current_trace_id() or ""
        return outcome

    outcome = execute()
    get_client().flush()
    report = {
        "source_trace_id": fixture["source_trace_id"],
        "trace_id": trace_id_box.get("trace_id", ""),
        "paragraph_ids": selected_ids,
        "proposed_rewrites": outcome.proposed_rewrites,
        "rewrite_route": outcome.rewrite_route,
        "repair_reason_codes": outcome.repair_reason_codes,
        "errors": outcome.errors,
        "diagnostics": outcome.diagnostics,
        "rewrite_metadata": _plain(outcome.rewrite_metadata),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument(
        "--decisions",
        action="append",
        dest="decisions_paths",
        default=[],
        type=Path,
        help=(
            "Optional Judgment decision mapping produced by a focused replay; "
            "may be supplied more than once and later files override earlier ones."
        ),
    )
    parser.add_argument(
        "--paragraph-id",
        action="append",
        dest="paragraph_ids",
        help="Replay only this saved paragraph id; may be supplied more than once.",
    )
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(Path.cwd() / ".env", override=False)
    os.environ["HYPOARGUS_REWRITE_CONCURRENCY"] = str(
        max(1, min(4, args.concurrency))
    )
    report = replay(
        args.fixture,
        args.output,
        paragraph_ids=args.paragraph_ids,
        decisions_paths=args.decisions_paths,
    )
    print(
        json.dumps(
            {
                "trace_id": report["trace_id"],
                "proposed_rewrite_count": len(report["proposed_rewrites"]),
                "rewrite_route": report["rewrite_route"],
                "errors": report["errors"],
                "diagnostics": {
                    key: report["diagnostics"].get(key)
                    for key in (
                        "planned_revision_count",
                        "accepted_revision_count",
                        "rewrite_result_drop_count",
                        "substantive_rewrite_count",
                        "external_evidence_rewrite_count",
                        "citation_materialization_required_count",
                        "citation_materialization_success_count",
                        "rewrite_repair_call_count",
                        "rewrite_repair_success_count",
                    )
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

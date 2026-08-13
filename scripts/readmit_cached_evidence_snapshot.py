"""Re-run Evidence Admission from a cached Retrieval snapshot.

No Search provider is called.  Existing queries, answers, URLs and source
summaries are preserved while VerifiedEvidencePacket is rebuilt with the
current admission policy.  The resulting snapshot can be passed directly to
``replay_judgment_from_retrieval_snapshot.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agents.retrieval.evidence_packet import (  # noqa: E402
    build_verified_evidence_packet,
    packet_metrics,
)
from domain import AISearchEvidenceBundle, Hypothesis  # noqa: E402


def _normalize_stage_snapshot(payload: dict[str, object]) -> dict[str, object]:
    """Accept the raw Langfuse node snapshot exported by the audit runner.

    Older replay commands expect the compact ``parse_input/hypotheses/retrieval``
    shape.  A saved ``parallel_retrieval`` node already contains exactly those
    stage boundaries under ``captured_input`` and ``captured_output``; project
    them locally so no Parse, Hypothesis, Bocha, or Structured call is repeated.
    """

    if "parse_input" in payload and "retrieval" in payload:
        return payload
    captured_input = payload.get("captured_input")
    captured_output = payload.get("captured_output")
    if not isinstance(captured_input, dict) or not isinstance(captured_output, dict):
        raise ValueError(
            "snapshot must contain either parse_input/retrieval or "
            "captured_input/captured_output"
        )
    diagnostics = dict(captured_output.get("retrieval_diagnostics") or {})
    diagnostics["structured_snapshots"] = list(
        captured_output.get("structured_snapshots") or []
    )
    return {
        "source_trace_id": payload.get("source_trace_id", ""),
        "parse_input": {
            key: captured_input[key]
            for key in (
                "paragraph_list",
                "argument_tree",
                "session_context",
                "query_time_range",
            )
            if key in captured_input
        },
        "hypotheses": captured_input.get("hypotheses") or {},
        "retrieval": {
            "ai_search_bundles": captured_output.get("ai_search_bundles") or {},
            "diagnostics": diagnostics,
        },
        "snapshot_projection": {
            "node_name": payload.get("node_name", "parallel_retrieval"),
            "observation_id": payload.get("observation_id", ""),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--paragraph-id",
        dest="paragraph_ids",
        action="append",
        default=[],
        help="Re-admit only this paragraph id; may be supplied more than once.",
    )
    args = parser.parse_args()

    payload = _normalize_stage_snapshot(
        json.loads(args.snapshot.read_text(encoding="utf-8"))
    )
    selected = {str(value) for value in args.paragraph_ids if str(value)}
    hypotheses = {
        row.hypothesis_id: row
        for values in dict(payload.get("hypotheses") or {}).values()
        for value in values
        for row in [Hypothesis.model_validate(value)]
    }
    retrieval = dict(payload.get("retrieval") or {})
    raw_bundles = retrieval.get("ai_search_bundles") or {}
    is_mapping = isinstance(raw_bundles, dict)
    bundle_items = list(raw_bundles.items()) if is_mapping else list(enumerate(raw_bundles))
    rebuilt: list[tuple[object, AISearchEvidenceBundle]] = []
    readmitted_count = 0
    for key, value in bundle_items:
        bundle = AISearchEvidenceBundle.model_validate(value)
        task = hypotheses.get(bundle.item_id)
        if (
            task is not None
            and (not selected or bundle.paragraph_id in selected)
        ):
            packet = build_verified_evidence_packet(
                bundle.model_copy(update={"verified_packet": None}),
                task,
            )
            bundle = bundle.model_copy(update={"verified_packet": packet})
            readmitted_count += 1
        rebuilt.append((key, bundle))

    retrieval["ai_search_bundles"] = (
        {str(key): bundle.model_dump(mode="json") for key, bundle in rebuilt}
        if is_mapping
        else [bundle.model_dump(mode="json") for _, bundle in rebuilt]
    )
    packets = [
        bundle.verified_packet
        for _, bundle in rebuilt
        if bundle.verified_packet is not None
    ]
    metrics = packet_metrics(packets)
    diagnostics = dict(retrieval.get("diagnostics") or {})
    diagnostics.update(metrics)
    retrieval["diagnostics"] = diagnostics
    payload["retrieval"] = retrieval
    payload["cached_evidence_readmission"] = {
        "source_snapshot": str(args.snapshot.resolve()),
        "selected_paragraph_ids": sorted(selected),
        "readmitted_bundle_count": readmitted_count,
        **metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            payload["cached_evidence_readmission"],
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

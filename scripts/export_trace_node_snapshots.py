"""Export reusable LangGraph node-input snapshots from a saved Langfuse trace.

The snapshots keep the real parsed paragraphs, argument tree and downstream
state without rerunning DOCX parsing.  They are local fixtures; replay scripts
may attach a new Langfuse callback so each node-only run remains observable as
its own trace instead of pretending to be a full E2E.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_NODES = ("hypothesis_propose", "parallel_retrieval", "judgment")


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "node"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--nodes", nargs="+", default=list(DEFAULT_NODES))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    trace: dict[str, Any] = json.loads(args.trace.read_text(encoding="utf-8"))
    observations = list(trace.get("observations") or [])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "source_trace_id": str(trace.get("id") or ""),
        "source_trace": str(args.trace.resolve()),
        "snapshots": [],
    }
    for node_name in args.nodes:
        matches = [row for row in observations if row.get("name") == node_name]
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one observation named {node_name!r}, got {len(matches)}"
            )
        observation = matches[0]
        snapshot = {
            "source_trace_id": manifest["source_trace_id"],
            "observation_id": observation.get("id"),
            "node_name": node_name,
            "captured_input": observation.get("input"),
            "captured_output": observation.get("output"),
        }
        output_path = args.output_dir / f"{_safe_name(node_name)}.json"
        output_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        manifest["snapshots"].append(
            {
                "node_name": node_name,
                "observation_id": observation.get("id"),
                "path": str(output_path.resolve()),
            }
        )

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Merge paragraph-level Hypothesis snapshots without rerunning upstream stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("overlays", type=Path, nargs="+")
    args = parser.parse_args()

    merged = json.loads(args.base.read_text(encoding="utf-8"))
    hypotheses = dict(merged.get("hypotheses") or {})
    replaced_paragraph_ids: list[str] = []
    for overlay_path in args.overlays:
        overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
        overlay_hypotheses = dict(overlay.get("hypotheses") or {})
        paragraph_ids = {
            str(row.get("paragraph_id") or "")
            for rows in overlay_hypotheses.values()
            for row in rows
            if row.get("paragraph_id")
        }
        if paragraph_ids:
            hypotheses = {
                owner_id: rows
                for owner_id, rows in hypotheses.items()
                if not any(
                    str(row.get("paragraph_id") or "") in paragraph_ids
                    for row in rows
                )
            }
        hypotheses.update(overlay_hypotheses)
        replaced_paragraph_ids.extend(sorted(paragraph_ids))

    merged["hypotheses"] = hypotheses
    merged["merged_from"] = [
        str(args.base),
        *[str(path) for path in args.overlays],
    ]
    merged["replaced_paragraph_ids"] = list(
        dict.fromkeys(replaced_paragraph_ids)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "owner_count": len(hypotheses),
                "replaced_paragraph_ids": merged["replaced_paragraph_ids"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

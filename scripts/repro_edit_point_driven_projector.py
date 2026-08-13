"""Replay harness for the EDIT_POINT_DRIVEN projector crash (issue #21 follow-up).

Replays the captured pipeline state through DiagnosisResultProjector.project(),
reproducing: ValueError: 'EDIT_POINT_DRIVEN' is not a valid RewriteType.

Usage: uv run python scripts/repro_edit_point_driven_projector.py [trace-a2e2c8bb54224e33952723fe583cc86c.json]
Exit 0 = projector survived (bug fixed); exit 1 = crash reproduced.
"""

import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from api_layer.result_projector import DiagnosisResultProjector  # noqa: E402
from domain import ProgramContext  # noqa: E402

TRACE = sys.argv[1] if len(sys.argv) > 1 else "var/trace-fbd56cbff4e24a31af52009bf6bc883e.json"

state = json.loads(Path(TRACE).read_text())
program_context = ProgramContext.model_validate(state["program_context"])

print(f"state keys: {len(state)}, proposed_rewrites: {len(state.get('proposed_rewrites') or {})}")
bad_types = {
    m.get("rewrite_type")
    for m in (state.get("rewrite_metadata") or {}).values()
}
print(f"rewrite_metadata rewrite_type values: {sorted(bad_types)}")

try:
    result = DiagnosisResultProjector().project(
        job_id="job_repro",
        program_context=program_context,
        state=state,
    )
except ValueError as exc:
    print(f"REPRODUCED: ValueError: {exc}")
    sys.exit(1)
except Exception:
    traceback.print_exc()
    sys.exit(2)

print(f"OK: projected {len(result.revisions)} revisions, {len(result.diagnoses)} diagnoses")
sys.exit(0)

"""Run the phase-1 SearchAgent acceptance against live Structured + Langfuse.

The script deliberately fails before invoking SearchAgent when Structured
``/health`` is not healthy.  A successful run performs three calls on one
long-lived runtime, verifies a real Function Tool (not
``no_structured_query``), verifies the health-cache miss/hit/hit sequence, and
saves the complete parent trace under ``docs/trace-<trace_id>.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

TARGET_TEXT = (
    "请按学年统计计算机应用技术专业2020年至2024年的学生人数，"
    "并计算各学年的同比增长率。"
)


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _decode(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def _find(value: Any, key: str) -> Any:
    value = _decode(value)
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = _find(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find(child, key)
            if found is not None:
                return found
    return None


def _observation_value(observation: Any, key: str) -> Any:
    for container_name in ("metadata", "output", "input"):
        found = _find(_field(observation, container_name), key)
        if found is not None:
            return found
    return None


def _payload(run_id: str, index: int, trace_id: str, parent_id: str) -> dict[str, Any]:
    item_id = f"structured-growth-{index}"
    return {
        "request_id": f"{run_id}-call-{index}",
        "document_id": f"{run_id}-document",
        "user_id": "phase1-acceptance",
        "paragraph": {
            "paragraph_id": f"p{index:04d}",
            "paragraph_text": TARGET_TEXT,
            "forward_items": [{
                "item_id": item_id,
                "target_text": TARGET_TEXT,
                "required_slots": [
                    "专业名称",
                    "起始学年",
                    "结束学年",
                    "学生人数",
                    "同比增长率",
                ],
            }],
            "reverse_items": [],
            "argument_context": {},
        },
        "trace_context": {
            "trace_id": trace_id,
            "parent_observation_id": parent_id,
        },
    }


async def _run(output_dir: Path) -> Path:
    from langfuse import Langfuse, get_client, observe
    from search_agent.api import SearchAgentRuntime

    runtime = SearchAgentRuntime.from_env(
        structured_intent_llm_enabled=True,
        evidence_judge_llm_enabled=False,
    )
    try:
        structured = runtime._dependencies.structured_client
        healthy, health_meta = await structured.healthy_with_meta(force=True)
        if not healthy:
            raise RuntimeError(
                "Structured /health is unhealthy; real Function Tool E2E was not run. "
                f"health_meta={health_meta}"
            )

        trace_box: dict[str, str] = {}
        run_id = f"phase1-{uuid.uuid4().hex[:12]}"

        @observe(name="search-agent-phase1-acceptance")
        async def invoke_three() -> list[dict[str, Any]]:
            client = get_client()
            trace_id = client.get_current_trace_id() or ""
            parent_id = client.get_current_observation_id() or ""
            if not trace_id or not parent_id:
                raise RuntimeError("Langfuse parent trace/observation id is unavailable")
            trace_box.update(trace_id=trace_id, parent_id=parent_id)
            return [
                await runtime.ainvoke(
                    _payload(run_id, index, trace_id, parent_id)
                )
                for index in range(1, 4)
            ]

        outputs = await invoke_three()
        if len(outputs) != 3:
            raise AssertionError(f"expected 3 SearchAgent outputs, got {len(outputs)}")

        get_client().flush()
        query = Langfuse()
        trace = None
        trace_id = trace_box["trace_id"]
        for _ in range(30):
            try:
                trace = query.api.trace.get(trace_id)
            except Exception:  # noqa: BLE001 - eventual-consistency polling
                trace = None
            if trace is not None and len(list(_field(trace, "observations", []) or [])) >= 3:
                break
            await asyncio.sleep(2)
        if trace is None:
            raise AssertionError(f"Langfuse did not persist parent trace {trace_id}")

        output_dir.mkdir(parents=True, exist_ok=True)
        trace_path = output_dir / f"trace-{trace_id}.json"
        trace_path.write_text(
            json.dumps(_plain(trace), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        observations = list(_field(trace, "observations", []) or [])
        prefetch = sorted(
            [row for row in observations if _field(row, "name") == "shared.prefetch"],
            key=lambda row: str(_field(row, "start_time", _field(row, "startTime", ""))),
        )
        if len(prefetch) != 3:
            raise AssertionError(
                f"parent trace must contain 3 shared.prefetch observations, got {len(prefetch)}; "
                f"saved diagnostic trace to {trace_path}"
            )
        cache_hits = [bool(_observation_value(row, "structured_health_cache_hit")) for row in prefetch]
        checks = [bool(_observation_value(row, "structured_health_check_executed")) for row in prefetch]
        if cache_hits != [False, True, True] or checks != [True, False, False]:
            raise AssertionError(
                f"unexpected health-cache sequence: cache_hits={cache_hits}, checks={checks}; "
                f"saved diagnostic trace to {trace_path}"
            )

        tool_calls = [
            row for row in observations
            if _field(row, "name") == "structured.tool_call"
            and _observation_value(row, "scenario_key") not in (None, "no_structured_query")
            and _observation_value(row, "status") in {"SUCCESS", "NO_DATA"}
        ]
        if not tool_calls:
            raise AssertionError(
                "no successful real Structured Function Tool call found; "
                f"saved diagnostic trace to {trace_path}"
            )

        deterministic_judge_rows = [
            row for row in observations
            if str(_field(row, "name", "")).startswith("batch_judge.")
            or _field(row, "name") == "gap.batch_judge"
        ]
        mislabeled = [
            row for row in deterministic_judge_rows
            if str(_field(row, "type", "")).upper() == "GENERATION"
            or _field(row, "model") not in (None, "", "unavailable")
        ]
        if mislabeled:
            raise AssertionError(
                "Deterministic Judge is still recorded as an LLM generation; "
                f"saved diagnostic trace to {trace_path}"
            )

        print(json.dumps({
            "trace_id": trace_id,
            "trace_path": str(trace_path.resolve()),
            "shared_prefetch_count": len(prefetch),
            "structured_health_cache_hits": cache_hits,
            "structured_health_checks_executed": checks,
            "real_structured_tool_call_count": len(tool_calls),
        }, ensure_ascii=False, indent=2))
        return trace_path
    finally:
        await runtime.aclose()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env", override=False)
    started = time.monotonic()
    try:
        asyncio.run(_run(args.output_dir))
    except RuntimeError as exc:
        print(f"BLOCKED: {exc}")
        return 2
    finally:
        print(f"elapsed_seconds={time.monotonic() - started:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

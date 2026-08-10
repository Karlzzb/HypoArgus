"""prototype_001 主 harness：在 trace 文档上跑六角度假说 + plan map，分 thinking 两档量产出率。

流程：
1. ``load_trace`` 取源文档 + 段落 + 按段证据池 + program_context。
2. 抽样段（默认取有证据的实质段，``sample_size`` 控制；``--all`` 跑全量）。
3. 对每段跑：
   - 六角度假说生成（thinking-off / thinking-on 两档）→ 可证伪假说产出率 + web_query 合规率。
   - plan map 生成（thinking-off / thinking-on 两档）→ 合法 map 条率 + 不变量① 违规数。
4. 顺带跑确定性侧量（无需 LLM）：准入错域过滤丢率 + 算术计算器稳定性 + map 条产出率。
5. 落 results JSON + 打印摘要。

thinking 旋钮：``infra.llm_adapters._thinking_extra_body(enable, None)`` +
``chat.bind(extra_body=...)``。
thinking-off 档用 ``DASHSCOPE_MODEL``（默认 qwen-max，非 thinking 模型）；thinking-on 档用
``PROTOTYPE_001_THINKING_MODEL``（默认 qwen3-235b-a22b-instruct-2502，支持 enable_thinking）。
两档模型不同是必要的——qwen-max 不支持 enable_thinking；ADR-0006 成本逃生舱以 thinking-off 为基线。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .arithmetic_map import (
    ArithmeticMetrics,
    measure_arithmetic_stability,
)
from .eligibility_conflict import apply_conflict_filter
from .plan_map import (
    MapMetrics,
    RewriteMapEntry,
    check_entry_legality,
    generate_plan,
    measure_map,
)
from .six_angle import HypothesisMetrics, generate_six_angle, measure_hypotheses
from .trace_loader import TraceDoc, load_trace

_THINKING_EXTRA_BODY_AVAILABLE = True
try:  # 复用生产 thinking 旋钮（同源，避免重复实现）。
    from infra.llm_adapters import _thinking_extra_body  # type: ignore
except Exception:  # pragma: no cover - 仅在 src 未上 path 时降级
    _THINKING_EXTRA_BODY_AVAILABLE = False

    def _thinking_extra_body(enable: bool, _budget):  # type: ignore[misc]
        return {"enable_thinking": True} if enable else None


from infra.llm_provider import build_qwen_chat_model  # noqa: E402

DEFAULT_THINKING_OFF_MODEL = os.environ.get("DASHSCOPE_MODEL", "qwen-max")
DEFAULT_THINKING_ON_MODEL = os.environ.get(
    "PROTOTYPE_001_THINKING_MODEL", "qwen3-235b-a22b-instruct-2502"
)


@dataclass
class ParagraphRun:
    paragraph_id: str
    role: str
    original_content: str
    evidence_count: int
    six_angle: dict[str, HypothesisMetrics] = field(default_factory=dict)  # tier -> metrics
    plan: dict[str, dict] = field(default_factory=dict)  # tier -> {metrics, entries, new_text}
    errors: dict[str, str] = field(default_factory=dict)  # tier -> error msg


@dataclass
class PrototypeResults:
    trace_id: str
    trace_path: str
    sample_size: int
    total_content_paragraphs: int
    thinking_off_model: str
    thinking_on_model: str
    paragraph_runs: list[ParagraphRun] = field(default_factory=list)
    conflict_filter: dict = field(default_factory=dict)
    arithmetic: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _build_chat(model: str, *, enable_thinking: bool):
    chat = build_qwen_chat_model(model=model, timeout=180.0, max_tokens=8192)
    body = _thinking_extra_body(enable_thinking, None)
    if body is not None:
        chat = chat.bind(extra_body=body)
    return chat


def _tier_models(thinking_off_model: str, thinking_on_model: str) -> dict[str, tuple[str, bool]]:
    return {
        "thinking_off": (thinking_off_model, False),
        "thinking_on": (thinking_on_model, True),
    }


def _run_six_angle_for_paragraph(
    chat, doc: TraceDoc, paragraph, max_count: int
) -> tuple[HypothesisMetrics, list]:
    parsed = generate_six_angle(
        chat,
        point_text=paragraph.original_content[:1200],
        max_count=max_count,
        genre="人才培养方案",
        major=doc.program_context.major_name,
        region=doc.program_context.employment_region,
        year=doc.program_context.enrollment_year,
    )
    metrics = measure_hypotheses(parsed, max_count=max_count)
    return metrics, [p.text for p in parsed]


def _run_plan_for_paragraph(
    chat, doc: TraceDoc, paragraph
) -> tuple[MapMetrics, list[RewriteMapEntry], str]:
    evidence = doc.evidence_for(paragraph.paragraph_id)
    evidence_pool = [
        {"source_id": e.source_id, "title": e.title, "snippet": e.snippet, "origin": e.origin}
        for e in evidence
    ]
    entries, new_text = generate_plan(
        chat,
        original_content=paragraph.original_content,
        evidence_pool=evidence_pool,
        major=doc.program_context.major_name,
        region=doc.program_context.employment_region,
        year=doc.program_context.enrollment_year,
        paragraph_summary=paragraph.summary,
    )
    metrics = measure_map(
        entries,
        allowed_citation_ids={e.source_id for e in evidence},
        snippet_by_id=doc.snippet_by_id(paragraph.paragraph_id),
        original_content=paragraph.original_content,
        new_paragraph_text=new_text,
    )
    return metrics, entries, new_text


def _sample_paragraphs(doc: TraceDoc, sample_size: int | None) -> list:
    """优先取有证据的实质段（plan 调用需要证据）；不足补无证据段。"""
    content = doc.content_paragraphs()
    with_evidence = [p for p in content if doc.evidence_for(p.paragraph_id)]
    without = [p for p in content if not doc.evidence_for(p.paragraph_id)]
    ordered = with_evidence + without
    if sample_size and sample_size > 0:
        ordered = ordered[:sample_size]
    return ordered


def _run_conflict_filter(doc: TraceDoc) -> dict:
    """对全段证据池跑错域过滤（确定性，无需 LLM）。"""
    total_kept = 0
    total_dropped = 0
    dropped_samples: list[dict] = []
    by_paragraph: list[dict] = []
    for paragraph in doc.content_paragraphs():
        evidence = doc.evidence_for(paragraph.paragraph_id)
        if not evidence:
            continue
        result = apply_conflict_filter(evidence, doc.program_context)
        total_kept += len(result.kept)
        total_dropped += len(result.dropped)
        by_paragraph.append(
            {
                "paragraph_id": paragraph.paragraph_id,
                "total": result.total,
                "kept": len(result.kept),
                "dropped": len(result.dropped),
                "drop_rate": round(result.drop_rate, 4),
            }
        )
        for dropped in result.dropped[:3]:  # 每段最多列 3 条丢样供人审
            dropped_samples.append(
                {
                    "paragraph_id": paragraph.paragraph_id,
                    "reason": dropped.reason,
                    "source_id": dropped.evidence.source_id,
                    "title": dropped.evidence.title[:80],
                    "snippet": dropped.evidence.snippet[:120],
                }
            )
    return {
        "total_kept": total_kept,
        "total_dropped": total_dropped,
        "drop_rate": round(total_dropped / (total_kept + total_dropped), 4)
        if (total_kept + total_dropped)
        else 0.0,
        "by_paragraph": by_paragraph,
        "dropped_samples_for_human_review": dropped_samples,
    }


def _run_arithmetic(doc: TraceDoc) -> tuple[ArithmeticMetrics, dict]:
    """对含算术 token 的段跑计算器（确定性，无需 LLM）。"""
    candidates: list[tuple[str, str, str]] = []
    for paragraph in doc.content_paragraphs():
        candidates.append(
            (paragraph.paragraph_id, "", paragraph.original_content)
        )
    metrics = measure_arithmetic_stability(candidates)
    return metrics, {
        "detected_count": metrics.detected_count,
        "computable_count": metrics.computable_count,
        "consistent_count": metrics.consistent_count,
        "inconsistent_count": metrics.inconsistent_count,
        "uncomputable_count": metrics.uncomputable_count,
        "map_entry_count": metrics.map_entry_count,
        "map_entry_rate": round(metrics.map_entry_rate, 4),
        "stability_pass": metrics.stability_pass,
        "per_paragraph": [
            {
                "paragraph_id": r.paragraph_id,
                "verdict": r.verdict,
                "expression": r.expression,
                "expected_value": r.expected_value,
                "observed_value": r.observed_value,
                "unit": r.unit,
                "reason": r.reason,
                "produced_map_entry": r.produced_map_entry,
            }
            for r in metrics.per_paragraph
        ],
    }


def run_prototype(
    trace_path: str | Path,
    *,
    sample_size: int | None = 8,
    thinking_off_model: str = DEFAULT_THINKING_OFF_MODEL,
    thinking_on_model: str = DEFAULT_THINKING_ON_MODEL,
    six_angle_max: int = 6,
    skip_llm: bool = False,
    output_path: str | Path | None = None,
) -> PrototypeResults:
    """跑原型，返回结果并可落 results JSON。"""
    load_dotenv(".env")
    doc = load_trace(trace_path)
    tiers = _tier_models(thinking_off_model, thinking_on_model)

    results = PrototypeResults(
        trace_id=doc.trace_id,
        trace_path=str(trace_path),
        sample_size=sample_size or 0,
        total_content_paragraphs=len(doc.content_paragraphs()),
        thinking_off_model=thinking_off_model,
        thinking_on_model=thinking_on_model,
    )

    # 确定性侧量（无需 LLM）——无论 skip_llm 都跑。
    results.conflict_filter = _run_conflict_filter(doc)
    _arith_metrics, results.arithmetic = _run_arithmetic(doc)

    if skip_llm:
        results.notes.append("skip_llm=True：跳过六角度 + plan LLM 调用（仅跑确定性侧量）。")
        _finalize(results, output_path)
        return results

    sampled = _sample_paragraphs(doc, sample_size)
    chats = {
        tier: _build_chat(model, enable_thinking=enable)
        for tier, (model, enable) in tiers.items()
    }

    for paragraph in sampled:
        run = ParagraphRun(
            paragraph_id=paragraph.paragraph_id,
            role=paragraph.role,
            original_content=paragraph.original_content[:400],
            evidence_count=len(doc.evidence_for(paragraph.paragraph_id)),
        )
        for tier in tiers:
            try:
                six_metrics, _six_texts = _run_six_angle_for_paragraph(
                    chats[tier], doc, paragraph, six_angle_max
                )
                run.six_angle[tier] = six_metrics
            except Exception as exc:  # noqa: BLE001 - 原型要把单段失败隔离不连坐整跑
                run.errors[f"{tier}.six_angle"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                run.six_angle[tier] = HypothesisMetrics(max_count=six_angle_max)
            try:
                plan_metrics, entries, new_text = _run_plan_for_paragraph(
                    chats[tier], doc, paragraph
                )
                run.plan[tier] = {
                    "metrics": plan_metrics,
                    "entries": [
                        {
                            "original_span": e.original_span[:80],
                            "evidence_kind": e.evidence_kind,
                            "bound_evidence_id": e.bound_evidence_id,
                            "delta_fact": e.delta_fact[:80],
                            "legal": check_entry_legality(
                                e,
                                allowed_citation_ids={
                                    ev.source_id
                                    for ev in doc.evidence_for(paragraph.paragraph_id)
                                },
                                snippet_by_id=doc.snippet_by_id(paragraph.paragraph_id),
                                paragraph_text=paragraph.original_content,
                            ).legal,
                        }
                        for e in entries
                    ],
                    "new_paragraph_text": new_text[:600],
                }
            except Exception as exc:  # noqa: BLE001
                run.errors[f"{tier}.plan"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                run.plan[tier] = {"metrics": MapMetrics(), "entries": [], "new_paragraph_text": ""}
        results.paragraph_runs.append(run)

    _finalize(results, output_path)
    return results


def _results_to_jsonable(obj):
    """递归把 dataclass / set 转成 JSON 可序列化结构。"""
    import dataclasses as dc

    if dc.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _results_to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _results_to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_results_to_jsonable(v) for v in obj]
    if isinstance(obj, set):
        return [_results_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _finalize(results: PrototypeResults, output_path: str | Path | None) -> None:
    if output_path:
        Path(output_path).write_text(
            json.dumps(_results_to_jsonable(results), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def print_summary(results: PrototypeResults) -> str:
    """打印并返回人读摘要（含决策建议）。"""
    lines: list[str] = []
    lines.append("# prototype_001 keystone 门结果")
    lines.append(
        f"trace={results.trace_id}  样本={results.sample_size}  "
        f"实质段总数={results.total_content_paragraphs}"
    )
    lines.append(
        f"thinking_off 模型={results.thinking_off_model}  "
        f"thinking_on 模型={results.thinking_on_model}"
    )

    # LLM 档聚合
    for tier in ("thinking_off", "thinking_on"):
        runs = [r for r in results.paragraph_runs if tier in r.six_angle]
        if not runs:
            continue
        hy = [r.six_angle[tier] for r in runs]
        pl = [r.plan.get(tier, {}).get("metrics") for r in runs]
        pl = [m for m in pl if m]
        n = len(runs)
        hy_yield = sum(h.yield_rate for h in hy) / n if n else 0
        hy_wq = sum(h.web_query_rate for h in hy) / n if n else 0
        cov = sum(1 for h in hy if h.parsed_count > 0) / n if n else 0
        legal_rate = sum(m.legal_entry_rate for m in pl) / len(pl) if pl else 0
        inv1 = sum(m.invariant1_violations for m in pl)
        entries_total = sum(m.entry_count for m in pl)
        lines.append("")
        lines.append(f"## {tier}")
        lines.append(
            f"  六角度: 可证伪假说产出率={hy_yield:.2%}  "
            f"段覆盖(≥1 假说)={cov:.2%}  web_query 合规率={hy_wq:.2%}"
        )
        lines.append(
            f"  plan map: 合法 map 条率={legal_rate:.2%}  "
            f"map 条总数={entries_total}  不变量①违规句数={inv1}"
        )
        errs = [r.errors for r in runs if r.errors]
        if errs:
            lines.append(f"  含错误段数: {len(errs)}")

    # 确定性侧量
    cf = results.conflict_filter
    ar = results.arithmetic
    lines.append("")
    lines.append("## 确定性侧量（无 LLM）")
    lines.append(
        f"  准入错域过滤: 丢 {cf.get('total_dropped',0)}/"
        f"{cf.get('total_kept',0)+cf.get('total_dropped',0)}"
        f" = {cf.get('drop_rate',0):.2%}（丢样见 results JSON 供人审）"
    )
    lines.append(
        f"  算术计算器: 检出 {ar.get('detected_count',0)} 段 / 可算 {ar.get('computable_count',0)}"
        f" / INCONSISTENT→map 条 {ar.get('map_entry_count',0)} / 稳定性={ar.get('stability_pass')}"
    )

    for note in results.notes:
        lines.append(f"  note: {note}")

    summary = "\n".join(lines)
    print(summary)
    return summary

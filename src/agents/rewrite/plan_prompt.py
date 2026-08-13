"""Prompt builders for the Rewrite plan→write split (issue #16).

The rewrite stage is split into two LLM calls:

* ``build_plan_prompt`` — the **plan** call. Carries the reasoning load and
  emits a structured ``RewriteMap`` (one entry per changed original span).
  thinking may be enabled on this call (ADR-0006 cost escape hatch).
* ``build_write_prompt`` (in ``write_prompt.py``) — the **write** call.
  Mechanically substitutes each approved map entry into the original paragraph
  and preserves every other sentence verbatim. thinking is always off.

The map is the load-bearing contract for both the writer and the validator.
The judgment-side ``rewrite_instruction`` / ``revision_reason_plan`` /
``revision_basis`` fields are fed to the plan call as advisory soft hints only;
they no longer drive the rewrite (issue #16 demotes them).
"""

from __future__ import annotations

import json
from typing import Any

from agents.rewrite_loop.contract import RewriteMapEntry, RewriteMapEvidenceKind
from domain import (
    ParagraphJudgmentDecision,
    ParagraphRecord,
    SessionContext,
)
from infra.retrieval import Source


def allowed_citation_ids(
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
) -> set[str]:
    """本段落 plan 闸门的 eligibility boundary：允许绑定的引用 id 集合。

    与 plan prompt 的 ``eligibility_boundary.allowed_citation_ids`` 同源同规则
    （issue #43）：``decision.source_ids`` ∪ evidence_scope_contract 准入 claim
    的 source_id，再交上 ``sources`` 实有 id（prompt 只声明能随 sources 给出
    snippet 的 id）。plan 闸门（``validate_rewrite_map``）用同一集合做
    ``bound_evidence_id ∈ allowed`` 硬校验，杜绝 LLM 编造候选池之外的 id。
    """

    contract = dict(decision.metadata.get("evidence_scope_contract") or {})
    admitted = {
        str(row.get("source_id") or "")
        for row in contract.get("admitted_claims", []) or []
        if isinstance(row, dict)
        and row.get("claim")
        and row.get("writable", True)
        and row.get("source_id")
    }
    ids = set(decision.source_ids) | admitted
    return ids & {source.source_id for source in sources}


def _allowed_citation_payload(
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
) -> tuple[list[dict[str, Any]], list[str], list[str], bool]:
    """Build the eligibility-boundary payload for the plan prompt.

    Returns ``(evidence_sources, forbidden_transfers, allowed_claims, fact_closed)``
    where ``evidence_sources`` is the list of admissible citations the plan may
    bind (``bound_evidence_id`` must be one of their ``source_id``s) together
    with each source's ``snippet`` (the provenance scope for ``delta_fact``).
    """

    contract = dict(decision.metadata.get("evidence_scope_contract") or {})
    admitted_by_source: dict[str, list[str]] = {}
    for row in contract.get("admitted_claims", []) or []:
        if not isinstance(row, dict):
            continue
        if not row.get("claim") or not row.get("writable", True):
            continue
        source_id = str(row.get("source_id") or "")
        if source_id:
            admitted_by_source.setdefault(source_id, []).append(
                str(row.get("claim") or "")
            )
    allowed_ids = set(decision.source_ids)
    allowed_ids.update(admitted_by_source)
    evidence_sources = [
        {
            "source_id": source.source_id,
            "title": source.title or "",
            "snippet": source.snippet or "",
            "admitted_claims": admitted_by_source.get(source.source_id, []),
            "reference_only": not bool(admitted_by_source.get(source.source_id)),
            "url": source.locator or "",
        }
        for source in sources
        if source.source_id in allowed_ids
    ]
    forbidden_transfers = [
        str(value)
        for value in contract.get("forbidden_transfers", []) or []
        if value
    ]
    allowed_claims = [
        str(value)
        for value in contract.get("allowed_evidence_claims", []) or []
        if value
    ]
    fact_closed = bool(contract.get("fact_closed"))
    return evidence_sources, forbidden_transfers, allowed_claims, fact_closed


def build_plan_prompt(
    *,
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
    session_context: SessionContext,
) -> str:
    """Emit the plan-call prompt producing a strict ``RewriteMapEnvelope`` JSON.

    The plan call reasons over the original paragraph plus the eligibility
    boundary and emits one ``RewriteMapEntry`` per original span that ought to
    change. It must not emit prose; the writer does that.
    """

    evidence_sources, forbidden_transfers, allowed_claims, fact_closed = (
        _allowed_citation_payload(decision, sources)
    )
    # 与 plan 闸门（validate_rewrite_map）同源：allowed 集合只此一处规则（issue #43）。
    allowed_ids = sorted(allowed_citation_ids(decision, sources))
    # EditPoint-driven paragraphs (issue #27) carry their real anchor →
    # instruction list on the decision (issue #21); surface it so the plan
    # call plans against the actual approved edit_points.
    edit_point_instructions = [
        dict(row)
        for row in dict(decision.metadata or {}).get("edit_point_instructions", [])
        or []
        if isinstance(row, dict)
    ]
    payload: dict[str, Any] = {
        "paragraph_id": paragraph.paragraph_id,
        "original_paragraph": paragraph.original_content,
        "rewrite_type": decision.rewrite_type.value if decision.rewrite_type else "KEEP",
        "eligibility_boundary": {
            "allowed_citation_ids": allowed_ids,
            "evidence_sources": evidence_sources,
            "allowed_evidence_claims": allowed_claims,
            "forbidden_transfers": forbidden_transfers,
            "fact_closed": fact_closed,
        },
        "advisory_soft_hints": {
            "note": (
                "以下判断侧（judgment-side）提示仅为参考性上下文，不具备约束力。"
                "你输出的 rewrite_map entries 才是权威契约（issue #16）。"
            ),
            "rewrite_instruction": decision.rewrite_instruction,
            "revision_reason_plan": decision.revision_reason_plan,
            "revision_basis": decision.revision_basis,
        },
        "protected_constraints": list(decision.protected_constraints),
        "session_context": session_context.model_dump(mode="json"),
    }
    if edit_point_instructions:
        payload["edit_point_instructions"] = edit_point_instructions
    # 算术核验结果（issue #34，确定性裁决）：注入 payload，改写必须采用重算值。
    arithmetic_errors = dict(decision.metadata or {}).get("arithmetic_errors")
    if isinstance(arithmetic_errors, str) and arithmetic_errors.strip():
        payload["arithmetic_errors"] = arithmetic_errors.strip()
    # issue #35：指令随证据可用性构造。空 allowed set 时绝不产生"必须含
    # [[id]]"类指令（否则 LLM 会编造 [[null]] 标记），只留 honest_empty 指引。
    instructions = _plan_instructions(has_external_evidence=bool(allowed_ids))
    return instructions + "\n\n" + json.dumps(payload, ensure_ascii=False)


def _plan_instructions(*, has_external_evidence: bool) -> str:
    """按证据可用性构造 PLAN 节点指令（issue #35）。

    无可用外部证据时，指令中不出现任何"必须携带 [[id]] 标记"的要求——非法
    状态（空 allowed set 下的 external_citation entry）在指令层即不可表示。
    """

    if has_external_evidence:
        return _PLAN_INSTRUCTIONS_WITH_EVIDENCE
    return _PLAN_INSTRUCTIONS_NO_EVIDENCE


_PLAN_INSTRUCTIONS_WITH_EVIDENCE = """你是 Rewrite 的 PLAN（规划）节点。请为本段落产出结构化的 rewrite_map。最终正文由程序按你的 rewrite_map 逐字替换执行，不再经过第二个模型；因此你的 map 必须自带全部改写决策。

针对每一处需要改动的原文片段，输出一条 RewriteMapEntry。每条 entry 恰好包含以下字段：
- original_span：你要改动的原文段落中的逐字子串。
- defect：对该原文片段缺陷的陈述（不是问题修复的行动描述），例如 "未给出来源"、"把规范要求写成已达成"、"长句嵌套三层"。
- action：你对该片段的改写意图。
- evidence_kind："external_citation" 或 "internal_arithmetic"。
- bound_evidence_id：来自 eligibility_boundary.allowed_citation_ids 的 source_id（external_citation 时）；internal_arithmetic 时为字面字符串 "none" 或 null。
- delta_fact：相对原文片段的新增内容。external_citation 时必须是所绑定证据来源 snippet 的子串；internal_arithmetic 时必须等于确定性重算得到的值。
- new_phrasing：该片段的完整替换文本，自带接缝——程序会用它逐字替换 original_span，替换发生后必须与前后文自然衔接、语法完整；禁止输出「例如，…」「此外，…」这类只有追加在原句之后才成立的片段。external_citation 时必须精确包含行内标记 [[bound_evidence_id]]；internal_arithmetic 不携带任何标记。

硬性规则：
1. 每条 external_citation entry 的 bound_evidence_id 必须在 eligibility_boundary.allowed_citation_ids 之内。绝不引用边界之外的来源。
2. new_phrasing 中的 [[id]] 标记必须等于该 entry 的 bound_evidence_id（仅 external_citation）。
3. delta_fact 必须能由所绑定来源的 snippet 支撑（external_citation）。
4. 不变式 1：entries 只覆盖你改动的片段。其余原文由程序逐字保留；不要列出未改动的句子。
5. forbidden_transfers 是硬约束：不得绑定会把其他主体的事实转移到本项目（programme）的证据。
6. fact_closed=true 表示不允许任何外部新增内容；此时应输出 honest_empty，而不是编造。
7. 如果不存在安全的、有证据支持的改动，输出空的 entries 列表并令 honest_empty=true（诚实的空操作逃生阀）。绝不编造，绝不做没有增量的同义替换。
8. 若 payload 含 arithmetic_errors，那是程序确定性重算的结论：涉及该处数值时必须采用重算后的正确值，delta_fact 必须等于该正确值。
9. new_phrasing 是逐字替换而非追加：必须是自带接缝的完整替换文本；「例如，…」式追加片段会被程序替换进 original_span 的位置，造成语义断裂。
10. 输出多条 entry 时要统筹指代、递进与衔接词：所有替换同时发生后，全段必须仍然通顺一致，不得互相矛盾或重复。
11. 若改写范围是整段（改写指令针对整段、无局部锚点），输出恰好一条 entry：original_span 为整段原文全文，new_phrasing 为整段新文本。

返回一个严格的 JSON 对象：{"map": {"paragraph_id": "...", "entries": [...], "honest_empty": false}, "plan_reasoning": "..."}。不要使用 Markdown 代码块。"""


_PLAN_INSTRUCTIONS_NO_EVIDENCE = """你是 Rewrite 的 PLAN（规划）节点。请为本段落产出结构化的 rewrite_map。最终正文由程序按你的 rewrite_map 逐字替换执行，不再经过第二个模型；因此你的 map 必须自带全部改写决策。

本段落没有任何可用的外部证据来源（eligibility_boundary.allowed_citation_ids 为空）。

针对每一处需要改动的原文片段，输出一条 RewriteMapEntry。每条 entry 恰好包含以下字段：
- original_span：你要改动的原文段落中的逐字子串。
- defect：对该原文片段缺陷的陈述（不是问题修复的行动描述），例如 "未给出来源"、"把规范要求写成已达成"、"长句嵌套三层"。
- action：你对该片段的改写意图。
- evidence_kind：仅可为 "internal_arithmetic"。
- bound_evidence_id：字面字符串 "none" 或 null。
- delta_fact：相对原文片段的新增内容，必须等于确定性重算得到的值。
- new_phrasing：该片段的完整替换文本，自带接缝——程序会用它逐字替换 original_span，替换发生后必须与前后文自然衔接、语法完整；禁止输出「例如，…」「此外，…」这类只有追加在原句之后才成立的片段。不携带任何 [[id]] 标记。

硬性规则：
1. 不得输出 external_citation 类型的 entry；没有可绑定的来源，任何 [[id]] 标记都是编造的。
2. 不变式 1：entries 只覆盖你改动的片段。其余原文由程序逐字保留；不要列出未改动的句子。
3. 如果不存在安全的改动，输出空的 entries 列表并令 honest_empty=true（诚实的空操作逃生阀）。绝不编造，绝不做没有增量的同义替换。
4. 若 payload 含 arithmetic_errors，那是程序确定性重算的结论：涉及该处数值时必须采用重算后的正确值，delta_fact 必须等于该正确值。
5. new_phrasing 是逐字替换而非追加：必须是自带接缝的完整替换文本；「例如，…」式追加片段会被程序替换进 original_span 的位置，造成语义断裂。
6. 输出多条 entry 时要统筹指代、递进与衔接词：所有替换同时发生后，全段必须仍然通顺一致，不得互相矛盾或重复。
7. 若改写范围是整段（改写指令针对整段、无局部锚点），输出恰好一条 entry：original_span 为整段原文全文，new_phrasing 为整段新文本。

返回一个严格的 JSON 对象：{"map": {"paragraph_id": "...", "entries": [...], "honest_empty": false}, "plan_reasoning": "..."}。不要使用 Markdown 代码块。"""


def entries_from_dicts(payload: list[dict[str, Any]]) -> list[RewriteMapEntry]:
    """Coerce a raw list of entry dicts into typed ``RewriteMapEntry`` objects.

    The plan-call envelope is validated by pydantic on the happy path; this
    helper is the tolerance path for gate tests and JSON-fallback payloads that
    hand ``dict`` literals.
    """

    rows: list[RewriteMapEntry] = []
    for raw in payload or []:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("evidence_kind") or "external_citation")
        try:
            evidence_kind = RewriteMapEvidenceKind(kind)
        except ValueError:
            evidence_kind = RewriteMapEvidenceKind.EXTERNAL_CITATION
        bound = raw.get("bound_evidence_id")
        if isinstance(bound, str) and bound.strip().lower() in {"none", "null", ""}:
            bound = None
        rows.append(
            RewriteMapEntry(
                original_span=str(raw.get("original_span") or ""),
                defect=str(raw.get("defect") or ""),
                action=str(raw.get("action") or ""),
                evidence_kind=evidence_kind,
                bound_evidence_id=bound if isinstance(bound, str) else None,
                delta_fact=str(raw.get("delta_fact") or ""),
                new_phrasing=str(raw.get("new_phrasing") or ""),
            )
        )
    return rows

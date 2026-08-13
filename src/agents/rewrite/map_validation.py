"""RewriteMap 代码级硬校验（issue #37）。

plan LLM 返回 ``RewriteMap`` 后、applier 执行前的校验闸门。模型层硬校验
（``RewriteMapEntry`` 的绑定/标记规则）保证「非法状态不可表示」；本模块是
需要段落原文才能判定的 span 规则、需要段落级上下文才能判定的 eligibility
boundary 白名单规则（issue #43），外加对 ``model_construct`` 旁路的纵深
防御。每条违规产出一条中文、可操作（含 entry 序号与原因）的反馈文本，由
调用方回喂 plan 重试；预算耗尽降 KEEP。
"""

from __future__ import annotations

from agents.rewrite_loop.contract import (
    CITATION_MARKER_RE,
    RewriteMap,
    RewriteMapEvidenceKind,
)

_SPAN_PREVIEW_LEN = 30


def _preview(span: str) -> str:
    text = span.replace("\n", " ")
    if len(text) <= _SPAN_PREVIEW_LEN:
        return text
    return text[:_SPAN_PREVIEW_LEN] + "…"


def validate_rewrite_map(
    rewrite_map: RewriteMap,
    original_content: str,
    allowed_citation_ids: set[str] | None = None,
) -> list[str]:
    """校验 map 的 span 命中性、绑定一致性与引用白名单，返回违规反馈列表（空 = 合法）。

    规则（序号与 plan prompt 硬性规则对齐）：

    1. ``original_span`` 非空，且在原文中**字面命中且唯一**（0 次=未命中，
       >1 次=多义——多义 span 让确定性替换无从定位）；
    2. 任意两条 entry 的 span 区间不重叠；
    3. 纵深防御：``external_citation`` 必须绑定 ``bound_evidence_id``，
       ``[[id]]`` 标记集合必须 == ``{bound_evidence_id}``（模型层已硬校验，
       此处兜住 ``model_construct`` 等旁路构造）。
    4. eligibility boundary（issue #43）：传入 ``allowed_citation_ids`` 时，
       每条 ``external_citation`` entry 的 ``bound_evidence_id`` 必须在集合内——
       编造候选池之外的 id 并自洽绑定可骗过规则 3，只能由本规则拦截。
    """

    violations: list[str] = []
    intervals: list[tuple[int, int, int]] = []  # (entry_index, start, end)
    for index, entry in enumerate(rewrite_map.entries):
        span = entry.original_span or ""
        if not span:
            violations.append(f"entry[{index}]：original_span 为空")
            continue
        count = original_content.count(span)
        if count == 0:
            violations.append(
                f"entry[{index}]：original_span 未命中原文（「{_preview(span)}」"
                "不是段落原文的逐字子串，请从原文逐字摘录）"
            )
            continue
        if count > 1:
            violations.append(
                f"entry[{index}]：original_span 在原文中出现 {count} 次（多义），"
                f"请扩展上下文使「{_preview(span)}」唯一定位"
            )
            continue
        start = original_content.find(span)
        intervals.append((index, start, start + len(span)))
        # 纵深防御：模型层硬校验的旁路（model_construct / 反序列化容错）兜捕。
        if (
            entry.evidence_kind is RewriteMapEvidenceKind.EXTERNAL_CITATION
            and entry.bound_evidence_id is None
        ):
            violations.append(
                f"entry[{index}]：external_citation 必须绑定 bound_evidence_id"
            )
        # eligibility boundary（issue #43）：绑定 id 必须 ∈ 本段落允许集合，
        # 自洽绑定（标记 == 绑定）但 id 系编造的 entry 只能在此拦截。
        if (
            allowed_citation_ids is not None
            and entry.evidence_kind is RewriteMapEvidenceKind.EXTERNAL_CITATION
            and entry.bound_evidence_id is not None
            and entry.bound_evidence_id not in allowed_citation_ids
        ):
            violations.append(
                f"entry[{index}]：bound_evidence_id「{entry.bound_evidence_id}」"
                "不在本段落的允许引用集合内，必须从 "
                "eligibility_boundary.allowed_citation_ids 中选取，"
                "不得绑定候选池之外的 id"
            )
        markers = set(CITATION_MARKER_RE.findall(entry.new_phrasing or ""))
        expected = {entry.bound_evidence_id} if entry.bound_evidence_id else set()
        if markers != expected:
            violations.append(
                f"entry[{index}]：new_phrasing 的 [[id]] 标记集合 {sorted(markers)}"
                f" 必须 == bound_evidence_id {sorted(expected)}"
            )
    intervals.sort(key=lambda row: row[1])
    for (prev_index, _, prev_end), (index, start, _) in zip(
        intervals, intervals[1:], strict=False
    ):
        if start < prev_end:
            violations.append(
                f"entry[{prev_index}] 与 entry[{index}] 的 original_span 区间重叠，"
                "请合并为一条 entry 或调整 span 边界"
            )
    return violations


__all__ = ["validate_rewrite_map"]

"""The write-call prompt for the Rewrite plan→write split (issue #16).

The write call is mechanical: it substitutes each approved ``RewriteMapEntry``'s
``original_span`` with its ``new_phrasing`` inside the original paragraph and
preserves every other sentence byte-for-byte (invariant ①). thinking is always
off on this call (ADR-0006 cost escape hatch). The writer obeys ONLY the
approved map — the judgment-side soft-hint fields are not passed here.
"""

from __future__ import annotations

import json
from typing import Any

from agents.rewrite_loop.contract import RewriteMap, RewriteMapEntry
from domain import ParagraphRecord
from infra.retrieval import Source


def _entry_view(entry: RewriteMapEntry) -> dict[str, Any]:
    view: dict[str, Any] = {
        "original_span": entry.original_span,
        "new_phrasing": entry.new_phrasing,
        "evidence_kind": entry.evidence_kind.value,
    }
    # issue #35：无绑定证据时不序列化该 key——避免 writer 看到 null 后
    # 编造 [[null]] 标记；非法状态在序列化层不可表示。
    if entry.bound_evidence_id is not None:
        view["bound_evidence_id"] = entry.bound_evidence_id
    return view


def build_write_prompt(
    *,
    paragraph: ParagraphRecord,
    approved_map: RewriteMap,
    sources: list[Source],
) -> str:
    """Emit the write-call prompt producing one complete revised paragraph.

    The writer returns strict JSON ``{proposed_text, applied_change_summary}``;
    inline ``[[id]]`` citation markers in ``new_phrasing`` are load-bearing and
    must be kept verbatim.
    """

    payload: dict[str, Any] = {
        "paragraph_id": paragraph.paragraph_id,
        "original_paragraph": paragraph.original_content,
        "approved_rewrite_map": [_entry_view(entry) for entry in approved_map.entries],
        "evidence_sources": [
            {
                "source_id": source.source_id,
                "title": source.title or "",
                "snippet": source.snippet or "",
                "url": source.locator or "",
            }
            for source in sources
        ],
    }
    return _WRITE_INSTRUCTIONS + "\n\n" + json.dumps(payload, ensure_ascii=False)


_WRITE_INSTRUCTIONS = """你是 Rewrite 的 WRITE（写作）节点。机械地执行已批准的 rewrite_map。产出一个完整的修订后 Markdown 段落，而不是片段、评论、引用说明或分析。

规则：
1. 对 approved_rewrite_map 中的每条 entry，将其 original_span 原位替换为 new_phrasing，保持位置与顺序不变。
2. 不变式 1：未被任何 entry 的 original_span 覆盖的每一句原文必须逐字出现在输出中。不要改写、删除、拆分、合并或重排它们。
3. 精确保留原文的 Markdown 标题（其 # 标记、编号、文字与换行），除非某条 entry 的片段覆盖了该标题。
4. 保留列表、表格与章节结构，除非某条 entry 明确要求改动。
5. new_phrasing 内的 [[id]] 标记是承载引用的关键标签。在输出中逐字保留；不要剥离、转义、重编号或改写它们。
6. 不要输出原始的或空的引用占位符，例如 [引用:1]、【引用2】、[Source: ]、（来源： ）或 来源：。
7. 不得编造已批准 map 之外的事实；不要添加评论或将来时态的计划。

在形成完整的 proposed_text 之后，用简体中文写一段简短的 applied_change_summary（80-180 字），只描述 proposed_text 中可见的改动。不要暴露内部 id、场景名称或 validator/fallback 标签。

返回一个严格的 JSON 对象：{"proposed_text": "...", "applied_change_summary": "..."}。不要使用 Markdown 代码块。"""

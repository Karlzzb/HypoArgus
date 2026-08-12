"""Edit_point-driven rewrite prompt builder (issue #27)。

为新架构提供基于 EditPoint 的改写 prompt 构造函数。
与 plan_prompt.py 的区别：输入是 EditPoint + EditPointJudgment，
prompt 使用中文，结构为"原文锚点 → 替换指令"列表。
"""

from __future__ import annotations

import json
from typing import Any

from domain import ParagraphRecord, SessionContext
from infra.retrieval import Source


def build_edit_point_plan_prompt(
    *,
    paragraph: ParagraphRecord,
    edit_points: list[tuple[int, dict[str, Any], dict[str, Any]]],
    sources: list[Source],
    session_context: SessionContext,
) -> str:
    """构建基于 edit_point 的重写规划 prompt（中文）。

    Args:
        paragraph: 段落记录（含 original_content）
        edit_points: (index, EditPoint, EditPointJudgment) 三元组列表
            只包含 rewrite_signal == "REWRITE" 的 edit_point
        sources: 引用资料列表（检索结果）
        session_context: 会话上下文

    Returns:
        完整的 prompt 字符串（中文）
    """

    # 构建引用资料列表
    source_list = []
    source_id_to_index = {}
    for idx, source in enumerate(sources, start=1):
        source_id_to_index[source.source_id] = idx
        source_list.append({
            "index": idx,
            "source_id": source.source_id,
            "title": source.title or "未知标题",
            "url": source.locator or "",
            "snippet": source.snippet or "",
        })

    # 构建待重写锚点列表
    anchor_instructions = []
    for ep_index, edit_point, judgment in edit_points:
        anchor_instructions.append({
            "index": ep_index,
            "original_anchor": edit_point.get("original_anchor") or "",
            "scope_description": edit_point.get("scope_description") or "",
            "edit_class": edit_point.get("edit_class") or "",
            "rewrite_instruction": (
                judgment.get("refined_rewrite_instruction")
                or edit_point.get("rewrite_instruction")
                or ""
            ),
            "rewrite_reason": judgment.get("rewrite_reason") or "",
            "retrieval_query": edit_point.get("retrieval_query") or "",
        })

    payload = {
        "paragraph_id": paragraph.paragraph_id,
        "original_paragraph": paragraph.original_content,
        "anchor_instructions": anchor_instructions,
        "sources": source_list,
        "source_id_map": source_id_to_index,
    }

    return _EDIT_POINT_PLAN_INSTRUCTIONS + "\n\n" + json.dumps(
        payload, ensure_ascii=False, indent=2
    )


_EDIT_POINT_PLAN_INSTRUCTIONS = """你是一位专业的学术编辑，负责根据给定的修改指令规划段落中特定锚点文本的重写方案。

## 任务要求

1. **锚点定位**：在原段落中找到每个"original_anchor"对应的文本位置
   - 优先寻找完全匹配（字符串完全相同）
   - 若无完全匹配，寻找包含该锚点的文本片段（部分匹配）
   - 若仍无法定位，基于 scope_description 和上下文进行语义定位

2. **重写规划**：为每个锚点根据对应的 rewrite_instruction 设计新的表述
   - **只改写锚点对应的文本片段**，段落其他部分严格保持不变
   - 按照修改指令调整内容，确保逻辑严密、表达清晰
   - 当 edit_class 为 RETRIEVAL_AUGMENTED 时，必须基于 sources 中的引用资料
   - 在使用引用资料的内容时，插入引用标记 [[source_id]]

3. **引用标注**：使用 sources 中的资料时，必须添加引用标记
   - 格式：[[source_id]]（source_id 来自 sources 列表）
   - 引用标记应放在相关论断或事实陈述之后
   - 不要引用 sources 列表之外的资料

4. **输出约束**：
   - original_span 必须是原段落中实际存在的文本片段
   - 若某个 original_anchor 无法在原段落中定位，跳过该锚点（不输出对应 entry）
   - new_phrasing 应完整、独立，可直接替换 original_span
   - 保持学术规范和原文风格

## 输出格式

返回严格的 JSON 对象（不要使用 Markdown 代码块）：

```json
{
  "map": {
    "paragraph_id": "...",
    "entries": [
      {
        "original_span": "原段落中实际存在的文本片段",
        "defect": "该文本片段存在的问题（陈述问题本身，非行动描述）",
        "action": "改写意图说明",
        "evidence_kind": "external_citation 或 internal_arithmetic",
        "bound_evidence_id": "source_id（来自 sources）或 null",
        "delta_fact": "新增的事实内容（必须是 source snippet 的子串）",
        "new_phrasing": "重写后的新表述，包含 [[source_id]] 标记"
      }
    ],
    "honest_empty": false
  },
  "plan_reasoning": "你的规划推理过程"
}
```

**硬性规则：**
1. bound_evidence_id 必须是 sources 列表中某个 source 的 source_id
2. new_phrasing 中的 [[id]] 标记必须等于该 entry 的 bound_evidence_id
3. delta_fact 必须是对应 source 的 snippet 的子串（external_citation 类型）
4. original_span 必须是原段落的子串（用于定位替换位置）
5. 如果没有安全的、有证据支持的改写方案，返回空 entries 列表且 honest_empty=true
6. 不要编造引用，不要引用 sources 之外的资料

只输出 JSON 对象，不要输出任何其他文字。"""

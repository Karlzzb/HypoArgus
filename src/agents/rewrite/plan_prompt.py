"""Compact prompt for the reasoning-heavy Rewrite planning call."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from domain import ParagraphJudgmentDecision, ParagraphRecord, SessionContext
from infra.retrieval import Source


@dataclass(frozen=True)
class RewritePrompt:
    system_prompt: str
    user_prompt: str


def _claim_payload(decision: ParagraphJudgmentDecision) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": claim.claim_id,
            "claim": claim.atomic_claim_text or claim.claim_text,
            "subject": claim.subject,
            "relation": claim.relation,
            "object": claim.object,
            "value": claim.value,
            "unit": claim.unit,
            "scope": claim.entity_scope,
            "region": claim.region,
            "time_scope": claim.time_scope,
            "normative_strength": claim.normative_strength,
            "source_id": claim.source_id,
            "source_title": claim.source_title,
            "source_url": claim.source_url,
            "admission": claim.admission.value,
            "admission_reasons": list(claim.admission_reasons),
            "scope_mismatch_dimensions": list(claim.scope_mismatch_dimensions),
        }
        for claim in decision.evidence_claims
    ]


def build_plan_prompt(
    *,
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
    session_context: SessionContext,
) -> RewritePrompt:
    actions = [
        {
            "action_id": action.action_id,
            "type": action.action_type.value,
            "origin": action.origin_type.value,
            "target_text": action.target_text,
            "expected_change": action.expected_change,
            "selected_claim_ids": action.selected_claim_ids,
            "selected_structured_result_ids": action.selected_structured_result_ids,
            "selected_source_ids": action.selected_source_ids,
            "must_preserve": action.must_preserve,
            "forbidden_changes": action.forbidden_changes,
            "required_atoms": action.required_atoms,
        }
        for action in decision.actions
        if action.document_patch_required
    ]
    payload = {
        "paragraph": {
            "paragraph_id": paragraph.paragraph_id,
            "role": paragraph.role.value,
            "content": paragraph.original_content,
        },
        "document_context": {
            "user_instruction": session_context.user_prompt,
            "current_date": session_context.current_time.date().isoformat(),
            "program": (
                session_context.program_context.model_dump(mode="json", exclude_none=True)
                if session_context.program_context is not None
                else {}
            ),
        },
        "judgment": {
            "rewrite_type": decision.rewrite_type.value if decision.rewrite_type else "",
            "diagnosis": decision.diagnosis_content,
            "reason": decision.revision_reason_plan,
            "basis": decision.revision_basis,
            "actions": actions,
            "protected_constraints": decision.protected_constraints,
        },
        "evidence_claims": _claim_payload(decision),
        "source_context": [
            {
                "source_id": source.source_id,
                "title": source.title or "",
                "content": (source.snippet or "")[:1800],
                "url": source.locator or "",
            }
            for source in sources
        ],
        "structured_evidence": list(
            decision.metadata.get("structured_evidence") or []
        ),
    }
    system = """你是人才培养方案的 Rewrite Planner（重写规划器）。

先理解整段原文、Judgment Action（裁决动作）和可用证据，再规划能够直接写入用户文档的实质性修改。你只负责规划，不输出最终段落。

规划原则：
1. 每个可执行 Action 对应一个 entry；action_id 必须来自输入。target_text 应沿用原文中的定位文本；当局部替换会破坏连贯性时，可设 full_paragraph_rewrite=true，让写作阶段重写整段。
2. defect 写清原文具体问题；revision_goal 写清修改后正文应达到的效果；required_content 只列必须进入正文的事实、计算结果、范围或专业表达，不写空泛连接词。
3. Internal Action（内部动作）可直接依据原文完成，不要求 Evidence Claim（证据主张）。External Action（外部动作）必须把实际采用的 claim_id 或 structured_result_id 写入对应 entry；source_ids 留空，系统会从 claim_id 自动绑定真实来源。证据可用于补充相关专业内容，不要求与原文领域名称逐字相同，但不要把参考场景写成原对象已经具备的事实。
4. 地区参数代表用户希望适配的目标地区。原文地区与目标地区不同且需要事实支撑时，应使用目标地区证据规划修订；不要机械替换地名。
5. 不要规划只改标点、单个连接词、“具体而言”等口水话。不要把“请用户补充”“未找到证据”“资料尚不充分”“建议进一步调研/研究”等检索过程写进正文；这些内容只能留在 Diagnosis（诊断），绝不能成为 required_content（正文必写内容）。
6. 保留原文中未被否定的主体、数值、课程名、规范强度和 Markdown 结构。若存在确定性重复、合计错误或内部冲突，应规划完整解决，而不是只动其中一个字符。
7. 只有在现有 Action 确实无法形成任何有意义的正文变化时，才返回空 entries，并在 no_revision_reason 中说明原因；不要为了规避任务轻易返回空规划。
8. 不要盲从 Judgment 的软性文字：若 Action 要求把“证据不足、没有检索到、实际可能不同”等后台说明写入正文，或所选 Claim 的主体、地区、教育层次与目标明显不相容，应返回空规划，不能制造低质量修订。
9. 引用其他地区、学校或行业案例时，只能提炼对当前专业真正有用的可迁移做法，并明确“可参考、可结合”的边界；不得声称目标地区已出台相同政策，也不得把来源机构的既有成绩改写成当前专业的成绩。
10. 只规划与 Action 直接相关的修改，不要顺带增加政策历史、宏观背景、宣传性评价或原文没有要求的结论。
11. Claim 和 Judgment instruction 中的引用句只表达必须实现的语义，不是逐字复制模板。required_content 应使用符合当前段落语体的规范中文，主动修正来源摘要或 instruction 中的 OCR、残句及“建立有……”等病句；不得改变证据的主体、数值、范围和规范强度。
12. 新增语义若与原文已有句子相邻或部分重合，应规划融合进最近原句，避免在段尾机械追加同义句。revision_goal 要说明融合位置与有效增量。
13. 对 Internal Action（内部动作）先复核缺陷在原文中是否客观成立。REMOVE_DUPLICATION（删除重复）要求同一语义单元在同一结构位置确属冗余；相关但含义不同的术语、分属不同表格单元或承担不同逻辑作用的重复出现，不得当成重复删除。
14. 规划 External Action（外部动作）时必须比较来源发布主体、教育层次、适用对象、地区、时间和规范强度。跨范围资料只有在确有可迁移方法且能自然写出边界时才能采用；不得把中职、本科或其他院校自身配置写成当前方案的既有要求。

返回严格结构化结果。plan_summary 用简体中文概括整体修改策略，不要暴露内部字段名。"""
    return RewritePrompt(
        system_prompt=system,
        user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
    )

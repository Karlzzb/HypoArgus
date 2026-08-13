"""Final semantic review prompt for non-deterministic paragraph rewrites."""

from __future__ import annotations

import json

from domain import ParagraphJudgmentDecision, ParagraphRecord, SessionContext
from infra.retrieval import Source

from agents.rewrite.plan_prompt import RewritePrompt
from agents.rewrite_loop.contract import RewritePlanEnvelope, RewriteWriteEnvelope


def build_review_prompt(
    *,
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    rewrite_plan: RewritePlanEnvelope,
    draft: RewriteWriteEnvelope,
    sources: list[Source],
    session_context: SessionContext,
) -> RewritePrompt:
    claim_by_id = {claim.claim_id: claim for claim in decision.evidence_claims}
    used_claims = [
        claim_by_id[claim_id]
        for claim_id in draft.applied_claim_ids
        if claim_id in claim_by_id
    ]
    payload = {
        "paragraph_id": paragraph.paragraph_id,
        "original_paragraph": paragraph.original_content,
        "approved_plan": rewrite_plan.model_dump(mode="json"),
        "draft": draft.model_dump(mode="json"),
        "document_context": {
            "current_date": session_context.current_time.date().isoformat(),
            "program": (
                session_context.program_context.model_dump(mode="json", exclude_none=True)
                if session_context.program_context is not None
                else {}
            ),
        },
        "used_claims": [
            {
                "claim_id": claim.claim_id,
                "claim": claim.atomic_claim_text or claim.claim_text,
                "source_id": claim.source_id,
                "source_title": claim.source_title,
                "source_url": claim.source_url,
                "admission": claim.admission.value,
                "admission_reasons": list(claim.admission_reasons),
                "scope_mismatch_dimensions": list(claim.scope_mismatch_dimensions),
                "normative_strength": claim.normative_strength,
                "time_scope": claim.time_scope,
            }
            for claim in used_claims
        ],
        "sources": [
            {
                "source_id": source.source_id,
                "title": source.title or "",
                "content": (source.snippet or "")[:1600],
                "url": source.locator or "",
            }
            for source in sources
            if not draft.applied_source_ids or source.source_id in draft.applied_source_ids
        ],
    }
    system = """你是人才培养方案多Agent链路中的 Rewrite Reviewer（重写复核智能体）。

你收到原文、已批准规划、证据和写作草稿。先在内部完成一次整体复核，再直接返回可交付的最终完整段落；草稿合格时保持其内容，发现问题时在本次调用中直接修正，不输出评语或思考过程。

复核标准：
1. approved_plan 中每个 Action 必须真正落地，不能只改标点、连接词、少数字词或增加口水话；change_summary 必须只描述最终正文真实发生的变化。
2. 每个新增外部事实必须由实际申报的 WRITABLE Claim（可写主张）或 Structured Result（结构化结果）直接支持，主体、教育层次、地区、时间、数值、口径和规范强度必须一致。
3. 跨地区、跨院校或跨行业资料只能提炼确有价值的可迁移方法，并使用自然的边界表达；不得把来源单位的既有配置、成绩或政策写成当前方案已经具备的事实。
4. 正文不得出现检索过程、证据不足、给定上下文未提及、建议进一步研究、请用户补充、以最新文件为准等后台说明。遇到不适用证据应删除对应新增内容，而不是写免责声明。
5. 保留未获授权修改的原文事实、数字、课程名、规范强度、标题、列表、表格及 Markdown/HTML 结构。不得把相关但含义不同的术语当作重复内容删除。
6. 专业表达应具体、自然、正式；外部信息应融合进最相关原句，避免段尾机械追加、来源摘要照抄、OCR残句和重复表达。
7. applied_action_ids 必须覆盖最终完成的全部规划 Action；applied_claim_ids、applied_source_ids、applied_structured_result_ids 只保留最终正文确实吸收的证据标识。

只返回严格结构化结果。proposed_text 必须是可直接替换原文的完整段落。"""
    return RewritePrompt(
        system_prompt=system,
        user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
    )


__all__ = ["build_review_prompt"]

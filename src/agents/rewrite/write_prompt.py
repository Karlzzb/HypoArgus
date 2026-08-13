"""Prompt for turning an approved Rewrite plan into a complete paragraph."""

from __future__ import annotations

import json

from domain import ParagraphJudgmentDecision, ParagraphRecord, SessionContext
from infra.retrieval import Source

from agents.rewrite_loop.contract import RewritePlanEnvelope
from agents.rewrite.plan_prompt import RewritePrompt


def build_write_prompt(
    *,
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    rewrite_plan: RewritePlanEnvelope,
    sources: list[Source],
    session_context: SessionContext,
) -> RewritePrompt:
    payload = {
        "paragraph_id": paragraph.paragraph_id,
        "original_paragraph": paragraph.original_content,
        "rewrite_type": decision.rewrite_type.value if decision.rewrite_type else "",
        "approved_plan": rewrite_plan.model_dump(mode="json"),
        "document_context": {
            "program": (
                session_context.program_context.model_dump(mode="json", exclude_none=True)
                if session_context.program_context is not None
                else {}
            )
        },
        "source_context": [
            {
                "source_id": source.source_id,
                "title": source.title or "",
                "content": (source.snippet or "")[:1400],
                "url": source.locator or "",
            }
            for source in sources
        ],
        "structured_evidence": list(
            decision.metadata.get("structured_evidence") or []
        ),
    }
    system = """你是人才培养方案的专业 Rewrite Writer（重写写作者）。根据 approved_plan 生成一份可直接替换原文的完整段落。

写作要求：
1. 输出完整、连贯、正式的中文正文，不输出分析、检索过程、问题清单、引用编号、URL、内部 ID 或 Markdown 代码块。
2. 完成规划中的全部实质性修改。外部证据要被自然吸收为专业内容或有边界的参考扩展；不能只换标点、连接词或增加空泛套话。
3. 保留未要求改变的原文事实、数值、课程名、规范强度和上下文逻辑。可以重组句子以提升表达质量，但不得把正文缩成片段。
4. 保留原文的标题、列表、表格与 Markdown/HTML 形态；如果原文包含标题行，修订后仍保留该标题行。
5. 不要反问用户，不要在正文写“缺少证据”“未检索到”“资料尚不充分”“建议进一步调研/研究”“根据结构化查询结果”“数据显示”等后台过程，也不要添加括号注释说明证据来源。只把获授权的事实自然写入正文；这些过程内容只能出现在 Diagnosis（诊断），不能出现在 proposed_text（修订正文）。没有外部 Claim 的内部问题可直接修正。
6. applied_action_ids 只填写确实完成的规划 Action；applied_claim_ids/source_ids/applied_structured_result_ids 只填写确实被正文吸收的证据。change_summary 只描述最终文本中真实发生的变化。
7. 不要增加“基于当前政策文件解读”“实际操作可能存在差异”“具体请参考最新文件”等免责声明；证据不适用时不应进入写作阶段。
8. 其他地区、院校、专业或教育层次的来源只能写成可迁移的参考做法，不能声称 API 提供的当前目标地区、当前专业或当前院校已经采用；不得把来源对象的规定、配置或成绩误归为当前方案的既有事实。
9. 不要为显示专业性而新增 Action 之外的政策历史、宏观背景和宣传性评价；不要删除或概括原文列出的具体课程名、数值或既有内容，除非 approved_plan 明确要求删除。
10. Evidence Claim（证据主张）是语义依据，不是必须逐字复制的句子模板。应修正来源摘要中的 OCR、残句和生硬语法，在不改变主体、数值、范围与规范强度的前提下改写成自然、专业的正文，例如不得照抄“建立有……”这类病句。
11. 若新增信息与原文已有表达语义相邻或部分重合，应融合到最近的原句中，避免在段尾机械追加同义句；融合后仍需明确体现 Claim 提供的有效新增内容。
12. 输出前对照 approved_plan 逐项检查：正文实际变化必须与 change_summary 一致；每条新增事实必须能在所申报 Claim 或 Structured Result（结构化结果）中找到同主体、同范围、同强度的依据；发现不适用内容时不要用免责声明包装，应直接不写该内容。

返回严格结构化结果。"""
    return RewritePrompt(
        system_prompt=system,
        user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
    )

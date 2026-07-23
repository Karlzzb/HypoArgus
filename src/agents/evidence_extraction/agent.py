"""单段落论据提取节点（evidence_extraction）的实现。

「节点的 API」：每次调用分析一个段落，判该段是否有真实论据（参照 parse_tree 的
evidence rubric + 具体数据/权威引源/具体事实/原文下位表述），有则提取。
输出 :class:`EvidenceItem`（status + paragraph_id + content + source_anchor）。

- 单段：``await extract_paragraph_evidence(paragraph_id, paragraph_text)``
- 批量并发：``await extract_evidence_batch([(pid, text), ...], max_concurrency=4)``

source_anchor 经 anchor_repair（LCS + 信号）修成段原文逐字切片，复用
:mod:`agents.parser.deconstruct.anchor_repair` 的原语，不改其代码。

本节点与 argument_tree 并存（独立论据池），供 retrieval 检索 / judgment 裁决；
hypothesis_propose 不消费它。节点本身的图装配 / state channel 由后续接入，本模块
只提供 callable。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.language_models import BaseChatModel

from agents.parser.deconstruct.anchor_repair import (
    _LCS_MIN,
    _lcs_slice,
    _normalize,
    _signal_window,
)

from .contract import EvidenceItem, ParagraphEvidenceDecision

__all__ = ["extract_paragraph_evidence", "extract_evidence_batch"]

logger = logging.getLogger(__name__)


_EVIDENCE_EXTRACTION_PROMPT = """你是论据提取智能体。判断下面这**一个段落**是否含有【真实论据】，有则提取。

【真实论据的判定】（满足任一即算有，has_evidence=true）
- 具体数据/统计/百分比/指标值（如"实践教学学时占比38.00%""县域实习率18.18%"）
- 权威引源/文件依据/标准条款（如"依据《职业教育专业目录（2021年）》""对照《职业分类大典》"）
- 具体事实/事例/案例（如"普渡机器人贝拉在日本餐厅场景畅销"）
- 原文中更下位、更具体的表述（支撑某上层论点的具象材料，非该论点本身的复述）

【不算真实论据】（has_evidence=false）
- 叙述性/前言/过渡句（如"本专业立足…培养…"）
- 泛泛断言/政策口号（如"增强学生实践能力"）
- 纯页码/目录项/表格表头残片/无实质内容的罗列

【输出】
- has_evidence：是否含真实论据。
- content（has_evidence=true 时必填）：论据主张，一句、≤50 字。
- text_anchor（has_evidence=true 时必填）：该论据在本段原文里的出处片段，≤60 字、尽量照抄原文（代码会再修成逐字，不必逐字苛求）。
- has_evidence=false 时 content / text_anchor 留空。

只输出 JSON（结构遵循 schema）。段落原文：
{paragraph_text}"""


def _repair_anchor_for_paragraph(
    anchor: str | None, content: str | None, paragraph_text: str
) -> str | None:
    """复用 anchor_repair 的 LCS + 信号原语，把 LLM 的 text_anchor 修成段原文逐字切片。

    不改 anchor_repair，只 import 其私有原语（``_lcs_slice`` / ``_signal_window`` /
    ``_normalize`` / ``_LCS_MIN``）。LCS 够长用它；否则按 content+anchor 的数字+4-gram
    在段里找密度最高窗口；都抽不出保留 LLM 原值。
    """

    a = (anchor or "").strip()
    c = (content or "").strip()
    if not paragraph_text or (not a and not c):
        return a or c or None
    lcs = _lcs_slice(paragraph_text, a or c)
    if len(_normalize(lcs)) >= _LCS_MIN:
        return lcs
    win = _signal_window(paragraph_text, c, a)
    if win:
        return win
    return a or c or None


async def extract_paragraph_evidence(
    paragraph_id: str,
    paragraph_text: str,
    chat_model: BaseChatModel | None = None,
) -> EvidenceItem:
    """提取单个段落的真实论据（节点的 API）。

    :param paragraph_id: 段落 canonical id。
    :param paragraph_text: 该段原文。
    :param chat_model: LLM；缺省由 :func:`infra.llm_provider.build_qwen_chat_model` 构建。
    :return: :class:`EvidenceItem`（status=UNVERIFIED；content=None 表示该段无真实论据）。
    """

    text = (paragraph_text or "").strip()
    if not text:
        return EvidenceItem(paragraph_id=paragraph_id)
    if chat_model is None:
        from infra.llm_provider import build_qwen_chat_model

        chat_model = build_qwen_chat_model()
    llm = chat_model.with_structured_output(ParagraphEvidenceDecision)
    decision: ParagraphEvidenceDecision = await llm.ainvoke(
        _EVIDENCE_EXTRACTION_PROMPT.format(paragraph_text=text)
    )
    if not decision.has_evidence or not decision.content:
        logger.info("evidence_extraction[%s]: 无真实论据", paragraph_id)
        return EvidenceItem(paragraph_id=paragraph_id)
    source_anchor = _repair_anchor_for_paragraph(
        decision.text_anchor, decision.content, text
    )
    logger.info(
        "evidence_extraction[%s]: 提取论据 content=%r anchor=%r",
        paragraph_id,
        decision.content[:40],
        (source_anchor or "")[:40],
    )
    return EvidenceItem(
        paragraph_id=paragraph_id,
        content=decision.content,
        source_anchor=source_anchor,
    )


async def extract_evidence_batch(
    paragraphs: list[tuple[str, str]],
    chat_model: BaseChatModel | None = None,
    max_concurrency: int = 4,
) -> list[EvidenceItem]:
    """批量并发提取：每个段落一次调用。

    :param paragraphs: ``[(paragraph_id, paragraph_text), ...]``。
    :param max_concurrency: 并发上限（控 DashScope QPS）。
    :return: 与输入同序的 :class:`EvidenceItem` 列表（含无论据段，content=None）。
    """

    sem = asyncio.Semaphore(max_concurrency)
    chat = chat_model  # 复用同一 chat_model（避免每段重建）

    async def _one(pid: str, ptext: str) -> EvidenceItem:
        async with sem:
            return await extract_paragraph_evidence(pid, ptext, chat)

    return list(
        await asyncio.gather(*(_one(pid, ptext) for pid, ptext in paragraphs))
    )

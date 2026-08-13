"""单段落论据提取节点（evidence_extraction）的实现。

「节点的 API」：每次调用分析一个段落，提取该段**所有**真实论据（0..N 条），每条产
一个 :class:`EvidenceItem`（带稳定 ``evidence_id``，供 retrieval 映射查询↔论据）。

- 单段：``await extract_paragraph_evidence(paragraph_id, paragraph_text) -> list[EvidenceItem]``
- 批量并发：``await extract_evidence_batch([(pid, text), ...]) -> list[EvidenceItem]``（展平）

``evidence_id`` 代码派生 ``e_{paragraph_id}_{idx}``（稳定、LLM 无权填）。
``source_anchor`` 经 anchor_repair（LCS + 信号）修成段原文逐字切片，复用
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
from langchain_core.messages import HumanMessage, SystemMessage

from agents.parser.deconstruct.anchor_repair import (
    _LCS_MIN,
    _lcs_slice,
    _normalize,
    _signal_window,
)

from .contract import EvidenceExtraction, EvidenceItem, ParagraphEvidenceResult

__all__ = ["extract_paragraph_evidence", "extract_evidence_batch", "dedup_evidence"]

logger = logging.getLogger(__name__)


_EVIDENCE_EXTRACTION_SYSTEM_PROMPT = """你是人才培养方案的 Evidence Extraction Agent（论据提取智能体）。
只从给定段落提取能够支持或反驳明确主张的原文事实，不得使用模型常识、固定示例或段落之外的信息。
有效论据可以是原文中的具体数值、统计、文件或标准引用、具体事实案例，以及支撑上层主张的下位表述。
前言、过渡句、口号、目录、表头残片和没有论点作用的名称清单不是论据。
课程、岗位、证书和学时表应按结构理解；只有明确的汇总或关系能够支撑主张时才提取，不逐行制造论据。
每条结果必须能够在原文中定位；无法定位的内容必须丢弃。没有有效论据时返回空 items。"""

_EVIDENCE_EXTRACTION_USER_PROMPT = """请分析下面这一段人才培养方案原文，提取全部可定位的真实论据。
返回结构化 items；每项包含 content（不超过50字的一句主张）和 text_anchor（原文片段，不超过60字）。
不要反问、不要解释、不要生成段落之外的年份、比例、机构或案例。

段落原文：
{paragraph_text}"""


def _repair_anchor_for_paragraph(
    anchor: str, content: str, paragraph_text: str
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
    *,
    config: dict[str, Any] | None = None,
) -> list[EvidenceItem]:
    """提取单个段落的**所有**真实论据（节点的 API）。

    :param paragraph_id: 段落 canonical id。
    :param paragraph_text: 该段原文。
    :param chat_model: LLM；缺省由 :func:`infra.llm_provider.build_qwen_chat_model` 构建。
    :return: 该段所有论据（0..N 条），每条带 ``evidence_id=e_{paragraph_id}_{idx}``、
        ``status=UNVERIFIED``、``content``、``source_anchor``（逐字）。无论据返回空 list。
    """

    text = (paragraph_text or "").strip()
    if not text:
        return []
    if chat_model is None:
        from infra.llm_provider import build_qwen_chat_model

        chat_model = build_qwen_chat_model()
    llm = chat_model.with_structured_output(ParagraphEvidenceResult)
    result: ParagraphEvidenceResult = await llm.ainvoke(
        [
            SystemMessage(content=_EVIDENCE_EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(
                content=_EVIDENCE_EXTRACTION_USER_PROMPT.format(paragraph_text=text)
            ),
        ],
        config=config or {},
    )
    items: list[EvidenceItem] = []
    for idx, ext in enumerate(result.items or []):
        if not ext.content:
            continue
        source_anchor = _repair_anchor_for_paragraph(ext.text_anchor, ext.content, text)
        items.append(
            EvidenceItem(
                evidence_id=f"e_{paragraph_id}_{idx}",
                paragraph_id=paragraph_id,
                content=ext.content,
                source_anchor=source_anchor,
            )
        )
    logger.info(
        "evidence_extraction[%s]: 提取 %d 条论据", paragraph_id, len(items)
    )
    return items


async def extract_evidence_batch(
    paragraphs: list[tuple[str, str]],
    chat_model: BaseChatModel | None = None,
    max_concurrency: int = 4,
    *,
    config: dict[str, Any] | None = None,
) -> list[EvidenceItem]:
    """批量并发提取：每个段落一次调用，结果展平。

    :param paragraphs: ``[(paragraph_id, paragraph_text), ...]``。
    :param max_concurrency: 并发上限（控 DashScope QPS）。
    :return: 所有段落所有论据的展平 :class:`EvidenceItem` 列表（``evidence_id`` 全局唯一：
        不同段 paragraph_id 不同 + 段内 idx 区分）。
    """

    sem = asyncio.Semaphore(max_concurrency)
    chat = chat_model

    async def _one(pid: str, ptext: str) -> list[EvidenceItem]:
        async with sem:
            return await extract_paragraph_evidence(
                pid,
                ptext,
                chat,
                config=config,
            )

    per_paragraph = await asyncio.gather(
        *(_one(pid, ptext) for pid, ptext in paragraphs)
    )
    return [item for sub in per_paragraph for item in sub]


def dedup_evidence(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """跨段按 content 去重，保留首次出现。

    逐段独立提取会产生跨段重复（如多个课程段都提"平时40%考试60%"考核规则）。
    按**归一化 content（去空白后完全相同）**去重，保留首次（其 evidence_id /
    paragraph_id / source_anchor 不变），丢弃后续重复项。仅精确去重；措辞略异的
    近似重复不合并（需模糊去重时另加）。
    """

    seen: set[str] = set()
    out: list[EvidenceItem] = []
    for it in items:
        key = _normalize(it.content or "")
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out

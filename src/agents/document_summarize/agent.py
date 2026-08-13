"""文档摘要生成 Agent（issue #22）。

生成 150-250 字的中文文档摘要，供 paragraph_planner 理解文档整体语境。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from domain import DOCUMENT_SUMMARY_LENGTH_MAX, DOCUMENT_SUMMARY_LENGTH_MIN

if TYPE_CHECKING:
    from agents.document_summarize.contract import DocumentSummarizeLlmClient
    from domain import ParagraphRecord

__all__ = ["summarize_document"]


def summarize_document(
    paragraph_records: list[ParagraphRecord],
    llm_client: DocumentSummarizeLlmClient,
    min_length: int = DOCUMENT_SUMMARY_LENGTH_MIN,
    max_length: int = DOCUMENT_SUMMARY_LENGTH_MAX,
) -> str:
    """生成文档摘要（issue #22）。

    将所有段落拼接后调用 LLM 生成 150-250 字的中文摘要。

    Args:
        paragraph_records: 段落记录列表
        llm_client: LLM 客约
        min_length: 最小字数（默认 150）
        max_length: 最大字数（默认 250）

    Returns:
        生成的文档摘要

    Raises:
        ValueError: 段落列表为空
    """
    if not paragraph_records:
        raise ValueError("段落列表不能为空")

    # 拼接所有段落的 original_content
    document_text = "\n\n".join(
        record.original_content
        for record in paragraph_records
        if record.original_content.strip()
    )

    if not document_text.strip():
        raise ValueError("文档内容为空")

    # 调用 LLM 生成摘要
    summary = llm_client(
        document_text=document_text,
        min_length=min_length,
        max_length=max_length,
    )

    return summary.strip()

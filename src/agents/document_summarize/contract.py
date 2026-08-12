"""文档摘要生成 LLM 客约（issue #22）。

定义 document_summarize 节点的 LLM 调用契约。
"""

from __future__ import annotations

from typing import Protocol

from domain import DOCUMENT_SUMMARY_LENGTH_MAX, DOCUMENT_SUMMARY_LENGTH_MIN


class DocumentSummarizeLlmClient(Protocol):
    """文档摘要生成 LLM 客约。

    Args:
        document_text: 完整文档文本（拼接所有段落）
        min_length: 最小字数
        max_length: 最大字数

    Returns:
        生成的文档摘要（150-250 字中文）
    """

    def __call__(
        self,
        document_text: str,
        min_length: int = DOCUMENT_SUMMARY_LENGTH_MIN,
        max_length: int = DOCUMENT_SUMMARY_LENGTH_MAX,
    ) -> str: ...

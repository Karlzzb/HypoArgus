"""文档摘要生成（issue #22）。"""

from __future__ import annotations

from agents.document_summarize.agent import summarize_document
from agents.document_summarize.contract import DocumentSummarizeLlmClient

__all__ = ["summarize_document", "DocumentSummarizeLlmClient"]

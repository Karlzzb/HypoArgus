"""测试 document_summarize agent（issue #22）。"""

from __future__ import annotations

import pytest

from agents.document_summarize import summarize_document
from domain import ParagraphRecord


class StubDocumentSummarizeLlmClient:
    """测试用 LLM 桩。"""

    def __call__(
        self, document_text: str, min_length: int = 150, max_length: int = 250
    ) -> str:
        return f"文档摘要：{len(document_text)} 字"


def test_summarize_document_basic():
    """测试基本摘要生成。"""
    paragraph_records = [
        ParagraphRecord(
            paragraph_id="p1",
            summary="",
            original_content="第一段内容。",
            argument_tree_ids=["n1"],
        ),
        ParagraphRecord(
            paragraph_id="p2",
            summary="",
            original_content="第二段内容。",
            argument_tree_ids=["n2"],
        ),
    ]

    llm_client = StubDocumentSummarizeLlmClient()
    summary = summarize_document(paragraph_records, llm_client)

    assert summary == "文档摘要：14 字"


def test_summarize_document_empty_list():
    """测试空段落列表。"""
    llm_client = StubDocumentSummarizeLlmClient()

    with pytest.raises(ValueError, match="段落列表不能为空"):
        summarize_document([], llm_client)


def test_summarize_document_empty_content():
    """测试空内容段落。"""
    paragraph_records = [
        ParagraphRecord(
            paragraph_id="p1",
            summary="",
            original_content="   ",
            argument_tree_ids=["n1"],
        ),
    ]

    llm_client = StubDocumentSummarizeLlmClient()

    with pytest.raises(ValueError, match="文档内容为空"):
        summarize_document(paragraph_records, llm_client)


def test_summarize_document_skips_empty_paragraphs():
    """测试跳过空段落。"""
    paragraph_records = [
        ParagraphRecord(
            paragraph_id="p1",
            summary="",
            original_content="第一段内容。",
            argument_tree_ids=["n1"],
        ),
        ParagraphRecord(
            paragraph_id="p2",
            summary="",
            original_content="   ",
            argument_tree_ids=["n2"],
        ),
        ParagraphRecord(
            paragraph_id="p3",
            summary="",
            original_content="第三段内容。",
            argument_tree_ids=["n3"],
        ),
    ]

    llm_client = StubDocumentSummarizeLlmClient()
    summary = summarize_document(paragraph_records, llm_client)

    # 应该只包含非空段落的内容（第一段 + 换行换行 + 第三段 = 14 字）
    assert summary == "文档摘要：14 字"


def test_summarize_document_strips_whitespace():
    """测试去除首尾空白。"""

    class WhitespaceClient:
        def __call__(
            self, document_text: str, min_length: int = 150, max_length: int = 250
        ) -> str:
            return "  摘要内容  "

    paragraph_records = [
        ParagraphRecord(
            paragraph_id="p1",
            summary="",
            original_content="内容",
            argument_tree_ids=["n1"],
        ),
    ]

    summary = summarize_document(paragraph_records, WhitespaceClient())
    assert summary == "摘要内容"


def test_summarize_document_passes_parameters():
    """测试参数传递。"""

    class ParameterCapturingClient:
        def __init__(self):
            self.captured_min = None
            self.captured_max = None

        def __call__(
            self, document_text: str, min_length: int = 150, max_length: int = 250
        ) -> str:
            self.captured_min = min_length
            self.captured_max = max_length
            return "摘要"

    paragraph_records = [
        ParagraphRecord(
            paragraph_id="p1",
            summary="",
            original_content="内容",
            argument_tree_ids=["n1"],
        ),
    ]

    client = ParameterCapturingClient()
    summarize_document(paragraph_records, client, min_length=200, max_length=300)

    assert client.captured_min == 200
    assert client.captured_max == 300

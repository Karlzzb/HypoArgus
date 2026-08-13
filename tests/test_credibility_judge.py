"""测试 credibility_judge agent（issue #26 / #34 新契约）。"""

from __future__ import annotations

import pytest

from agents.credibility_judge import judge_credibility
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSource,
    AISearchSourceConfidence,
    ParagraphRecord,
)
from planner_model import (
    EditorialPoint,
    EditPointJudgment,
    KeepPoint,
    ParagraphCredibilityJudgment,
    RetrievalPoint,
)


class StubCredibilityJudgeLlmClient:
    """测试用 LLM 桩。"""

    def __init__(
        self, judgments_map: dict[str, ParagraphCredibilityJudgment] | None = None
    ):
        """
        Args:
            judgments_map: paragraph_id -> ParagraphCredibilityJudgment 的映射（用于测试不同场景）
        """
        self.judgments_map = judgments_map or {}
        self.call_count = 0
        self.last_call_args: dict[str, any] = {}

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        edit_points: list[dict[str, str | None]],
        citations_text: str,
        valid_citation_ids: frozenset[str],
        document_summary: str,
        arithmetic_errors: str = "（无算术错误）",
    ) -> ParagraphCredibilityJudgment:
        self.call_count += 1
        self.last_call_args = {
            "paragraph_id": paragraph_id,
            "paragraph_text": paragraph_text,
            "edit_points": edit_points,
            "citations_text": citations_text,
            "valid_citation_ids": valid_citation_ids,
            "document_summary": document_summary,
            "arithmetic_errors": arithmetic_errors,
        }

        # 返回预设的 judgment 或默认 KEEP 所有 edit_point
        if paragraph_id in self.judgments_map:
            return self.judgments_map[paragraph_id]

        return ParagraphCredibilityJudgment(
            paragraph_id=paragraph_id,
            paragraph_credibility="credible",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=i,
                    citation_quality=None,
                    rewrite_signal="KEEP",
                    rewrite_reason="质量良好，保持原文",
                    refined_rewrite_instruction=None,
                )
                for i in range(len(edit_points))
            ],
        )


class RecordingStubClient(StubCredibilityJudgeLlmClient):
    """按段落记录 arithmetic_errors 渲染文本的 LLM 桩（并发安全）。"""

    def __init__(self, judgments_map: dict[str, ParagraphCredibilityJudgment] | None = None):
        super().__init__(judgments_map)
        self.arithmetic_errors_by_paragraph: dict[str, str] = {}

    def __call__(self, paragraph_id, **kwargs):
        self.arithmetic_errors_by_paragraph[paragraph_id] = kwargs.get(
            "arithmetic_errors", "（无算术错误）"
        )
        return super().__call__(paragraph_id=paragraph_id, **kwargs)


def _make_paragraph_record(paragraph_id: str, content: str) -> ParagraphRecord:
    """构造测试用段落记录。"""
    return ParagraphRecord(
        paragraph_id=paragraph_id,
        summary="",
        original_content=content,
        argument_tree_ids=[],
    )


def _make_keep_point(paragraph_id: str, scope_description: str = "段落质量良好") -> KeepPoint:
    """构造 KEEP 改写点（仅三字段，issue #34 判别联合契约）。"""
    return KeepPoint(
        paragraph_id=paragraph_id,
        edit_class="KEEP",
        scope_description=scope_description,
    )


def _make_editorial_point(
    paragraph_id: str,
    original_anchor: str,
    scope_description: str,
    rewrite_instruction: str,
) -> EditorialPoint:
    """构造 EDITORIAL 改写点（含 hitl2 展示字段，issue #34 判别联合契约）。"""
    return EditorialPoint(
        paragraph_id=paragraph_id,
        edit_class="EDITORIAL",
        original_anchor=original_anchor,
        scope_description=scope_description,
        rewrite_instruction=rewrite_instruction,
        advantages="提升可读性",
        disadvantages="可能增加篇幅",
        rewrite_direction="补充细节并保持原论断",
    )


def _make_retrieval_point(
    paragraph_id: str,
    original_anchor: str,
    scope_description: str,
    retrieval_query: str,
) -> RetrievalPoint:
    """构造 RETRIEVAL_AUGMENTED 改写点（含 hitl2 展示字段，issue #34 判别联合契约）。"""
    return RetrievalPoint(
        paragraph_id=paragraph_id,
        edit_class="RETRIEVAL_AUGMENTED",
        original_anchor=original_anchor,
        scope_description=scope_description,
        retrieval_query=retrieval_query,
        advantages="数据更可靠",
        disadvantages="依赖检索质量",
        retrieval_direction="用检索结果更新数据",
    )


def _make_ai_search_bundle(
    paragraph_id: str,
    item_id: str,
    query: str,
    answer: str,
    sources: list[dict[str, str]] | None = None,
) -> AISearchEvidenceBundle:
    """构造测试用 AI 搜索结果。"""
    source_objects = []
    if sources:
        for source in sources:
            source_objects.append(
                AISearchSource(
                    source_id=source["source_id"],
                    title=source.get("title", "测试标题"),
                    url=source.get("url", "http://example.com"),
                )
            )

    return AISearchEvidenceBundle(
        paragraph_id=paragraph_id,
        item_id=item_id,
        task_id=item_id,
        query_id=item_id,
        query=query,
        target_text="",
        answer=answer,
        sources=source_objects,
        source_ids=[s["source_id"] for s in sources] if sources else [],
        source_urls=[s.get("url", "http://example.com") for s in sources] if sources else [],
        evidence_type=AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS if sources else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY,
        source_confidence=AISearchSourceConfidence.MULTI_SOURCE if sources else AISearchSourceConfidence.ANSWER_ONLY,
        metadata={},
    )


# --------------------------------------------------------------------------- #
# 基础功能测试
# --------------------------------------------------------------------------- #


def test_judge_credibility_basic():
    """测试基本的可信度判断流程。"""
    paragraph_records = [
        _make_paragraph_record("p1", "第一段内容。"),
        _make_paragraph_record("p2", "第二段内容。"),
    ]

    paragraph_edit_points = {
        "p1": [_make_keep_point("p1", "段落质量良好")],
        "p2": [_make_editorial_point("p2", "第二段", "补充细节", "扩展描述")],
    }

    llm_client = StubCredibilityJudgeLlmClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    assert len(result) == 2
    assert "p1" in result
    assert "p2" in result
    assert result["p1"]["paragraph_credibility"] == "credible"
    assert len(result["p1"]["edit_point_judgments"]) == 1
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"


def test_judge_credibility_empty_edit_points():
    """测试空 edit_points。"""
    llm_client = StubCredibilityJudgeLlmClient()

    with pytest.raises(ValueError, match="paragraph_edit_points 不能为空"):
        judge_credibility(
            paragraph_records=[],
            paragraph_edit_points={},
            ai_search_bundles={},
            valid_citation_ids={},
            document_summary="文档摘要",
            llm_client=llm_client,
        )


def test_judge_credibility_empty_document_summary():
    """测试空文档摘要。"""
    paragraph_edit_points = {"p1": [_make_keep_point("p1", "测试")]}
    llm_client = StubCredibilityJudgeLlmClient()

    with pytest.raises(ValueError, match="document_summary 不能为空"):
        judge_credibility(
            paragraph_records=[],
            paragraph_edit_points=paragraph_edit_points,
            ai_search_bundles={},
            valid_citation_ids={},
            document_summary="",
            llm_client=llm_client,
        )


# --------------------------------------------------------------------------- #
# EDITORIAL 反思校验测试（issue #26 acceptance criteria）
# --------------------------------------------------------------------------- #


def test_editorial_misjudgment_corrected():
    """测试 EDITORIAL 误判被纠正（实际需要检索但 planner 判断不需要）。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="doubtful",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality=None,  # EDITORIAL 时为 None
                    rewrite_signal="KEEP",
                    rewrite_reason="该论断缺乏数据支撑，实际需要检索验证，planner 误判为纯编辑",
                    refined_rewrite_instruction=None,
                )
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "平均薪资较高。")]
    paragraph_edit_points = {
        "p1": [
            _make_editorial_point("p1", "平均薪资较高", "补充具体数据", "添加具体薪资数字")
        ]
    }

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证反思校验结果
    assert result["p1"]["paragraph_credibility"] == "doubtful"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"
    assert "实际需要检索" in result["p1"]["edit_point_judgments"][0]["rewrite_reason"]


def test_editorial_correct_judgment_kept():
    """测试 EDITORIAL 正确判断被保留。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="credible",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality=None,
                    rewrite_signal="REWRITE",
                    rewrite_reason="表述确实过于笼统，补充细节可提高可读性",
                    refined_rewrite_instruction="扩展课程设置的具体内容，保持原有论断不变",
                )
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "课程设置合理。")]
    paragraph_edit_points = {
        "p1": [
            _make_editorial_point("p1", "课程设置合理", "补充课程详情", "详细描述课程设置")
        ]
    }

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证正确判断被保留
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "REWRITE"
    assert result["p1"]["edit_point_judgments"][0]["refined_rewrite_instruction"] is not None


def test_keep_point_flipped_to_rewrite_means_whole_paragraph():
    """测试 KEEP 改写点被 judge 改判 REWRITE（语义为整段改写，无局部定位依据）。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="error",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality=None,
                    rewrite_signal="REWRITE",
                    rewrite_reason="发现遗漏的事实错误，需整段改写",
                    refined_rewrite_instruction=None,
                )
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "本专业共开设 19 门课程。")]
    paragraph_edit_points = {"p1": [_make_keep_point("p1", "段落质量良好")]}

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # KEEP 被翻转为 REWRITE：整段改写，refined_rewrite_instruction 不携带局部定位
    assert result["p1"]["paragraph_credibility"] == "error"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "REWRITE"
    assert "整段改写" in result["p1"]["edit_point_judgments"][0]["rewrite_reason"]
    assert result["p1"]["edit_point_judgments"][0]["refined_rewrite_instruction"] is None


# --------------------------------------------------------------------------- #
# RETRIEVAL_AUGMENTED 检索质量验证测试
# --------------------------------------------------------------------------- #


def test_retrieval_sufficient_quality():
    """测试检索结果质量充分时标记为 REWRITE。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="credible",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality="sufficient",
                    rewrite_signal="REWRITE",
                    rewrite_reason="检索结果质量充分，来源可靠，可用于改写",
                    refined_rewrite_instruction="根据检索结果更新薪资数据为 8000 元",
                )
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "平均薪资 5000 元。")]
    paragraph_edit_points = {
        "p1": [
            _make_retrieval_point(
                "p1", "平均薪资 5000 元", "更新薪资数据", "计算机专业 2025 年平均薪资"
            )
        ]
    }

    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="计算机专业 2025 年平均薪资",
            answer="根据最新统计，计算机专业毕业生平均薪资为 8000 元。",
            sources=[
                {"source_id": "citation_001", "title": "就业报告", "url": "http://edu.gov.cn/report"}
            ],
        )
    }

    valid_citation_ids = {"p1": frozenset(["citation_001"])}

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        valid_citation_ids=valid_citation_ids,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证检索质量判断
    assert result["p1"]["edit_point_judgments"][0]["citation_quality"] == "sufficient"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "REWRITE"


def test_retrieval_insufficient_quality():
    """测试检索结果质量不足时标记为 KEEP。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="doubtful",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality="insufficient",
                    rewrite_signal="KEEP",
                    rewrite_reason="检索结果质量不足，来源单一且数据模糊，不适合用于改写",
                    refined_rewrite_instruction=None,
                )
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "就业率较高。")]
    paragraph_edit_points = {
        "p1": [
            _make_retrieval_point("p1", "就业率较高", "更新就业率数据", "计算机专业就业率")
        ]
    }

    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="计算机专业就业率",
            answer="就业率比较高。",  # 模糊答案
            sources=None,  # 无来源
        )
    }

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证低质量检索被拒绝
    assert result["p1"]["edit_point_judgments"][0]["citation_quality"] == "insufficient"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"


def test_retrieval_irrelevant_quality():
    """测试检索结果不相关时标记为 KEEP。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="doubtful",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality="irrelevant",
                    rewrite_signal="KEEP",
                    rewrite_reason="检索结果与原文论断不相关，无法用于改写",
                    refined_rewrite_instruction=None,
                )
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "师资力量雄厚。")]
    paragraph_edit_points = {
        "p1": [
            _make_retrieval_point("p1", "师资力量雄厚", "补充师资数据", "计算机专业师资力量")
        ]
    }

    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="计算机专业师资力量",
            answer="学生满意度较高。",  # 不相关答案
            sources=[{"source_id": "citation_001", "title": "满意度调查"}],
        )
    }

    valid_citation_ids = {"p1": frozenset(["citation_001"])}

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        valid_citation_ids=valid_citation_ids,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证不相关检索被拒绝
    assert result["p1"]["edit_point_judgments"][0]["citation_quality"] == "irrelevant"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"


# --------------------------------------------------------------------------- #
# citation ID 防幻觉测试
# --------------------------------------------------------------------------- #


def test_hallucinated_citation_id_filtered_with_warning(caplog):
    """测试幻觉 citation ID 被过滤并记录 warning。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="credible",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality="sufficient",
                    rewrite_signal="REWRITE",
                    rewrite_reason="检索结果充分",
                    refined_rewrite_instruction="根据 citation_valid_001 和 citation_hallucinated_999 更新数据",
                )
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "测试内容。")]
    paragraph_edit_points = {
        "p1": [_make_retrieval_point("p1", "测试", "测试", "测试查询")]
    }

    valid_citation_ids = {"p1": frozenset(["citation_valid_001"])}

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids=valid_citation_ids,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证返回了结果（但有 warning）
    assert "p1" in result

    # 应该记录 ID 防幻觉 warning
    assert "幻觉" in caplog.text or "hallucinated" in caplog.text.lower()
    assert "citation_hallucinated_999" in caplog.text


# --------------------------------------------------------------------------- #
# 多 edit_point 测试
# --------------------------------------------------------------------------- #


def test_multiple_edit_points_judgment():
    """测试单个段落的多个 edit_point 判断。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="credible",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality=None,
                    rewrite_signal="REWRITE",
                    rewrite_reason="EDITORIAL 判断正确，可补充细节",
                    refined_rewrite_instruction="补充课程设置详情",
                ),
                EditPointJudgment(
                    edit_point_index=1,
                    citation_quality="sufficient",
                    rewrite_signal="REWRITE",
                    rewrite_reason="检索结果充分，可更新数据",
                    refined_rewrite_instruction="更新就业率为 95%",
                ),
                EditPointJudgment(
                    edit_point_index=2,
                    citation_quality=None,
                    rewrite_signal="KEEP",
                    rewrite_reason="原文表述准确，无需改写",
                    refined_rewrite_instruction=None,
                ),
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "课程设置合理，就业率高，师资力量强。")]
    paragraph_edit_points = {
        "p1": [
            _make_editorial_point("p1", "课程设置合理", "补充课程详情", "详细描述课程"),
            _make_retrieval_point("p1", "就业率高", "更新就业率", "就业率统计"),
            _make_editorial_point("p1", "师资力量强", "检查表述", "优化表述"),
        ]
    }

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证所有 edit_point 都被判断
    assert len(result["p1"]["edit_point_judgments"]) == 3
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "REWRITE"
    assert result["p1"]["edit_point_judgments"][1]["rewrite_signal"] == "REWRITE"
    assert result["p1"]["edit_point_judgments"][2]["rewrite_signal"] == "KEEP"


# --------------------------------------------------------------------------- #
# 参数传递测试
# --------------------------------------------------------------------------- #


def test_llm_client_receives_correct_parameters():
    """测试 LLM client 收到正确的参数。"""
    paragraph_records = [_make_paragraph_record("p1", "段落内容")]
    paragraph_edit_points = {
        "p1": [_make_retrieval_point("p1", "段落", "测试", "测试查询")]
    }

    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="测试查询",
            answer="测试答案",
            sources=[{"source_id": "citation_001"}],
        )
    }

    valid_citation_ids = {"p1": frozenset(["citation_001"])}
    document_summary = "这是一份测试文档"

    llm_client = StubCredibilityJudgeLlmClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        valid_citation_ids=valid_citation_ids,
        document_summary=document_summary,
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证 LLM 收到的参数
    args = llm_client.last_call_args
    assert args["paragraph_id"] == "p1"
    assert args["paragraph_text"] == "段落内容"
    assert len(args["edit_points"]) == 1
    assert "测试查询" in args["citations_text"]
    assert "测试答案" in args["citations_text"]
    assert args["valid_citation_ids"] == frozenset(["citation_001"])
    assert args["document_summary"] == document_summary
    # 未传 arithmetic_errors 时渲染为默认文本
    assert args["arithmetic_errors"] == "（无算术错误）"


def test_arithmetic_errors_passed_to_llm_client():
    """测试算术核验结果（issue #34 确定性裁决）渲染后真实传入 LLM client。"""
    paragraph_records = [
        _make_paragraph_record("p1", "本专业共开设课程 19 门，其中必修 3 门、限选 3 门、任选 6 门。"),
        _make_paragraph_record("p2", "第二段内容。"),
    ]
    paragraph_edit_points = {
        "p1": [_make_keep_point("p1", "待核验算术声明")],
        "p2": [_make_keep_point("p2", "无算术声明")],
    }

    arithmetic_errors = {
        "p1": {
            "status": "INCONSISTENT",
            "reason": "文内分项加总为12门，与列示合计19门不一致",
            "expression": "3 + 3 + 6",
            "expected": "12",
            "observed": "19",
            "unit": "门",
        }
    }

    llm_client = RecordingStubClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        arithmetic_errors=arithmetic_errors,
        max_workers=1,
    )

    # 两段都被处理
    assert len(result) == 2

    # 渲染文本包含错误详情（reason / 算式 / 文内声称值）
    rendered = llm_client.arithmetic_errors_by_paragraph["p1"]
    assert rendered.startswith("算术错误：")
    assert "文内分项加总为12门，与列示合计19门不一致" in rendered
    assert "3 + 3 + 6" in rendered
    assert "12门" in rendered
    assert "19门" in rendered


def test_arithmetic_errors_per_paragraph_isolation():
    """测试算术错误按段落隔离：无错误段落收到默认渲染文本。"""
    paragraph_records = [
        _make_paragraph_record("p_err", "合计 19 门，分项 3、3、6。"),
        _make_paragraph_record("p_ok", "正常段落。"),
    ]
    paragraph_edit_points = {
        "p_err": [_make_keep_point("p_err", "待核验")],
        "p_ok": [_make_keep_point("p_ok", "正常")],
    }

    arithmetic_errors = {
        "p_err": {
            "status": "INCONSISTENT",
            "reason": "分项加总与合计不一致",
            "expression": "3 + 3 + 6",
            "expected": "12",
            "observed": "19",
            "unit": "门",
        }
    }

    llm_client = RecordingStubClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        arithmetic_errors=arithmetic_errors,
        max_workers=1,
    )

    assert llm_client.arithmetic_errors_by_paragraph["p_err"].startswith("算术错误：")
    assert llm_client.arithmetic_errors_by_paragraph["p_ok"] == "（无算术错误）"


# --------------------------------------------------------------------------- #
# 并发测试
# --------------------------------------------------------------------------- #


def test_concurrent_processing():
    """测试并发处理多个段落。"""
    paragraph_records = [_make_paragraph_record(f"p{i}", f"内容{i}") for i in range(10)]
    paragraph_edit_points = {
        f"p{i}": [_make_keep_point(f"p{i}", "测试")]
        for i in range(10)
    }

    llm_client = StubCredibilityJudgeLlmClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=4,
    )

    # 验证所有段落都被处理
    assert len(result) == 10
    assert llm_client.call_count == 10
    for i in range(10):
        assert f"p{i}" in result


def test_failure_returns_defensive_keep(caplog):
    """测试单个段落失败时返回防御性 KEEP。"""

    class FailingLlmClient:
        def __call__(self, **kwargs):
            raise RuntimeError("LLM 调用失败")

    paragraph_records = [_make_paragraph_record("p1", "内容")]
    paragraph_edit_points = {
        "p1": [_make_editorial_point("p1", "内容", "测试", "测试")]
    }

    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=FailingLlmClient(),
        max_workers=1,
    )

    # 应该返回防御性 KEEP
    assert result["p1"]["paragraph_credibility"] == "doubtful"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"
    assert "质量判断失败" in result["p1"]["edit_point_judgments"][0]["rewrite_reason"]
    assert "failed" in caplog.text


def test_missing_paragraph_record_returns_defensive_keep(caplog):
    """测试缺少 ParagraphRecord 时返回防御性 KEEP。"""
    # 不提供 paragraph_records，但提供 paragraph_edit_points
    paragraph_edit_points = {
        "p1": [_make_editorial_point("p1", "测试", "测试", "测试")]
    }

    llm_client = StubCredibilityJudgeLlmClient()
    result = judge_credibility(
        paragraph_records=[],  # 空列表，导致 p1 找不到 ParagraphRecord
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 应该返回防御性 KEEP
    assert result["p1"]["paragraph_credibility"] == "doubtful"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"
    assert "段落记录缺失" in result["p1"]["edit_point_judgments"][0]["rewrite_reason"]
    assert "不存在" in caplog.text


# --------------------------------------------------------------------------- #
# 检索结果渲染测试
# --------------------------------------------------------------------------- #


def test_citations_rendering_with_sources():
    """测试有来源的检索结果正确渲染。"""
    paragraph_records = [_make_paragraph_record("p1", "内容")]
    paragraph_edit_points = {
        "p1": [_make_retrieval_point("p1", "内容", "测试", "测试查询")]
    }

    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="测试查询",
            answer="测试答案",
            sources=[
                {"source_id": "citation_001", "title": "来源1", "url": "http://example.com/1"},
                {"source_id": "citation_002", "title": "来源2", "url": "http://example.com/2"},
            ],
        )
    }

    llm_client = StubCredibilityJudgeLlmClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        valid_citation_ids={"p1": frozenset(["citation_001", "citation_002"])},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证渲染的 citations_text 包含正确信息
    args = llm_client.last_call_args
    citations_text = args["citations_text"]
    assert "item_p1_0" in citations_text
    assert "测试查询" in citations_text
    assert "测试答案" in citations_text
    assert "citation_001" in citations_text
    assert "citation_002" in citations_text
    assert "来源1" in citations_text
    assert "来源2" in citations_text


def test_citations_rendering_without_sources():
    """测试无来源的检索结果正确渲染。"""
    paragraph_records = [_make_paragraph_record("p1", "内容")]
    paragraph_edit_points = {
        "p1": [_make_retrieval_point("p1", "内容", "测试", "测试查询")]
    }

    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="测试查询",
            answer="测试答案",
            sources=None,  # 无来源
        )
    }

    llm_client = StubCredibilityJudgeLlmClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证渲染的 citations_text 显示无来源
    args = llm_client.last_call_args
    citations_text = args["citations_text"]
    assert "来源：无" in citations_text


def test_citations_rendering_empty_bundles():
    """测试无检索结果时渲染为默认文本。"""
    paragraph_records = [_make_paragraph_record("p1", "内容")]
    paragraph_edit_points = {
        "p1": [_make_editorial_point("p1", "内容", "测试", "测试")]
    }

    llm_client = StubCredibilityJudgeLlmClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},  # 无检索结果
        valid_citation_ids={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证渲染为默认文本
    args = llm_client.last_call_args
    citations_text = args["citations_text"]
    assert "（无检索结果）" in citations_text

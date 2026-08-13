"""测试 credibility_judge agent（issue #26 / #34 / #35 新契约）。

issue #35 决策 3（按 edit_class 分流）：
- KEEP / EDITORIAL 改写点不进 LLM，planner 信号直接透传（KEEP→KEEP、EDITORIAL→REWRITE）。
- 只有 RETRIEVAL_AUGMENTED 改写点进 LLM；LLM 只见该子集（相对下标），返回后
  由 agent remap 回原始下标。
- 段落级零可引用来源时不调 LLM，强制 insufficient → KEEP（``sufficient`` 以
  存在可引用来源为前提）。

issue #35 决策 2（citation id 单一命名空间）：``valid_citation_ids`` 白名单不再
是独立入参，由 agent 从本段渲染进 prompt 的 bundle ``source_id`` 集合就地推导
（渲染集 ≡ 白名单集），``_filter_hallucinated_citation_ids`` 已删除。

issue #42（裁决材料换人）：bundle ``answer`` 不进 judge prompt（也不进任何下游
LLM prompt），judge 只见每个来源的 title + URL + summary/snippet 正文节选
（有界截断 520 字符）；无正文节选的来源不渲染、不入白名单，段落级零源 =
无可渲染 snippet/summary，维持强制 insufficient → KEEP 分支。
"""

from __future__ import annotations

import pytest

from agents.credibility_judge import judge_credibility
from agents.credibility_judge.agent import _render_citations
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
    """构造测试用 AI 搜索结果。

    issue #42：judge 的裁决材料是来源正文节选（summary/snippet），无节选的来源
    不渲染、不入白名单。来源默认带非空 snippet（贴合真实检索数据）；要构造
    「有来源但零节选」的零源场景，显式传 ``snippet=""`` 且不给 ``summary``。
    """
    source_objects = []
    if sources:
        for source in sources:
            source_objects.append(
                AISearchSource(
                    source_id=source["source_id"],
                    title=source.get("title", "测试标题"),
                    url=source.get("url", "http://example.com"),
                    snippet=source.get("snippet", "测试来源摘要"),
                    summary=source.get("summary", ""),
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
    """测试基本的可信度判断流程（KEEP / EDITORIAL 全部透传，不进 LLM）。"""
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
    assert result["p2"]["edit_point_judgments"][0]["rewrite_signal"] == "REWRITE"
    # KEEP / EDITORIAL 分流不透传 LLM（issue #35 决策 3）
    assert llm_client.call_count == 0


def test_judge_credibility_empty_edit_points():
    """测试空 edit_points。"""
    llm_client = StubCredibilityJudgeLlmClient()

    with pytest.raises(ValueError, match="paragraph_edit_points 不能为空"):
        judge_credibility(
            paragraph_records=[],
            paragraph_edit_points={},
            ai_search_bundles={},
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
            document_summary="",
            llm_client=llm_client,
        )


# --------------------------------------------------------------------------- #
# edit_class 分流测试（issue #35 决策 3）
# --------------------------------------------------------------------------- #


def test_editorial_passthrough_without_llm():
    """EDITORIAL 改写点不进 LLM：纯文字编辑不依赖外部资料，REWRITE 信号直接透传。"""
    paragraph_records = [_make_paragraph_record("p1", "课程设置合理。")]
    paragraph_edit_points = {
        "p1": [
            _make_editorial_point("p1", "课程设置合理", "补充课程详情", "详细描述课程设置")
        ]
    }

    llm_client = StubCredibilityJudgeLlmClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    assert llm_client.call_count == 0
    judgment = result["p1"]["edit_point_judgments"][0]
    assert judgment["rewrite_signal"] == "REWRITE"
    assert judgment["citation_quality"] is None
    assert "纯文字编辑" in judgment["rewrite_reason"]
    assert judgment["refined_rewrite_instruction"] is None


def test_keep_passthrough_without_llm():
    """KEEP 改写点不进 LLM：planner 的 KEEP 信号带 scope 理由直接透传，judge 不再翻案。"""
    paragraph_records = [_make_paragraph_record("p1", "本专业共开设 19 门课程。")]
    paragraph_edit_points = {"p1": [_make_keep_point("p1", "段落质量良好")]}

    llm_client = StubCredibilityJudgeLlmClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles={},
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    assert llm_client.call_count == 0
    assert result["p1"]["paragraph_credibility"] == "credible"
    judgment = result["p1"]["edit_point_judgments"][0]
    assert judgment["rewrite_signal"] == "KEEP"
    assert judgment["citation_quality"] is None
    assert "段落质量良好" in judgment["rewrite_reason"]  # scope 理由透传
    assert judgment["refined_rewrite_instruction"] is None


def test_retrieval_sourceless_forced_keep_without_llm():
    """RETRIEVAL_AUGMENTED 改写点在段落零可引用来源时不调 LLM，强制 insufficient → KEEP。"""
    paragraph_records = [_make_paragraph_record("p1", "就业率较高。")]
    paragraph_edit_points = {
        "p1": [
            _make_retrieval_point("p1", "就业率较高", "更新就业率数据", "计算机专业就业率")
        ]
    }

    # ANSWER_ONLY bundle：有回答但零可引用来源
    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="计算机专业就业率",
            answer="就业率比较高。",
            sources=None,
        )
    }

    llm_client = StubCredibilityJudgeLlmClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    assert llm_client.call_count == 0
    judgment = result["p1"]["edit_point_judgments"][0]
    assert judgment["citation_quality"] == "insufficient"
    assert judgment["rewrite_signal"] == "KEEP"
    assert "无可引用来源" in judgment["rewrite_reason"]
    assert judgment["refined_rewrite_instruction"] is None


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

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证检索质量判断
    assert result["p1"]["edit_point_judgments"][0]["citation_quality"] == "sufficient"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "REWRITE"


def test_retrieval_insufficient_quality():
    """测试检索结果质量不足时标记为 KEEP（有可引用来源，LLM 裁决为不足）。"""
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="doubtful",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,
                    citation_quality="insufficient",
                    rewrite_signal="KEEP",
                    rewrite_reason="检索结果质量不足，来源数据模糊，不适合用于改写",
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
            sources=[{"source_id": "citation_001", "title": "就业调查"}],
        )
    }

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证低质量检索被拒绝
    assert llm_client.call_count == 1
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

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证不相关检索被拒绝
    assert result["p1"]["edit_point_judgments"][0]["citation_quality"] == "irrelevant"
    assert result["p1"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"


# --------------------------------------------------------------------------- #
# 多 edit_point 测试（分流 + 子集相对下标 remap）
# --------------------------------------------------------------------------- #


def test_multiple_edit_points_judgment():
    """混合 edit_class：KEEP / EDITORIAL 透传，只有 RETRIEVAL_AUGMENTED 进 LLM。

    LLM 只见检索增强子集（相对下标 0），返回后由 agent remap 回原始下标 1。
    """
    judgments_map = {
        "p1": ParagraphCredibilityJudgment(
            paragraph_id="p1",
            paragraph_credibility="credible",
            edit_point_judgments=[
                EditPointJudgment(
                    edit_point_index=0,  # 子集相对下标 → remap 回原始下标 1
                    citation_quality="sufficient",
                    rewrite_signal="REWRITE",
                    rewrite_reason="检索结果充分，可更新数据",
                    refined_rewrite_instruction="更新就业率为 95%",
                ),
            ],
        )
    }

    paragraph_records = [_make_paragraph_record("p1", "课程设置合理，就业率高，师资力量强。")]
    paragraph_edit_points = {
        "p1": [
            _make_editorial_point("p1", "课程设置合理", "补充课程详情", "详细描述课程"),
            _make_retrieval_point("p1", "就业率高", "更新就业率", "就业率统计"),
            _make_keep_point("p1", "师资力量表述准确"),
        ]
    }

    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="就业率统计",
            answer="2025 年就业率为 95%。",
            sources=[{"source_id": "citation_001", "title": "就业报告"}],
        )
    }

    llm_client = StubCredibilityJudgeLlmClient(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # LLM 只收到 RETRIEVAL_AUGMENTED 子集（1 条，相对下标 0）
    assert llm_client.call_count == 1
    assert len(llm_client.last_call_args["edit_points"]) == 1
    assert llm_client.last_call_args["edit_points"][0]["edit_class"] == "RETRIEVAL_AUGMENTED"

    # 验证所有 edit_point 都被判断：EDITORIAL → REWRITE 透传；检索点 remap 回下标 1；
    # KEEP → KEEP 透传
    judgments = result["p1"]["edit_point_judgments"]
    assert len(judgments) == 3
    assert judgments[0]["edit_point_index"] == 0
    assert judgments[0]["rewrite_signal"] == "REWRITE"  # EDITORIAL 透传
    assert judgments[1]["edit_point_index"] == 1
    assert judgments[1]["rewrite_signal"] == "REWRITE"  # LLM 裁决 remap
    assert judgments[1]["citation_quality"] == "sufficient"
    assert judgments[1]["refined_rewrite_instruction"] == "更新就业率为 95%"
    assert judgments[2]["edit_point_index"] == 2
    assert judgments[2]["rewrite_signal"] == "KEEP"  # KEEP 透传


# --------------------------------------------------------------------------- #
# 参数传递测试
# --------------------------------------------------------------------------- #


def test_llm_client_receives_correct_parameters():
    """测试 LLM client 收到正确的参数（白名单由 bundle 就地推导，渲染集 ≡ 白名单集）。"""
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

    document_summary = "这是一份测试文档"

    llm_client = StubCredibilityJudgeLlmClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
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
    # issue #42：answer 不进 prompt
    assert "测试答案" not in args["citations_text"]
    # issue #35 决策 2：白名单 = 本段渲染进 prompt 的 bundle source_id 集合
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
        "p1": [_make_retrieval_point("p1", "课程 19 门", "核验课程门数", "课程门数统计")],
        "p2": [_make_retrieval_point("p2", "第二段内容", "补充数据", "第二段数据")],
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

    ai_search_bundles = {
        f"item_{pid}_0": _make_ai_search_bundle(
            paragraph_id=pid,
            item_id=f"item_{pid}_0",
            query="查询",
            answer="答案",
            sources=[{"source_id": f"citation_{pid}"}],
        )
        for pid in ("p1", "p2")
    }

    llm_client = RecordingStubClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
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
        "p_err": [_make_retrieval_point("p_err", "合计 19 门", "核验合计", "合计核验")],
        "p_ok": [_make_retrieval_point("p_ok", "正常段落", "补充数据", "数据查询")],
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

    ai_search_bundles = {
        f"item_{pid}_0": _make_ai_search_bundle(
            paragraph_id=pid,
            item_id=f"item_{pid}_0",
            query="查询",
            answer="答案",
            sources=[{"source_id": f"citation_{pid}"}],
        )
        for pid in ("p_err", "p_ok")
    }

    llm_client = RecordingStubClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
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
    """测试并发处理多个段落（全 KEEP 点：全部透传，不进 LLM）。"""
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
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=4,
    )

    # 验证所有段落都被处理（KEEP 透传，LLM 零调用）
    assert len(result) == 10
    assert llm_client.call_count == 0
    for i in range(10):
        assert f"p{i}" in result


def test_failure_returns_defensive_keep(caplog):
    """测试单个段落失败时返回防御性 KEEP。"""

    class FailingLlmClient:
        def __call__(self, **kwargs):
            raise RuntimeError("LLM 调用失败")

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
            sources=[{"source_id": "citation_001"}],
        )
    }

    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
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
# 检索结果渲染测试（_render_citations：返回 (文本, 可引用白名单) 二元组）
# --------------------------------------------------------------------------- #


def test_citations_rendering_with_sources():
    """有来源的检索结果渲染 title + URL + 正文节选，白名单 ≡ 渲染的 source_id 集合。

    issue #42：bundle answer 不得出现在渲染文本中。
    """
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
                {
                    "source_id": "citation_001",
                    "title": "来源1",
                    "url": "http://example.com/1",
                    "snippet": "来源一正文节选",
                },
                {
                    "source_id": "citation_002",
                    "title": "来源2",
                    "url": "http://example.com/2",
                    "summary": "来源二正文节选",
                },
            ],
        )
    }

    llm_client = StubCredibilityJudgeLlmClient()
    judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证渲染的 citations_text 包含正确信息
    args = llm_client.last_call_args
    citations_text = args["citations_text"]
    assert "item_p1_0" in citations_text
    assert "测试查询" in citations_text
    # issue #42：answer 不进 prompt，裁决材料为来源正文节选
    assert "测试答案" not in citations_text
    assert "回答" not in citations_text
    assert "citation_001" in citations_text
    assert "citation_002" in citations_text
    assert "来源1" in citations_text
    assert "来源2" in citations_text
    assert "来源一正文节选" in citations_text
    assert "来源二正文节选" in citations_text
    # issue #35 决策 2：白名单与渲染集结构性恒等
    assert args["valid_citation_ids"] == frozenset(["citation_001", "citation_002"])


def test_citations_rendering_without_sources():
    """测试无来源的检索结果正确渲染（来源：无），白名单为空。"""
    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="测试查询",
            answer="测试答案",
            sources=None,  # 无来源
        )
    }

    citations_text, citable_ids = _render_citations("p1", ai_search_bundles)

    assert "来源：无" in citations_text
    assert citable_ids == frozenset()


def test_citations_rendering_empty_bundles():
    """测试无检索结果时渲染为默认文本，白名单为空。"""
    citations_text, citable_ids = _render_citations("p1", {})

    assert "（无检索结果）" in citations_text
    assert citable_ids == frozenset()


def test_source_without_excerpt_not_citable():
    """issue #42：无 summary/snippet 正文节选的来源不渲染、不入白名单。"""
    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="测试查询",
            answer="测试答案",
            sources=[
                {"source_id": "citation_001", "title": "无节选来源", "snippet": ""},
                {"source_id": "citation_002", "title": "有节选来源", "snippet": "有效正文节选"},
            ],
        )
    }

    citations_text, citable_ids = _render_citations("p1", ai_search_bundles)

    assert "citation_001" not in citations_text
    assert "无节选来源" not in citations_text
    assert "citation_002" in citations_text
    assert "有效正文节选" in citations_text
    assert citable_ids == frozenset(["citation_002"])


def test_retrieval_excerptless_sources_forced_keep_without_llm():
    """issue #42：来源全部无正文节选 = 零源段落，强制 insufficient → KEEP，不调 LLM。"""
    paragraph_records = [_make_paragraph_record("p1", "就业率较高。")]
    paragraph_edit_points = {
        "p1": [
            _make_retrieval_point("p1", "就业率较高", "更新就业率数据", "计算机专业就业率")
        ]
    }

    # 有来源条目但全部零 summary/snippet：judge 无从核对，等同零源
    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="计算机专业就业率",
            answer="就业率比较高。",
            sources=[{"source_id": "citation_001", "title": "就业调查", "snippet": ""}],
        )
    }

    llm_client = StubCredibilityJudgeLlmClient()
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm_client,
        max_workers=1,
    )

    assert llm_client.call_count == 0
    judgment = result["p1"]["edit_point_judgments"][0]
    assert judgment["citation_quality"] == "insufficient"
    assert judgment["rewrite_signal"] == "KEEP"
    assert "无可引用来源" in judgment["rewrite_reason"]


def test_citations_excerpt_truncation_bounded():
    """issue #42：来源正文节选注入 prompt 前有界截断（空白折叠 + 长度上限）。"""
    long_excerpt = "长正文 " * 200  # 远超 520 字符上限
    ai_search_bundles = {
        "item_p1_0": _make_ai_search_bundle(
            paragraph_id="p1",
            item_id="item_p1_0",
            query="测试查询",
            answer="测试答案",
            sources=[{"source_id": "citation_001", "snippet": long_excerpt}],
        )
    }

    citations_text, citable_ids = _render_citations("p1", ai_search_bundles)

    excerpt_lines = [line for line in citations_text.splitlines() if "节选：" in line]
    assert len(excerpt_lines) == 1
    excerpt = excerpt_lines[0].split("节选：", 1)[1]
    assert len(excerpt) == 520
    assert len(excerpt) < len(long_excerpt.strip())
    assert citable_ids == frozenset(["citation_001"])

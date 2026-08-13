"""测试 paragraph_planner agent（issue #24 / #34）。

issue #34 契约：EditPoint 为判别联合（KeepPoint | EditorialPoint | RetrievalPoint）；
LLM client 返回 ParagraphPlanResult（改写点 + 疑似算术声明）；plan_paragraphs 返回
ParagraphPlans（edit_points / suspected_arithmetic_claims 两个 channel）；
算术错误不再作为 planner 输入，由 LLM 上报疑似算术声明、确定性代码裁决；
结构性段落（record.is_structural=True）被跳过，不产改写点、不调 LLM。
"""

from __future__ import annotations

from typing import Any

import pytest

from agents.paragraph_planner import plan_paragraphs
from api_layer.talent_models import StructuredSnapshotResult
from domain import Argument, ArgumentType, ParagraphRecord
from planner_model import (
    ArithmeticClaim,
    EditorialPoint,
    EditPoint,
    KeepPoint,
    ParagraphPlanResult,
    RetrievalPoint,
)


def _keep_point(paragraph_id: str, scope_description: str = "段落质量良好，无需改写") -> KeepPoint:
    return KeepPoint(
        paragraph_id=paragraph_id,
        edit_class="KEEP",
        scope_description=scope_description,
    )


def _editorial_point(
    paragraph_id: str,
    original_anchor: str,
    scope_description: str = "编辑改写",
    rewrite_instruction: str = "改写该处表述",
) -> EditorialPoint:
    return EditorialPoint(
        paragraph_id=paragraph_id,
        edit_class="EDITORIAL",
        original_anchor=original_anchor,
        scope_description=scope_description,
        rewrite_instruction=rewrite_instruction,
        advantages="改写后表述更准确",
        disadvantages="原表述存在问题",
        rewrite_direction="提升表述质量",
    )


def _retrieval_point(
    paragraph_id: str,
    original_anchor: str,
    retrieval_query: str,
    scope_description: str = "检索佐证",
) -> RetrievalPoint:
    return RetrievalPoint(
        paragraph_id=paragraph_id,
        edit_class="RETRIEVAL_AUGMENTED",
        original_anchor=original_anchor,
        scope_description=scope_description,
        retrieval_query=retrieval_query,
        advantages="引入外部数据支撑",
        disadvantages="原数据可能过时",
        retrieval_direction="查询最新统计",
    )


class StubParagraphPlannerLlmClient:
    """测试用 LLM 桩（issue #34 契约：返回 ParagraphPlanResult）。"""

    def __init__(
        self,
        edit_points_map: dict[str, list[EditPoint]] | None = None,
        claims_map: dict[str, list[ArithmeticClaim]] | None = None,
    ):
        """
        Args:
            edit_points_map: paragraph_id -> EditPoint 列表的映射（用于测试不同场景）
            claims_map: paragraph_id -> 疑似算术声明列表的映射
        """
        self.edit_points_map = edit_points_map or {}
        self.claims_map = claims_map or {}
        self.call_count = 0
        self.last_call_args: dict[str, Any] = {}

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        arguments_summary: str,
        document_summary: str,
        prefetch_data: str,
        valid_prefetch_ids: frozenset[str],
        max_edit_points: int = 5,
    ) -> ParagraphPlanResult:
        self.call_count += 1
        self.last_call_args = {
            "paragraph_id": paragraph_id,
            "paragraph_text": paragraph_text,
            "arguments_summary": arguments_summary,
            "document_summary": document_summary,
            "prefetch_data": prefetch_data,
            "valid_prefetch_ids": valid_prefetch_ids,
            "max_edit_points": max_edit_points,
        }

        return ParagraphPlanResult(
            edit_points=self.edit_points_map.get(
                paragraph_id, [_keep_point(paragraph_id)]
            ),
            suspected_arithmetic_claims=self.claims_map.get(paragraph_id, []),
        )


def _make_paragraph_record(
    paragraph_id: str, content: str, is_structural: bool = False
) -> ParagraphRecord:
    """构造测试用段落记录。"""
    return ParagraphRecord(
        paragraph_id=paragraph_id,
        summary="",
        original_content=content,
        argument_tree_ids=[],
        is_structural=is_structural,
    )


def _make_structured_snapshot(
    scenario_key: str, result_id: str, summary: str
) -> StructuredSnapshotResult:
    """构造测试用预取快照。"""
    return StructuredSnapshotResult(
        scenario_key=scenario_key,
        structured_result_id=result_id,
        paragraph_id="",
        redis_key="",
        status="SUCCESS",
        data_type="TABLE",
        summary=summary,
        result_summary="测试数据",
        row_count=1,
        column_count=2,
    )


# --------------------------------------------------------------------------- #
# 基础功能测试
# --------------------------------------------------------------------------- #


def test_plan_paragraphs_basic() -> None:
    """测试基本的段落规划流程。"""
    paragraph_records = [
        _make_paragraph_record("p1", "第一段内容。"),
        _make_paragraph_record("p2", "第二段内容。"),
    ]

    llm_client = StubParagraphPlannerLlmClient()
    result = plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    edit_points = result["edit_points"]
    assert len(edit_points) == 2
    assert "p1" in edit_points
    assert "p2" in edit_points
    assert len(edit_points["p1"]) == 1
    assert edit_points["p1"][0]["edit_class"] == "KEEP"
    assert result["suspected_arithmetic_claims"] == {}


def test_plan_paragraphs_empty_list() -> None:
    """测试空段落列表。"""
    llm_client = StubParagraphPlannerLlmClient()

    with pytest.raises(ValueError, match="段落列表不能为空"):
        plan_paragraphs(
            paragraph_records=[],
            argument_tree=[],
            document_summary="文档摘要",
            structured_snapshots=[],
            valid_prefetch_ids=frozenset(),
            llm_client=llm_client,
        )


def test_plan_paragraphs_empty_document_summary() -> None:
    """测试空文档摘要。"""
    paragraph_records = [_make_paragraph_record("p1", "内容")]
    llm_client = StubParagraphPlannerLlmClient()

    with pytest.raises(ValueError, match="document_summary 不能为空"):
        plan_paragraphs(
            paragraph_records=paragraph_records,
            argument_tree=[],
            document_summary="",
            structured_snapshots=[],
            valid_prefetch_ids=frozenset(),
            llm_client=llm_client,
        )


# --------------------------------------------------------------------------- #
# 三类改写点分类测试（issue #24 / #34 acceptance criteria）
# --------------------------------------------------------------------------- #


def test_high_quality_paragraph_returns_keep() -> None:
    """测试高质量段落返回 KEEP。"""
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [_keep_point("p1", "段落质量良好，论证充分")]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "高质量段落内容。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert result["edit_points"]["p1"][0]["edit_class"] == "KEEP"


def test_needs_retrieval_paragraph_returns_retrieval_augmented() -> None:
    """测试需要检索的段落返回 RETRIEVAL_AUGMENTED。"""
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [
            _retrieval_point(
                "p1",
                original_anchor="平均薪资 5000 元",
                retrieval_query="计算机专业 2025 年平均薪资",
                scope_description="更新就业薪资数据",
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "平均薪资 5000 元。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    point = result["edit_points"]["p1"][0]
    assert point["edit_class"] == "RETRIEVAL_AUGMENTED"
    assert point["retrieval_query"] == "计算机专业 2025 年平均薪资"


def test_needs_editorial_paragraph_returns_editorial() -> None:
    """测试需要编辑的段落返回 EDITORIAL。"""
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [
            _editorial_point(
                "p1",
                original_anchor="课程设置合理",
                scope_description="补充课程设置详细说明",
                rewrite_instruction="扩展课程设置的具体内容",
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "课程设置合理。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    point = result["edit_points"]["p1"][0]
    assert point["edit_class"] == "EDITORIAL"
    assert "retrieval_query" not in point


# --------------------------------------------------------------------------- #
# 疑似算术声明测试（issue #34：算术权责倒置，planner 不再接收 arithmetic_errors）
# --------------------------------------------------------------------------- #


def test_suspected_arithmetic_claims_surface_in_paragraph_plans() -> None:
    """LLM 上报的疑似算术声明进入 ParagraphPlans.suspected_arithmetic_claims。

    issue #34 根因三：算术错误不再是 planner 的输入；LLM 负责发现（recall），
    确定性代码负责裁决。planner 透传 LLM 上报的声明到独立 channel。
    """
    claims_map: dict[str, list[ArithmeticClaim]] = {
        "p1": [
            ArithmeticClaim(
                paragraph_id="p1",
                items=["必修课 120 学分", "选修课 30 学分"],
                claimed_total="总学分 150 分",
                claimed_share=None,
                share_basis=None,
                source_excerpt="总学分 150 分。",
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(claims_map=claims_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "总学分 150 分。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    claims = result["suspected_arithmetic_claims"]
    assert len(claims["p1"]) == 1
    assert claims["p1"][0]["claimed_total"] == "总学分 150 分"
    # edit_points channel 不受影响
    assert result["edit_points"]["p1"][0]["edit_class"] == "KEEP"


def test_no_claims_omits_paragraph_from_claims_channel() -> None:
    """LLM 未上报疑似算术声明时，该段落不出现在 claims channel。"""
    llm_client = StubParagraphPlannerLlmClient()
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "普通段落内容。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert result["suspected_arithmetic_claims"] == {}


# --------------------------------------------------------------------------- #
# 结构性段落测试（issue #34：标题/目录/前言不是事实载体）
# --------------------------------------------------------------------------- #


def test_structural_paragraphs_skipped() -> None:
    """结构性段落被跳过：不产改写点、不调 LLM。"""
    paragraph_records = [
        _make_paragraph_record("title", "文档标题", is_structural=True),
        _make_paragraph_record("p1", "正文段落内容。"),
    ]

    llm_client = StubParagraphPlannerLlmClient()
    result = plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert "title" not in result["edit_points"]
    assert "title" not in result["suspected_arithmetic_claims"]
    assert "p1" in result["edit_points"]
    assert llm_client.call_count == 1


# --------------------------------------------------------------------------- #
# original_anchor 存在性测试
# --------------------------------------------------------------------------- #


def test_original_anchor_exists_in_paragraph(caplog: pytest.LogCaptureFixture) -> None:
    """测试 original_anchor 在原文中存在时不报 warning。"""
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [_editorial_point("p1", original_anchor="平均薪资")]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "平均薪资 5000 元。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    # 不应有 warning
    assert "original_anchor" not in caplog.text


def test_original_anchor_not_exists_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    """测试 original_anchor 不在原文中时记录 warning。"""
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [_editorial_point("p1", original_anchor="不存在的锚点")]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "真实的段落内容。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    # 应该记录 warning
    assert "original_anchor" in caplog.text
    assert "不存在的锚点" in caplog.text


# --------------------------------------------------------------------------- #
# ID 防幻觉测试
# --------------------------------------------------------------------------- #


def test_hallucinated_scenario_id_filtered_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    """测试幻觉 scenario ID 被过滤并记录 warning。"""
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [
            _retrieval_point(
                "p1",
                original_anchor="薪资数据",
                retrieval_query="参考 sr_valid_001 和 sr_hallucinated_999 的数据",
            )
        ]
    }

    valid_prefetch_ids = frozenset(["sr_valid_001", "sr_valid_002"])
    llm_client = StubParagraphPlannerLlmClient(edit_points_map)

    plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "薪资数据。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=valid_prefetch_ids,
        llm_client=llm_client,
        max_workers=1,
    )

    # 应该记录 ID 防幻觉 warning
    assert "幻觉 ID" in caplog.text or "hallucinated" in caplog.text.lower()


# --------------------------------------------------------------------------- #
# 多 edit_point 测试
# --------------------------------------------------------------------------- #


def test_multiple_edit_points_per_paragraph() -> None:
    """测试单个段落返回多个 edit_point。"""
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [
            _editorial_point("p1", original_anchor="课程设置"),
            _retrieval_point(
                "p1", original_anchor="就业率", retrieval_query="2025 年就业率"
            ),
            _editorial_point("p1", original_anchor="师资力量"),
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[
            _make_paragraph_record("p1", "课程设置合理，就业率高，师资力量雄厚。")
        ],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    points = result["edit_points"]["p1"]
    assert len(points) == 3
    assert points[0]["edit_class"] == "EDITORIAL"
    assert points[1]["edit_class"] == "RETRIEVAL_AUGMENTED"
    assert points[2]["edit_class"] == "EDITORIAL"


def test_max_edit_points_truncation(caplog: pytest.LogCaptureFixture) -> None:
    """测试超过 MAX_EDIT_POINTS_PER_PARAGRAPH 时截断。"""
    # 生成 7 个 edit_point（超过上限 5）
    edit_points_map: dict[str, list[EditPoint]] = {
        "p1": [
            _editorial_point("p1", original_anchor=f"锚点{i}")
            for i in range(7)
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "测试内容。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    # 应该截断为 5 个
    assert len(result["edit_points"]["p1"]) == 5
    assert "超过上限" in caplog.text


# --------------------------------------------------------------------------- #
# 参数传递测试
# --------------------------------------------------------------------------- #


def test_llm_client_receives_correct_parameters() -> None:
    """测试 LLM client 收到正确的参数（issue #34：不再有 arithmetic_errors 参数）。"""
    paragraph_records = [_make_paragraph_record("p1", "段落内容")]
    argument_tree = [
        Argument(
            argument_id="a1",
            paragraph_id="p1",
            argument_type=ArgumentType.MAIN_CLAIM,
            source_text="主论点文本",
        )
    ]
    document_summary = "这是一份关于计算机专业的培养方案文档"
    structured_snapshots: list[StructuredSnapshotResult | dict[str, object]] = [
        _make_structured_snapshot("scenario_4", "sr_test_001", "就业数据")
    ]
    valid_prefetch_ids = frozenset(["sr_test_001"])

    llm_client = StubParagraphPlannerLlmClient()
    plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=argument_tree,
        document_summary=document_summary,
        structured_snapshots=structured_snapshots,
        valid_prefetch_ids=valid_prefetch_ids,
        llm_client=llm_client,
        max_workers=1,
    )

    # 验证 LLM 收到的参数
    args = llm_client.last_call_args
    assert args["paragraph_id"] == "p1"
    assert args["paragraph_text"] == "段落内容"
    assert "主论点文本" in args["arguments_summary"]
    assert args["document_summary"] == document_summary
    assert "sr_test_001" in args["prefetch_data"]
    assert args["valid_prefetch_ids"] == valid_prefetch_ids
    assert args["max_edit_points"] == 5


# --------------------------------------------------------------------------- #
# 并发测试
# --------------------------------------------------------------------------- #


def test_concurrent_processing() -> None:
    """测试并发处理多个段落。"""
    paragraph_records = [_make_paragraph_record(f"p{i}", f"内容{i}") for i in range(10)]

    llm_client = StubParagraphPlannerLlmClient()
    result = plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=4,
    )

    # 验证所有段落都被处理
    edit_points = result["edit_points"]
    assert len(edit_points) == 10
    assert llm_client.call_count == 10
    for i in range(10):
        assert f"p{i}" in edit_points


def test_failure_returns_defensive_keep(caplog: pytest.LogCaptureFixture) -> None:
    """测试单个段落失败时返回防御性 KEEP。"""

    class FailingLlmClient:
        def __call__(
            self,
            paragraph_id: str,
            paragraph_text: str,
            arguments_summary: str,
            document_summary: str,
            prefetch_data: str,
            valid_prefetch_ids: frozenset[str],
            max_edit_points: int = 5,
        ) -> ParagraphPlanResult:
            raise RuntimeError("LLM 调用失败")

    paragraph_records = [_make_paragraph_record("p1", "内容")]
    result = plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        valid_prefetch_ids=frozenset(),
        llm_client=FailingLlmClient(),
        max_workers=1,
    )

    # 应该返回防御性 KEEP
    point = result["edit_points"]["p1"][0]
    assert point["edit_class"] == "KEEP"
    assert "段落规划失败" in point["scope_description"]
    assert "failed" in caplog.text


def test_prefetch_data_rendered_from_channel_dicts() -> None:
    """channel 中的快照是 dict（model_dump 序列化），渲染结果与模型输入一致。

    锁定流水线真实形状：``structured_snapshots`` channel 类型为
    ``list[dict[str, object]]``，planner 不得对其做属性访问。
    """
    snapshot = _make_structured_snapshot("scenario_4", "sr_001", "就业数据")
    dict_snapshot = snapshot.model_dump(mode="json")

    snapshots_variants: list[list[StructuredSnapshotResult | dict[str, object]]] = [
        [snapshot],
        [dict_snapshot],
    ]
    for snapshots in snapshots_variants:
        llm_client = StubParagraphPlannerLlmClient()
        plan_paragraphs(
            paragraph_records=[_make_paragraph_record("p1", "内容")],
            argument_tree=[],
            document_summary="文档摘要",
            structured_snapshots=snapshots,
            valid_prefetch_ids=frozenset(),
            llm_client=llm_client,
            max_workers=1,
        )
        prefetch_data = llm_client.last_call_args["prefetch_data"]
        assert "[scenario_4] 就业数据" in prefetch_data
        assert "ID: sr_001" in prefetch_data
        assert "测试数据" in prefetch_data

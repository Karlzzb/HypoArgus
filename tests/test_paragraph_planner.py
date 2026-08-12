"""测试 paragraph_planner agent（issue #24）。"""

from __future__ import annotations

import pytest

from agents.paragraph_planner import plan_paragraphs
from api_layer.talent_models import StructuredSnapshotResult
from domain import Argument, ArgumentType, ParagraphRecord
from planner_model import EditPoint


class StubParagraphPlannerLlmClient:
    """测试用 LLM 桩。"""

    def __init__(self, edit_points_map: dict[str, list[EditPoint]] | None = None):
        """
        Args:
            edit_points_map: paragraph_id -> EditPoint 列表的映射（用于测试不同场景）
        """
        self.edit_points_map = edit_points_map or {}
        self.call_count = 0
        self.last_call_args: dict[str, any] = {}

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        arguments_summary: str,
        document_summary: str,
        prefetch_data: str,
        arithmetic_errors: str,
        valid_prefetch_ids: frozenset[str],
        max_edit_points: int = 5,
    ) -> list[EditPoint]:
        self.call_count += 1
        self.last_call_args = {
            "paragraph_id": paragraph_id,
            "paragraph_text": paragraph_text,
            "arguments_summary": arguments_summary,
            "document_summary": document_summary,
            "prefetch_data": prefetch_data,
            "arithmetic_errors": arithmetic_errors,
            "valid_prefetch_ids": valid_prefetch_ids,
            "max_edit_points": max_edit_points,
        }

        # 返回预设的 edit_points 或默认 KEEP
        if paragraph_id in self.edit_points_map:
            return self.edit_points_map[paragraph_id]

        return [
            EditPoint(
                paragraph_id=paragraph_id,
                edit_class="KEEP",
                original_anchor=None,
                scope_description="段落质量良好，无需改写",
                rewrite_instruction=None,
                retrieval_query=None,
                advantages="原文表述准确",
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            )
        ]


def _make_paragraph_record(paragraph_id: str, content: str) -> ParagraphRecord:
    """构造测试用段落记录。"""
    return ParagraphRecord(
        paragraph_id=paragraph_id,
        summary="",
        original_content=content,
        argument_tree_ids=[],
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


def test_plan_paragraphs_basic():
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
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert len(result) == 2
    assert "p1" in result
    assert "p2" in result
    assert len(result["p1"]) == 1
    assert result["p1"][0]["edit_class"] == "KEEP"


def test_plan_paragraphs_empty_list():
    """测试空段落列表。"""
    llm_client = StubParagraphPlannerLlmClient()

    with pytest.raises(ValueError, match="段落列表不能为空"):
        plan_paragraphs(
            paragraph_records=[],
            argument_tree=[],
            document_summary="文档摘要",
            structured_snapshots=[],
            arithmetic_errors={},
            valid_prefetch_ids=frozenset(),
            llm_client=llm_client,
        )


def test_plan_paragraphs_empty_document_summary():
    """测试空文档摘要。"""
    paragraph_records = [_make_paragraph_record("p1", "内容")]
    llm_client = StubParagraphPlannerLlmClient()

    with pytest.raises(ValueError, match="document_summary 不能为空"):
        plan_paragraphs(
            paragraph_records=paragraph_records,
            argument_tree=[],
            document_summary="",
            structured_snapshots=[],
            arithmetic_errors={},
            valid_prefetch_ids=frozenset(),
            llm_client=llm_client,
        )


# --------------------------------------------------------------------------- #
# 四类段落分类测试（issue #24 acceptance criteria）
# --------------------------------------------------------------------------- #


def test_high_quality_paragraph_returns_keep():
    """测试高质量段落返回 KEEP。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="KEEP",
                original_anchor=None,
                scope_description="段落质量良好，论证充分",
                rewrite_instruction=None,
                retrieval_query=None,
                advantages="论证逻辑清晰，数据来源明确",
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "高质量段落内容。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert result["p1"][0]["edit_class"] == "KEEP"


def test_needs_retrieval_paragraph_returns_retrieval_augmented():
    """测试需要检索的段落返回 RETRIEVAL_AUGMENTED。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="RETRIEVAL_AUGMENTED",
                original_anchor="平均薪资 5000 元",
                scope_description="更新就业薪资数据",
                rewrite_instruction="根据最新数据更新薪资",
                retrieval_query="计算机专业 2025 年平均薪资",
                advantages=None,
                disadvantages="原数据可能过时",
                rewrite_direction="数据更新",
                retrieval_direction="查询最新薪资统计",
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "平均薪资 5000 元。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert result["p1"][0]["edit_class"] == "RETRIEVAL_AUGMENTED"
    assert result["p1"][0]["retrieval_query"] == "计算机专业 2025 年平均薪资"


def test_needs_editorial_paragraph_returns_editorial():
    """测试需要编辑的段落返回 EDITORIAL。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor="课程设置合理",
                scope_description="补充课程设置详细说明",
                rewrite_instruction="扩展课程设置的具体内容",
                retrieval_query=None,
                advantages=None,
                disadvantages="表述过于笼统",
                rewrite_direction="增加细节描述",
                retrieval_direction=None,
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "课程设置合理。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert result["p1"][0]["edit_class"] == "EDITORIAL"
    assert result["p1"][0]["retrieval_query"] is None


def test_arithmetic_error_paragraph_triggers_correction():
    """测试算术错误段落触发纠正。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor="总学分 150 分",
                scope_description="纠正学分计算错误",
                rewrite_instruction="修正为正确的总学分 160 分",
                retrieval_query=None,
                advantages=None,
                disadvantages="计算错误",
                rewrite_direction="数据纠正",
                retrieval_direction=None,
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    arithmetic_errors = {"p1": {"error": "总学分计算错误：实际 160，声称 150"}}

    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "总学分 150 分。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors=arithmetic_errors,
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert result["p1"][0]["edit_class"] == "EDITORIAL"
    assert "总学分" in result["p1"][0]["original_anchor"]


# --------------------------------------------------------------------------- #
# original_anchor 存在性测试
# --------------------------------------------------------------------------- #


def test_original_anchor_exists_in_paragraph(caplog):
    """测试 original_anchor 在原文中存在时不报 warning。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor="平均薪资",
                scope_description="更新薪资数据",
                rewrite_instruction="更新为最新薪资",
                retrieval_query=None,
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "平均薪资 5000 元。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    # 不应有 warning
    assert "original_anchor" not in caplog.text


def test_original_anchor_not_exists_logs_warning(caplog):
    """测试 original_anchor 不在原文中时记录 warning。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor="不存在的锚点",
                scope_description="测试锚点",
                rewrite_instruction="测试",
                retrieval_query=None,
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            )
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "真实的段落内容。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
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


def test_hallucinated_scenario_id_filtered_with_warning(caplog):
    """测试幻觉 scenario ID 被过滤并记录 warning。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="RETRIEVAL_AUGMENTED",
                original_anchor="薪资数据",
                scope_description="检索薪资",
                rewrite_instruction="更新薪资",
                retrieval_query="参考 sr_valid_001 和 sr_hallucinated_999 的数据",
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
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
        arithmetic_errors={},
        valid_prefetch_ids=valid_prefetch_ids,
        llm_client=llm_client,
        max_workers=1,
    )

    # 应该记录 ID 防幻觉 warning
    assert "幻觉 ID" in caplog.text or "hallucinated" in caplog.text.lower()


# --------------------------------------------------------------------------- #
# 多 edit_point 测试
# --------------------------------------------------------------------------- #


def test_multiple_edit_points_per_paragraph():
    """测试单个段落返回多个 edit_point。"""
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor="课程设置",
                scope_description="补充课程设置详情",
                rewrite_instruction="详细描述课程设置",
                retrieval_query=None,
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            ),
            EditPoint(
                paragraph_id="p1",
                edit_class="RETRIEVAL_AUGMENTED",
                original_anchor="就业率",
                scope_description="更新就业率数据",
                rewrite_instruction="更新为最新就业率",
                retrieval_query="2025 年就业率",
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            ),
            EditPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor="师资力量",
                scope_description="补充师资信息",
                rewrite_instruction="详细描述师资队伍",
                retrieval_query=None,
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            ),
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
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    assert len(result["p1"]) == 3
    assert result["p1"][0]["edit_class"] == "EDITORIAL"
    assert result["p1"][1]["edit_class"] == "RETRIEVAL_AUGMENTED"
    assert result["p1"][2]["edit_class"] == "EDITORIAL"


def test_max_edit_points_truncation(caplog):
    """测试超过 MAX_EDIT_POINTS_PER_PARAGRAPH 时截断。"""
    # 生成 7 个 edit_point（超过上限 5）
    edit_points_map = {
        "p1": [
            EditPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor=f"锚点{i}",
                scope_description=f"编辑{i}",
                rewrite_instruction=f"改写{i}",
                retrieval_query=None,
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            )
            for i in range(7)
        ]
    }

    llm_client = StubParagraphPlannerLlmClient(edit_points_map)
    result = plan_paragraphs(
        paragraph_records=[_make_paragraph_record("p1", "测试内容。")],
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=llm_client,
        max_workers=1,
    )

    # 应该截断为 5 个
    assert len(result["p1"]) == 5
    assert "超过上限" in caplog.text


# --------------------------------------------------------------------------- #
# 参数传递测试
# --------------------------------------------------------------------------- #


def test_llm_client_receives_correct_parameters():
    """测试 LLM client 收到正确的参数。"""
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
    structured_snapshots = [
        _make_structured_snapshot("scenario_4", "sr_test_001", "就业数据")
    ]
    arithmetic_errors = {"p1": {"error": "测试错误"}}
    valid_prefetch_ids = frozenset(["sr_test_001"])

    llm_client = StubParagraphPlannerLlmClient()
    plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=argument_tree,
        document_summary=document_summary,
        structured_snapshots=structured_snapshots,
        arithmetic_errors=arithmetic_errors,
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
    assert "测试错误" in args["arithmetic_errors"]
    assert args["valid_prefetch_ids"] == valid_prefetch_ids
    assert args["max_edit_points"] == 5


# --------------------------------------------------------------------------- #
# 并发测试
# --------------------------------------------------------------------------- #


def test_concurrent_processing():
    """测试并发处理多个段落。"""
    paragraph_records = [_make_paragraph_record(f"p{i}", f"内容{i}") for i in range(10)]

    llm_client = StubParagraphPlannerLlmClient()
    result = plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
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
    result = plan_paragraphs(
        paragraph_records=paragraph_records,
        argument_tree=[],
        document_summary="文档摘要",
        structured_snapshots=[],
        arithmetic_errors={},
        valid_prefetch_ids=frozenset(),
        llm_client=FailingLlmClient(),
        max_workers=1,
    )

    # 应该返回防御性 KEEP
    assert result["p1"][0]["edit_class"] == "KEEP"
    assert "段落规划失败" in result["p1"][0]["scope_description"]
    assert "failed" in caplog.text


def test_prefetch_data_rendered_from_channel_dicts():
    """channel 中的快照是 dict（model_dump 序列化），渲染结果与模型输入一致。

    锁定流水线真实形状：``structured_snapshots`` channel 类型为
    ``list[dict[str, object]]``，planner 不得对其做属性访问。
    """
    snapshot = _make_structured_snapshot("scenario_4", "sr_001", "就业数据")
    dict_snapshot = snapshot.model_dump(mode="json")

    for snapshots in ([snapshot], [dict_snapshot]):
        llm_client = StubParagraphPlannerLlmClient()
        plan_paragraphs(
            paragraph_records=[_make_paragraph_record("p1", "内容")],
            argument_tree=[],
            document_summary="文档摘要",
            structured_snapshots=snapshots,
            arithmetic_errors={},
            valid_prefetch_ids=frozenset(),
            llm_client=llm_client,
            max_workers=1,
        )
        prefetch_data = llm_client.last_call_args["prefetch_data"]
        assert "[scenario_4] 就业数据" in prefetch_data
        assert "ID: sr_001" in prefetch_data
        assert "测试数据" in prefetch_data

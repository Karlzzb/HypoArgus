"""集成测试：issue #24 — 流水线跑完后 ``state["paragraph_edit_points"]`` 按段正确填充。

用全套桩智能体（``Orchestrator()`` + ``default_pipeline``）跑一次完整流水线，
断言 ``document_summarize → paragraph_planner → parallel_retrieval → credibility_judge``
链路的 state channel 端到端 wiring：

- ``document_summary`` 为非空字符串；
- ``paragraph_edit_points`` 覆盖每个段落、每段为非空 EditPoint 列表
  （形状对齐 :class:`planner_model.EditPoint`）；
- ``credibility_judgments`` 覆盖每个段落（形状对齐
  :class:`planner_model.ParagraphCredibilityJudgment`），且每段的
  ``edit_point_judgments`` 与该段 EditPoint 一一对应。

单测级覆盖见 ``test_document_summarize.py`` / ``test_paragraph_planner.py`` /
``test_credibility_judge.py``；本文件只验端到端 wiring，不验 LLM 行为。
"""

from __future__ import annotations

from typing import Any

import pytest

from domain import DEFAULT_SESSION_CONTEXT
from planner_model import EditPoint, EditPointJudgment, ParagraphCredibilityJudgment
from runtime.orchestrator import Orchestrator

# markdown 节段文档：前言（"0"）+ 两个 ``##`` 顶层节段（"1" / "2"），
# 保证 paragraph_list 有多段、per-paragraph 断言非平凡。
_DOC = (
    "# 培养方案修订稿\n"
    "\n"
    "前言：本次修订聚焦培养目标与课程设置。\n"
    "\n"
    "## 一、培养目标\n"
    "\n"
    "本专业培养具备扎实理论基础与实践能力的复合型人才。\n"
    "\n"
    "## 二、课程设置\n"
    "\n"
    "课程体系包含通识课程、专业课程与实践环节三部分。\n"
)

_EDIT_POINT_KEYS = set(EditPoint.__annotations__)
_EDIT_POINT_JUDGMENT_KEYS = set(EditPointJudgment.__annotations__)
_PARAGRAPH_JUDGMENT_KEYS = set(ParagraphCredibilityJudgment.__annotations__)


@pytest.fixture(scope="module")
def pipeline_state() -> dict[str, Any]:
    """跑一次完整 stub 流水线，返回终态 state（全 channel）。"""

    orchestrator = Orchestrator()
    return orchestrator.graph.invoke(
        {
            "original_doc": _DOC.encode("utf-8"),
            "session_context": DEFAULT_SESSION_CONTEXT,
        }
    )


def test_document_summary_populated(pipeline_state: dict[str, Any]) -> None:
    """document_summarize 节点产出非空文档摘要（供 paragraph_planner 消费）。"""

    summary = pipeline_state["document_summary"]
    assert isinstance(summary, str)
    assert summary.strip()


def test_paragraph_edit_points_populated_per_paragraph(
    pipeline_state: dict[str, Any],
) -> None:
    """paragraph_planner 节点为每个段落填充非空 EditPoint 列表。"""

    paragraph_ids = [r.paragraph_id for r in pipeline_state["paragraph_list"]]
    assert len(paragraph_ids) >= 2

    edit_points = pipeline_state["paragraph_edit_points"]
    assert isinstance(edit_points, dict)
    assert set(edit_points) == set(paragraph_ids)

    for paragraph_id in paragraph_ids:
        points = edit_points[paragraph_id]
        assert isinstance(points, list)
        assert points, f"段落 {paragraph_id} 的 EditPoint 列表为空"
        for point in points:
            assert isinstance(point, dict)
            assert set(point) <= _EDIT_POINT_KEYS
            assert point["paragraph_id"] == paragraph_id
            assert point["edit_class"] in {"KEEP", "EDITORIAL", "RETRIEVAL_AUGMENTED"}
            assert isinstance(point["scope_description"], str)
            assert point["scope_description"].strip()


def test_credibility_judgments_populated_per_paragraph(
    pipeline_state: dict[str, Any],
) -> None:
    """credibility_judge 节点为每个段落填充判断，且与该段 EditPoint 一一对应。"""

    paragraph_ids = [r.paragraph_id for r in pipeline_state["paragraph_list"]]
    edit_points = pipeline_state["paragraph_edit_points"]
    judgments = pipeline_state["credibility_judgments"]

    assert isinstance(judgments, dict)
    assert set(judgments) == set(paragraph_ids)

    for paragraph_id in paragraph_ids:
        judgment = judgments[paragraph_id]
        assert isinstance(judgment, dict)
        assert set(judgment) <= _PARAGRAPH_JUDGMENT_KEYS
        assert judgment["paragraph_id"] == paragraph_id
        assert judgment["paragraph_credibility"] in {"credible", "doubtful", "error"}

        point_judgments = judgment["edit_point_judgments"]
        assert len(point_judgments) == len(edit_points[paragraph_id])
        assert {pj["edit_point_index"] for pj in point_judgments} == set(
            range(len(edit_points[paragraph_id]))
        )
        for point_judgment in point_judgments:
            assert set(point_judgment) <= _EDIT_POINT_JUDGMENT_KEYS
            assert point_judgment["rewrite_signal"] in {"KEEP", "REWRITE"}
            assert isinstance(point_judgment["rewrite_reason"], str)
            assert point_judgment["rewrite_reason"].strip()


def test_stub_pipeline_final_document_byte_identical(
    pipeline_state: dict[str, Any],
) -> None:
    """桩路径 tracer bullet 承诺：无采纳改动 → 终稿逐字节等于原文。"""

    assert pipeline_state["final_document"] == _DOC.encode("utf-8")


def test_stub_pipeline_no_swallowed_errors(pipeline_state: dict[str, Any]) -> None:
    """全程无节点异常被 ``_guarded`` 吞入 ``errors``（含 hitl2 桩签名一致性）。"""

    assert pipeline_state["errors"] == []

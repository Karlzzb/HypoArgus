"""测试 internal_arithmetic_check 节点（issue #29）。

单测锁定纯函数 :func:`check_internal_arithmetic` 的收敛语义与 planner 渲染；
集成测试锁定 ``hitl1 →（document_summarize ∥ internal_arithmetic_check）→
structured_prefetch → paragraph_planner`` 链路的 channel wiring：含算术不一致的
文档跑完整流水线后，``state["arithmetic_errors"]`` 携带该段错误详情，且注入的
planner 真实收到。
"""

from __future__ import annotations

from typing import Any

from agents.assembly import create_stub_agents
from agents.paragraph_planner.agent import _render_arithmetic_error
from agents.verification import check_internal_arithmetic
from domain import DEFAULT_SESSION_CONTEXT, ParagraphRecord
from runtime.orchestrator import Orchestrator

# --------------------------------------------------------------------------- #
# 纯函数单测
# --------------------------------------------------------------------------- #


def _record(paragraph_id: str, content: str) -> ParagraphRecord:
    return ParagraphRecord(
        paragraph_id=paragraph_id,
        summary="",
        original_content=content,
        argument_tree_ids=[],
    )


def test_inconsistent_natural_language_total_produces_error_entry() -> None:
    """分项加总与文内合计不一致 → 产错误条目，含渲染所需全部字段。"""

    record = _record("p0001", "课程设置包含通识课 3门、专业课 3门、实践课 6门，合计19门。")
    errors = check_internal_arithmetic([record])

    assert set(errors) == {"p0001"}
    error = errors["p0001"]
    assert error["status"] == "INCONSISTENT"
    assert error["expression"] == "3 + 3 + 6"
    assert error["expected"] == "12"
    assert error["observed"] == "19"
    assert error["unit"] == "门"
    assert error["reason"]


def test_consistent_paragraph_produces_no_entry() -> None:
    """分项加总与文内合计一致 → 不产条目。"""

    record = _record("p0001", "课程设置包含通识课 3门、专业课 3门、实践课 6门，合计12门。")
    assert check_internal_arithmetic([record]) == {}


def test_uncomputable_paragraph_produces_no_entry() -> None:
    """缺少可唯一确定的分项 / 合计 → UNCOMPUTABLE 不产条目（非错误）。"""

    record = _record("p0001", "本专业培养具备扎实理论基础的复合型人才。")
    assert check_internal_arithmetic([record]) == {}


def test_empty_paragraph_list_produces_empty_mapping() -> None:
    assert check_internal_arithmetic([]) == {}


def test_mixed_paragraphs_only_inconsistent_collected() -> None:
    """多段混合：仅 INCONSISTENT 段收敛进 channel。"""

    records = [
        _record("p0001", "课程设置包含通识课 3门、专业课 3门、实践课 6门，合计19门。"),
        _record("p0002", "课程设置包含通识课 3门、专业课 3门、实践课 6门，合计12门。"),
        _record("p0003", "本专业培养具备扎实理论基础的复合型人才。"),
    ]
    errors = check_internal_arithmetic(records)
    assert set(errors) == {"p0001"}


# --------------------------------------------------------------------------- #
# planner 渲染单测
# --------------------------------------------------------------------------- #


def test_render_arithmetic_error_none() -> None:
    """无错误段（channel 缺失）→ 渲染「无算术错误」，行为与上线前一致。"""

    assert _render_arithmetic_error(None) == "（无算术错误）"


def test_render_arithmetic_error_details() -> None:
    """已知形状 → 渲染算式 / 期望值 / 实际值等错误详情。"""

    error = {
        "status": "INCONSISTENT",
        "expression": "3 + 3 + 6",
        "expected": "12",
        "observed": "19",
        "unit": "门",
        "reason": "文内分项加总为12门，与列示合计19门不一致",
    }
    rendered = _render_arithmetic_error(error)
    assert "算术错误" in rendered
    assert "3 + 3 + 6" in rendered
    assert "12门" in rendered
    assert "19门" in rendered


def test_render_arithmetic_error_unknown_shape_fallback() -> None:
    """未知形状 → 回退通用渲染（不抛错）。"""

    rendered = _render_arithmetic_error({"foo": "bar"})
    assert rendered.startswith("算术错误")


# --------------------------------------------------------------------------- #
# 集成测试：channel wiring + planner 真实消费
# --------------------------------------------------------------------------- #

# 第二节段含自然语言算术不一致（3 + 3 + 6 = 12 ≠ 19）。
_DOC_INCONSISTENT = (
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
    "课程设置包含通识课 3门、专业课 3门、实践课 6门，合计19门。\n"
)

_DOC_CONSISTENT = (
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
    "课程设置包含通识课 3门、专业课 3门、实践课 6门，合计12门。\n"
)


def _run_pipeline(
    doc: str,
    agents: Any | None = None,
) -> dict[str, Any]:
    orchestrator = Orchestrator(agents=agents)
    return orchestrator.graph.invoke(
        {
            "original_doc": doc.encode("utf-8"),
            "session_context": DEFAULT_SESSION_CONTEXT,
        }
    )


def test_pipeline_populates_arithmetic_errors_channel() -> None:
    """含算术不一致的文档跑完整 stub 流水线 → channel 携带该段错误详情。"""

    state = _run_pipeline(_DOC_INCONSISTENT)

    arithmetic_errors = state["arithmetic_errors"]
    assert isinstance(arithmetic_errors, dict)
    assert len(arithmetic_errors) == 1
    paragraph_id = next(iter(arithmetic_errors))
    error = arithmetic_errors[paragraph_id]
    assert error["status"] == "INCONSISTENT"
    assert error["expected"] == "12"
    assert error["observed"] == "19"

    # 错误段落确为「课程设置」段
    paragraph = next(
        r for r in state["paragraph_list"] if r.paragraph_id == paragraph_id
    )
    assert "合计19门" in paragraph.original_content

    # 新节点无异常被吞入 errors
    assert state["errors"] == []


def test_pipeline_consistent_doc_leaves_channel_empty() -> None:
    """无算术不一致的文档 → channel 为空（无错误段行为不变）。"""

    state = _run_pipeline(_DOC_CONSISTENT)
    assert state["arithmetic_errors"] == {}
    assert state["errors"] == []


def test_paragraph_planner_receives_real_arithmetic_errors() -> None:
    """注入捕获型 planner：生产路径下 planner 收到真实的算术错误输入。

    验证 ``arithmetic_errors`` channel → ``agents.paragraph_planner`` 的 wiring，
    而非桩路径的优雅降级空映射。
    """

    captured: dict[str, Any] = {}
    agents = create_stub_agents()
    stub_planner = agents.paragraph_planner

    def capturing_planner(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return stub_planner(**kwargs)  # type: ignore[misc]

    agents.paragraph_planner = capturing_planner  # type: ignore[assignment]

    state = _run_pipeline(_DOC_INCONSISTENT, agents=agents)

    arithmetic_errors = captured["arithmetic_errors"]
    assert isinstance(arithmetic_errors, dict)
    assert len(arithmetic_errors) == 1
    error = next(iter(arithmetic_errors.values()))
    assert error["status"] == "INCONSISTENT"
    assert error["expression"] == "3 + 3 + 6"

    # planner 仍正常产出（捕获包装不改变行为）
    paragraph_ids = [r.paragraph_id for r in state["paragraph_list"]]
    assert set(state["paragraph_edit_points"]) == set(paragraph_ids)

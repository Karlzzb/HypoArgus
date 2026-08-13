"""测试 internal_arithmetic_check 节点（issue #29 / #34）。

issue #34 算术权责倒置后，核验分两条通道：

1. **LLM 发现通道（主）**：planner LLM 上报疑似算术声明（``ArithmeticClaim``），
   本模块经 :func:`adjudicate_suspected_claim` 确定性重算裁决；
2. **关键词触发探测器（独立信号，保留）**：盲扫「合计/总计/总学分」类模式。

单测锁定纯函数 :func:`check_internal_arithmetic` / :func:`adjudicate_suspected_claim`
的裁决语义与渲染；集成测试锁定 ``paragraph_planner → internal_arithmetic_check →
credibility_judge`` 链路的 channel wiring：含算术不一致的文档跑完整流水线后，
``state["arithmetic_errors"]`` 携带该段错误详情，且注入的 judge 真实收到。
"""

from __future__ import annotations

from typing import Any

from agents.assembly import create_stub_agents
from agents.verification import (
    InternalCalculationStatus,
    adjudicate_suspected_claim,
    check_internal_arithmetic,
    render_arithmetic_error,
)
from domain import DEFAULT_SESSION_CONTEXT, ParagraphRecord
from planner_model import ArithmeticClaim, ParagraphPlans
from runtime.orchestrator import Orchestrator

# --------------------------------------------------------------------------- #
# 纯函数单测（关键词触发探测器通道）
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
# LLM 发现通道单测：adjudicate_suspected_claim（issue #34）
# --------------------------------------------------------------------------- #


def test_adjudicate_total_claim_inconsistent_credit_case() -> None:
    """「共X学分」案例：分项 4.5 + 7.5 = 12 ≠ 声称 6 → INCONSISTENT。"""

    claim = ArithmeticClaim(
        paragraph_id="p0001",
        items=["实践教学 4.5学分", "顶岗实习 7.5学分"],
        claimed_total="共6学分",
        source_excerpt="实践教学 4.5学分、顶岗实习 7.5学分，共6学分。",
    )
    result = adjudicate_suspected_claim(claim)

    assert result.status is InternalCalculationStatus.INCONSISTENT
    assert result.expected_value == 12.0
    assert result.observed_value == 6.0
    assert result.unit == "学分"
    assert result.paragraph_id == "p0001"


def test_adjudicate_total_claim_consistent() -> None:
    """分项加总与声称合计一致 → CONSISTENT（不产错误条目）。"""

    claim = ArithmeticClaim(
        paragraph_id="p0001",
        items=["通识课 3门", "专业课 3门", "实践课 6门"],
        claimed_total="合计12门",
        source_excerpt="课程设置包含通识课 3门、专业课 3门、实践课 6门，合计12门。",
    )
    result = adjudicate_suspected_claim(claim)
    assert result.status is InternalCalculationStatus.CONSISTENT


def test_adjudicate_share_claim_inconsistent() -> None:
    """占比声明：分项合计 / 基数 ≠ 声称占比 → INCONSISTENT。"""

    claim = ArithmeticClaim(
        paragraph_id="p0001",
        items=["实践环节 40学时"],
        claimed_share="占比50%",
        share_basis="总学时 100学时",
        source_excerpt="实践环节 40学时，占总学时 100学时 的50%。",
    )
    result = adjudicate_suspected_claim(claim)

    assert result.status is InternalCalculationStatus.INCONSISTENT
    assert result.expected_value == 40.0
    assert result.observed_value == 50.0


def test_adjudicate_share_claim_consistent() -> None:
    claim = ArithmeticClaim(
        paragraph_id="p0001",
        items=["实践环节 50学时"],
        claimed_share="占比50%",
        share_basis="总学时 100学时",
        source_excerpt="实践环节 50学时，占总学时 100学时 的50%。",
    )
    assert adjudicate_suspected_claim(claim).status is InternalCalculationStatus.CONSISTENT


def test_adjudicate_uncomputable_when_numbers_missing() -> None:
    """数字无法解析（分项不足两项 / 声称无数值）→ UNCOMPUTABLE，不产错误。"""

    claim = ArithmeticClaim(
        paragraph_id="p0001",
        items=["实践环节若干学时"],
        claimed_total="共若干学时",
        source_excerpt="实践环节若干学时，共若干学时。",
    )
    assert (
        adjudicate_suspected_claim(claim).status
        is InternalCalculationStatus.UNCOMPUTABLE
    )


def test_llm_claim_channel_adjudicated_and_preferred() -> None:
    """check_internal_arithmetic：LLM 声明通道裁决为 INCONSISTENT 即收敛。"""

    record = _record(
        "p0001", "实践教学 4.5学分、顶岗实习 7.5学分，共6学分。"
    )
    claims = {
        "p0001": [
            ArithmeticClaim(
                paragraph_id="p0001",
                items=["实践教学 4.5学分", "顶岗实习 7.5学分"],
                claimed_total="共6学分",
                source_excerpt="实践教学 4.5学分、顶岗实习 7.5学分，共6学分。",
            )
        ]
    }
    errors = check_internal_arithmetic([record], suspected_claims=claims)

    assert set(errors) == {"p0001"}
    error = errors["p0001"]
    assert error["status"] == "INCONSISTENT"
    assert error["expected"] == "12"
    assert error["observed"] == "6"
    assert error["unit"] == "学分"


def test_llm_claim_consistent_does_not_suppress_keyword_channel() -> None:
    """LLM 声明裁决 CONSISTENT 但关键词探测器发现另一处不一致 → 仍收敛。"""

    record = _record("p0001", "通识课 3门、专业课 3门、实践课 6门，合计19门。")
    claims = {
        "p0001": [
            ArithmeticClaim(
                paragraph_id="p0001",
                items=["通识课 3门", "专业课 3门", "实践课 6门"],
                claimed_total="共12门",
                source_excerpt="通识课 3门、专业课 3门、实践课 6门，共12门。",
            )
        ]
    }
    errors = check_internal_arithmetic([record], suspected_claims=claims)
    assert set(errors) == {"p0001"}
    assert errors["p0001"]["observed"] == "19"


# --------------------------------------------------------------------------- #
# 渲染单测
# --------------------------------------------------------------------------- #


def test_render_arithmetic_error_none() -> None:
    """无错误段（channel 缺失）→ 渲染「无算术错误」，行为与上线前一致。"""

    assert render_arithmetic_error(None) == "（无算术错误）"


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
    rendered = render_arithmetic_error(error)
    assert "算术错误" in rendered
    assert "3 + 3 + 6" in rendered
    assert "12门" in rendered
    assert "19门" in rendered


def test_render_arithmetic_error_unknown_shape_fallback() -> None:
    """未知形状 → 回退通用渲染（不抛错）。"""

    rendered = render_arithmetic_error({"foo": "bar"})
    assert rendered.startswith("算术错误")


# --------------------------------------------------------------------------- #
# 集成测试：channel wiring + judge 真实消费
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


def test_credibility_judge_receives_real_arithmetic_errors() -> None:
    """注入捕获型 judge：生产路径下 judge 收到真实的算术错误输入。

    issue #34 后 ``arithmetic_errors`` 在 planner 之后裁决、供 judge / rewrite
    可见；验证 ``arithmetic_errors`` channel → ``agents.credibility_judge`` 的
    wiring，而非桩路径的优雅降级空映射。
    """

    captured: dict[str, Any] = {}
    agents = create_stub_agents()
    stub_judge = agents.credibility_judge

    def capturing_judge(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return stub_judge(**kwargs)  # type: ignore[misc]

    agents.credibility_judge = capturing_judge  # type: ignore[assignment]

    state = _run_pipeline(_DOC_INCONSISTENT, agents=agents)

    arithmetic_errors = captured["arithmetic_errors"]
    assert isinstance(arithmetic_errors, dict)
    assert len(arithmetic_errors) == 1
    error = next(iter(arithmetic_errors.values()))
    assert error["status"] == "INCONSISTENT"
    assert error["expression"] == "3 + 3 + 6"

    # judge 仍正常产出（捕获包装不改变行为）
    assert state["credibility_judgments"]


def test_planner_reported_claim_flows_to_arithmetic_errors() -> None:
    """「共X学分」端到端：planner 上报疑似声明 → 确定性裁决进 channel → judge 可见。

    验证 issue #34 算术权责倒置的完整链路：
    ``paragraph_arithmetic_claims`` channel → internal_arithmetic_check 裁决 →
    ``arithmetic_errors`` channel → credibility_judge 输入。
    """

    agents = create_stub_agents()

    def claiming_planner(**kwargs: Any) -> ParagraphPlans:
        records: list[ParagraphRecord] = kwargs["paragraph_records"]
        target = next(r for r in records if "合计19门" in r.original_content)
        base = ParagraphPlans(
            edit_points={},
            suspected_arithmetic_claims={
                target.paragraph_id: [
                    ArithmeticClaim(
                        paragraph_id=target.paragraph_id,
                        items=["通识课 3门", "专业课 3门", "实践课 6门"],
                        claimed_total="合计19门",
                        source_excerpt="课程设置包含通识课 3门、专业课 3门、实践课 6门，合计19门。",
                    )
                ]
            },
        )
        from planner_model import KeepPoint

        base["edit_points"] = {
            r.paragraph_id: [
                KeepPoint(
                    paragraph_id=r.paragraph_id,
                    edit_class="KEEP",
                    scope_description="桩实现，保持原文",
                )
            ]
            for r in records
            if not r.is_structural
        }
        return base

    captured: dict[str, Any] = {}
    stub_judge = agents.credibility_judge

    def capturing_judge(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return stub_judge(**kwargs)  # type: ignore[misc]

    agents.paragraph_planner = claiming_planner  # type: ignore[assignment]
    agents.credibility_judge = capturing_judge  # type: ignore[assignment]

    state = _run_pipeline(_DOC_INCONSISTENT, agents=agents)

    # planner 上报的声明经确定性裁决进 channel
    arithmetic_errors = state["arithmetic_errors"]
    assert len(arithmetic_errors) == 1
    error = next(iter(arithmetic_errors.values()))
    assert error["status"] == "INCONSISTENT"
    assert error["expected"] == "12"
    assert error["observed"] == "19"

    # judge 真实收到裁决结果
    assert captured["arithmetic_errors"] == arithmetic_errors
    assert state["errors"] == []

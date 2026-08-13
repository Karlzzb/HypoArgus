"""回归测试(issue #21 重构链路):edit_point 新管线的 job 必须可投影为公开结果。

Bug 背景(生产 trace 83cc2b39 确认,job 以 JOB_FAILED 告终):
issue #27 的 edit_point 改写路径是 paragraph-planner 新管线唯一的
rewrite 生产者,但它产出的 ``RewriteMetadata`` 违反了 projector 契约:

1. ``rewrite_type="EDIT_POINT_DRIVEN"`` —— 内部标签被写进公共词表字段,
   ``RewriteType(...)`` 强转抛出
   ``ValueError: 'EDIT_POINT_DRIVEN' is not a valid RewriteType``;
2. ``hypothesis_ids=[]`` 且 state 的 ``hypotheses`` channel 随 issue #28
   清空 —— 新模型 job 根本不存在 Hypothesis 记录,投影器的追溯性守卫
   (project 与 validate_result_integrity 两处)必然拒绝整条 job。

修复契约:
- 新模型 job(state 无任何 Hypothesis 记录)的实质修订以段落裁决为追溯
  锚点,``hypothesis_id=None``(公开 API 契约本就允许 null),诊断由
  PARAGRAPH_JUDGMENT 兜底循环生成;
- 已在野的旧标签 ``EDIT_POINT_DRIVEN`` 按证据形态归一化为公共词表
  (有来源 → EVIDENCE_BACKED,无来源 → JUDGMENT_DRIVEN),使已持久化的
  失败 job state 也能投影;
- 生产端修复后发公共词表的 metadata 同样必须投影成功。
"""

from __future__ import annotations

import pytest

from api_layer.result_projector import (
    DiagnosisResultProjector,
    ResultProjectionError,
)
from api_layer.talent_models import RewriteType
from domain import ProgramContext

_ORIGINAL_0 = "课程设置包括若干模块。学生应完成规定学分。"
_REWRITTEN_0 = "课程设置包括若干模块,每个模块附有简短描述。学生应完成规定学分。"
_ORIGINAL_1 = "本方案自 2026 级起施行。"
_SOURCE_ID = "web-aaa111bbb222"


def _new_model_state(metadata_rewrite_type: str) -> dict:
    """构造 paragraph-planner 新管线的最小投影输入(无任何旧模型 channel)。"""
    return {
        "paragraph_list": [
            {
                "paragraph_id": "0",
                "summary": "课程设置",
                "original_content": _ORIGINAL_0,
            },
            {
                "paragraph_id": "1",
                "summary": "施行日期",
                "original_content": _ORIGINAL_1,
            },
        ],
        "argument_tree": [],
        "judgment_decisions": {
            "0": {
                "paragraph_id": "0",
                "rewrite_type": "EVIDENCE_ENHANCEMENT",
                "diagnosis_title": "模块描述缺失",
                "diagnosis_content": "课程设置段落缺少各模块的教学目标描述。",
                "revision_reason_plan": "为每个课程模块补充简短描述。",
                "revision_basis": "依据检索到的课程方案规范要求。",
                "reason": "EDIT_POINT_DRIVEN",
                "basis": "edit_point改写",
                "confidence": 0.85,
                "source_ids": [_SOURCE_ID],
            },
            "1": {
                "paragraph_id": "1",
                "rewrite_type": None,
                "diagnosis_title": "表述合规",
                "diagnosis_content": "施行日期表述清晰,无需修改。",
                "confidence": 0.9,
            },
        },
        "ai_search_bundles": {
            "bundle-0": {
                "item_id": "bundle-0",
                "paragraph_id": "0",
                "query": "课程模块 教学目标 描述",
                "sources": [
                    {
                        "source_id": _SOURCE_ID,
                        "url": "https://example.edu.cn/curriculum",
                        "title": "课程方案编制规范",
                        "summary": "课程方案应为每个模块说明教学目标与学时安排。",
                    }
                ],
                "source_ids": [_SOURCE_ID],
            }
        },
        "proposed_rewrites": {"0": _REWRITTEN_0},
        "rewrite_metadata": {
            "0": {
                "paragraph_id": "0",
                "rewrite_type": metadata_rewrite_type,
                "diagnosis_title": "模块描述缺失",
                "diagnosis_content": "课程设置段落缺少各模块的教学目标描述。",
                "revision_reason_plan": "为每个课程模块补充简短描述。",
                "revision_basis": "依据检索到的课程方案规范要求。",
                "applied_change_summary": "改写 1 处锚点",
                "hypothesis_ids": [],
                "source_ids": [_SOURCE_ID],
                "search_rewrite_type": "EDIT_POINT",
                "direct_decision_source": "CREDIBILITY_JUDGE",
            }
        },
    }


def _project(state: dict):
    return DiagnosisResultProjector().project(
        job_id="job_repro",
        program_context=ProgramContext(),
        state=state,
    )


def test_projector_survives_legacy_edit_point_driven_label():
    """失败 job 的原样输入(EDIT_POINT_DRIVEN 标签)必须能投影,不再 ValueError。"""
    result = _project(_new_model_state("EDIT_POINT_DRIVEN"))

    assert len(result.revisions) == 1, (
        f"段落 0 的实质改写必须生成 revision,实际 revisions="
        f"{[r.paragraph_id for r in result.revisions]}"
    )
    revision = result.revisions[0]
    assert revision.paragraph_id == "0"
    assert revision.rewrite_type is RewriteType.EVIDENCE_BACKED, (
        "EDIT_POINT_DRIVEN 携带准入来源,应归一化为 EVIDENCE_BACKED,"
        f"实际:{revision.rewrite_type}"
    )
    assert revision.hypothesis_id is None, (
        "新管线无 Hypothesis 记录,修订应以段落裁决为追溯锚点(hypothesis_id=None),"
        f"实际:{revision.hypothesis_id!r}"
    )
    assert revision.source_ids == [_SOURCE_ID]

    diagnosis_by_paragraph = {d.paragraph_id: d for d in result.diagnoses}
    assert "0" in diagnosis_by_paragraph, "被改写段落必须保留可见诊断"
    assert "1" in diagnosis_by_paragraph, "KEEP 段落必须保留可见诊断"


def test_projector_projects_new_model_job_with_public_vocabulary():
    """生产端修复后发 EVIDENCE_BACKED 的 edit_point metadata 必须投影成功。"""
    result = _project(_new_model_state("EVIDENCE_BACKED"))

    assert len(result.revisions) == 1
    revision = result.revisions[0]
    assert revision.rewrite_type is RewriteType.EVIDENCE_BACKED
    assert revision.hypothesis_id is None
    assert revision.source_ids == [_SOURCE_ID]


_EDITORIAL_ORIGINAL = (
    "思政品格与理想信念素养实践、职场礼仪与行业规范素养实践、"
    "工匠精神与职业规划素养实践。共6学分。"
)
_EDITORIAL_REWRITTEN = (
    "思政品格与理想信念素养实践。\n"
    "职场礼仪与行业规范素养实践。\n"
    "工匠精神与职业规划素养实践。共6学分。"
)


def _editorial_punctuation_only_state(
    metadata_quality_status: str | None,
) -> dict:
    """构造「拆句式 EDITORIAL 改写」的最小投影输入。

    改写只动标点与换行(顿号枚举拆为独立短句),NFKC+剥标点归一化后
    与原文逐字相等 —— 即 job_c7bd1615 段落 4.1.2 的故障形态。
    ``metadata_quality_status=None`` 表示无 RewriteMetadata 的 legacy 数据。
    """
    state = _new_model_state("JUDGMENT_DRIVEN")
    state["paragraph_list"][0]["original_content"] = _EDITORIAL_ORIGINAL
    state["proposed_rewrites"] = {"0": _EDITORIAL_REWRITTEN}
    state["judgment_decisions"]["0"]["source_ids"] = []
    state["ai_search_bundles"] = {}
    if metadata_quality_status is None:
        state["rewrite_metadata"] = {}
    else:
        state["rewrite_metadata"]["0"].update(
            {
                "rewrite_type": "JUDGMENT_DRIVEN",
                "source_ids": [],
                "quality_status": metadata_quality_status,
                "quality_grade": "SUBSTANTIVE",
            }
        )
    return state


def test_projector_projects_editorial_punctuation_only_rewrite():
    """新管线质量门放行的拆句式改写,归一化相等也必须生成 revision。

    projector 的标点级跳过是给质量门上线前的旧持久化数据准备的防御,
    不得二次裁决新管线(质量门 PASSED)的合法 EDITORIAL 产出,
    否则零丢失检查必然把整条 job 打挂。
    """
    result = _project(_editorial_punctuation_only_state("PASSED"))

    assert len(result.revisions) == 1, (
        f"质量门放行的拆句式改写必须生成 revision,实际 revisions="
        f"{[r.paragraph_id for r in result.revisions]}"
    )
    revision = result.revisions[0]
    assert revision.paragraph_id == "0"
    assert revision.proposed_text == _EDITORIAL_REWRITTEN
    assert revision.rewrite_type is RewriteType.JUDGMENT_DRIVEN


def test_projector_still_rejects_legacy_punctuation_only_proposal():
    """无 metadata 的旧持久化标点级 proposal 仍被跳过,由零丢失检查显式失败。"""
    with pytest.raises(ResultProjectionError, match="零丢失"):
        _project(_editorial_punctuation_only_state(None))


def test_projector_still_rejects_quality_gate_failed_punctuation_only_proposal():
    """质量门未放行(quality_status 非 PASSED)的标点级 proposal 同样不得暴露。"""
    with pytest.raises(ResultProjectionError, match="零丢失"):
        _project(_editorial_punctuation_only_state("FAILED"))

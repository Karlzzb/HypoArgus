"""回归测试(issue #38):projector 终稿引用标记最后防线。

Bug 背景(trace ba688976 段 14.2 / issue37-replay 段 9 确认):
改写文本中的 ``[[id]]`` 引用标记全链路无任何「id ∈ 该段准入源集合」校验,
编造 id、错绑他段 id、单括号畸形形态都能直达终稿。

修复契约(下游兜底,与上游 #37 解耦):
- 准入集合与 credibility_judge 白名单同源就地推导:本段
  ``ai_search_bundles``(``bundle.paragraph_id == 本段``)的全部非黑名单
  ``source_id``;
- 严格形态 ``[[id]]``(无空白、双方括号,同 contract.CITATION_MARKER_RE)
  且 id ∈ 本段准入集合 → 逐字保留;
- 其余一切形似标记(id 编造/他段 id/单括号/空白变体/裸 id)→ 出仓前剥离,
  并计入 ``warnings``(数量 + 样本),trace 可查。
"""

from __future__ import annotations

import re

from api_layer.result_projector import DiagnosisResultProjector
from domain import ProgramContext

_ORIGINAL_0 = "课程设置包括若干模块。学生应完成规定学分。"
_ORIGINAL_1 = "本方案自 2026 级起施行。"

# 本段(bundle 归属段落 0)准入来源
_ADMITTED_ID = "web-aaa111bbb222"
# 全局存在但归属他段的来源(对段落 0 而言 ∉ 准入集合)
_OTHER_PARAGRAPH_ID = "web-bbb222ccc333"
# 任何 bundle 都不存在的编造 id
_FABRICATED_ID = "web-deadbeef9999"


def _state(proposed_text: str) -> dict:
    """构造新管线最小投影输入:段落 0 带改写,段落 1 KEEP。"""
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
                "source_ids": [_ADMITTED_ID],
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
                        "source_id": _ADMITTED_ID,
                        "url": "https://example.edu.cn/curriculum",
                        "title": "课程方案编制规范",
                        "summary": "课程方案应为每个模块说明教学目标与学时安排。",
                    }
                ],
                "source_ids": [_ADMITTED_ID],
            },
            "bundle-1": {
                "item_id": "bundle-1",
                "paragraph_id": "1",
                "query": "施行日期 规范",
                "sources": [
                    {
                        "source_id": _OTHER_PARAGRAPH_ID,
                        "url": "https://example.edu.cn/policy",
                        "title": "培养方案施行规范",
                        "summary": "培养方案应注明适用年级与施行日期。",
                    }
                ],
                "source_ids": [_OTHER_PARAGRAPH_ID],
            },
        },
        "proposed_rewrites": {"0": proposed_text},
        "rewrite_metadata": {
            "0": {
                "paragraph_id": "0",
                "rewrite_type": "EVIDENCE_BACKED",
                "diagnosis_title": "模块描述缺失",
                "diagnosis_content": "课程设置段落缺少各模块的教学目标描述。",
                "revision_reason_plan": "为每个课程模块补充简短描述。",
                "revision_basis": "依据检索到的课程方案规范要求。",
                "applied_change_summary": "改写 1 处锚点",
                "hypothesis_ids": [],
                "source_ids": [_ADMITTED_ID],
                "search_rewrite_type": "EDIT_POINT",
                "direct_decision_source": "CREDIBILITY_JUDGE",
            }
        },
    }


def _project(state: dict):
    return DiagnosisResultProjector().project(
        job_id="job_issue38",
        program_context=ProgramContext(),
        state=state,
    )


def _marker_warnings(result):
    return [
        warning
        for warning in result.warnings
        if warning.code == "ILLEGAL_CITATION_MARKER_STRIPPED"
    ]


def test_legal_marker_kept_verbatim():
    """合法标记(严格形态 + id ∈ 本段准入集合)不受影响,逐字保留。"""
    proposed = (
        "课程设置包括若干模块,每个模块附有简短描述"
        f"[[{_ADMITTED_ID}]]。学生应完成规定学分。"
    )
    result = _project(_state(proposed))

    assert len(result.revisions) == 1
    text = result.revisions[0].proposed_text
    assert f"[[{_ADMITTED_ID}]]" in text, f"合法标记必须逐字保留,实际:{text!r}"
    assert not _marker_warnings(result), "全合法标记不得产生剥离告警"


def test_fabricated_and_cross_paragraph_and_malformed_markers_stripped():
    """编造 id / 他段 id / 单括号畸形形态全部剥离,并计入 diagnostics。"""
    proposed = (
        "课程设置包括若干模块,每个模块附有简短描述"
        f"[[{_ADMITTED_ID}]]。"
        f"另据公开资料[[{_FABRICATED_ID}]]补充了教学要求,"
        f"并参考[{_ADMITTED_ID}]与[[{_OTHER_PARAGRAPH_ID}]]调整了表述。"
        "学生应完成规定学分。"
    )
    result = _project(_state(proposed))

    assert len(result.revisions) == 1
    text = result.revisions[0].proposed_text
    # 合法标记保留
    assert f"[[{_ADMITTED_ID}]]" in text
    # 编造 id / 他段 id 剥离
    assert _FABRICATED_ID not in text
    assert _OTHER_PARAGRAPH_ID not in text
    # 单括号畸形形态剥离(注意双方括号合法形态含子串 [id],须用边界断言)
    assert not re.search(
        rf"(?<!\[)\[{re.escape(_ADMITTED_ID)}\](?!\])", text
    ), f"单括号畸形形态必须剥离,实际:{text!r}"

    warnings = _marker_warnings(result)
    assert len(warnings) == 1, "剥离结果必须计入 warnings(trace 可查)"
    warning = warnings[0]
    assert warning.details.get("stripped_count") == 3, (
        f"编造/他段/畸形各 1 处,实际:{warning.details!r}"
    )
    assert warning.paragraph_ids == ["0"]
    samples = warning.details.get("stripped_samples") or []
    assert isinstance(samples, list) and len(samples) == 3
    assert any(_FABRICATED_ID in str(sample) for sample in samples)
    assert any(_OTHER_PARAGRAPH_ID in str(sample) for sample in samples)


def test_whitespace_variant_marker_stripped():
    """空白变体 ``[[ id ]]`` 属非法形态(严格契约无空白),即使 id 准入也剥离。"""
    proposed = (
        "课程设置包括若干模块,每个模块附有简短描述"
        f"[[ {_ADMITTED_ID} ]]。学生应完成规定学分。"
    )
    result = _project(_state(proposed))

    assert len(result.revisions) == 1
    text = result.revisions[0].proposed_text
    assert _ADMITTED_ID not in text, f"空白变体属非法形态,必须剥离,实际:{text!r}"
    warnings = _marker_warnings(result)
    assert len(warnings) == 1
    assert warnings[0].details.get("stripped_count") == 1


def test_unclosed_marker_stripped():
    """未闭合形态 ``[[web-xxx `` 不得从渔网网眼逃逸(收窄渔网曾引入的回归洞)。"""
    proposed = (
        "课程设置包括若干模块,每个模块附有简短描述"
        "[[" + _FABRICATED_ID + " 。学生应完成规定学分。"
    )
    result = _project(_state(proposed))

    assert len(result.revisions) == 1
    text = result.revisions[0].proposed_text
    assert _FABRICATED_ID not in text, f"未闭合标记必须剥离,实际:{text!r}"
    assert "[[" not in text, f"未闭合标记的残括号不得出仓,实际:{text!r}"
    warnings = _marker_warnings(result)
    assert len(warnings) == 1
    assert warnings[0].details.get("stripped_count") == 1

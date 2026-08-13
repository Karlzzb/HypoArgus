"""plan prompt 构造式规则契约测试（issue #37 任务#6）。

write 节点去 LLM 化后，plan 是唯一的散文生成点，prompt 必须把「融合」职责
讲清楚（两个指令变体：有/无外部证据）：

1. ``new_phrasing`` 必须是自带接缝的完整替换文本——执行器逐字替换
   ``original_span``，禁止「例如，…」式只有追加在原句后才成立的片段；
2. 多 entry 之间统筹指代/递进/衔接词（所有替换同时发生后仍然通顺）；
3. 整段改写（改写指令针对整段、无局部锚点）输出 ``original_span`` = 整段
   原文的 single entry。

约束：prompt 全中文、不含任务特定信息；write LLM 已下线，指令不得再把
正文生成职责指向「writer 节点」。
"""

from __future__ import annotations

import pytest

from agents.rewrite.plan_prompt import _plan_instructions

_BOTH_VARIANTS = [
    pytest.param(True, id="with_evidence"),
    pytest.param(False, id="no_evidence"),
]


@pytest.mark.parametrize("has_external_evidence", _BOTH_VARIANTS)
def test_new_phrasing_must_be_complete_seamless_replacement(has_external_evidence):
    instructions = _plan_instructions(has_external_evidence=has_external_evidence)
    assert "完整替换文本" in instructions
    # 「例如，…」式追加片段禁令
    assert "例如" in instructions and "追加" in instructions


@pytest.mark.parametrize("has_external_evidence", _BOTH_VARIANTS)
def test_multi_entry_coordination_rule(has_external_evidence):
    instructions = _plan_instructions(has_external_evidence=has_external_evidence)
    assert "统筹" in instructions
    assert "衔接" in instructions or "指代" in instructions


@pytest.mark.parametrize("has_external_evidence", _BOTH_VARIANTS)
def test_full_paragraph_rewrite_single_entry_rule(has_external_evidence):
    instructions = _plan_instructions(has_external_evidence=has_external_evidence)
    assert "整段" in instructions
    assert "original_span" in instructions
    assert "一条 entry" in instructions or "single entry" in instructions


@pytest.mark.parametrize("has_external_evidence", _BOTH_VARIANTS)
def test_instructions_no_longer_delegate_prose_to_writer(has_external_evidence):
    """write LLM 已下线：指令不得再把正文生成职责指向 writer 节点。"""
    instructions = _plan_instructions(has_external_evidence=has_external_evidence)
    assert "writer 节点" not in instructions

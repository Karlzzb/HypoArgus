"""issue #37：确定性 applier（write 节点去 LLM 化）公开接口行为契约测试。

只测 ``apply_rewrite_map`` 的公开行为：区间拼接语义、前置防御校验、
替换后内联断言（未覆盖区域逐字节保全 / HTML 表格标记计数平衡 / ``**`` 奇偶）。
测试 entry 一律 ``internal_arithmetic``（无需绑定证据、不带 ``[[id]]`` 标记），
与 issue #35 的外部引用绑定硬校验解耦。
"""

from __future__ import annotations

import pytest

from agents.rewrite.applier import ApplierAssertionError, apply_rewrite_map
from agents.rewrite_loop.contract import RewriteMap, RewriteMapEntry


def _entry(original_span: str, new_phrasing: str = "") -> RewriteMapEntry:
    """构造无外部证据绑定的测试 entry（internal_arithmetic 豁免绑定校验）。"""

    return RewriteMapEntry(
        original_span=original_span,
        defect="测试缺陷",
        action="替换",
        evidence_kind="internal_arithmetic",
        new_phrasing=new_phrasing,
    )


def _map(
    entries: list[RewriteMapEntry], *, honest_empty: bool = False
) -> RewriteMap:
    return RewriteMap(paragraph_id="p-1", entries=entries, honest_empty=honest_empty)


# --------------------------------------------------------------------------- #
# 正常路径：区间拼接语义
# --------------------------------------------------------------------------- #


def test_single_entry_replacement() -> None:
    original = "这是一段原文，需要修改。"
    result = apply_rewrite_map(original, _map([_entry("需要修改", "已完成修订")]))
    assert result == "这是一段原文，已完成修订。"


def test_multiple_entries_preserve_uncovered_regions() -> None:
    original = "开头保持原样。中间的甲处要改。尾部乙处也要改。"
    result = apply_rewrite_map(
        original,
        _map([_entry("甲处要改", "甲处已改"), _entry("乙处也要改", "乙处已改")]),
    )
    assert result == "开头保持原样。中间的甲处已改。尾部乙处已改。"


def test_full_paragraph_rewrite() -> None:
    original = "整段都是错的。"
    result = apply_rewrite_map(original, _map([_entry(original, "整段都已重写。")]))
    assert result == "整段都已重写。"


def test_uncovered_html_table_and_bold_preserved_byte_for_byte() -> None:
    original = "前导语。**关键词**<table><tr><td>a</td><td>b</td></tr></table>结尾处有错。"
    result = apply_rewrite_map(original, _map([_entry("结尾处有错", "结尾处已修正")]))
    assert result == "前导语。**关键词**<table><tr><td>a</td><td>b</td></tr></table>结尾处已修正。"


def test_empty_new_phrasing_is_legal_deletion() -> None:
    original = "他很明显地犯了错。"
    result = apply_rewrite_map(original, _map([_entry("很明显地", "")]))
    assert result == "他犯了错。"


# --------------------------------------------------------------------------- #
# 替换后内联断言：标记完整性
# --------------------------------------------------------------------------- #


def test_table_tag_count_imbalance_raises() -> None:
    # new_phrasing 删掉一处 </td>（生产 trace 中 write LLM 打烂表格的回归锁）
    original = "<table><tr><td>甲</td><td>乙</td></tr></table>"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(original, _map([_entry("<td>乙</td>", "<td>乙")]))


def test_extra_table_tag_added_raises() -> None:
    original = "<table><tr><td>甲</td><td>乙</td></tr></table>"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(original, _map([_entry("乙", "乙</td><td>丙")]))


def test_odd_bold_marker_count_raises() -> None:
    # 原文 ** 计数为偶数（4），new_phrasing 引入奇数 ** → 加粗断裂
    original = "他写了**加粗**的错句。"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(original, _map([_entry("错句", "错**句")]))


def test_bold_marker_parity_conserved_both_directions() -> None:
    # 奇偶守恒是双向的：原文已断裂（奇数 **）时，结果不得悄悄「修复」成偶数
    # ——奇偶变化本身即未声明的标记改动（生产事故 36→34 为成对删除，奇偶
    # 不变但已由未覆盖区域 diff 断言兜捕；此处锁奇偶守恒方向完备性）。
    original = "错句带有断裂的**标记。"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(original, _map([_entry("断裂的**标记", "断裂的标记")]))


def test_heading_marker_imbalance_raises() -> None:
    # 标题标记平衡：整段改写的新文本丢掉 ATX 标题行 → 打烂文档结构
    original = "# 一、专业概述\n\n本专业面向人工智能应用领域。"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(
            original, _map([_entry(original, "本专业面向人工智能应用领域，前景广阔。")])
        )


def test_heading_marker_preserved_passes() -> None:
    original = "# 一、专业概述\n\n本专业面向人工智能应用领域，表述有错。"
    result = apply_rewrite_map(
        original, _map([_entry("表述有错", "表述已修正")])
    )
    assert result == "# 一、专业概述\n\n本专业面向人工智能应用领域，表述已修正。"


# --------------------------------------------------------------------------- #
# 前置防御校验
# --------------------------------------------------------------------------- #


def test_span_not_found_raises() -> None:
    original = "这是一段原文。"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(original, _map([_entry("不存在的内容", "新内容")]))


def test_ambiguous_span_raises() -> None:
    original = "他重复了重复。"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(original, _map([_entry("重复", "重述")]))


def test_empty_span_raises() -> None:
    original = "这是一段原文。"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(original, _map([_entry("", "新内容")]))


def test_overlapping_spans_raise() -> None:
    original = "今天天气不错，适合出门。"
    with pytest.raises(ApplierAssertionError):
        apply_rewrite_map(
            original,
            _map([_entry("天气不错", "天气很好"), _entry("不错，适合", "好，适合")]),
        )


# --------------------------------------------------------------------------- #
# 诚实空逃逸阀
# --------------------------------------------------------------------------- #


def test_empty_entries_returns_original() -> None:
    original = "这是一段原文。"
    assert apply_rewrite_map(original, _map([])) == original


def test_honest_empty_returns_original() -> None:
    original = "这是一段原文。"
    assert apply_rewrite_map(original, _map([], honest_empty=True)) == original
    # honest_empty 短路优先：即使带了 entry 也直接回原文（调用方一般不会这么用）
    assert (
        apply_rewrite_map(original, _map([_entry("原文", "新文")], honest_empty=True))
        == original
    )

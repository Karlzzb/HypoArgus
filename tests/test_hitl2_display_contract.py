"""HITL-2 细粒度展示字段硬契约回归测试（issue #27 / #34）。

``EditPointReview`` 的展示字段名（``original_anchor`` / ``rewrite_instruction`` /
``scope_description`` / ``advantages`` / ``disadvantages`` / ``rewrite_direction`` /
``retrieval_direction`` 等）是 hitl2 前端展示的硬契约：issue #34 把 planner 输出
改为判别联合后，KEEP 点在类型层不再携带锚点/推理字段，本文件锁定：

1. 展示字段名集合不变（重命名/删字段会被本测试拦住）；
2. 判别联合三类点经 ``_build_edit_point_reviews`` 渲染不抛错：
   KEEP 行锚点/推理字段渲染为 ``None``，EDITORIAL / RETRIEVAL_AUGMENTED 行
   各字段原样呈现。
"""

from __future__ import annotations

from agents.hitl2.agent import _build_edit_point_reviews
from agents.hitl2.contract import EditPointReview
from planner_model import EditorialPoint, KeepPoint, RetrievalPoint

#: 展示字段名硬契约（issue #27 定义，#34 保持不变）。
_DISPLAY_FIELDS = {
    "edit_point_index",
    "edit_class",
    "original_anchor",
    "scope_description",
    "rewrite_instruction",
    "advantages",
    "disadvantages",
    "rewrite_direction",
    "retrieval_direction",
    "citation_quality",
    "rewrite_signal",
    "rewrite_reason",
    "refined_rewrite_instruction",
    "before_text",
    "after_text",
    "citations",
}


def test_edit_point_review_display_field_names_frozen() -> None:
    """EditPointReview 字段名集合逐字锁定（改名/删字段即红）。"""

    assert set(EditPointReview.model_fields) == _DISPLAY_FIELDS


def _judgment(n_points: int) -> dict[str, object]:
    return {
        "edit_point_judgments": [
            {
                "edit_point_index": i,
                "citation_quality": None,
                "rewrite_signal": "KEEP",
                "rewrite_reason": "桩判断",
                "refined_rewrite_instruction": None,
            }
            for i in range(n_points)
        ]
    }


def test_union_edit_points_render_without_missing_keys() -> None:
    """判别联合三类点渲染：KEEP 豁免字段为 None，EDITORIAL/RETRIEVAL 字段全呈现。"""

    edit_points: list[dict[str, object]] = [
        dict(
            KeepPoint(
                paragraph_id="p1",
                edit_class="KEEP",
                scope_description="整体表述清晰，保持原文",
            )
        ),
        dict(
            EditorialPoint(
                paragraph_id="p1",
                edit_class="EDITORIAL",
                original_anchor="表述含混",
                scope_description="语病修正",
                rewrite_instruction="改为主动语态",
                advantages="提升可读性",
                disadvantages="可能改变语气",
                rewrite_direction="句式优化",
            )
        ),
        dict(
            RetrievalPoint(
                paragraph_id="p1",
                edit_class="RETRIEVAL_AUGMENTED",
                original_anchor="占比50%",
                scope_description="数据核验",
                retrieval_query="实践教学占比 政策要求",
                advantages="事实更可靠",
                disadvantages="引入外部来源",
                retrieval_direction="核验占比数据",
            )
        ),
    ]

    reviews = _build_edit_point_reviews("p1", edit_points, _judgment(3), None)

    assert len(reviews) == 3

    keep = reviews[0]
    assert keep.edit_class == "KEEP"
    assert keep.original_anchor is None
    assert keep.rewrite_instruction is None
    assert keep.advantages is None
    assert keep.disadvantages is None
    assert keep.rewrite_direction is None
    assert keep.retrieval_direction is None
    assert keep.before_text is None
    assert keep.scope_description == "整体表述清晰，保持原文"

    editorial = reviews[1]
    assert editorial.edit_class == "EDITORIAL"
    assert editorial.original_anchor == "表述含混"
    assert editorial.rewrite_instruction == "改为主动语态"
    assert editorial.advantages == "提升可读性"
    assert editorial.disadvantages == "可能改变语气"
    assert editorial.rewrite_direction == "句式优化"
    assert editorial.before_text == "表述含混"

    retrieval = reviews[2]
    assert retrieval.edit_class == "RETRIEVAL_AUGMENTED"
    assert retrieval.original_anchor == "占比50%"
    assert retrieval.retrieval_direction == "核验占比数据"
    assert retrieval.rewrite_instruction is None

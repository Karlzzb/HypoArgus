"""``agents.parser.agent`` 适配器的离线单测（agentkit 产物 → manifest ParseOutput）。

本测试**不联网、不调 LLM**——直接构造合成的 agentkit 形状输入（``ArgumentationTree``
/ result dict），喂给 ``agent.py`` 的纯翻译函数（``_translate_argument_tree`` /
``_translate_query_time_range`` / ``_build_paragraph_list``），锁定其代码不变式：

- canonical ``paragraph_id`` 与 ``source_anchor`` 在原文精确定位后写入 Argument。
- 影子节点 weight 恒 0；越界 weight clamp 到 [0,100]。
- ``query_time_range`` 串解析失败 / 缺失 → 回落桩 ``DEFAULT_QUERY_TIME_RANGE``。
- 节点→字节级段落按 ``text_anchor`` 精确重对齐；落空或不唯一直接失败；每个节点恰属一段
  （过 ``validate_paragraph_consistency``）；``original_content`` 逐字节来自只读表。

这些是「LLM 不可信、必须代码兜底」的硬约束在适配器层的延续——agentkit 的 LLM 节点
（建树/对齐/评分）不在此测（它们非代码不变式、且需真实 provider）。
"""

from __future__ import annotations

import datetime

import pytest

from agents.assembly import _guarded
from agents.parser import ArgumentLocationError
from agents.parser.agent import (
    _build_paragraph_list,
    _clamp_weight,
    _normalize,
    _parse_date,
    _translate_argument_tree,
    _translate_query_time_range,
)
from agents.parser.deconstruct.state import (
    ArgumentationNode,
    ArgumentationTree,
    NodeType,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    Argument,
    ArgumentStatus,
    ArgumentType,
    TimeRange,
)
from original_paragraphs import OriginalParagraphs
from tree_invariants import rebuild_children, validate_paragraph_consistency, validate_tree

# --------------------------------------------------------------------------- #
# 构造助手
# --------------------------------------------------------------------------- #


def _store(*paragraphs: str) -> OriginalParagraphs:
    """从纯文本构造字节级只读段落表（与 test_parser.py 同形）。"""

    return OriginalParagraphs.from_text("".join(paragraphs).encode())


def _ak_node(
    node_id: str,
    node_type: NodeType,
    *,
    text_anchor: str = "",
    content: str = "",
    parent_id: str | None = None,
    paragraph_id: str | None = None,
    argument_weight: int = 0,
    depth: int = 1,
) -> ArgumentationNode:
    """构造 agentkit ArgumentationNode（content 默认取 text_anchor，depth 合法占位）。"""

    return ArgumentationNode(
        node_id=node_id,
        node_type=node_type,
        content=content or text_anchor or "x",
        text_anchor=text_anchor or content or "x",
        parent_id=parent_id,
        depth=depth,
        argument_weight=argument_weight,
        paragraph_id=paragraph_id,
    )


def _result(
    tree: ArgumentationTree | None,
    *,
    query_time_range: dict | None = None,
    paragraph_summaries: dict | None = None,
    original_paragraphs: list[dict] | None = None,
) -> dict:
    """构造 agentkit ``build_graph().invoke`` 的合成结果 dict。"""

    return {
        "argument_tree": tree,
        "query_time_range": query_time_range or {},
        "paragraph_summaries": paragraph_summaries or {},
        "original_paragraphs": original_paragraphs or [],
    }


# --------------------------------------------------------------------------- #
# _translate_argument_tree：T-04 折损 + clamp + status
# --------------------------------------------------------------------------- #


def test_translate_tree_initializes_canonical_location_fields():
    """翻译先保留推理字段；canonical 位置由 _build_paragraph_list 精确写入。"""

    tree = ArgumentationTree(
        nodes=[
            _ak_node(
                "node_001", NodeType.MAIN_CLAIM,
                text_anchor="主论点", content="主论点内容", depth=1, argument_weight=70,
            ),
            _ak_node(
                "node_002", NodeType.EVIDENCE, text_anchor="论据", parent_id="node_001",
                depth=3, paragraph_id="0", argument_weight=90,
            ),
        ]
    )
    args = _translate_argument_tree(tree)
    assert len(args) == 2
    a0, a1 = args
    # 保留字段
    assert a0.argument_id == "node_001"
    assert a0.argument_type == ArgumentType.MAIN_CLAIM
    assert a0.parent_id is None
    assert a0.argument_weight == 70
    assert a1.argument_id == "node_002"
    assert a1.parent_id == "node_001"
    assert "depth" not in Argument.model_fields
    assert "paragraph_id" in Argument.model_fields
    assert "source_anchor" in Argument.model_fields
    assert a0.paragraph_id == ""
    assert a0.source_anchor == ""
    assert "content" in Argument.model_fields
    assert a0.content == "主论点内容"


def test_translate_tree_clamps_shadow_weight_to_zero():
    """background/evaluation 影子节点 argument_weight 恒 0（不参与传导）。"""

    tree = ArgumentationTree(
        nodes=[
            _ak_node("node_001", NodeType.BACKGROUND, argument_weight=80),
            _ak_node("node_002", NodeType.EVALUATION, argument_weight=60),
        ]
    )
    args = _translate_argument_tree(tree)
    assert all(a.argument_weight == 0 for a in args)
    assert all(a.argument_type.is_shadow for a in args)


def test_translate_tree_clamps_out_of_range_weight():
    """越界 weight clamp 到 [0,100]（适配器 safety net；agentkit 模型 le=100 已先拒，
    此处构造后赋值绕过模型校验，模拟「模型万一放行」的兜底）。"""

    n_hi = _ak_node("node_001", NodeType.EVIDENCE, argument_weight=50)
    n_hi.argument_weight = 150  # 构造后赋值（pydantic v2 默认不重校验赋值）
    n_lo = _ak_node("node_002", NodeType.EVIDENCE, argument_weight=50)
    n_lo.argument_weight = -5
    args = _translate_argument_tree(ArgumentationTree(nodes=[n_hi, n_lo]))
    assert args[0].argument_weight == 100
    assert args[1].argument_weight == 0


def test_translate_tree_empty_when_none():
    """agentkit 未产树（LLM bail / 异常兜底）→ 空 argument_tree。"""

    assert _translate_argument_tree(None) == []
    assert _translate_argument_tree(ArgumentationTree(nodes=[])) == []


def test_translate_tree_status_always_unverified():
    """所有节点初始恒 unverified（即便 agentkit 内部 status 被篡改）。"""

    tree = ArgumentationTree(
        nodes=[_ak_node("node_001", NodeType.MAIN_CLAIM, argument_weight=70)]
    )
    tree.nodes[0].status = "adopted"  # 假设 LLM 越权填了终态
    for a in _translate_argument_tree(tree):
        assert a.status == ArgumentStatus.UNVERIFIED


# --------------------------------------------------------------------------- #
# _translate_query_time_range：解析 + 回落桩
# --------------------------------------------------------------------------- #


def test_translate_query_time_range_valid_iso():
    """合法 YYYY-MM-DD → TimeRange，rationale 标注 agentkit 识别。"""

    qtr = _translate_query_time_range(
        {"start_time": "2024-05-01", "end_time": "2026-03-15"}
    )
    assert isinstance(qtr, TimeRange)
    assert qtr.start == datetime.date(2024, 5, 1)
    assert qtr.end == datetime.date(2026, 3, 15)
    assert "agentkit" in qtr.rationale


@pytest.mark.parametrize(
    "start,end",
    [
        ("2024/05/01", "2026/03/15"),       # 斜杠
        ("2024年05月01日", "2026年03月15日"),  # 中文年月日
    ],
)
def test_translate_query_time_range_parses_non_iso_formats(start, end):
    """``/`` 与 ``年月日`` 也应被规整解析（agentkit LLM 输出格式不保证 ISO）。"""

    qtr = _translate_query_time_range({"start_time": start, "end_time": end})
    assert qtr.start == datetime.date(2024, 5, 1)
    assert qtr.end == datetime.date(2026, 3, 15)


def test_translate_query_time_range_invalid_falls_back_to_stub():
    """任一端不可解析 → 回落 DEFAULT_QUERY_TIME_RANGE（不阻断流程）。"""

    qtr = _translate_query_time_range({"start_time": "前年", "end_time": ""})
    assert qtr == DEFAULT_QUERY_TIME_RANGE
    assert qtr.start == datetime.date(2025, 1, 1)
    assert qtr.end == datetime.date(2026, 12, 31)


def test_translate_query_time_range_none_falls_back_to_stub():
    """agentkit 未产时间（None/空 dict）→ 回落桩。"""

    assert _translate_query_time_range(None) == DEFAULT_QUERY_TIME_RANGE
    assert _translate_query_time_range({}) == DEFAULT_QUERY_TIME_RANGE


# --------------------------------------------------------------------------- #
# _build_paragraph_list：text_anchor 重对齐 + 孤儿兜底 + 字节级原文
# --------------------------------------------------------------------------- #


def test_build_paragraph_list_aligns_nodes_by_text_anchor():
    """节点按 text_anchor 子串落到对应字节级段落（agentkit 对齐不复用、重对齐）。"""

    op = _store("主论点段。\n\n论据段。\n")
    pids = list(op.paragraph_ids())
    tree = ArgumentationTree(
        nodes=[
            _ak_node("node_001", NodeType.MAIN_CLAIM, text_anchor="主论点段"),
            _ak_node("node_002", NodeType.EVIDENCE, text_anchor="论据段", parent_id="node_001"),
        ]
    )
    pl = _build_paragraph_list(op, pids, _result(tree), _translate_argument_tree(tree))
    assert [r.paragraph_id for r in pl] == pids
    by_pid = {r.paragraph_id: r for r in pl}
    assert by_pid["p0001"].argument_tree_ids == ["node_001"]
    assert by_pid["p0002"].argument_tree_ids == ["node_002"]


def test_build_paragraph_list_original_content_byte_equals_store():
    """每段 original_content 逐字节等于只读表解码（LLM 永不撰写原文）。"""

    op = _store("# 标题\n\n正文段落。\n")
    pids = list(op.paragraph_ids())
    tree = ArgumentationTree(nodes=[_ak_node("node_001", NodeType.MAIN_CLAIM, text_anchor="正文段落")])
    pl = _build_paragraph_list(op, pids, _result(tree), _translate_argument_tree(tree))
    for rec in pl:
        assert rec.original_content == op.get(rec.paragraph_id).decode(
            "utf-8", errors="surrogateescape"
        )


def test_build_paragraph_list_rejects_unlocatable_argument():
    """text_anchor/content 都不在原文时必须失败，禁止猜测或归首段。"""

    op = _store("第一段。\n\n第二段。\n")
    pids = list(op.paragraph_ids())
    # 三个孤儿：anchor 全是文档里不存在的串、无 chunk 兜底
    tree = ArgumentationTree(
        nodes=[
            _ak_node("node_001", NodeType.MAIN_CLAIM, text_anchor="不存在的锚点A"),
            _ak_node("node_002", NodeType.EVIDENCE, text_anchor="不存在的锚点B", parent_id="node_001"),
            _ak_node("node_003", NodeType.EVIDENCE, text_anchor="不存在的锚点C", parent_id="node_001"),
        ]
    )
    with pytest.raises(ValueError, match="cannot be uniquely located"):
        _build_paragraph_list(op, pids, _result(tree), _translate_argument_tree(tree))


def test_argument_location_error_is_not_swallowed_by_stage_fallback() -> None:
    """位置完整性错误必须让任务失败，不能降级成空树后继续。"""

    with pytest.raises(ArgumentLocationError, match="bad ownership"):
        _guarded(
            "parse+partition",
            lambda: (_ for _ in ()).throw(ArgumentLocationError("bad ownership")),
            lambda: {"argument_tree": []},
        )


def test_build_paragraph_list_ignores_colliding_agentkit_chunk_id():
    """AgentKit chunk 17 不得把实际位于 canonical paragraph 29 的节点挂到 17。"""

    paragraphs = [f"普通段落 {index}。\n\n" for index in range(1, 29)]
    paragraphs.append("中国制造总成本较法国产品低50%。\n")
    op = _store(*paragraphs)
    pids = list(op.paragraph_ids())
    tree = ArgumentationTree(
        nodes=[
            _ak_node(
                "node_cost",
                NodeType.EVIDENCE,
                text_anchor="中国制造总成本较法国产品低50%",
                paragraph_id="p0017",
            )
        ]
    )
    arguments = _translate_argument_tree(tree)
    records = _build_paragraph_list(op, pids, _result(tree), arguments)

    assert arguments[0].paragraph_id == "p0029"
    assert arguments[0].source_anchor == "中国制造总成本较法国产品低50%"
    assert "node_cost" not in records[16].argument_tree_ids
    assert records[28].argument_tree_ids == ["node_cost"]


def test_build_paragraph_list_empty_tree_all_empty_ids():
    """agentkit 未产节点 → 每段 argument_tree_ids 为空，仍按字节级段序全覆盖。"""

    op = _store("段一。\n\n段二。\n\n段三。\n")
    pids = list(op.paragraph_ids())
    pl = _build_paragraph_list(op, pids, _result(None), [])
    assert [r.paragraph_id for r in pl] == pids
    assert all(r.argument_tree_ids == [] for r in pl)


def test_build_paragraph_list_summary_mapped_from_chunk():
    """agentkit chunk 摘要按 chunk 文本↔段落重叠映射到字节级段落。"""

    op = _store("主论点段。\n\n论据段。\n")
    pids = list(op.paragraph_ids())
    tree = ArgumentationTree(
        nodes=[
            _ak_node("node_001", NodeType.MAIN_CLAIM, text_anchor="主论点段", paragraph_id="c0"),
            _ak_node("node_002", NodeType.EVIDENCE, text_anchor="论据段", paragraph_id="c1"),
        ]
    )
    result = _result(
        tree,
        paragraph_summaries={"c0": "主论点段摘要", "c1": "论据段摘要"},
        original_paragraphs=[
            {"chunk_id": "c0", "text": "主论点段。"},
            {"chunk_id": "c1", "text": "论据段。"},
        ],
    )
    pl = _build_paragraph_list(op, pids, result, _translate_argument_tree(tree))
    by_pid = {r.paragraph_id: r for r in pl}
    assert by_pid["p0001"].summary == "主论点段摘要"
    assert by_pid["p0002"].summary == "论据段摘要"


def test_build_paragraph_list_summary_empty_when_no_chunk_overlap():
    """agentkit chunk 与字节级段落无重叠 → 该段 summary 为空（best-effort、不硬造）。"""

    op = _store("主论点段。\n\n论据段。\n")
    pids = list(op.paragraph_ids())
    tree = ArgumentationTree(nodes=[_ak_node("node_001", NodeType.MAIN_CLAIM, text_anchor="主论点段")])
    result = _result(
        tree,
        paragraph_summaries={"c0": "某无关摘要"},
        original_paragraphs=[{"chunk_id": "c0", "text": "完全不同的内容"}],
    )
    pl = _build_paragraph_list(op, pids, result, _translate_argument_tree(tree))
    assert all(r.summary == "" for r in pl)


# --------------------------------------------------------------------------- #
# 端到端翻译流水线（合成输入，过全部结构自检）
# --------------------------------------------------------------------------- #


def test_full_translation_pipeline_passes_invariants():
    """复刻 parse() 的翻译流水线（合成 agentkit 输入）：translate + rebuild + validate 全过。

    覆盖：含跨段父子树 + 一个影子节点；断言三道自检（validate_tree /
    validate_paragraph_consistency / 字节级原文）均通过。
    """

    op = _store("主论点段。\n\n支撑段。\n\n无锚点段。\n")
    pids = list(op.paragraph_ids())
    tree = ArgumentationTree(
        nodes=[
            _ak_node("node_001", NodeType.MAIN_CLAIM, text_anchor="主论点段", argument_weight=70),
            _ak_node(
                "node_002", NodeType.SUB_CLAIM, text_anchor="支撑段",
                parent_id="node_001", argument_weight=65,
            ),
            _ak_node(
                "node_003", NodeType.EVIDENCE, text_anchor="支撑段",
                parent_id="node_002", argument_weight=90,
            ),
            _ak_node("node_004", NodeType.BACKGROUND, text_anchor="无锚点段", argument_weight=50),
        ]
    )
    arguments = _translate_argument_tree(tree)
    rebuild_children(arguments)  # 据 parent_id 重算 children_ids
    validate_tree(arguments)  # 不抛即通过

    pl = _build_paragraph_list(op, pids, _result(tree), arguments)
    validate_paragraph_consistency(arguments, pl)  # 每节点恰属一段、无悬空

    by_id = {a.argument_id: a for a in arguments}
    by_pid = {r.paragraph_id: r for r in pl}

    # 跨段父子：node_002 在 p0002、parent 指向 p0001 的 node_001
    assert "node_001" in by_pid["p0001"].argument_tree_ids
    assert "node_002" in by_pid["p0002"].argument_tree_ids
    assert by_id["node_002"].parent_id == "node_001"
    assert "node_002" in by_id["node_001"].children_ids

    assert "node_004" in by_pid["p0003"].argument_tree_ids
    assert by_id["node_004"].argument_weight == 0

    # 字节级原文逐段等于只读表
    for rec in pl:
        assert rec.original_content == op.get(rec.paragraph_id).decode(
            "utf-8", errors="surrogateescape"
        )


# --------------------------------------------------------------------------- #
# 小工具：_parse_date / _normalize / _clamp_weight
# --------------------------------------------------------------------------- #


def test_parse_date_handles_formats_and_invalid():
    assert _parse_date("2024-05-01") == datetime.date(2024, 5, 1)
    assert _parse_date("2024/5/1") == datetime.date(2024, 5, 1)
    assert _parse_date("") is None
    assert _parse_date("not-a-date") is None


def test_normalize_strips_all_whitespace():
    assert _normalize("  a b\n c") == "abc"
    assert _normalize("") == ""


def test_clamp_weight_bounds_and_shadow():
    assert _clamp_weight(150, ArgumentType.EVIDENCE) == 100
    assert _clamp_weight(-5, ArgumentType.EVIDENCE) == 0
    assert _clamp_weight(50, ArgumentType.MAIN_CLAIM) == 50
    assert _clamp_weight(99, ArgumentType.BACKGROUND) == 0  # 影子恒 0

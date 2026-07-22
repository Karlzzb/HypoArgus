"""解构 Agent 的图装配。

StateGraph + 条件边 + InMemorySaver checkpointer（断点续跑 / HITL 前提，指南 §7/§8）。
"""
from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .anchor_repair import repair_anchors_node
from .nodes import (
    align_node,
    decide,
    evaluate_node,
    parse_tree_node,
    post_process_node,
    segment_node,
)
from .state import DeconstructState


def build_graph():
    graph = StateGraph(DeconstructState)
    graph.add_node("parse_tree", parse_tree_node)
    graph.add_node("repair_anchors", repair_anchors_node)
    graph.add_node("segment", segment_node)
    graph.add_node("align", align_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("post_process", post_process_node)

    graph.add_edge(START, "parse_tree")
    # parse_tree 后、segment 前修 anchor：把 LLM 写的 text_anchor 修成原文逐字切片
    # （numeric_evidence 按 numeric_value 定位；其他按 LCS/信号），下游 locate 回归 exact
    graph.add_edge("parse_tree", "repair_anchors")
    graph.add_edge("repair_anchors", "segment")
    graph.add_edge("segment", "align")
    graph.add_edge("align", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        decide,
        {"segment": "segment", "post_process": "post_process"},
    )
    graph.add_edge("post_process", END)

    return graph.compile(checkpointer=InMemorySaver())

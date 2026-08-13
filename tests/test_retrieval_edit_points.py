"""Issue #25: 从 paragraph_edit_points 构造检索请求测试（issue #35 适配版）。

测试 build_search_agent_payload_from_edit_points 函数能够：
1. 只处理 edit_class=RETRIEVAL_AUGMENTED 的 edit_point
2. 为每个 RETRIEVAL_AUGMENTED edit_point 创建 ReverseItem
3. 过滤掉没有 retrieval_query 的 edit_point
4. 生成正确的 SearchAgentInputState payload

测试 real_retrieval 函数能够：
1. 优先使用 paragraph_edit_points（新架构）
2. 回退到 hypotheses（旧架构，向后兼容）
3. 以 ai_search_bundles 为检索证据的唯一事实源（issue #35：独立的
   ``citations`` / ``valid_citation_ids`` 通道已删除）
"""

from __future__ import annotations

from datetime import datetime

from agents.retrieval.agent import build_real_retrieval, real_retrieval
from agents.retrieval.contract import (
    FakeSearchAgentRuntime,
    build_search_agent_payload_from_edit_points,
)
from domain import ParagraphRecord, SessionContext, TimeRange


def test_build_payload_from_edit_points_filters_retrieval_augmented():
    """只处理 RETRIEVAL_AUGMENTED 类型的 edit_point。"""
    paragraph_edit_points = {
        "p1": [
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                "retrieval_query": "What is the GDP growth rate?",
            },
            {
                "edit_class": "DIRECT_EDIT",
                "new_content": "Some text",
            },
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                "retrieval_query": "What is the unemployment rate?",
            },
        ],
    }

    session_context = SessionContext(
        session_id="test-session",
        user_id="test-user",
        current_time=datetime(2024, 1, 1),
    )

    paragraph_list = [
        ParagraphRecord(
            paragraph_id="p1",
            original_content="Original paragraph content.",
            summary="Paragraph summary",
        ),
    ]

    time_range = TimeRange(start_date="2024-01-01", end_date="2024-12-31")

    payloads = build_search_agent_payload_from_edit_points(
        paragraph_edit_points,
        session_context,
        paragraph_list,
        time_range,
    )

    assert len(payloads) == 1
    assert payloads[0].paragraph.paragraph_id == "p1"

    # 应该有 2 个 reverse_items（2 个 RETRIEVAL_AUGMENTED edit_point）
    reverse_items = payloads[0].paragraph.reverse_items
    assert len(reverse_items) == 2

    # 验证 item_id 格式
    assert reverse_items[0].item_id == "p1-ep0"
    assert reverse_items[1].item_id == "p1-ep1"

    # 验证 retrieval_query 被正确提取
    assert "GDP growth rate" in reverse_items[0].retrieval_query
    assert "unemployment rate" in reverse_items[1].retrieval_query


def test_build_payload_from_edit_points_skips_empty_retrieval_query():
    """过滤掉没有 retrieval_query 的 edit_point。"""
    paragraph_edit_points = {
        "p1": [
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                "retrieval_query": "",  # 空查询
            },
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                # 缺少 retrieval_query 字段
            },
        ],
    }

    session_context = SessionContext(
        session_id="test-session",
        current_time=datetime(2024, 1, 1),
    )
    paragraph_list = [
        ParagraphRecord(
            paragraph_id="p1",
            original_content="Content",
        ),
    ]
    time_range = TimeRange(start_date="2024-01-01", end_date="2024-12-31")

    payloads = build_search_agent_payload_from_edit_points(
        paragraph_edit_points,
        session_context,
        paragraph_list,
        time_range,
    )

    # 没有有效的 retrieval_query，不应该生成 payload
    assert len(payloads) == 0


def test_build_payload_from_edit_points_multiple_paragraphs():
    """处理多个段落的 edit_points。"""
    paragraph_edit_points = {
        "p1": [
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                "retrieval_query": "Query for p1",
            },
        ],
        "p2": [
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                "retrieval_query": "Query for p2",
            },
        ],
        "p3": [
            {
                "edit_class": "DIRECT_EDIT",  # 非检索类型
                "new_content": "Text",
            },
        ],
    }

    session_context = SessionContext(
        session_id="test-session",
        current_time=datetime(2024, 1, 1),
    )
    paragraph_list = [
        ParagraphRecord(paragraph_id="p1", original_content="Content p1"),
        ParagraphRecord(paragraph_id="p2", original_content="Content p2"),
        ParagraphRecord(paragraph_id="p3", original_content="Content p3"),
    ]
    time_range = TimeRange(start_date="2024-01-01", end_date="2024-12-31")

    payloads = build_search_agent_payload_from_edit_points(
        paragraph_edit_points,
        session_context,
        paragraph_list,
        time_range,
    )

    # 应该为 p1 和 p2 生成 payload（p3 没有 RETRIEVAL_AUGMENTED）
    assert len(payloads) == 2
    paragraph_ids = {p.paragraph.paragraph_id for p in payloads}
    assert paragraph_ids == {"p1", "p2"}


def test_real_retrieval_outcome_bundles_single_source_of_truth():
    """real_retrieval 的 outcome 以 ai_search_bundles 为唯一证据通道（issue #35）。

    独立的 ``citations`` / ``valid_citation_ids`` 字段已删除——citation id 的
    单一命名空间即 bundle 内 ``AISearchSource.source_id``，下游一律从 bundle
    就地推导可引用集合。
    """
    # 使用默认的 FakeSearchAgentRuntime，它返回空输出
    runtime = FakeSearchAgentRuntime()

    paragraph_edit_points = {
        "p1": [
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                "retrieval_query": "Test query",
            },
        ],
    }

    session_context = SessionContext(
        session_id="test-session",
        current_time=datetime(2024, 1, 1),
    )
    paragraph_list = [
        ParagraphRecord(paragraph_id="p1", original_content="Content"),
    ]
    time_range = TimeRange(start_date="2024-01-01", end_date="2024-12-31")

    outcome = real_retrieval(
        argument_tree=[],
        hypotheses={},
        query_time_range=time_range,
        session_context=session_context,
        paragraph_list=paragraph_list,
        runtime=runtime,
        paragraph_edit_points=paragraph_edit_points,
    )

    # bundle 单一事实源：字段存在且为 dict（Fake runtime 空输出 → 空映射）
    assert isinstance(outcome.ai_search_bundles, dict)
    # 旧双通道字段必须保持不存在（幻觉温床已拆除）
    assert not hasattr(outcome, "citations")
    assert not hasattr(outcome, "valid_citation_ids")


def test_real_retrieval_backward_compatibility_with_hypotheses():
    """real_retrieval 在没有 paragraph_edit_points 时应该回退到 hypotheses。"""
    # 这个测试确保向后兼容性
    # 当 paragraph_edit_points=None 时，应该使用旧的 hypotheses 路径

    runtime = FakeSearchAgentRuntime()  # 默认返回空输出

    session_context = SessionContext(
        session_id="test-session",
        current_time=datetime(2024, 1, 1),
    )
    paragraph_list = [
        ParagraphRecord(paragraph_id="p1", original_content="Content"),
    ]
    time_range = TimeRange(start_date="2024-01-01", end_date="2024-12-31")

    # 不传 paragraph_edit_points，应该使用 hypotheses 路径
    outcome = real_retrieval(
        argument_tree=[],
        hypotheses={},  # 空 hypotheses
        query_time_range=time_range,
        session_context=session_context,
        paragraph_list=paragraph_list,
        runtime=runtime,
        paragraph_edit_points=None,  # 显式传 None
    )

    # 应该返回空结果（因为 hypotheses 为空）
    assert outcome.ai_search_bundles == {}
    assert outcome.decisions == {}


def test_real_retrieval_accepts_protocol_positional_call_shape():
    """real_retrieval 必须接受 RetrievalFn Protocol 的 6 位置参数调用形。

    回归测试：``parallel_retrieval_node``（assembly.py）按 Protocol 以位置参数传入
    ``paragraph_edit_points``，而 real_retrieval 曾将其声明为 ``runtime`` 之后的
    keyword-only 参数 → 生产路径 TypeError（测试全用 keyword 调用，未能捕获）。
    本测试以 ``build_real_retrieval``（生产装配路径）+ 位置参数调用锁定契约。
    """
    # 与生产 create_real_agents 相同装配：build_real_retrieval(runtime)
    # 空输入在触碰 runtime 前提前返回，Fake runtime 即可验证参数绑定。
    fn = build_real_retrieval(FakeSearchAgentRuntime())

    session_context = SessionContext(
        session_id="test-session",
        current_time=datetime(2024, 1, 1),
    )
    time_range = TimeRange(start_date="2024-01-01", end_date="2024-12-31")

    outcome = fn(
        [],              # argument_tree
        {},              # hypotheses
        time_range,      # query_time_range
        session_context, # session_context
        [],              # paragraph_list
        None,            # paragraph_edit_points（第 6 个位置参数）
    )

    assert outcome.ai_search_bundles == {}
    assert outcome.decisions == {}

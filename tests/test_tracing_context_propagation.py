"""回归测试：planner / credibility_judge 的并发 worker 线程必须继承调用方 contextvars。

背景：LangChain 通过 contextvar 把 Langfuse callback 传播进节点内的 LLM 调用。
``ThreadPoolExecutor`` 的 worker 线程默认不继承 context，导致这两个节点的
LLM 调用在 Langfuse 中没有 GENERATION span（rewrite 节点已用
``copy_context().run`` 规避，见 ``agents/rewrite/agent.py``）。
修复后 worker 线程内必须能读到调用线程设置的 contextvar。
"""

from __future__ import annotations

import contextvars

from agents.credibility_judge.agent import judge_credibility
from agents.paragraph_planner.agent import plan_paragraphs
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSource,
    AISearchSourceConfidence,
    ParagraphRecord,
)

_probe: contextvars.ContextVar[str] = contextvars.ContextVar(
    "tracing_context_probe", default="<unset>"
)

_PROBE_VALUE = "langfuse-callback-context"


class _ContextProbingPlannerLlm:
    """记录 worker 线程内 contextvar 可见性的 planner 假客户端（issue #34 契约）。"""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(
        self,
        paragraph_id,
        paragraph_text,
        arguments_summary,
        document_summary,
        prefetch_data,
        valid_prefetch_ids,
        max_edit_points,
    ):
        self.seen.append(_probe.get())
        return {
            "edit_points": [
                {
                    "paragraph_id": paragraph_id,
                    "edit_class": "KEEP",
                    "scope_description": "无需改写",
                }
            ],
            "suspected_arithmetic_claims": [],
        }


class _ContextProbingJudgeLlm:
    """记录 worker 线程内 contextvar 可见性的 judge 假客户端。"""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(
        self,
        paragraph_id,
        paragraph_text,
        edit_points,
        citations_text,
        valid_citation_ids,
        document_summary,
        arithmetic_errors,
    ):
        self.seen.append(_probe.get())
        return {
            "paragraph_id": paragraph_id,
            "paragraph_credibility": "credible",
            "edit_point_judgments": [
                {
                    "edit_point_index": i,
                    "citation_quality": None,
                    "rewrite_signal": "KEEP",
                    "rewrite_reason": "无需改写",
                    "refined_rewrite_instruction": None,
                }
                for i in range(len(edit_points))
            ],
        }


def _paragraphs(count: int) -> list[ParagraphRecord]:
    return [
        ParagraphRecord(
            paragraph_id=str(i),
            summary=f"段落{i}",
            original_content=f"段落{i}的原文内容，长度足够用于测试。",
        )
        for i in range(count)
    ]


def test_plan_paragraphs_workers_inherit_caller_context():
    """planner 的 worker 线程必须看到调用线程的 contextvar（tracing 依赖它）。"""
    llm = _ContextProbingPlannerLlm()
    token = _probe.set(_PROBE_VALUE)
    try:
        result = plan_paragraphs(
            paragraph_records=_paragraphs(4),
            argument_tree=[],
            document_summary="文档摘要" * 30,
            structured_snapshots=[],
            valid_prefetch_ids=frozenset(),
            llm_client=llm,
            max_workers=4,
        )
    finally:
        _probe.reset(token)

    assert len(result["edit_points"]) == 4
    assert llm.seen, "LLM 客户端应被调用"
    assert all(value == _PROBE_VALUE for value in llm.seen), (
        f"worker 线程丢失了调用方 context（Langfuse span 会随之丢失）：{llm.seen}"
    )


def test_judge_credibility_workers_inherit_caller_context():
    """credibility_judge 的 worker 线程必须看到调用线程的 contextvar。"""
    paragraphs = _paragraphs(4)
    # issue #35：只有 RETRIEVAL_AUGMENTED 改写点进 LLM（KEEP / EDITORIAL 透传），
    # 且段落需有可引用来源才会真实调用——本测试用带源 bundle 保证 LLM 被触达。
    edit_points = {
        record.paragraph_id: [
            {
                "paragraph_id": record.paragraph_id,
                "edit_class": "RETRIEVAL_AUGMENTED",
                "original_anchor": "段落",
                "scope_description": "整段",
                "retrieval_query": "检索查询",
                "advantages": "数据更可靠",
                "disadvantages": "依赖检索质量",
                "retrieval_direction": "用检索结果更新数据",
            }
        ]
        for record in paragraphs
    }
    ai_search_bundles = {
        f"item_{record.paragraph_id}_0": AISearchEvidenceBundle(
            paragraph_id=record.paragraph_id,
            item_id=f"item_{record.paragraph_id}_0",
            task_id=f"item_{record.paragraph_id}_0",
            query_id=f"item_{record.paragraph_id}_0",
            query="检索查询",
            target_text="",
            answer="检索答案",
            sources=[
                # issue #42：无 summary/snippet 的来源不可引用（等同零源，不进 LLM），
                # 必须带正文节选才能保证 LLM 被触达。
                AISearchSource(
                    source_id=f"citation_{record.paragraph_id}",
                    snippet="检索来源正文节选",
                )
            ],
            source_ids=[f"citation_{record.paragraph_id}"],
            source_urls=[],
            evidence_type=AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS,
            source_confidence=AISearchSourceConfidence.MULTI_SOURCE,
            metadata={},
        )
        for record in paragraphs
    }
    llm = _ContextProbingJudgeLlm()
    token = _probe.set(_PROBE_VALUE)
    try:
        result = judge_credibility(
            paragraph_records=paragraphs,
            paragraph_edit_points=edit_points,
            ai_search_bundles=ai_search_bundles,
            document_summary="文档摘要" * 30,
            llm_client=llm,
            max_workers=4,
        )
    finally:
        _probe.reset(token)

    assert len(result) == 4
    assert llm.seen, "LLM 客户端应被调用"
    assert all(value == _PROBE_VALUE for value in llm.seen), (
        f"worker 线程丢失了调用方 context（Langfuse span 会随之丢失）：{llm.seen}"
    )

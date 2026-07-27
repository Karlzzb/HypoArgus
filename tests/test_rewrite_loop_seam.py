"""Rewrite Gate 的 provider-free 契约测试。"""

from __future__ import annotations

import inspect
import time

import pytest

from agents.rewrite_loop import (
    FakeRewriteLlmClient,
    RewriteLoopOutcome,
    compute_rewrite_eligibilities,
    propose_rewrites,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentType,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
    MergeAction,
    MergeDecision,
    ParagraphRecord,
    RewriteBlockReason,
    RewriteMode,
)
from infra.retrieval import Source


def _source(source_id: str) -> Source:
    return Source(
        source_id=source_id,
        kind="network",
        origin="web",
        title=f"证据 {source_id}",
        snippet=f"{source_id} 的可追溯证据片段",
        locator=f"https://example.test/{source_id}",
    )


def _case(
    suffix: str,
    *,
    merge_action: MergeAction = MergeAction.REWRITE,
    evidence_gap: bool = False,
    include_source: bool = True,
) -> tuple[Argument, ParagraphRecord, dict[str, list[Source]], EvidenceDecision]:
    hypothesis_id = f"h-{suffix}"
    source_id = f"s-{suffix}"
    hypothesis = Hypothesis(
        hypothesis_id=hypothesis_id,
        argument_id=f"a-{suffix}",
        paragraph_id=f"p-{suffix}",
        text=f"需要写入的已证实修订 {suffix}",
        relation=HypothesisRelation.ADVANCE,
        status=HypothesisStatus.SUPPORTED,
    )
    argument = Argument(
        argument_id=f"a-{suffix}",
        paragraph_id=f"p-{suffix}",
        source_anchor=f"原文 {suffix}",
        argument_type=ArgumentType.EVIDENCE,
        candidate_hypotheses=[hypothesis],
        merge_decision=MergeDecision(
            action=merge_action,
            activated_hypothesis_ids=[hypothesis_id],
        ),
    )
    paragraph = ParagraphRecord(
        paragraph_id=f"p-{suffix}",
        summary=f"摘要 {suffix}",
        original_content=f"原文 {suffix}",
        argument_tree_ids=[argument.argument_id],
    )
    citations = {hypothesis_id: [_source(source_id)]} if include_source else {}
    decision = EvidenceDecision(
        item_id=hypothesis_id,
        paragraph_id=f"p-{suffix}",
        target_text=hypothesis.text,
        verdict=EvidenceVerdict.SUPPORTED,
        effective_verdict=(
            EvidenceVerdict.INCONCLUSIVE if evidence_gap else EvidenceVerdict.SUPPORTED
        ),
        confidence=0.91,
        citation_ids=[source_id],
        supporting_citation_ids=[source_id],
        evidence_gap=evidence_gap,
        reason=f"证据明确支持 {suffix}",
    )
    return argument, paragraph, citations, decision


def _eligibilities(arguments, citations, decisions, paragraphs):  # type: ignore[no-untyped-def]
    return compute_rewrite_eligibilities(arguments, citations, decisions, paragraphs)[0]


def test_rewrite_requires_supported_decision_modifiable_action_and_accepted_citation() -> None:
    argument, paragraph, citations, decision = _case("1")
    llm = FakeRewriteLlmClient(
        propose_factory=lambda pid, summary, original, args, sources, sc, qtr: (
            f"重写 {pid}[[{sources[0].source_id}]]"
        )
    )

    outcome = propose_rewrites(
        [argument],
        citations,
        {decision.item_id: decision},
        [paragraph],
        DEFAULT_SESSION_CONTEXT,
        DEFAULT_QUERY_TIME_RANGE,
        llm,
        rewrite_eligibilities=_eligibilities(
            [argument], citations, {decision.item_id: decision}, [paragraph]
        ),
    )

    assert isinstance(outcome, RewriteLoopOutcome)
    assert outcome.proposed_rewrites == {"p-1": "重写 p-1[[s-1]]"}
    assert [source.source_id for source in llm.calls[0].citations] == ["s-1"]
    assert llm.calls[0].decision_reasons == {"h-1": "证据明确支持 1"}


@pytest.mark.parametrize(
    ("mode", "action", "gap", "include_source", "expected_mode"),
    [
        (
            "missing_decision",
            MergeAction.REWRITE,
            False,
            True,
            RewriteMode.EDITORIAL_REWRITE,
        ),
        (
            "evidence_gap",
            MergeAction.REWRITE,
            True,
            True,
            RewriteMode.CAUTIOUS_REWRITE,
        ),
        (
            "missing_citation",
            MergeAction.REWRITE,
            False,
            False,
            RewriteMode.CAUTIOUS_REWRITE,
        ),
        (
            "non_modifiable",
            MergeAction.KEEP,
            False,
            True,
            RewriteMode.EVIDENCE_ENHANCEMENT,
        ),
    ],
)
def test_verdict_selects_bounded_rewrite_instead_of_blocking(
    mode: str,
    action: MergeAction,
    gap: bool,
    include_source: bool,
    expected_mode: RewriteMode,
) -> None:
    argument, paragraph, citations, decision = _case(
        mode,
        merge_action=action,
        evidence_gap=gap,
        include_source=include_source,
    )
    decisions = {} if mode == "missing_decision" else {decision.item_id: decision}
    llm = FakeRewriteLlmClient(propose_factory=lambda *args: "按裁决边界完成改写")

    outcome = propose_rewrites(
        [argument],
        citations,
        decisions,
        [paragraph],
        DEFAULT_SESSION_CONTEXT,
        DEFAULT_QUERY_TIME_RANGE,
        llm,
        rewrite_eligibilities=_eligibilities([argument], citations, decisions, [paragraph]),
    )

    assert outcome.proposed_rewrites == {
        paragraph.paragraph_id: "按裁决边界完成改写"
    }
    assert len(llm.calls) == 1
    assert llm.calls[0].rewrite_plan is not None
    assert llm.calls[0].rewrite_plan.primary_mode is expected_mode


def test_eligible_paragraphs_rewrite_with_bounded_parallelism() -> None:
    first = _case("1")
    second = _case("2")

    def slow_factory(pid, summary, original, args, sources, sc, qtr):  # type: ignore[no-untyped-def]
        time.sleep(0.15)
        return f"并行重写 {pid}[[{sources[0].source_id}]]"

    llm = FakeRewriteLlmClient(propose_factory=slow_factory)
    started = time.perf_counter()
    outcome = propose_rewrites(
        [first[0], second[0]],
        {**first[2], **second[2]},
        {first[3].item_id: first[3], second[3].item_id: second[3]},
        [first[1], second[1]],
        DEFAULT_SESSION_CONTEXT,
        DEFAULT_QUERY_TIME_RANGE,
        llm,
        rewrite_eligibilities=_eligibilities(
            [first[0], second[0]],
            {**first[2], **second[2]},
            {first[3].item_id: first[3], second[3].item_id: second[3]},
            [first[1], second[1]],
        ),
    )
    elapsed = time.perf_counter() - started

    assert set(outcome.proposed_rewrites) == {"p-1", "p-2"}
    assert elapsed < 0.27
    calls = {call.paragraph_id: call for call in llm.calls}
    assert calls["p-1"].prev_paragraph_text is None
    assert calls["p-2"].prev_paragraph_text == "原文 1"


def test_one_rewrite_failure_does_not_abort_other_paragraphs() -> None:
    first = _case("1")
    second = _case("2")

    def factory(pid, summary, original, args, sources, sc, qtr):  # type: ignore[no-untyped-def]
        if pid == "p-1":
            raise RuntimeError("boom")
        return "成功[[s-2]]"

    outcome = propose_rewrites(
        [first[0], second[0]],
        {**first[2], **second[2]},
        {first[3].item_id: first[3], second[3].item_id: second[3]},
        [first[1], second[1]],
        DEFAULT_SESSION_CONTEXT,
        DEFAULT_QUERY_TIME_RANGE,
        FakeRewriteLlmClient(propose_factory=factory),
        rewrite_eligibilities=_eligibilities(
            [first[0], second[0]],
            {**first[2], **second[2]},
            {first[3].item_id: first[3], second[3].item_id: second[3]},
            [first[1], second[1]],
        ),
    )

    assert outcome.proposed_rewrites["p-2"] == "成功[[s-2]]"
    assert outcome.proposed_rewrites["p-1"] != first[1].original_content
    assert outcome.errors == []
    assert outcome.fallback_generated_paragraph_ids == ["p-1"]
    assert outcome.llm_call_count == 3
    assert outcome.generated_rewrite_count == 2
    assert outcome.substantive_rewrite_count == 2


@pytest.mark.parametrize("empty", [None, "   "])
def test_eligible_empty_llm_output_is_observable(empty: str | None) -> None:
    argument, paragraph, citations, decision = _case("empty")
    llm = FakeRewriteLlmClient(propose_factory=lambda *_: empty)
    outcome = propose_rewrites(
        [argument],
        citations,
        {decision.item_id: decision},
        [paragraph],
        DEFAULT_SESSION_CONTEXT,
        DEFAULT_QUERY_TIME_RANGE,
        llm,
        rewrite_eligibilities=_eligibilities(
            [argument], citations, {decision.item_id: decision}, [paragraph]
        ),
    )
    assert outcome.eligible_paragraph_count == 1
    assert outcome.llm_call_count == 2
    assert outcome.generated_rewrite_count == 1
    assert outcome.substantive_rewrite_count == 1
    assert outcome.empty_generation_paragraph_ids == []
    assert outcome.empty_generation_count == 0
    assert outcome.fallback_generated_paragraph_ids == ["p-empty"]
    assert outcome.errors == []
    assert outcome.no_op_rewrite_count == 0
    assert outcome.chain_failed is False


def test_all_skipped_paragraphs_have_auditable_block_reasons() -> None:
    """Regression: 48 skipped paragraphs can never report an empty reason map."""

    paragraphs = [
        ParagraphRecord(
            paragraph_id=f"p-{index}",
            original_content=f"paragraph {index}",
            argument_tree_ids=[f"a-{index}"],
        )
        for index in range(48)
    ]
    arguments = [
        Argument(argument_id=f"a-{index}", argument_type=ArgumentType.BACKGROUND)
        for index in range(48)
    ]
    outcome = propose_rewrites(
        arguments,
        {},
        {},
        paragraphs,
        DEFAULT_SESSION_CONTEXT,
        DEFAULT_QUERY_TIME_RANGE,
        FakeRewriteLlmClient(),
        rewrite_eligibilities=[],
    )

    assert outcome.paragraph_count == 48
    assert outcome.planned_paragraph_count == 48
    assert outcome.rewrite_candidate_paragraph_count == 38
    assert outcome.substantive_rewrite_count == 38
    assert outcome.skipped_paragraph_count == 0
    assert outcome.blocked_reason_counts == {
        RewriteBlockReason.REWRITE_COVERAGE_CAP.value: 10
    }
    assert outcome.llm_call_count == 76
    assert len(outcome.proposed_rewrites) == 38


def test_rewrite_contract_exposes_evidence_decisions_without_prev_state_channel() -> None:
    assert list(inspect.signature(propose_rewrites).parameters) == [
        "argument_tree",
        "citations",
        "evidence_decisions",
        "paragraph_list",
        "session_context",
        "query_time_range",
        "llm",
        "rewrite_eligibilities",
    ]

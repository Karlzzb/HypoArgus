"""Prefetch → six-angle prompt wiring tests (issue #15).

Verifies the two halves of the wiring that issue #15 adds on top of the #14
six-angle generator:

1. The three hypothesis propose-prompt builders splice a prefetched anchor
   segment into the six-angle prompt and adapt the grounding instruction
   (cite-from-anchors when anchors exist, empty-array when degraded).
2. ``propose_hypotheses`` threads prefetched snapshots through to
   ``valid_grounding_ids`` so a proposal's ``grounding_result_ids`` keep only
   ids the prefetch actually produced (LLM-hallucinated ids are dropped), and
   degrade to empty when no prefetch is supplied.
"""

from __future__ import annotations

from datetime import datetime

from search_agent.evidence_retrieval.structured.contracts import (
    StructuredQueryResponse,
)

from agents.assembly import _structured_prefetch_node, create_stub_agents
from agents.hypothesis import (
    FakeHypothesisLlmClient,
    HypothesisProposal,
    HypothesisRelation,
    PrefetchOutcome,
    propose_hypotheses,
)
from agents.hypothesis.structured_prefetch import (
    PrefetchPlan,
    build_prefetch_snapshot,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    Argument,
    ArgumentType,
    ClaimProvenance,
    ParagraphRecord,
    ProgramContext,
    SessionContext,
)
from infra.llm_adapters import (
    _build_batch_propose_prompt,
    _build_paragraph_propose_prompt,
    _build_propose_prompt,
)

ANCHOR = (
    "前置数据预取锚点（program_context 驱动；假说可在 grounding_result_ids "
    "引用下列 structured_result_id，未列出的 id 一律丢弃）：\n"
    "- [scenario_4] 各专业毕业生实习薪资质量评估（1 行）（id=sr_valid）\n"
    "    major_name=计算机; salary=5000\n"
)


def _argument() -> Argument:
    return Argument(
        argument_id="n0",
        paragraph_id="p0001",
        source_anchor="原文论据",
        argument_type=ArgumentType.EVIDENCE,
        alignment_confidence=1.0,
        claim_provenance=ClaimProvenance.VERBATIM,
    )


def _paragraph_list() -> list[ParagraphRecord]:
    return [
        ParagraphRecord(
            paragraph_id="p0001",
            summary="摘要",
            original_content="原文论据",
            argument_tree_ids=["n0"],
        )
    ]


def _one_snapshot(snapshot_id: str = "sr_valid") -> list:
    plan = PrefetchPlan(scenario_key="scenario_4", params={"major_name": "计算机"})
    response = StructuredQueryResponse(
        rows=[{"major_name": "计算机", "salary": 5000}],
        columns=["major_name", "salary"],
        row_count=1,
    )
    snapshot = build_prefetch_snapshot(plan, response, job_id="job-1")
    assert snapshot is not None
    # Override the id to a known stable value for the assertions below.
    return [snapshot.model_copy(update={"structured_result_id": snapshot_id})]


# --------------------------------------------------------------------------- #
# Prompt builders splice the anchor segment + adapt the grounding clause
# --------------------------------------------------------------------------- #


def test_argument_prompt_with_anchor_cites_listed_ids() -> None:
    prompt = _build_propose_prompt(
        _argument(), "摘要", "原文论据", user_prompt="u", anchor_segment=ANCHOR
    )
    assert "sr_valid" in prompt
    assert "从上方列出的 structured_result_id 中选取" in prompt
    # The degraded "留空数组" clause must NOT appear when anchors are present.
    assert "grounding_result_ids 留空数组" not in prompt


def test_argument_prompt_without_anchor_uses_empty_clause() -> None:
    prompt = _build_propose_prompt(_argument(), "摘要", "原文论据")
    assert "grounding_result_ids 留空数组" in prompt
    assert "从上方列出的 structured_result_id" not in prompt


def test_paragraph_prompt_with_anchor_cites_listed_ids() -> None:
    prompt = _build_paragraph_propose_prompt(
        "p0001", "摘要", "原文论据", anchor_segment=ANCHOR
    )
    assert "sr_valid" in prompt
    assert "从上方列出的 structured_result_id 中选取" in prompt


def test_batch_prompt_with_anchor_cites_listed_ids() -> None:
    items = [{"owner_id": "n0", "original_content": "原文论据", "user_prompt": ""}]
    prompt = _build_batch_propose_prompt(items, anchor_segment=ANCHOR)
    assert "sr_valid" in prompt
    assert "从上方列出的 structured_result_id 中选取" in prompt


# --------------------------------------------------------------------------- #
# propose_hypotheses threads valid_grounding_ids (hallucinated ids dropped)
# --------------------------------------------------------------------------- #


def _proposal_with_grounding_ids(*ids: str) -> list[HypothesisProposal]:
    return [
        HypothesisProposal(
            text="对立假设：原文数据口径存疑",
            relation=HypothesisRelation.OPPOSE,
            confidence=0.8,
            grounding_result_ids=list(ids),
        )
    ]


def test_grounding_ids_keep_only_prefetched_ids() -> None:
    snapshots = _one_snapshot("sr_valid")
    llm = FakeHypothesisLlmClient(
        propose_factory=lambda argument, summary, oc: _proposal_with_grounding_ids(
            "sr_valid", "sr_hallucinated"
        )
    )
    outcome = propose_hypotheses(
        [_argument()],
        _paragraph_list(),
        llm,
        grounding_snapshots=snapshots,
    )
    hypotheses = outcome.hypotheses["n0"]
    assert len(hypotheses) == 1
    # The hallucinated id is dropped; only the prefetched id survives.
    assert hypotheses[0].grounding_result_ids == ["sr_valid"]


def test_no_prefetch_filters_all_grounding_ids() -> None:
    """Empty prefetch ⇒ empty valid_grounding_ids ⇒ all cited ids dropped.

    This is the no-DB graceful-degradation form: the hypothesis is still
    produced (driven by web_query) but cites no prefetched anchor.
    """

    llm = FakeHypothesisLlmClient(
        propose_factory=lambda argument, summary, oc: _proposal_with_grounding_ids(
            "sr_anything"
        )
    )
    outcome = propose_hypotheses(
        [_argument()],
        _paragraph_list(),
        llm,
        grounding_snapshots=None,
    )
    hypotheses = outcome.hypotheses["n0"]
    assert len(hypotheses) == 1
    assert hypotheses[0].grounding_result_ids == []
    # Diagnostics surface the degraded (no-anchor) form.
    assert outcome.diagnostics["grounding_anchor_present"] is False
    assert outcome.diagnostics["valid_grounding_id_count"] == 0


def test_prefetch_diagnostics_surface_when_anchors_present() -> None:
    snapshots = _one_snapshot("sr_valid")
    llm = FakeHypothesisLlmClient(
        propose_factory=lambda argument, summary, oc: _proposal_with_grounding_ids(
            "sr_valid"
        )
    )
    outcome = propose_hypotheses(
        [_argument()],
        _paragraph_list(),
        llm,
        grounding_snapshots=snapshots,
    )
    assert outcome.diagnostics["grounding_anchor_present"] is True
    assert outcome.diagnostics["valid_grounding_id_count"] == 1


# --------------------------------------------------------------------------- #
# Orchestrator prefetch node (issue #15): produces grounding state, never blocks
# --------------------------------------------------------------------------- #


def _state(program_context: ProgramContext | None) -> dict[str, object]:
    session = SessionContext(
        session_id="job-prefetch",
        user_id="u",
        current_time=datetime(2025, 1, 1, 0, 0, 0),
        program_context=program_context,
    )
    return {
        "session_context": session,
        "program_context": program_context,
        "query_time_range": DEFAULT_QUERY_TIME_RANGE,
    }


def test_prefetch_node_writes_grounding_snapshots_and_diagnostics() -> None:
    pc = ProgramContext(
        major_name="计算机", employment_region="湖北", enrollment_year=2020
    )

    def fake_prefetch(program_context, query_time_range, job_id):  # type: ignore[no-untyped-def]
        assert job_id == "job-prefetch"
        assert program_context is pc
        plan = PrefetchPlan(scenario_key="scenario_4", params={"major_name": "计算机"})
        response = StructuredQueryResponse(
            rows=[{"major_name": "计算机", "salary": 5000}],
            columns=["major_name", "salary"],
            row_count=1,
        )
        snapshot = build_prefetch_snapshot(plan, response, job_id=job_id)
        assert snapshot is not None
        return PrefetchOutcome(snapshots=[snapshot], diagnostics={"degraded": False})

    agents = create_stub_agents()
    # Inject the fake prefetch fn (replace the stub field directly).
    object.__setattr__(agents, "structured_prefetch", fake_prefetch)
    node = _structured_prefetch_node(agents)
    patch = node(_state(pc))

    grounding = patch["grounding_snapshots"]
    assert len(grounding) == 1
    row = grounding[0]
    assert row["scenario_key"] == "scenario_4"
    assert row["structured_result_id"]
    # Job-scoped, in-memory: stays out of the per-paragraph DTO.
    assert row["paragraph_id"] == ""
    assert row["redis_key"] == ""
    assert patch["prefetch_diagnostics"]["degraded"] is False
    assert "structured_prefetch_ms" in patch["timings_ms"]


def test_prefetch_node_degrades_to_empty_on_failure_without_raising() -> None:
    """Prefetch fn raising must not abort hypothesis generation (issue #15 AC)."""

    def exploding_prefetch(program_context, query_time_range, job_id):  # type: ignore[no-untyped-def]
        raise RuntimeError("doris down")

    agents = create_stub_agents()
    object.__setattr__(agents, "structured_prefetch", exploding_prefetch)
    node = _structured_prefetch_node(agents)
    patch = node(_state(ProgramContext(major_name="计算机", enrollment_year=2020)))

    assert patch["grounding_snapshots"] == []
    assert patch["prefetch_diagnostics"]["degraded"] is True
    assert patch["prefetch_diagnostics"]["reason"] == "PREFETCH_STAGE_FAILED"


def test_prefetch_node_empty_program_context_yields_no_grounding() -> None:
    agents = create_stub_agents()
    node = _structured_prefetch_node(agents)
    patch = node(_state(None))
    assert patch["grounding_snapshots"] == []
    # The stub degrades cleanly (no program_context ⇒ no plans).
    assert patch["prefetch_diagnostics"]["degraded"] is True

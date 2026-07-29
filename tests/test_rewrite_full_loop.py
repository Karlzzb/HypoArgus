"""rewrite_loop full-loop 编排单测（内部子 seam，provider-free、确定性）。

驱动 ``FakeRewriteDraftClient``（脚本化 draft/audit + spy），断言
``run_rewrite_full_loop`` 的 ``draft → lint → audit → revise一次`` 控制流：

- 干净 draft + 空 audit → 不 revise、emit str；
- audit 违规 → 触发一次 revise、不再二次自审；
- lint 违规（池外标记）→ 触发一次 revise；
- 无 citations → 跳过 audit；
- emit 边界裁剪（空产出 → ``None``，hitl2 逐字节拷回）；
- ``[[source_id]]`` 标记核心（emit 段含池内标记）。

与 ``test_rewrite_loop_seam.py``（外层 ``propose_rewrites`` 编排，S1–S3）互补：本测锁
真实 adapter 内部 full loop 的控制流契约，经内部子 seam 离线复现 Writer ``write_chapter`` 之形。
"""

from __future__ import annotations

from agents.rewrite_loop.loop import (
    AuditEnvelope,
    AuditViolation,
    FakeRewriteDraftClient,
    RewriteDraftEnvelope,
    RewriteLoopInput,
    run_rewrite_full_loop,
)
from agents.rewrite_loop.style_linter import STYLE_GUIDE_PATH
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
)
from infra.retrieval import RetrievalKind, Source

GUIDE = STYLE_GUIDE_PATH


# --------------------------------------------------------------------------- #
# 构造小工具
# --------------------------------------------------------------------------- #


def _hyp(hid: str) -> Hypothesis:
    return Hypothesis(
        hypothesis_id=hid,
        text=f"假设-{hid}",
        relation=HypothesisRelation.ADVANCE,
        status=HypothesisStatus.SUPPORTED,
    )


def _argument(aid: str, hid: str) -> Argument:
    return Argument(
        argument_id=aid,
        argument_type=ArgumentType.EVIDENCE,
        candidate_hypotheses=[_hyp(hid)],
    )


def _source(sid: str, snippet: str = "素材正文。") -> Source:
    return Source(
        source_id=sid,
        kind=RetrievalKind.NETWORK,
        origin="https://example.org",
        title="素材",
        snippet=snippet,
    )


def _inp(
    *,
    original_content: str = "## 五、培养目标与培养规格\n\n践行社会主义核心价值观。",
    citations: list[Source] | None = None,
    prev_paragraph_text: str | None = None,
) -> RewriteLoopInput:
    return RewriteLoopInput(
        paragraph_id="p0002",
        original_content=original_content,
        paragraph_summary="培养规格段。",
        arguments=[_argument("a1", "h1")],
        citations=list(citations if citations is not None else [_source("s1")]),
        prev_paragraph_text=prev_paragraph_text,
        tier="本科",
        domain=None,
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
    )


# --------------------------------------------------------------------------- #
# slice 1：干净 draft + 空 audit → 不 revise、emit str
# --------------------------------------------------------------------------- #


def test_clean_draft_no_violations_no_revise():
    clean = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。[[s1]]")
    llm = FakeRewriteDraftClient([clean], [AuditEnvelope()])

    out = run_rewrite_full_loop(_inp(), llm, GUIDE)

    assert out == clean.rewritten_text
    assert llm.draft_inputs == [None]  # 仅初稿、无 revise
    assert llm.audit_count == 1  # citations 非空 → 调一次 audit


def test_production_single_pass_skips_nested_audit_and_revise():
    """Outer rewrite gate owns retry; one paragraph attempt is one generation."""

    clean = RewriteDraftEnvelope(
        rewritten_text="重写段含社会主义核心价值观与工匠精神。[[s1]]"
    )
    llm = FakeRewriteDraftClient([clean], [AuditEnvelope()])

    out = run_rewrite_full_loop(
        _inp(),
        llm,
        GUIDE,
        enable_llm_repair=False,
    )

    assert out == clean.rewritten_text
    assert llm.draft_count == 1
    assert llm.audit_count == 0


# --------------------------------------------------------------------------- #
# slice 2：audit 违规 → 触发一次 revise、不再二次自审
# --------------------------------------------------------------------------- #


def test_audit_violation_triggers_one_revise_no_reaudit():
    clean = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。[[s1]]")
    revised = RewriteDraftEnvelope(rewritten_text="修订段含社会主义核心价值观与工匠精神。[[s1]]")
    llm = FakeRewriteDraftClient(
        [clean, revised],
        [AuditEnvelope(violations=[AuditViolation(citation_id="s1", excerpt="重写段")])],
    )

    out = run_rewrite_full_loop(_inp(), llm, GUIDE)

    assert out == revised.rewritten_text
    assert len(llm.draft_inputs) == 2  # 初稿 + 一次 revise
    assert llm.draft_inputs[0] is None
    assert llm.draft_inputs[1] is not None  # revise 带 violations
    assert llm.audit_count == 1  # revise 后不再二次自审


# --------------------------------------------------------------------------- #
# slice 3：lint 违规（池外标记）→ 触发一次 revise
# --------------------------------------------------------------------------- #


def test_lint_fabricated_marker_triggers_one_revise():
    dirty = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。[[bad]]")
    revised = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。[[s1]]")
    llm = FakeRewriteDraftClient([dirty, revised], [AuditEnvelope()])

    out = run_rewrite_full_loop(_inp(), llm, GUIDE)

    assert out == revised.rewritten_text
    assert len(llm.draft_inputs) == 2
    assert llm.draft_inputs[0] is None
    assert llm.draft_inputs[1] is not None  # lint 违规驱动 revise


# --------------------------------------------------------------------------- #
# slice 4：无 citations → 跳过 audit
# --------------------------------------------------------------------------- #


def test_no_citations_skips_audit():
    clean = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。")
    llm = FakeRewriteDraftClient([clean], [AuditEnvelope()])

    out = run_rewrite_full_loop(_inp(citations=[]), llm, GUIDE)

    assert out == clean.rewritten_text
    assert llm.draft_inputs == [None]
    assert llm.audit_count == 0  # 无引用池 → 不调 audit


# --------------------------------------------------------------------------- #
# slice 5：emit 边界裁剪——空产出 → None（hitl2 逐字节拷回）
# --------------------------------------------------------------------------- #


def test_empty_draft_returns_none():
    llm = FakeRewriteDraftClient([RewriteDraftEnvelope(rewritten_text="")], [AuditEnvelope()])

    out = run_rewrite_full_loop(_inp(), llm, GUIDE)

    assert out is None
    assert llm.audit_count == 0  # 空 draft → 不进 lint/audit


def test_revise_to_empty_returns_none():
    dirty = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。[[bad]]")
    llm = FakeRewriteDraftClient([dirty, RewriteDraftEnvelope(rewritten_text="")], [AuditEnvelope()])

    out = run_rewrite_full_loop(_inp(), llm, GUIDE)

    assert out is None  # revise 产空 → emit None
    assert len(llm.draft_inputs) == 2


# --------------------------------------------------------------------------- #
# slice 6：[[source_id]] 标记核心——emit 段含池内 source_id 标记
# --------------------------------------------------------------------------- #


def test_emitted_text_carries_in_pool_source_id_marker():
    clean = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。[[s1]]")
    llm = FakeRewriteDraftClient([clean], [AuditEnvelope()])

    out = run_rewrite_full_loop(_inp(citations=[_source("s1")]), llm, GUIDE)

    assert out is not None
    assert "[[s1]]" in out


# --------------------------------------------------------------------------- #
# audit 违规折为 self_audit_unmarked_derived_content（规则名与 Writer 一致）
# --------------------------------------------------------------------------- #


def test_audit_violations_fold_to_self_audit_rule_name():
    clean = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观与工匠精神。[[s1]]")
    revised = RewriteDraftEnvelope(rewritten_text="修订段含社会主义核心价值观与工匠精神。[[s1]]")
    llm = FakeRewriteDraftClient(
        [clean, revised],
        [AuditEnvelope(violations=[AuditViolation(citation_id="s1", excerpt="重写段")])],
    )

    run_rewrite_full_loop(_inp(), llm, GUIDE)

    # revise 收到的违规清单含 self_audit 折算条目（驱动 revise prompt）。
    revise_violations = llm.draft_inputs[1]
    assert revise_violations is not None
    assert any(v.rule == "self_audit_unmarked_derived_content" for v in revise_violations)

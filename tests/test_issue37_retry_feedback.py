"""五类非法 map 的带反馈重试测试（issue #37 验收②）。

五类非法 RewriteMap——null 绑定 / 标记≠绑定 / span 未命中 / span 多义 /
span 重叠——均必须触发「违规原因回喂 plan 重试」：spy 断言第二次调用收到
含违规原因的中文反馈；预算耗尽后降 KEEP，终稿该段逐字节=原文
（``resolve_rewrites`` + ``assemble_final_document`` 拼稿验证）。

绑定/标记两类在模型层硬校验（``RewriteMapEntry`` model_validator）即不可
表示，测试用 ``model_construct`` 旁路构造以验证代码层
``validate_rewrite_map`` 的纵深防御；span 三类只有代码层能判定（需原文）。
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from agents.hitl2.agent import assemble_final_document, resolve_rewrites
from agents.rewrite.agent import rewrite_paragraphs
from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEnvelope,
    RewriteMapEvidenceKind,
)
from domain import ParagraphRecord, SessionContext
from original_paragraphs import OriginalParagraphs
from partition import Paragraph

_ORIGINAL = (
    "人工智能是本专业的重要方向。人工智能课程体系建设持续推进，"
    "产业链包括上游研发企业与下游应用企业。"
)

_HIT_SPAN = "人工智能课程体系建设持续推进"


def _entry(
    *,
    span: str,
    bound: str | None = None,
    new_phrasing: str = "替换文本",
    bypass: bool = False,
) -> RewriteMapEntry:
    kwargs = {
        "original_span": span,
        "defect": "表述笼统",
        "action": "clarify",
        "evidence_kind": (
            RewriteMapEvidenceKind.EXTERNAL_CITATION
            if bound is not None or bypass
            else RewriteMapEvidenceKind.INTERNAL_ARITHMETIC
        ),
        "bound_evidence_id": bound,
        "delta_fact": "",
        "new_phrasing": new_phrasing,
    }
    if bypass:
        # 模型层硬校验的旁路构造（反序列化容错/model_construct 场景）。
        return RewriteMapEntry.model_construct(**kwargs)
    return RewriteMapEntry(**kwargs)


def _illegal_maps() -> dict[str, tuple[list[RewriteMapEntry], str]]:
    """五类非法 map：entry 列表 + 反馈中必须出现的违规原因关键词。"""

    return {
        "null_binding": (
            [
                _entry(
                    span=_HIT_SPAN,
                    bypass=True,  # external_citation + bound=None
                )
            ],
            "bound_evidence_id",
        ),
        "marker_mismatch": (
            [
                _entry(
                    span=_HIT_SPAN,
                    bound="web-abc123",
                    new_phrasing="替换文本[[web-other999]]",
                    bypass=True,  # 标记集合 ≠ {bound}
                )
            ],
            "标记集合",
        ),
        "span_not_found": (
            [_entry(span="原文中并不存在的一句话", bound=None)],
            "未命中原文",
        ),
        "span_ambiguous": (
            [_entry(span="人工智能", bound=None)],  # 原文出现 2 次
            "多义",
        ),
        "span_overlap": (
            [
                _entry(span="人工智能是本专业的重要方向", bound=None),
                _entry(span="重要方向。人工智能课程体系", bound=None),
            ],
            "重叠",
        ),
    }


class _IllegalThenLegalLlm:
    """前 N 次返回非法 map、之后返回合法 map 的 spy（记录 retry_feedback）。"""

    def __init__(
        self,
        paragraph_id: str,
        illegal_entries: list[RewriteMapEntry],
        *,
        illegal_call_count: int,
    ) -> None:
        self.paragraph_id = paragraph_id
        self.illegal_entries = illegal_entries
        self.illegal_call_count = illegal_call_count
        self.calls: list[str | None] = []

    def plan_rewrite(
        self, *, paragraph, decision, sources, session_context, retry_feedback=None
    ):
        self.calls.append(retry_feedback)
        if len(self.calls) <= self.illegal_call_count:
            return RewriteMapEnvelope.model_construct(
                map=RewriteMap.model_construct(
                    paragraph_id=self.paragraph_id,
                    entries=list(self.illegal_entries),
                    honest_empty=False,
                )
            )
        return RewriteMapEnvelope(
            map=RewriteMap(
                paragraph_id=self.paragraph_id,
                entries=[
                    RewriteMapEntry(
                        original_span=_HIT_SPAN,
                        defect="表述笼统",
                        action="clarify",
                        evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
                        bound_evidence_id=None,
                        delta_fact="",
                        new_phrasing="人工智能课程体系建设持续深入推进",
                    )
                ],
            )
        )


def _run(llm: object) -> tuple[ParagraphRecord, object]:
    paragraph = ParagraphRecord(
        paragraph_id="1",
        summary="专业建设",
        original_content=_ORIGINAL,
    )
    outcome = rewrite_paragraphs(
        decisions={},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles={},
        session_context=SessionContext(current_time=datetime.now(UTC)),
        query_time_range=None,
        llm=llm,
        paragraph_edit_points={
            "1": [
                {
                    "paragraph_id": "1",
                    "edit_class": "EDITORIAL",
                    "original_anchor": _HIT_SPAN,
                    "scope_description": "局部",
                    "rewrite_instruction": "把该句表述写得更准确",
                    "retrieval_query": None,
                }
            ]
        },
        credibility_judgments={
            "1": {
                "paragraph_id": "1",
                "paragraph_credibility": "doubtful",
                "edit_point_judgments": [
                    {
                        "edit_point_index": 0,
                        "citation_quality": None,
                        "rewrite_signal": "REWRITE",
                        "rewrite_reason": "需要更准确表述",
                        "refined_rewrite_instruction": None,
                    }
                ],
            }
        },
    )
    return paragraph, outcome


@pytest.mark.parametrize(
    ("case", "expect_keyword"),
    [
        (case, keyword) for case, (_, keyword) in _illegal_maps().items()
    ],
    ids=list(_illegal_maps()),
)
def test_illegal_map_retries_with_feedback_then_degrades_to_keep(
    case: str, expect_keyword: str
):
    """五类非法 map：反馈重试 → 耗尽降 KEEP → 终稿该段逐字节=原文。"""
    entries, _ = _illegal_maps()[case]
    llm = _IllegalThenLegalLlm("1", entries, illegal_call_count=99)

    paragraph, outcome = _run(llm)

    retry_limit = int(outcome.diagnostics["plan_retry_limit"])
    assert len(llm.calls) == retry_limit, "非法 map 必须触发重试直至预算耗尽"
    assert llm.calls[0] is None, "首次调用不带反馈"
    for attempt, feedback in enumerate(llm.calls[1:], start=2):
        assert feedback is not None, f"第 {attempt} 次调用必须收到违规反馈"
        assert expect_keyword in feedback, (
            f"第 {attempt} 次反馈须含违规原因关键词「{expect_keyword}」，"
            f"实际：{feedback!r}"
        )
    assert "1" not in outcome.proposed_rewrites
    assert outcome.diagnostics["plan_validation_exhausted_keep_count"] == 1
    assert outcome.diagnostics["rewrite_downgraded_to_keep_count"] == 1

    # 终稿该段逐字节=原文（hitl2 拼稿验证：无提议 → 拷回原文 bytes）
    original_paragraphs = OriginalParagraphs(
        [Paragraph(paragraph_id="1", content=_ORIGINAL.encode("utf-8"))]
    )
    resolved = resolve_rewrites(outcome.proposed_rewrites, [])
    final = assemble_final_document(original_paragraphs, resolved)
    assert final == _ORIGINAL.encode("utf-8")


@pytest.mark.parametrize(
    ("case", "expect_keyword"),
    [
        (case, keyword) for case, (_, keyword) in _illegal_maps().items()
    ],
    ids=list(_illegal_maps()),
)
def test_illegal_map_corrected_by_feedback_succeeds_on_retry(
    case: str, expect_keyword: str
):
    """反馈回喂后 LLM 修正为合法 map：第二次调用成功产出改写提议。"""
    entries, _ = _illegal_maps()[case]
    llm = _IllegalThenLegalLlm("1", entries, illegal_call_count=1)

    paragraph, outcome = _run(llm)

    assert len(llm.calls) == 2
    assert llm.calls[0] is None
    assert llm.calls[1] is not None and expect_keyword in llm.calls[1]
    proposal = outcome.proposed_rewrites.get("1")
    assert proposal is not None, "反馈修正后的合法 map 必须产出改写提议"
    assert "人工智能课程体系建设持续深入推进" in proposal
    assert outcome.approved_maps["1"].entries, "批准 map 必须落 outcome"


class _ValidationThenProviderFailureLlm:
    """第一次返回非法 map（validation 违规），第二次抛 provider 错误。"""

    def __init__(self, paragraph_id: str, illegal_entries: list[RewriteMapEntry]) -> None:
        self.paragraph_id = paragraph_id
        self.illegal_entries = illegal_entries
        self.calls: list[str | None] = []

    def plan_rewrite(
        self, *, paragraph, decision, sources, session_context, retry_feedback=None
    ):
        self.calls.append(retry_feedback)
        if len(self.calls) == 1:
            return RewriteMapEnvelope.model_construct(
                map=RewriteMap.model_construct(
                    paragraph_id=self.paragraph_id,
                    entries=list(self.illegal_entries),
                    honest_empty=False,
                )
            )
        raise RuntimeError("provider 抖动")


def test_provider_failure_after_validation_preserves_rejection_history():
    """validation 失败后接 provider 失败：违规历史保留（可观测性要求「校验
    拒绝记录」落 trace），但耗尽原因按 provider 失败归因——history 与归因
    分离，history 不随后续 provider 失败被清除。
    """
    entries, _ = _illegal_maps()["span_not_found"]
    llm = _ValidationThenProviderFailureLlm("1", entries)

    paragraph, outcome = _run(llm)

    assert "1" not in outcome.proposed_rewrites
    samples = outcome.diagnostics["validation_rejection_samples"]
    assert len(samples) == 1
    sample = samples[0]
    # 归因：最后一轮是 provider 失败 → 耗尽原因按 provider 记录
    assert sample["validation_reason"] == "RuntimeError: provider 抖动"
    # 历史：第一轮 validation 违规作为拒绝记录保留
    assert any(
        "未命中原文" in row for row in sample["plan_validation_violations"]
    )
    assert outcome.diagnostics["plan_validation_exhausted_keep_count"] == 0

"""Issue #35 acceptance tests: 证据单一命名空间与 prompt 契约层防幻觉。

All tests are provider-free and deterministic (no LLM calls, no network).

Coverage:
- retrieval 直通（ADR-0029）：``filter_web_bundle_sources`` 只做安全黑名单过滤，
  不做相关性/适用性裁决；丢弃理由逐源落盘 ``metadata["web_source_filter"]
  ["dropped_sources"]``；``real_retrieval`` 端到端落盘 + diagnostics 计数。
- plan prompt 空集变体：allowed set 为空时指令不含任何"必须携带 [[id]]"要求
  （NO_EVIDENCE 变体），含证据时用 WITH_EVIDENCE 变体。
- write prompt ``_entry_view``：``bound_evidence_id=None`` 时不序列化该 key
  （非法状态在序列化层不可表示）。
"""

from __future__ import annotations

import json
from datetime import datetime

from agents.retrieval.agent import real_retrieval
from agents.retrieval.contract import FakeSearchAgentRuntime
from agents.retrieval.source_quality import filter_web_bundle_sources
from agents.rewrite.plan_prompt import build_plan_prompt
from agents.rewrite.write_prompt import build_write_prompt
from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEvidenceKind,
)
from domain import (
    DEFAULT_SESSION_CONTEXT,
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSource,
    AISearchSourceConfidence,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)
from infra.retrieval import RetrievalKind, Source

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _bundle(
    item_id: str,
    *,
    paragraph_id: str = "p1",
    answer: str | None = "检索答案。",
    sources: list[AISearchSource] | None = None,
) -> AISearchEvidenceBundle:
    """构造测试用 AI 搜索证据 bundle。"""
    sources = sources or []
    return AISearchEvidenceBundle(
        item_id=item_id,
        paragraph_id=paragraph_id,
        task_id=item_id,
        query_id=item_id,
        query="检索查询",
        target_text="",
        answer=answer,
        sources=sources,
        source_ids=[source.source_id for source in sources],
        source_urls=[source.url for source in sources if source.url],
        evidence_type=(
            AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
            if sources
            else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
        ),
        source_confidence=(
            AISearchSourceConfidence.MULTI_SOURCE
            if sources
            else AISearchSourceConfidence.ANSWER_ONLY
        ),
        metadata={},
    )


_BLACKLISTED_SOURCE = AISearchSource(
    source_id="src_black",
    url="https://news.qq.com/rain/a/20240101",
    title="腾讯新闻报道",
)
_CLEAN_SOURCE = AISearchSource(
    source_id="src_clean",
    url="https://example.edu.cn/report",
    title="就业质量报告",
)


# --------------------------------------------------------------------------- #
# retrieval 直通 + 黑名单 metadata 取证
# --------------------------------------------------------------------------- #


def test_filter_web_bundle_sources_drops_blacklisted_and_records_reason():
    """黑名单来源被丢弃，source_id / url / 理由逐条落盘 metadata，干净来源直通。"""
    bundle = _bundle("item-1", sources=[_BLACKLISTED_SOURCE, _CLEAN_SOURCE])

    filtered, metrics = filter_web_bundle_sources(bundle)

    # 干净来源直通（不做相关性/适用性裁决，ADR-0029）
    assert [source.source_id for source in filtered.sources] == ["src_clean"]
    assert filtered.source_ids == ["src_clean"]
    assert filtered.answer == "检索答案。"

    # 黑名单丢弃理由落盘可取证
    dropped = filtered.metadata["web_source_filter"]["dropped_sources"]
    assert dropped == [
        {
            "source_id": "src_black",
            "url": "https://news.qq.com/rain/a/20240101",
            "reason": "DOMAIN:news.qq.com",
        }
    ]

    # metrics 计数
    assert metrics.web_source_count_before_blacklist == 2
    assert metrics.web_source_count_after_blacklist == 1
    assert metrics.web_source_blacklist_rejection_count == 1
    assert metrics.web_source_blacklist_rejection_by_reason == {"DOMAIN:news.qq.com": 1}


def test_filter_web_bundle_sources_all_dropped_degrades_to_answer_only():
    """全部被黑名单丢弃但有 answer → bundle 自洽降级为 ANSWER_ONLY。"""
    bundle = _bundle("item-1", sources=[_BLACKLISTED_SOURCE])

    filtered, metrics = filter_web_bundle_sources(bundle)

    assert filtered.sources == []
    assert filtered.evidence_type == AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
    assert filtered.source_confidence == AISearchSourceConfidence.ANSWER_ONLY
    assert metrics.web_source_blacklist_rejection_count == 1


class _BundleCannedRuntime(FakeSearchAgentRuntime):
    """在 diagnostic_output.flow_metrics.web_task 里携带 ai_search_bundles 的 Fake runtime。"""

    def __init__(self, bundles: list[AISearchEvidenceBundle]) -> None:
        super().__init__()
        self._bundles = bundles

    async def ainvoke_batch(self, payloads):
        outputs = [await self.ainvoke(payload) for payload in payloads]
        return {
            "request_id": "req",
            "document_id": "doc",
            "outputs": outputs,
            "diagnostic_output": {
                "paragraph_results": [],
                "flow_metrics": {
                    "web_task": {
                        "task-1": {
                            "ai_search_bundles": [
                                bundle.model_dump(mode="json")
                                for bundle in self._bundles
                            ],
                        }
                    }
                },
                "errors": [],
            },
        }


def test_real_retrieval_passthrough_with_blacklist_metadata():
    """real_retrieval 端到端：候选直通 + 黑名单丢弃理由落盘 bundle metadata。"""
    runtime = _BundleCannedRuntime(
        [
            _bundle("p1-ep0", sources=[_BLACKLISTED_SOURCE, _CLEAN_SOURCE]),
            # 零源 ANSWER_ONLY bundle 同样直通（检索层不做质量裁决）
            _bundle("p1-ep1", answer="仅有结论性回答。", sources=[]),
        ]
    )

    outcome = real_retrieval(
        argument_tree=[],
        hypotheses={},
        query_time_range=TimeRange(start_date="2024-01-01", end_date="2024-12-31"),
        session_context=SessionContext(
            session_id="test-session",
            current_time=datetime(2024, 1, 1),
        ),
        paragraph_list=[ParagraphRecord(paragraph_id="p1", original_content="内容")],
        paragraph_edit_points={
            "p1": [
                {"edit_class": "RETRIEVAL_AUGMENTED", "retrieval_query": "查询一"},
                {"edit_class": "RETRIEVAL_AUGMENTED", "retrieval_query": "查询二"},
            ]
        },
        runtime=runtime,
    )

    # 两个 bundle 都直通保留（含零源 ANSWER_ONLY）
    assert set(outcome.ai_search_bundles) == {"p1-ep0", "p1-ep1"}

    bundle = outcome.ai_search_bundles["p1-ep0"]
    assert [source.source_id for source in bundle.sources] == ["src_clean"]
    dropped = bundle.metadata["web_source_filter"]["dropped_sources"]
    assert [row["source_id"] for row in dropped] == ["src_black"]
    assert dropped[0]["reason"] == "DOMAIN:news.qq.com"

    # diagnostics 黑名单计数落盘
    diagnostics = outcome.diagnostics
    assert diagnostics.web_source_count_before_blacklist == 2
    assert diagnostics.web_source_count_after_blacklist == 1
    assert diagnostics.web_source_blacklist_rejection_count == 1
    assert diagnostics.web_source_blacklist_rejection_by_reason == {
        "DOMAIN:news.qq.com": 1
    }


# --------------------------------------------------------------------------- #
# plan prompt 空集变体（issue #35：非法状态在指令层不可表示）
# --------------------------------------------------------------------------- #


def _decision(source_ids: list[str]) -> ParagraphJudgmentDecision:
    return ParagraphJudgmentDecision(
        paragraph_id="p1",
        rewrite_type=ParagraphJudgmentRewriteType.FACT_CORRECTION,
        reason="测试",
        source_ids=source_ids,
    )


def _paragraph() -> ParagraphRecord:
    return ParagraphRecord(
        paragraph_id="p1",
        original_content="本专业共开设课程 19 门。",
        summary="",
    )


def _evidence_source(source_id: str = "s1") -> Source:
    return Source(
        source_id=source_id,
        kind=RetrievalKind.NETWORK,
        origin="example.edu.cn",
        title="就业质量报告",
        snippet="2025 年就业率为 95%。",
        locator="https://example.edu.cn/report",
        admission_status="ACCEPTED",
    )


def _payload_json(prompt: str) -> dict:
    """prompt = 指令段 + 空行 + 单行 JSON payload；取最后一行解析。"""
    return json.loads(prompt.rsplit("\n", 1)[-1])


def test_plan_prompt_no_evidence_variant_when_allowed_set_empty():
    """allowed set 为空时用 NO_EVIDENCE 变体：不含任何"必须携带 [[id]]"类指令。"""
    prompt = build_plan_prompt(
        paragraph=_paragraph(),
        decision=_decision(source_ids=[]),
        sources=[],
        session_context=DEFAULT_SESSION_CONTEXT,
    )

    # NO_EVIDENCE 变体：明示零证据、只允许 internal_arithmetic、指引 honest_empty
    assert "没有任何可用的外部证据来源" in prompt
    assert '仅可为 "internal_arithmetic"' in prompt
    assert "honest_empty" in prompt
    # 绝不出现"必须含 [[id]]"类指令（WITH_EVIDENCE 专属文案）
    assert "必须精确包含行内标记" not in prompt
    assert '"external_citation" 或' not in prompt

    payload = _payload_json(prompt)
    assert payload["eligibility_boundary"]["allowed_citation_ids"] == []


def test_plan_prompt_with_evidence_variant_when_allowed_set_nonempty():
    """allowed set 非空时用 WITH_EVIDENCE 变体：含 [[id]] 标记硬约束。"""
    prompt = build_plan_prompt(
        paragraph=_paragraph(),
        decision=_decision(source_ids=["s1"]),
        sources=[_evidence_source("s1")],
        session_context=DEFAULT_SESSION_CONTEXT,
    )

    assert "必须精确包含行内标记 [[bound_evidence_id]]" in prompt
    assert '"external_citation" 或 "internal_arithmetic"' in prompt
    # 不出现 NO_EVIDENCE 专属文案
    assert "没有任何可用的外部证据来源" not in prompt

    payload = _payload_json(prompt)
    assert payload["eligibility_boundary"]["allowed_citation_ids"] == ["s1"]


# --------------------------------------------------------------------------- #
# write prompt _entry_view：bound_evidence_id=None 不序列化该 key
# --------------------------------------------------------------------------- #


def _entry(bound_evidence_id: str | None) -> RewriteMapEntry:
    bound = bound_evidence_id is not None
    return RewriteMapEntry(
        original_span="原句",
        defect="缺少依据",
        action="补充",
        evidence_kind=(
            RewriteMapEvidenceKind.INTERNAL_ARITHMETIC
            if bound_evidence_id is None
            else RewriteMapEvidenceKind.EXTERNAL_CITATION
        ),
        bound_evidence_id=bound_evidence_id,
        delta_fact="",
        # issue #37 硬校验：有绑定则 new_phrasing 必须携带对应 [[id]] 标记。
        new_phrasing=f"新句 [[{bound_evidence_id}]]" if bound else "新句",
    )


def test_write_prompt_entry_view_omits_none_bound_evidence_id():
    """``bound_evidence_id=None`` 时 approved_rewrite_map entry 不携带该 key。"""
    prompt = build_write_prompt(
        paragraph=_paragraph(),
        approved_map=RewriteMap(paragraph_id="p1", entries=[_entry(None)]),
        sources=[],
    )

    entry_view = _payload_json(prompt)["approved_rewrite_map"][0]
    assert "bound_evidence_id" not in entry_view
    assert entry_view["evidence_kind"] == "internal_arithmetic"


def test_write_prompt_entry_view_keeps_bound_evidence_id():
    """绑定了证据时 ``bound_evidence_id`` 正常序列化。"""
    prompt = build_write_prompt(
        paragraph=_paragraph(),
        approved_map=RewriteMap(paragraph_id="p1", entries=[_entry("s1")]),
        sources=[_evidence_source("s1")],
    )

    entry_view = _payload_json(prompt)["approved_rewrite_map"][0]
    assert entry_view["bound_evidence_id"] == "s1"
    assert entry_view["evidence_kind"] == "external_citation"


def test_rewrite_map_entry_normalizes_none_sentinels():
    """LLM 输出的空值哨兵在契约边界折叠为 None（issue #35 评审发现）。

    prompt 允许无证据场景填 ``null`` 或字面 ``"none"``；生产路径
    （pydantic 校验）必须把它们归一为 ``None``，否则 write prompt 会把
    哨兵字符串序列化给 writer，「非法状态不可表示」在主路径落空。
    """
    for sentinel in ("none", "None", "NONE", "null", "", "  "):
        entry = RewriteMapEntry(
            original_span="原句",
            defect="缺少依据",
            action="补充",
            evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
            bound_evidence_id=sentinel,
            delta_fact="",
            new_phrasing="新句",
        )
        assert entry.bound_evidence_id is None, f"sentinel {sentinel!r} 未归一"

    # 真实 source_id 不受影响
    assert _entry("s1").bound_evidence_id == "s1"

"""回放回归测试（issue #37 验收①）：trace ba688976 三个事故段落的回放。

诊断基线（``tests/fixtures/issue37_trace_ba688976.json``，逐字提取自
``var/trace-ba688976e9ee4302a2a5bcf1efcfb3bc.json``）：

- 段 14.2：plan 产出 ``external_citation`` 但 ``bound_evidence_id=null`` 的
  非法 entry（write 忠实执行后 12 个编造书名进终稿）——契约硬校验必须拒绝，
  重试耗尽降 KEEP，该段不进 proposed_rewrites；
- 段 0：批准锚点仅 3 个词（新产业 / 产业集群 / 产业链中下游企业），write
  在锚点区外插入两句带引用的新事实并破坏 ``**`` 加粗标记——确定性 applier
  区间拼接保证未覆盖区域与原文逐字节一致；
- 段 18：批准锚点仅「签名」二字，write 删掉 5 处 ``</td><td>`` 打烂 HTML
  表格——applier 只替换锚点 span，表格标记计数不变。

每个回放同时用 trace 中的 ``bad_proposed_rewrite`` 作反例：zone 校验必须
能捕获当年 write LLM 产出的坏文本。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from agents.hitl2.agent import assemble_final_document, resolve_rewrites
from agents.hitl2.contract import ConfirmRewriteOp
from agents.rewrite.agent import rewrite_paragraphs
from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEnvelope,
    RewriteMapEvidenceKind,
)
from domain import (
    AISearchEvidenceBundle,
    ParagraphRecord,
    SessionContext,
)
from original_paragraphs import OriginalParagraphs
from partition import Paragraph

_FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "issue37_trace_ba688976.json"
)


def _load_fixture() -> dict:
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def _build_state(fixture: dict, paragraph_id: str) -> tuple[
    ParagraphRecord,
    dict[str, list[dict[str, object]]],
    dict[str, dict[str, object]],
    dict[str, AISearchEvidenceBundle],
]:
    """从 fixture 逐字还原该段的 rewrite_paragraphs 输入。"""

    row = fixture["paragraphs"][paragraph_id]
    record = row["paragraph_record"]
    paragraph = ParagraphRecord(
        paragraph_id=paragraph_id,
        summary=record.get("summary", ""),
        original_content=record["original_content"],
    )
    paragraph_edit_points = {paragraph_id: row["edit_points"]}
    credibility_judgments = {paragraph_id: row["credibility_judgment"]}
    bundles = {
        item_id: AISearchEvidenceBundle(**bundle)
        for item_id, bundle in (row["ai_search_bundles"] or {}).items()
    }
    return paragraph, paragraph_edit_points, credibility_judgments, bundles


def _run_rewrite(
    paragraph: ParagraphRecord,
    paragraph_edit_points: dict[str, list[dict[str, object]]],
    credibility_judgments: dict[str, dict[str, object]],
    bundles: dict[str, AISearchEvidenceBundle],
    llm: object,
):
    return rewrite_paragraphs(
        decisions={},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles=bundles,
        session_context=SessionContext(current_time=datetime.now(UTC)),
        query_time_range=None,
        llm=llm,
        paragraph_edit_points=paragraph_edit_points,
        credibility_judgments=credibility_judgments,
    )


def _final_document_bytes(
    paragraph: ParagraphRecord,
    proposed_rewrites: dict[str, str],
) -> bytes:
    """经 hitl2 拼终稿：全部提议确认后 assemble_final_document。"""

    original_paragraphs = OriginalParagraphs(
        [
            Paragraph(
                paragraph_id=paragraph.paragraph_id,
                content=paragraph.original_content.encode("utf-8"),
            )
        ]
    )
    resolved = resolve_rewrites(
        proposed_rewrites,
        [ConfirmRewriteOp(paragraph_id=pid) for pid in proposed_rewrites],
    )
    return assemble_final_document(original_paragraphs, resolved)


def _zone_consistent(original: str, final: str, spans: list[str]) -> bool:
    """zone 校验：final 是否只改动了 ``spans`` 覆盖的区间。

    即存在一组替换文本使 final == 原文按 span 区间逐段拼接；未覆盖区域
    必须与原文逐字节一致（顺序、内容均不可变）。

    管线对提议文本做首尾空白归一（``_strip_raw_citation_markers`` 尾部
    ``.strip()``，pre-existing 行为），故比较前两侧先做同样归一——zone
    校验锁定的是「内容区域零改动」，不含首尾空白。
    """

    original = original.strip()
    final = final.strip()
    intervals = sorted(
        (original.find(span), original.find(span) + len(span)) for span in spans
    )
    uncovered: list[str] = []
    cursor = 0
    for start, end in intervals:
        uncovered.append(original[cursor:start])
        cursor = end
    uncovered.append(original[cursor:])

    if not final.startswith(uncovered[0]):
        return False
    pos = len(uncovered[0])
    for segment in uncovered[1:-1]:
        found = final.find(segment, pos) if segment else pos
        if found < 0:
            return False
        pos = found + len(segment)
    tail = uncovered[-1]
    return final.endswith(tail) and pos <= len(final) - len(tail)


class _AlwaysInvalidPlanLlm:
    """模拟结构化输出边界：plan 每次产出非法 entry（ValidationError 冒出）。"""

    def __init__(self, new_phrasing: str) -> None:
        self.new_phrasing = new_phrasing
        self.calls: list[str | None] = []

    def plan_rewrite(
        self, *, paragraph, decision, sources, session_context, retry_feedback=None
    ):
        self.calls.append(retry_feedback)
        # 诊断基线段 14.2 的非法产出：external_citation 但 bound_evidence_id
        # 缺省——契约硬校验在模型边界即拒绝（ValidationError 冒出 seam）。
        RewriteMapEntry(
            original_span=paragraph.original_content[:20],
            defect="图书文献种类表述笼统",
            action="enumerate_literature",
            evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
            bound_evidence_id=None,
            delta_fact="",
            new_phrasing=self.new_phrasing,
        )
        raise AssertionError("契约硬校验必须拒绝 null 绑定的 external_citation")


class _ModelConstructBypassLlm:
    """纵深防御回放：用 model_construct 旁路模型校验，返回非法 map。"""

    def __init__(self, paragraph_id: str, original_span: str, new_phrasing: str) -> None:
        self.paragraph_id = paragraph_id
        self.original_span = original_span
        self.new_phrasing = new_phrasing
        self.calls: list[str | None] = []

    def plan_rewrite(
        self, *, paragraph, decision, sources, session_context, retry_feedback=None
    ):
        self.calls.append(retry_feedback)
        illegal_entry = RewriteMapEntry.model_construct(
            original_span=self.original_span,
            defect="图书文献种类表述笼统",
            action="enumerate_literature",
            evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
            bound_evidence_id=None,
            delta_fact="",
            new_phrasing=self.new_phrasing,
        )
        return RewriteMapEnvelope.model_construct(
            map=RewriteMap.model_construct(
                paragraph_id=self.paragraph_id,
                entries=[illegal_entry],
                honest_empty=False,
            )
        )


class _FixedMapLlm:
    """返回一份合法 RewriteMap 的 spy（记录 retry_feedback 序列）。"""

    def __init__(self, rewrite_map: RewriteMap) -> None:
        self.rewrite_map = rewrite_map
        self.calls: list[str | None] = []

    def plan_rewrite(
        self, *, paragraph, decision, sources, session_context, retry_feedback=None
    ):
        self.calls.append(retry_feedback)
        return RewriteMapEnvelope(map=self.rewrite_map)


# --------------------------------------------------------------------------- #
# 段 14.2：非法 entry（null 绑定的编造引用）必须被拒绝，耗尽降 KEEP
# --------------------------------------------------------------------------- #

_FABRICATED_PHRASING = (
    "专业类图书文献主要包括：例如，《中华人民共和国标准化法》、"
    "《工业机器人安全规范》、《工业机器人编程和操作指南》等相关政策法规、"
    "行业标准和技术规范，以及《工业机器人设计与应用手册》等设计手册。"
)


def test_14_2_validation_error_plan_rejected_and_degrades_to_keep():
    """结构化输出边界抛 ValidationError → 回喂重试耗尽 → KEEP，终稿=原文。"""
    fixture = _load_fixture()
    paragraph, edit_points, judgments, bundles = _build_state(fixture, "14.2")
    llm = _AlwaysInvalidPlanLlm(_FABRICATED_PHRASING)

    outcome = _run_rewrite(paragraph, edit_points, judgments, bundles, llm)

    assert "14.2" not in outcome.proposed_rewrites, (
        "非法 plan 输出（编造引用）不得进入 proposed_rewrites"
    )
    assert len(llm.calls) == int(outcome.diagnostics["plan_retry_limit"]), (
        "校验失败后必须把违规原因回喂 plan 重试，直至预算耗尽"
    )
    assert outcome.diagnostics["plan_validation_exhausted_keep_count"] == 1
    assert outcome.diagnostics["rewrite_downgraded_to_keep_count"] == 1
    # 编造书名不得出现在任何产出中
    assert "《中华人民共和国标准化法》" not in str(outcome.proposed_rewrites)

    final = _final_document_bytes(paragraph, outcome.proposed_rewrites)
    assert final == paragraph.original_content.encode("utf-8"), (
        "降 KEEP 后终稿该段必须逐字节=原文"
    )


def test_14_2_model_construct_bypass_caught_by_code_validation():
    """model_construct 旁路模型校验的非法 map，由代码级 span/绑定校验兜捕。"""
    fixture = _load_fixture()
    paragraph, edit_points, judgments, bundles = _build_state(fixture, "14.2")
    anchor = edit_points["14.2"][0]["original_anchor"]
    llm = _ModelConstructBypassLlm("14.2", anchor, _FABRICATED_PHRASING)

    outcome = _run_rewrite(paragraph, edit_points, judgments, bundles, llm)

    assert "14.2" not in outcome.proposed_rewrites
    assert len(llm.calls) == int(outcome.diagnostics["plan_retry_limit"])
    # 第二次调用必须收到含违规原因的中文反馈（绑定缺失）
    assert llm.calls[0] is None
    assert llm.calls[1] is not None and "bound_evidence_id" in llm.calls[1]
    assert outcome.diagnostics["plan_validation_exhausted_keep_count"] == 1

    final = _final_document_bytes(paragraph, outcome.proposed_rewrites)
    assert final == paragraph.original_content.encode("utf-8")


# --------------------------------------------------------------------------- #
# 段 0：批准锚点仅 3 个词，applier 保证锚点区外零改动
# --------------------------------------------------------------------------- #


def test_0_legal_map_leaves_uncovered_zones_byte_identical():
    """合法 map（只覆盖 3 个锚点 span）经 applier 后未覆盖区域逐字节=原文。"""
    fixture = _load_fixture()
    paragraph, edit_points, judgments, bundles = _build_state(fixture, "0")
    original = paragraph.original_content
    source_ep0 = bundles["0-ep0"].sources[0].source_id
    source_ep1 = bundles["0-ep1"].sources[0].source_id

    rewrite_map = RewriteMap(
        paragraph_id="0",
        entries=[
            RewriteMapEntry(
                original_span="新产业",
                defect="新产业表述未与最新政策语境对齐",
                action="align_with_evidence",
                evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
                bound_evidence_id=source_ep0,
                delta_fact="新产业语境补充",
                new_phrasing=f"新产业（含战略性新兴产业方向）[[{source_ep0}]]",
            ),
            RewriteMapEntry(
                original_span="产业集群",
                defect="产业集群表述需补充证据",
                action="align_with_evidence",
                evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
                bound_evidence_id=source_ep1,
                delta_fact="产业集群语境补充",
                new_phrasing=f"产业集群协同发展[[{source_ep1}]]",
            ),
            RewriteMapEntry(
                original_span="产业链中下游企业",
                defect="表述笼统",
                action="clarify",
                evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
                bound_evidence_id=None,
                delta_fact="",
                new_phrasing="产业链中下游各环节企业",
            ),
        ],
    )
    llm = _FixedMapLlm(rewrite_map)

    outcome = _run_rewrite(paragraph, edit_points, judgments, bundles, llm)

    proposal = outcome.proposed_rewrites.get("0")
    assert proposal is not None, "合法 map 必须产出改写提议"
    assert outcome.approved_maps["0"].model_dump(mode="json")["entries"], (
        "批准的 RewriteMap 全文必须落 outcome 供 trace 回放"
    )
    spans = [entry.original_span for entry in rewrite_map.entries]
    assert _zone_consistent(original, proposal, spans), (
        "applier 产出在锚点 span 之外的区域必须与原文逐字节一致"
    )
    # 加粗标记不断裂（诊断基线：write LLM 曾把 36 处 ** 改成 34 处）
    assert proposal.count("**") == original.count("**")

    final = _final_document_bytes(paragraph, outcome.proposed_rewrites)
    final_text = final.decode("utf-8")
    assert _zone_consistent(original, final_text, spans)

    # 反例：当年 write LLM 的坏文本（越界插入新事实 + 破坏 **）必须被
    # zone 校验捕获。
    bad = fixture["paragraphs"]["0"]["bad_proposed_rewrite"]
    assert not _zone_consistent(original, bad, spans), (
        "zone 校验必须能捕获 write LLM 在锚点区外插入新事实的坏文本"
    )
    assert bad.count("**") != original.count("**")


# --------------------------------------------------------------------------- #
# 段 18：批准锚点仅「签名」，表格结构必须保全
# --------------------------------------------------------------------------- #


def test_18_single_anchor_replacement_preserves_table_structure():
    """锚点「签名」单 entry 替换后，``</td><td>`` 等表格标记计数不变。"""
    fixture = _load_fixture()
    paragraph, edit_points, judgments, bundles = _build_state(fixture, "18")
    original = paragraph.original_content

    rewrite_map = RewriteMap(
        paragraph_id="18",
        entries=[
            RewriteMapEntry(
                original_span="签名",
                defect="签署栏表述不完整",
                action="clarify",
                evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
                bound_evidence_id=None,
                delta_fact="",
                new_phrasing="签名（手写或电子签章）",
            )
        ],
    )
    llm = _FixedMapLlm(rewrite_map)

    outcome = _run_rewrite(paragraph, edit_points, judgments, bundles, llm)

    proposal = outcome.proposed_rewrites.get("18")
    assert proposal is not None, "合法 map 必须产出改写提议"
    for token in ("<table", "</table>", "<tr", "</tr>", "<td", "</td>"):
        assert proposal.count(token) == original.count(token), (
            f"表格标记 {token!r} 计数必须不变"
        )
    assert "</td><td>" in proposal
    assert "签名（手写或电子签章）" in proposal
    assert _zone_consistent(original, proposal, ["签名"])

    # 反例：当年 write LLM 的坏文本删掉 5 处 </td><td>，zone 校验与计数
    # 断言都必须能捕获。
    bad = fixture["paragraphs"]["18"]["bad_proposed_rewrite"]
    assert bad.count("</td><td>") != original.count("</td><td>")
    assert not _zone_consistent(original, bad, ["签名"])

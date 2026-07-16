"""rewrite_loop seam provider-free 单测：经 ``FakeRewriteLlmClient`` 驱动
``propose_rewrites``，断言 ``RewriteLoopOutcome``（S1 tracer）。

按主智能体「一缝一 Fake」约定，``FakeRewriteLlmClient`` 同时是单测与（后续）真跑注入点。
本测只触 public seam——contract（``RewriteLlmClient`` Protocol + ``FakeRewriteLlmClient`` spy）
→ agent（``propose_rewrites`` 纯函数）→ test，一刀切穿。不触真实 provider SDK、不触任何
client 私有属性；实现细节（重试退避、SDK tool-call 解析）一律不测。

S1 薄路径：单触达段经 Fake 桩端到端成立——首段 ``prev_paragraph_text is None``（spy 断言）、
``proposed_rewrites[pid]`` 含 Fake 脚本给出的 ``[[source_id]]`` 标记文本、调用前后
``argument_tree`` 不变、outcome 只含 ``proposed_rewrites`` 与 ``errors``。链式多段承接（S2）
与降级（S3）留给后续 slice。
"""

from __future__ import annotations

from agents.rewrite_loop import (
    FakeRewriteLlmClient,
    RewriteLoopOutcome,
    propose_rewrites,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentStatus,
    ArgumentType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
    ParagraphRecord,
)
from infra.retrieval import Source
from original_paragraphs import OriginalParagraphs

# --------------------------------------------------------------------------- #
# 构造小工具（与 test_writeback 同形：原文表 + paragraph_list + 假说 / 节点）
# --------------------------------------------------------------------------- #


def _store(*paragraphs: tuple[str, str]) -> OriginalParagraphs:
    """从 (paragraph_id, text) 序列构造只读原文表（文本以 utf-8 编码固化）。"""

    from partition import Paragraph

    return OriginalParagraphs(
        [Paragraph(pid, text.encode("utf-8")) for pid, text in paragraphs]
    )


def _paragraph_list(
    store: OriginalParagraphs,
    argument_tree: list[Argument],
    summaries: dict[str, str] | None = None,
) -> list[ParagraphRecord]:
    """从原文表 + 树构造 paragraph_list（original_content 取自段 bytes 解码，与 parse 同源）。"""

    summaries = summaries or {}
    by_para: dict[str, list[str]] = {}
    for a in argument_tree:
        by_para.setdefault(getattr(a, "_test_paragraph_id", "p0001"), []).append(a.argument_id)
    return [
        ParagraphRecord(
            paragraph_id=pid,
            summary=summaries.get(pid, ""),
            original_content=store.get(pid).decode("utf-8", errors="surrogateescape"),
            argument_tree_ids=by_para.get(pid, []),
        )
        for pid in store.paragraph_ids()
    ]


def _hyp(
    hid: str,
    *,
    relation: HypothesisRelation = HypothesisRelation.OPPOSE,
    status: HypothesisStatus = HypothesisStatus.SUPPORTED,
    text: str | None = None,
) -> Hypothesis:
    return Hypothesis(
        hypothesis_id=hid,
        text=text or f"假设-{hid}",
        relation=relation,
        status=status,
    )


def _argument(
    argument_id: str,
    *,
    paragraph_id: str,
    argument_type: ArgumentType = ArgumentType.EVIDENCE,
    status: ArgumentStatus = ArgumentStatus.UNVERIFIED,
    content: str = "",
    candidates: list[Hypothesis] | None = None,
) -> Argument:
    arg = Argument(
        argument_id=argument_id,
        argument_type=argument_type,
        status=status,
        candidate_hypotheses=list(candidates or []),
    )
    object.__setattr__(arg, "_test_paragraph_id", paragraph_id)
    object.__setattr__(arg, "_test_content", content)
    return arg


# --------------------------------------------------------------------------- #
# S1 tracer：单触达段端到端
# --------------------------------------------------------------------------- #


def test_single_touched_paragraph_tracer_emits_marked_text_prev_none():
    """S1 tracer：单触达段经 Fake 驱动 ``propose_rewrites``，产出合法 ``RewriteLoopOutcome``。

    一刀切穿 contract → agent → test：证明 provider-free 端到端路径成立，先于任何真实 provider。
    - 唯一触达段 ``p0002`` 承接其前未触达段 ``p0001`` 的 ``original_content``（``prev_paragraph_text
      == "主论点。"``，S2 链式承接：未触达段推进 running）；首触达段前无未触达段时才为 ``None``
      （见 ``test_consecutive_touched_paragraphs_chain_prev_to_previous_rewrite``）。
    - ``proposed_rewrites[pid]`` 含 Fake 脚本给出的 ``[[source_id]]`` 标记文本。
    - outcome 只含 ``proposed_rewrites`` 与 ``errors`` 两通道。
    - 调用前后 ``argument_tree`` 不变（不碰树）。
    """

    store = _store(("p0001", "主论点。"), ("p0002", "分论点原文。"))
    source = Source(
        source_id="s1",
        kind="network",
        origin="url",
        snippet="本专业面向新一代信息技术产业人才需求。",
    )
    argument_tree = [
        _argument(
            "n0",
            paragraph_id="p0001",
            argument_type=ArgumentType.MAIN_CLAIM,
            content="主论点。",
        ),
        _argument(
            "n1",
            paragraph_id="p0002",
            content="分论点原文。",
            candidates=[_hyp("h1", status=HypothesisStatus.SUPPORTED)],
        ),
    ]
    citations = {"n1": [source]}

    marked_text = "本专业面向新一代信息技术产业人才需求[[s1]]，培养规格有据可循。"

    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        assert pid == "p0002"
        assert original_content == "分论点原文。"  # T-02：seam 收到段原文
        return marked_text

    llm = FakeRewriteLlmClient(propose_factory=factory)
    snapshot = [n.model_dump() for n in argument_tree]

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree, {"p0002": "分论点摘要"}),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    # outcome 形状：仅 proposed_rewrites 与 errors；标记文本落地。
    assert isinstance(outcome, RewriteLoopOutcome)
    assert outcome.proposed_rewrites == {"p0002": marked_text}
    assert "[[s1]]" in outcome.proposed_rewrites["p0002"]
    assert outcome.errors == []

    # spy：唯一一次调用收到链式承接 prev == 前未触达段 p0001 原文 + 段上下文。
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call.paragraph_id == "p0002"
    assert call.prev_paragraph_text == "主论点。"  # 承接前未触达段 original_content
    assert call.original_content == "分论点原文。"

    # 不碰 argument_tree。
    assert [n.model_dump() for n in argument_tree] == snapshot


# --------------------------------------------------------------------------- #
# S2 链式承接：running prev_paragraph_text 逐段推进
# --------------------------------------------------------------------------- #


def test_consecutive_touched_paragraphs_chain_prev_to_previous_rewrite():
    """S2：相邻两触达段——后段 ``propose_rewrite`` 收到的 prev == 前段重写产出。

    链式承接核心：触达段调 seam 时多带 running 值，拿到重写产出后以该产出更新 running，
    故第二触达段见到的是第一触达段的重写文本（非 ``original_content``、非 ``None``）。
    首触达段前无可推进段 → ``prev_paragraph_text is None``。段序与 ``paragraph_list`` 一致。
    """

    store = _store(("p0001", "原文一。"), ("p0002", "原文二。"))
    argument_tree = [
        _argument(
            "n1",
            paragraph_id="p0001",
            content="原文一。",
            candidates=[_hyp("h1", status=HypothesisStatus.SUPPORTED)],
        ),
        _argument(
            "n2",
            paragraph_id="p0002",
            content="原文二。",
            candidates=[_hyp("h2", status=HypothesisStatus.SUPPORTED)],
        ),
    ]
    citations: dict[str, list[Source]] = {}

    rewrites = {"p0001": "重写一[[s1]]。", "p0002": "重写二[[s2]]。"}

    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        return rewrites[pid]

    llm = FakeRewriteLlmClient(propose_factory=factory)

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    # 顺序保真：proposed_rewrites 段序与 paragraph_list 一致。
    assert list(outcome.proposed_rewrites) == ["p0001", "p0002"]
    assert outcome.proposed_rewrites == rewrites

    # 链式承接：首段 prev None，次段 prev == 前段重写产出。
    assert len(llm.calls) == 2
    assert llm.calls[0].paragraph_id == "p0001"
    assert llm.calls[0].prev_paragraph_text is None
    assert llm.calls[1].paragraph_id == "p0002"
    assert llm.calls[1].prev_paragraph_text == rewrites["p0001"]


def test_untouched_paragraph_between_touched_feeds_its_original_to_next():
    """S2：触达-未触达-触达三段——后触达段承接中间未触达段的 ``original_content``。

    链式承接 running 值在未触达段取其 ``original_content``（逐字节）：中间未触达段不入
    ``proposed_rewrites``（→ hitl2 逐字节拷回原文），但其原文即该段终稿真实形态 → 推进 running，
    故末段 ``propose_rewrite`` 见到的是中段原文（而非前触达段的重写产出）。
    """

    store = _store(
        ("p0001", "前段原文。"),
        ("p0002", "中段未触达原文。"),
        ("p0003", "后段原文。"),
    )
    argument_tree = [
        _argument(
            "n1",
            paragraph_id="p0001",
            content="前段原文。",
            candidates=[_hyp("h1", status=HypothesisStatus.SUPPORTED)],
        ),
        # p0002：无 supported 假说、无命中 citation → 未触达。
        _argument("n2", paragraph_id="p0002", content="中段未触达原文。"),
        _argument(
            "n3",
            paragraph_id="p0003",
            content="后段原文。",
            candidates=[_hyp("h3", status=HypothesisStatus.SUPPORTED)],
        ),
    ]
    citations: dict[str, list[Source]] = {}

    rewrites = {"p0001": "重写一[[s1]]。", "p0003": "重写三[[s3]]。"}

    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        return rewrites[pid]

    llm = FakeRewriteLlmClient(propose_factory=factory)

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    # 未触达段不出现在 proposed_rewrites；段序保真（跳过中段，仍按 paragraph_list 序）。
    assert "p0002" not in outcome.proposed_rewrites
    assert list(outcome.proposed_rewrites) == ["p0001", "p0003"]
    assert outcome.proposed_rewrites == rewrites
    assert outcome.errors == []

    # 链式承接：中段未触达 → running 取其 original_content，末段 prev == 中段原文（逐字节）。
    assert len(llm.calls) == 2
    assert llm.calls[0].paragraph_id == "p0001"
    assert llm.calls[0].prev_paragraph_text is None
    assert llm.calls[1].paragraph_id == "p0003"
    assert llm.calls[1].prev_paragraph_text == "中段未触达原文。"


def test_propose_rewrites_manifest_closure_signature_unchanged():
    """S1：``propose_rewrites`` 外层签名与 ``RewriteLoopOutcome`` 返回类型与既有一致。

    manifest ``real`` 闭包 ``partial(propose_rewrites, llm=...)`` 不感知 ``prev_paragraph_text``
    （子智能体内部参数）：闭包只绑 ``llm``，其余位置参数由节点从 state 喂入，新参数不外溢。
    本测把「外层签名不增 ``prev_paragraph_text`` 形参」锁为回归。
    """

    import inspect

    sig = inspect.signature(propose_rewrites)
    params = list(sig.parameters)
    # 外层参数（manifest 闭包不绑、由节点喂）：argument_tree / citations / paragraph_list /
    # session_context / query_time_range / llm。无 prev_paragraph_text（子智能体内部、主图不可见）。
    assert params == [
        "argument_tree",
        "citations",
        "paragraph_list",
        "session_context",
        "query_time_range",
        "llm",
    ]
    assert sig.return_annotation == RewriteLoopOutcome.__name__


# --------------------------------------------------------------------------- #
# 触达判定 + 降级与省略：per-段抛错 / 空串省略 / 触达边界
# --------------------------------------------------------------------------- #


def test_llm_raise_on_touched_paragraph_omits_logs_others_unaffected():
    """触达段 LLM 抛错 → 该段省略（不入 ``proposed_rewrites``）+ ``errors`` 记既定格式日志，
    他段不受牵连；链式承接 running 回退该段 ``original_content``（终稿真实形态）。

    per-段捕获（``except Exception``）保证单点 LLM 故障不杀全树：抛错段省略、回退原文、
    记 ``[rewrite_loop] {pid}: ExcType: msg`` 日志；前后触达段仍正常提议。抛错段的终稿真实
    形态 = 原文 → running 以 ``original_content`` 推进，故后段承接的是抛错段原文（非前段重写
    产出）。全程 ``argument_tree`` 不变。
    """

    store = _store(
        ("p0001", "原文一。"),
        ("p0002", "原文二。"),
        ("p0003", "原文三。"),
    )
    argument_tree = [
        _argument(
            "n1",
            paragraph_id="p0001",
            content="原文一。",
            candidates=[_hyp("h1", status=HypothesisStatus.SUPPORTED)],
        ),
        _argument(
            "n2",
            paragraph_id="p0002",
            content="原文二。",
            candidates=[_hyp("h2", status=HypothesisStatus.SUPPORTED)],
        ),
        _argument(
            "n3",
            paragraph_id="p0003",
            content="原文三。",
            candidates=[_hyp("h3", status=HypothesisStatus.SUPPORTED)],
        ),
    ]
    citations: dict[str, list[Source]] = {}

    rewrites = {"p0001": "重写一[[s1]]。", "p0003": "重写三[[s3]]。"}

    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        if pid == "p0002":
            raise RuntimeError("boom")
        return rewrites[pid]

    llm = FakeRewriteLlmClient(propose_factory=factory)
    snapshot = [n.model_dump() for n in argument_tree]

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    # 抛错段省略、他段不受牵连。
    assert "p0002" not in outcome.proposed_rewrites
    assert outcome.proposed_rewrites == {
        "p0001": rewrites["p0001"],
        "p0003": rewrites["p0003"],
    }

    # errors：唯一一条既定格式日志（``[rewrite_loop] {pid}: ExcType: msg``）。
    assert outcome.errors == ["[rewrite_loop] p0002: RuntimeError: boom"]

    # spy：三段皆被调（触达判定通过，抛错在 LLM 层）；链式承接——抛错段回退原文。
    assert [c.paragraph_id for c in llm.calls] == ["p0001", "p0002", "p0003"]
    assert llm.calls[0].prev_paragraph_text is None
    assert llm.calls[1].prev_paragraph_text == rewrites["p0001"]  # 前触达段重写产出
    assert llm.calls[2].prev_paragraph_text == "原文二。"  # 抛错段回退 original_content

    # 不碰 argument_tree。
    assert [n.model_dump() for n in argument_tree] == snapshot


def test_llm_returns_empty_or_none_omits_without_error():
    """触达段 LLM 返回空串 / ``None`` → 该段省略（不入 ``proposed_rewrites``）且不计为失败
    error；链式承接 running 回退该段 ``original_content``。

    ``None`` / 空串 = 「选择不提议」（省略、非失败）：区别于抛错的失败语义，不记 ``errors``。
    省略段终稿真实形态 = 原文 → running 以 ``original_content`` 推进，后段承接原文。
    """

    store = _store(
        ("p0001", "原文一。"),
        ("p0002", "原文二。"),
        ("p0003", "原文三。"),
    )
    argument_tree = [
        _argument(
            "n1",
            paragraph_id="p0001",
            content="原文一。",
            candidates=[_hyp("h1", status=HypothesisStatus.SUPPORTED)],
        ),
        _argument(
            "n2",
            paragraph_id="p0002",
            content="原文二。",
            candidates=[_hyp("h2", status=HypothesisStatus.SUPPORTED)],
        ),
        _argument(
            "n3",
            paragraph_id="p0003",
            content="原文三。",
            candidates=[_hyp("h3", status=HypothesisStatus.SUPPORTED)],
        ),
    ]
    citations: dict[str, list[Source]] = {}

    # p0001 返回空串、p0002 返回 None、p0003 返回标记文本。
    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        if pid == "p0001":
            return ""
        if pid == "p0002":
            return None
        return "重写三[[s3]]。"

    llm = FakeRewriteLlmClient(propose_factory=factory)

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    # 空串 / None 段省略、不计 error；仅 p0003 提议。
    assert outcome.proposed_rewrites == {"p0003": "重写三[[s3]]。"}
    assert outcome.errors == []

    # 链式承接：省略段回退 original_content → 后段承接原文（逐字节形态）。
    assert [c.paragraph_id for c in llm.calls] == ["p0001", "p0002", "p0003"]
    assert llm.calls[0].prev_paragraph_text is None
    assert llm.calls[1].prev_paragraph_text == "原文一。"  # 空串段回退原文
    assert llm.calls[2].prev_paragraph_text == "原文二。"  # None 段回退原文


def test_touch_requires_supported_hypothesis_or_citation_hit():
    """触达判定边界：段内假说非 supported 且无命中 citations → 不触达、不调 seam、
    不入 ``proposed_rewrites``；段内无 supported 假说但 citations 命中 → 触达（citation 路径）。

    触达 = supported 假说 **或** 命中 citations（``_is_touched``）。仅有非 supported 假说
    （如已驳回 ``refuted``）而无命中 citations 的段不触达——与「无假说」同处理：不调 LLM、
    不提议、hitl2 逐字节拷回原文。未触达段原文即终稿真实形态 → 推进 running，后触达段承接
    其 ``original_content``。
    """

    store = _store(("p0001", "仅驳回假说段。"), ("p0002", "命中 citation 段。"))
    source = Source(
        source_id="s1",
        kind="network",
        origin="url",
        snippet="本专业面向新一代信息技术产业人才需求。",
    )
    argument_tree = [
        _argument(
            "n1",
            paragraph_id="p0001",
            content="仅驳回假说段。",
            candidates=[_hyp("h1", status=HypothesisStatus.REFUTED)],  # 非 supported
        ),
        _argument(
            "n2",
            paragraph_id="p0002",
            content="命中 citation 段。",
            candidates=[],  # 无 supported 假说，但有命中 citation → 触达
        ),
    ]
    # citations key 命中 n2（p0002 段内 argument_id）→ p0002 经 citation 触达。
    citations = {"n2": [source]}

    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        assert pid == "p0002"  # 仅触达段 p0002 被调（p0001 非触达、不调 seam）
        assert c == [source]  # 命中 citation 聚合到该段
        return f"重写[[{c[0].source_id}]]。"

    llm = FakeRewriteLlmClient(propose_factory=factory)

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    # p0001 非触达（驳回假说、无命中）→ 不调 seam、不入 proposed_rewrites；
    # p0002 经 citation 命中触达 → 提议含 [[source_id]] 标记。
    assert "p0001" not in outcome.proposed_rewrites
    assert outcome.proposed_rewrites == {"p0002": "重写[[s1]]。"}
    assert outcome.errors == []

    # 仅 p0002 被调；承接前未触达段 p0001 的 original_content。
    assert [c.paragraph_id for c in llm.calls] == ["p0002"]
    assert llm.calls[0].prev_paragraph_text == "仅驳回假说段。"

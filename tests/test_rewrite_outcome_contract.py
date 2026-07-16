"""rewrite_loop outcome 契约回归闸门：迁移后外层 outcome 契约保真、主图消费方不受影响。

收口 slice：不新增能力，只做契约保真的最终确认与回归守门。锁定的不变量：

- **outcome 形状不变**：``RewriteLoopOutcome`` 仅 ``proposed_rewrites: dict[str,str]`` +
  ``errors: list[str]`` 两通道——迁移未新增 / 改名 outcome 通道（``prev_paragraph_text``
  是子智能体 seam 入参，不进 outcome）。
- **单写者 / 读者 + argument_tree 解耦**：rewrite_loop 只写 ``proposed_rewrites`` /
  ``errors``（无 ``argument_tree`` 通道）；调用前后 ``argument_tree`` 字节不变（不碰树）。
- **adapter 换切 outcome 形状均合法**：新 adapter（Writer 派生 full loop）与 legacy adapter
  （薄逐段形）注入同一 ``propose_rewrites``，产出同形合法 ``RewriteLoopOutcome``——回切不破坏
  外层契约（结合 legacy 回切验证）；二者产出**内容**有别（新 adapter 带 ``[[source_id]]``
  标记、legacy 薄形无标记）但 **outcome 形状**一致。
- **顺序保真**：``proposed_rewrites`` 段序与 ``paragraph_list`` 规范段序一致。
- **主图消费方不受影响**：manifest ``real`` 闭包 ``partial(propose_rewrites, llm=...)`` 以
  6 外层 state 参调用即产合法 outcome（链式承接 ``prev_paragraph_text`` 藏子智能体内部、
  不进闭包 / 不进主图）。

provider-free、确定、不触真实网络：新 adapter 经鸭子类型 scripted chat 驱动其 draft / audit
子链（``with_structured_output`` 按信封类型分派）；legacy adapter 经 scripted chat 驱动其薄
信封链。与 ``test_rewrite_loop_seam``（Fake 驱动外层 seam S1–S3）、``test_rewrite_full_loop``
（内部 full loop 控制流）、``test_rewrite_legacy_rollback``（legacy drop-in）互补——本测把
「outcome 契约跨 adapter 不变」收口为单一回归闸门，主图消费方（writeback / real_llm_wiring /
orchestrator_topology）的 outcome 层回归由各自测覆盖、本闸门做契约级最终守门。
"""

from __future__ import annotations

from functools import partial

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
# 构造小工具（与 test_rewrite_loop_seam / test_rewrite_legacy_rollback 同形）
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


def _source(sid: str, snippet: str = "本专业面向新一代信息技术产业人才需求。") -> Source:
    return Source(
        source_id=sid,
        kind="network",
        origin="url",
        snippet=snippet,
    )


def _assert_legal_outcome(outcome: object) -> None:
    """断言 ``outcome`` 是合法 ``RewriteLoopOutcome``：类型 + 两通道字段类型正确。

    契约级守门：迁移后 outcome 形状须为 ``proposed_rewrites: dict[str,str]`` +
    ``errors: list[str]``——跨 adapter 注入不变。单点断言供 parity / wiring 两路复用。
    """

    assert isinstance(outcome, RewriteLoopOutcome)
    assert isinstance(outcome.proposed_rewrites, dict)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in outcome.proposed_rewrites.items())
    assert isinstance(outcome.errors, list)
    assert all(isinstance(e, str) for e in outcome.errors)


# --------------------------------------------------------------------------- #
# outcome 形状不变 + 单写者 / argument_tree 解耦（模型级守门）
# --------------------------------------------------------------------------- #


def test_rewrite_loop_outcome_model_shape_unchanged_after_migration():
    """``RewriteLoopOutcome`` 仅有 ``proposed_rewrites`` / ``errors`` 两通道——迁移未新增 / 改名。

    锁「单写者 / 读者 + argument_tree 解耦」的模型级不变量：rewrite_loop 只写这两通道，
    无 ``argument_tree`` 通道（argument 状态仍归 judgment 单写者）。迁移加的是 seam 入参
    ``prev_paragraph_text``（子智能体内部），outcome 通道集合与迁移前一致。未来若误把
    argument_tree / 其它状态塞进 outcome，本测即红。
    """

    fields = set(RewriteLoopOutcome.model_fields)
    assert fields == {"proposed_rewrites", "errors"}

    # 默认值形态：空 dict / 空 list（hitl2 见空 → 逐字节拷回原文）。
    empty = RewriteLoopOutcome()
    assert empty.proposed_rewrites == {}
    assert empty.errors == []


# --------------------------------------------------------------------------- #
# adapter 换切 outcome 形状均合法（新 full-loop adapter + legacy 薄形 adapter）
# --------------------------------------------------------------------------- #


class _ScriptedChain:
    """``with_structured_output`` 返回的脚本链：``invoke`` 记录 prompt 并回脚本信封。"""

    def __init__(self, envelope) -> None:
        self._envelope = envelope
        self.prompts: list[str] = []

    def invoke(self, prompt, config=None, **kwargs):  # noqa: ARG002
        self.prompts.append(prompt)
        return self._envelope


class _NewAdapterChat:
    """鸭子类型 fake of :class:`BaseChatModel`——驱动新 ``QwenRewriteLlmClient`` 的 full loop。

    ``with_structured_output`` 按信封类型分派：``RewriteDraftEnvelope`` → 脚本初稿链、
    ``AuditEnvelope`` → 空裁决链（自审不阻断）。thinking 默认关故无 ``bind`` 调用；为稳健仍提供
    ``bind`` 透传。不触真实网络 / SDK tool-call 解析。与 ``test_rewrite_adapter_tracing`` 的
    ``_ScriptedChatModel`` 同形（本测只需分派 + 记录，不需 callbacks 透传断言）。
    """

    def __init__(self, draft_env, audit_env) -> None:  # noqa: ANN001
        self._draft_env = draft_env
        self._audit_env = audit_env
        self.draft_chain: _ScriptedChain | None = None
        self.audit_chain: _ScriptedChain | None = None

    def bind(self, **kwargs):  # noqa: ARG002
        return self

    def with_structured_output(self, envelope_cls, *, method=None):  # noqa: ARG002
        from agents.rewrite_loop.loop import AuditEnvelope, RewriteDraftEnvelope

        if envelope_cls is RewriteDraftEnvelope:
            if self.draft_chain is None:
                self.draft_chain = _ScriptedChain(self._draft_env)
            return self.draft_chain
        if envelope_cls is AuditEnvelope:
            if self.audit_chain is None:
                self.audit_chain = _ScriptedChain(self._audit_env)
            return self.audit_chain
        raise AssertionError(f"unexpected envelope: {envelope_cls!r}")


def _touched_tree_and_citations():
    """单触达段的最小输入树 + citations（p0002 含 supported 假说 h1 + 命中 source s1）。

    ``original_content`` 取「培养规格」章型原文以让新 adapter 的 linter（重写保真、tier 门控）
    在脚本干净初稿下通过——与 ``test_rewrite_full_loop`` 同源（tier=本科、池内 ``[[s1]]`` 标记）。
    """

    store = _store(
        ("p0001", "主论点。"),
        ("p0002", "## 五、培养目标与培养规格\n\n践行社会主义核心价值观。"),
    )
    source = _source("s1")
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
            content="## 五、培养目标与培养规格\n\n践行社会主义核心价值观。",
            candidates=[_hyp("h1", status=HypothesisStatus.SUPPORTED)],
        ),
    ]
    citations = {"n1": [source]}
    return store, argument_tree, citations, source


def test_new_adapter_injection_produces_legal_outcome_with_marker():
    """新 ``QwenRewriteLlmClient``（Writer 派生 full loop）注入 ``propose_rewrites``：合法 outcome。

    - outcome 形状合法（``proposed_rewrites: dict[str,str]`` + ``errors: list[str]``、``errors`` 空）。
    - 新 adapter 跑 ``draft → lint → audit → revise`` full loop，emit 带 ``[[source_id]]`` 标记
      （脚本干净初稿 + 空裁决 → 不 revise、emit 初稿）；标记内容即 outcome 的 proposed_rewrites 值。
    - ``argument_tree`` 字节不变（不碰树）。

    离线驱动：scripted chat 的初稿链回干净 ``RewriteDraftEnvelope``（含池内 ``[[s1]]``、linter 通过）、
    裁决链回空 ``AuditEnvelope``（不触发 revise）。
    """

    from agents.rewrite_loop.loop import AuditEnvelope, RewriteDraftEnvelope
    from infra.llm_adapters import QwenRewriteLlmClient

    store, argument_tree, citations, _source = _touched_tree_and_citations()
    marked = "重写段含社会主义核心价值观与工匠精神。[[s1]]"
    chat = _NewAdapterChat(
        draft_env=RewriteDraftEnvelope(rewritten_text=marked),
        audit_env=AuditEnvelope(),
    )
    client = QwenRewriteLlmClient(chat, max_attempts=1)
    snapshot = [n.model_dump() for n in argument_tree]

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree, {"p0002": "培养规格段。"}),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=client,
    )

    _assert_legal_outcome(outcome)
    assert outcome.proposed_rewrites == {"p0002": marked}
    assert "[[s1]]" in outcome.proposed_rewrites["p0002"]  # 标记核心在 outcome 落地
    assert outcome.errors == []
    assert [n.model_dump() for n in argument_tree] == snapshot  # 不碰 argument_tree


def test_legacy_adapter_injection_produces_legal_outcome_thin_form():
    """legacy ``LegacyQwenRewriteLlmClient``（薄逐段形）注入 ``propose_rewrites``：合法 outcome。

    - outcome 形状合法（与新 adapter 同形：``proposed_rewrites`` 命中、``errors`` 空）。
    - legacy 是迁移前薄逐段形：emit 脚本信封文本、无 ``[[source_id]]`` 标记 / 无风格闸门——
      与新 adapter 的 full-loop 产出**内容**有别，但 **outcome 形状**一致（回切不破坏外层契约）。
    - ``argument_tree`` 字节不变。

    离线驱动：scripted chat 的薄信封链回 ``_LegacyRewriteEnvelope``（与新 adapter 不同信封类、
    不同链数，但同经 ``propose_rewrites`` 外层编部署形）。
    """

    from infra.llm_adapters import LegacyQwenRewriteLlmClient, _LegacyRewriteEnvelope

    store, argument_tree, citations, _source = _touched_tree_and_citations()
    thin = "legacy 薄逐段重写段（无标记、无风格闸门）。"

    class _LegacyChat:
        """legacy 单链 scripted chat：``with_structured_output`` 回脚本信封链。"""

        def __init__(self, envelope) -> None:  # noqa: ANN001
            self._envelope = envelope
            self.chain: _ScriptedChain | None = None

        def with_structured_output(self, envelope_cls, *, method=None):  # noqa: ARG002
            if self.chain is None:
                self.chain = _ScriptedChain(self._envelope)
            return self.chain

    chat = _LegacyChat(_LegacyRewriteEnvelope(rewritten_text=thin))
    client = LegacyQwenRewriteLlmClient(chat)
    snapshot = [n.model_dump() for n in argument_tree]

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree, {"p0002": "培养规格段。"}),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=client,
    )

    _assert_legal_outcome(outcome)
    assert outcome.proposed_rewrites == {"p0002": thin}
    assert "[[" not in outcome.proposed_rewrites["p0002"]  # legacy 薄形无标记（与新 adapter 有别）
    assert outcome.errors == []
    assert [n.model_dump() for n in argument_tree] == snapshot  # 不碰 argument_tree


def test_new_and_legacy_adapter_outcome_shape_parity():
    """新 / legacy adapter 注入同一 ``propose_rewrites``：outcome **形状**一致（adapter 可换切）。

    回切契约的最终守门：换 adapter（``QwenRewriteLlmClient`` ↔ ``LegacyQwenRewriteLlmClient``）
    不破坏外层 outcome 契约——两者 outcome 字段集合 / 字段类型相同、``errors`` 均空、
    ``argument_tree`` 均不变。产出**内容**有别（新 adapter 带标记、legacy 薄形无标记），但形状
    不变，故主图消费方（hitl2 / 终稿拼装）不因 adapter 换切而需改。
    """

    from agents.rewrite_loop.loop import AuditEnvelope, RewriteDraftEnvelope
    from infra.llm_adapters import (
        LegacyQwenRewriteLlmClient,
        QwenRewriteLlmClient,
        _LegacyRewriteEnvelope,
    )

    store, argument_tree, citations, _source = _touched_tree_and_citations()
    paragraph_list = _paragraph_list(store, argument_tree, {"p0002": "培养规格段。"})

    # 新 adapter：full loop、emit 带标记。
    marked = "重写段含社会主义核心价值观与工匠精神。[[s1]]"
    new_chat = _NewAdapterChat(
        draft_env=RewriteDraftEnvelope(rewritten_text=marked),
        audit_env=AuditEnvelope(),
    )
    new_outcome = propose_rewrites(
        [a.model_copy() for a in argument_tree],
        citations=citations,
        paragraph_list=paragraph_list,
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=QwenRewriteLlmClient(new_chat, max_attempts=1),
    )

    # legacy adapter：薄形、emit 无标记。
    thin = "legacy 薄逐段重写段。"

    class _LegacyChat:
        def __init__(self, envelope) -> None:  # noqa: ANN001
            self._envelope = envelope
            self.chain: _ScriptedChain | None = None

        def with_structured_output(self, envelope_cls, *, method=None):  # noqa: ARG002
            if self.chain is None:
                self.chain = _ScriptedChain(self._envelope)
            return self.chain

    legacy_chat = _LegacyChat(_LegacyRewriteEnvelope(rewritten_text=thin))
    legacy_outcome = propose_rewrites(
        [a.model_copy() for a in argument_tree],
        citations=citations,
        paragraph_list=paragraph_list,
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=LegacyQwenRewriteLlmClient(legacy_chat),
    )

    # 形状一致：字段集合 / 类型 / errors 空。内容有别（标记 vs 薄形）。
    _assert_legal_outcome(new_outcome)
    _assert_legal_outcome(legacy_outcome)
    assert set(new_outcome.proposed_rewrites) == set(legacy_outcome.proposed_rewrites) == {"p0002"}
    assert new_outcome.errors == legacy_outcome.errors == []
    assert new_outcome.proposed_rewrites["p0002"] != legacy_outcome.proposed_rewrites["p0002"]
    assert "[[s1]]" in new_outcome.proposed_rewrites["p0002"]
    assert "[[" not in legacy_outcome.proposed_rewrites["p0002"]


# --------------------------------------------------------------------------- #
# 顺序保真：proposed_rewrites 段序与 paragraph_list 规范段序一致
# --------------------------------------------------------------------------- #


def test_proposed_rewrites_order_follows_paragraph_list_order():
    """多触达段：``proposed_rewrites`` 段序与 ``paragraph_list`` 规范段序一致。

    顺序保真回归锁：``propose_rewrites`` 按 ``paragraph_list`` 顺序遍历、触达段入
    ``proposed_rewrites``，故 outcome 的 key 序（dict 保插入序）与规范段序一致——hitl2 /
    终稿拼装按此序消费。跨 adapter 注入顺序不变（外层编部署序，adapter 不参序）。
    """

    store = _store(("p0001", "原文一。"), ("p0002", "原文二。"), ("p0003", "原文三。"))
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
    rewrites = {"p0001": "重写一[[s1]]。", "p0002": "重写二。", "p0003": "重写三[[s3]]。"}

    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        return rewrites[pid]

    llm = FakeRewriteLlmClient(propose_factory=factory)
    outcome = propose_rewrites(
        argument_tree,
        citations={},
        paragraph_list=_paragraph_list(store, argument_tree),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    _assert_legal_outcome(outcome)
    assert list(outcome.proposed_rewrites) == ["p0001", "p0002", "p0003"]
    assert outcome.errors == []


# --------------------------------------------------------------------------- #
# 主图消费方不受影响：manifest real 闭包 6 外层参调用即产合法 outcome
# --------------------------------------------------------------------------- #


def test_manifest_real_closure_six_param_wiring_unaffected_by_migration():
    """manifest ``real`` 闭包 ``partial(propose_rewrites, llm=...)`` 以 6 外层 state 参调用即产合法 outcome。

    主图消费方不受影响：runtime 注入点 ``partial(propose_rewrites, llm=d.rewrite_llm)`` 只绑
    ``llm``，其余 6 外层 state 参（``argument_tree`` / ``citations`` / ``paragraph_list`` /
    ``session_context`` / ``query_time_range``——``llm`` 已绑）由节点从 state 喂入；链式承接
    ``prev_paragraph_text`` 藏子智能体内部、不进闭包（故主图 / manifest 不感知迁移新增参）。
    本测以闭包形态调用——锁「闭包不绑 ``prev_paragraph_text``、6 参调用成立」。
    """

    store, argument_tree, citations, _source = _touched_tree_and_citations()

    def factory(pid, summary, original_content, arguments, c, sc, qtr):  # type: ignore[no-untyped-def]
        assert pid == "p0002"
        return "REWRITTEN[[s1]]"

    # manifest real 工厂之形：partial(propose_rewrites, llm=...)。
    rewrite_loop = partial(propose_rewrites, llm=FakeRewriteLlmClient(propose_factory=factory))
    snapshot = [n.model_dump() for n in argument_tree]

    outcome = rewrite_loop(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree, {"p0002": "培养规格段。"}),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
    )

    _assert_legal_outcome(outcome)
    assert outcome.proposed_rewrites == {"p0002": "REWRITTEN[[s1]]"}
    assert outcome.errors == []
    assert [n.model_dump() for n in argument_tree] == snapshot

"""S7 legacy 回切契约单测：旧真实 adapter 以 ``LegacyQwenRewriteLlmClient`` 之名保留，
三处 runtime 注入点仅换名即可回切（「暂时替代、代码保留、可回切」）。

本测只触 public seam——``propose_rewrites`` 纯函数 + ``RewriteLlmClient`` Protocol 的
第二 adapter ``LegacyQwenRewriteLlmClient``——provider-free、确定、不触真实网络。
注入鸭子类型化的 ``_LegacyScriptedChat``（``with_structured_output`` 返回脚本信封链）驱动
legacy adapter 的 ``propose_rewrite``，断言：

- legacy adapter 是当前 ``propose_rewrites``（链式版、调 seam 时多带 ``prev_paragraph_text``）
  的 drop-in：注入下产出合法 ``RewriteLoopOutcome``（``proposed_rewrites`` 命中、``errors`` 空、
  ``argument_tree`` 不变）。这一并锁「legacy adapter 的 ``propose_rewrite`` 接受
  ``prev_paragraph_text`` 入参」（否则当前链式编排的 8 参位置调用会 ``TypeError``、被 per-段
  降级吞成 errors）——即回切仅需换名、不需改编排。
- legacy adapter 是**迁移前的薄逐段形**（faithful snapshot）：其构造的 prompt 不织入
  ``prev_paragraph_text`` 承接块、不含 ``[[source_id]]`` 标记指令——与新 ``QwenRewriteLlmClient``
  的 Writer 派生 full loop（风格指南 + 标记纪律 + 链式承接）行为有别，回切即退回薄形。

旧 ``propose_rewrites``（迁移前逐段无状态独立调用版）的搬迁保留见 cycle 2。
"""

from __future__ import annotations

from agents.rewrite_loop import RewriteLoopOutcome, propose_rewrites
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
    SessionContext,
    TimeRange,
)
from infra.retrieval import Source
from original_paragraphs import OriginalParagraphs

# --------------------------------------------------------------------------- #
# 构造小工具（与 test_rewrite_loop_seam 同形：原文表 + paragraph_list + 假说 / 节点）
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
        by_para.setdefault(getattr(a, "_test_paragraph_id", "p0001"), []).append(
            a.argument_id
        )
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
# 鸭子类型 fake chat model（legacy adapter 单链形）：脚本信封 + 记录 prompt
# --------------------------------------------------------------------------- #


class _LegacyScriptedChain:
    """legacy adapter 的 ``with_structured_output`` 返回链：``invoke`` 回脚本信封、记录 prompt。"""

    def __init__(self, envelope) -> None:  # noqa: ANN001
        self._envelope = envelope
        self.prompts: list[str] = []

    def invoke(self, prompt, config=None, **kwargs):  # noqa: ARG002
        self.prompts.append(prompt)
        return self._envelope


class _LegacyScriptedChat:
    """鸭子类型 fake of :class:`BaseChatModel`（legacy 单链、无 bind / 无 thinking）。

    ``with_structured_output`` 返回一条脚本链，原样回脚本信封、记录每次 invoke 收到的 prompt
    （供 thin-form 断言：prompt 不含承接块 / 标记指令）。不触真实网络、不触 SDK tool-call 解析。
    """

    def __init__(self, envelope) -> None:  # noqa: ANN001
        self._envelope = envelope
        self.wso_calls: list[type] = []
        self.chain: _LegacyScriptedChain | None = None

    def with_structured_output(self, envelope_cls, *, method=None):  # noqa: ARG002
        self.wso_calls.append(envelope_cls)
        if self.chain is None:
            self.chain = _LegacyScriptedChain(self._envelope)
        return self.chain


# --------------------------------------------------------------------------- #
# Cycle 1：legacy adapter drop-in + thin-form
# --------------------------------------------------------------------------- #


def test_legacy_adapter_drop_in_produces_valid_outcome_and_is_thin_form():
    """legacy adapter 注入当前链式 ``propose_rewrites``：合法 outcome + 薄逐段形 prompt。

    - 回切 drop-in：``LegacyQwenRewriteLlmClient`` 作 ``llm`` 注入，当前链式编排把
      ``prev_paragraph_text``（= 上一未触达段 ``p0001`` 的 ``original_content``「主论点。」）位置
      传给 ``propose_rewrite``——legacy adapter 须接受该参（不 ``TypeError``）、产合法 outcome
      （``proposed_rewrites`` 命中、``errors`` 空、树不变）。锁「回切仅需换名」。
    - 薄逐段形：legacy adapter 构造的 prompt 不织入承接块（无「上一段终稿文本」）、不含
      ``[[source_id]]`` 标记指令——与新 adapter 的 full-loop prompt 有别，回切即退回薄形。
    """

    from infra.llm_adapters import LegacyQwenRewriteLlmClient, _LegacyRewriteEnvelope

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

    rewritten = "legacy 薄逐段重写段（无标记、无风格闸门）。"
    chat = _LegacyScriptedChat(_LegacyRewriteEnvelope(rewritten_text=rewritten))
    client = LegacyQwenRewriteLlmClient(chat)
    snapshot = [n.model_dump() for n in argument_tree]

    outcome = propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree, {"p0002": "分论点摘要"}),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=client,
    )

    # 回切 drop-in：合法 outcome（链式编排传 prev_paragraph_text 不炸、命中、无 error、树不变）。
    assert isinstance(outcome, RewriteLoopOutcome)
    assert outcome.proposed_rewrites == {"p0002": rewritten}
    assert outcome.errors == []
    assert [n.model_dump() for n in argument_tree] == snapshot

    # 薄逐段形：legacy prompt 不织入承接块、不含标记指令（与新 full-loop adapter 有别）。
    assert chat.chain is not None and chat.chain.prompts
    prompt = chat.chain.prompts[0]
    assert "上一段终稿文本" not in prompt
    assert "[[source_id]]" not in prompt


# --------------------------------------------------------------------------- #
# 鸭子类型 legacy Fake（迁移前 7 参 seam 形：无 ``prev_paragraph_text``）
# --------------------------------------------------------------------------- #


class _LegacyFakeLlm:
    """迁移前 7 参 seam 形的离线桩（``propose_rewrite`` 无 ``prev_paragraph_text``）。

    与现 ``FakeRewriteLlmClient``（8 参、spy ``prev_paragraph_text``）区分：legacy 编排
    （迁移前逐段无状态独立调用版）调 seam 不传承接参。驱动它可锁「legacy 编排不传 prev」
    ——若 legacy 编排误传第 8 参，本桩的 7 参签名会 ``TypeError``、被 per-段降级吞成 errors。
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self.calls: list[str] = []

    def propose_rewrite(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> str | None:
        self.calls.append(paragraph_id)
        return self._text


# --------------------------------------------------------------------------- #
# Cycle 2：旧 propose_rewrites 搬至 standby_agents 仍产合法 outcome
# --------------------------------------------------------------------------- #


def test_legacy_propose_rewrites_relocated_to_standby_agents():
    """旧 ``propose_rewrites``（迁移前逐段无状态独立调用版）搬至 ``standby_agents`` 仍可用。

    - 搬迁保真：``standby_agents.legacy_rewrite_loop.propose_rewrites`` 可导入、与迁移前
      7 参 seam 形 Fake 配对驱动，产合法 ``RewriteLoopOutcome``（``proposed_rewrites`` 命中、
      ``errors`` 空、``argument_tree`` 不变）。
    - 无链式：legacy 编排调 seam 不传 ``prev_paragraph_text``（7 参 seam 形）——若误传第 8 参，
      7 参 Fake 会 ``TypeError`` 被降级吞成 errors，故 ``errors == []`` 即锁「legacy 无链式承接」。

    ``standby_agents/`` 为本地 standby 保留区（``.gitignore`` 整目录忽略，与既有交付件同），
    故 fresh clone 无此模块时本测 ``importorskip`` 跳过、不炸 CI；本地模块在场则实跑锁契约。
    """

    import pytest

    legacy_mod = pytest.importorskip("standby_agents.legacy_rewrite_loop")
    legacy_propose_rewrites = legacy_mod.propose_rewrites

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

    rewritten = "legacy 无状态独立调用重写段。"
    llm = _LegacyFakeLlm(rewritten)
    snapshot = [n.model_dump() for n in argument_tree]

    outcome = legacy_propose_rewrites(
        argument_tree,
        citations=citations,
        paragraph_list=_paragraph_list(store, argument_tree, {"p0002": "分论点摘要"}),
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )

    assert isinstance(outcome, RewriteLoopOutcome)
    assert outcome.proposed_rewrites == {"p0002": rewritten}
    assert outcome.errors == []  # 7 参 seam 形不 TypeError → 锁 legacy 无链式
    assert llm.calls == ["p0002"]
    assert [n.model_dump() for n in argument_tree] == snapshot

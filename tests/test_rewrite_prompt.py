"""rewrite prompt 构造单测（S4）：``_build_rewrite_prompt`` 把 HypoArgus 已产模型
（``Argument.candidate_hypotheses`` / 段聚合 ``Source`` / ``original_content``）
映射为重写 prompt——标记 id 绑 ``Source.source_id``、摘录用 ``snippet``、链式承接
``prev_paragraph_text``、tier 从 ``original_content`` 继承。

provider-free、纯函数：只测 ``_build_rewrite_prompt`` 构造出的 prompt 字符串内容，
不触真实 provider SDK。wiring（``propose_rewrite`` 透传 ``prev_paragraph_text``）经
duck-typed capturing fake chat 锁，不 import ``BaseChatModel``。

与 ``test_rewrite_loop_seam.py`` 互补：后者经 ``FakeRewriteLlmClient`` 驱动编排
（S1–S3 outcome 契约）；本测只锁真实 adapter 的 prompt 构造契约（S4）。
"""

from __future__ import annotations

from agents.rewrite_loop.loop import RewriteDraftEnvelope
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentStatus,
    ArgumentType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
)
from infra.llm_adapters import QwenRewriteLlmClient, _build_rewrite_prompt
from infra.retrieval import Source

# --------------------------------------------------------------------------- #
# 构造小工具（与 test_rewrite_loop_seam 同形）
# --------------------------------------------------------------------------- #


def _hyp(
    hid: str,
    *,
    relation: HypothesisRelation = HypothesisRelation.ADVANCE,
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
    argument_type: ArgumentType = ArgumentType.EVIDENCE,
    status: ArgumentStatus = ArgumentStatus.UNVERIFIED,
    candidates: list[Hypothesis] | None = None,
) -> Argument:
    return Argument(
        argument_id=argument_id,
        argument_type=argument_type,
        status=status,
        candidate_hypotheses=list(candidates or []),
    )


def _source(
    sid: str,
    *,
    snippet: str = "素材摘录。",
    title: str | None = None,
) -> Source:
    return Source(
        source_id=sid,
        kind="network",
        origin="example.com",
        title=title,
        snippet=snippet,
    )


def _prompt(
    *,
    original_content: str = "分论点原文。",
    arguments: list[Argument] | None = None,
    citations: list[Source] | None = None,
    prev_paragraph_text: str | None = None,
) -> str:
    return _build_rewrite_prompt(
        paragraph_id="p0002",
        paragraph_summary="分论点摘要。",
        original_content=original_content,
        arguments=arguments or [],
        citations=citations or [],
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        prev_paragraph_text=prev_paragraph_text,
    )


# --------------------------------------------------------------------------- #
# Slice 1：标记核心 —— source_id 作标记 id + [[source_id]] 指示
# --------------------------------------------------------------------------- #


def test_prompt_surfaces_source_id_as_citation_marker_id():
    """citation 块显式呈现 ``Source.source_id`` 作标记 id，并指示产出内嵌 ``[[source_id]]``。

    标记核心（PRD §标记核心）：emit 的段落 str 内嵌 ``[[source_id]]``、``source_id`` 绑定
    ``Source.source_id``。prompt 须把池内每条 ``Source`` 的 ``source_id`` 呈现给模型、并指示
    仅可用池内 id。本测锁 prompt 构造侧——emit 落地由 S5 full loop + smoke 覆盖。
    """

    src = _source("s1", snippet="本专业面向新一代信息技术产业人才需求。")
    prompt = _prompt(citations=[src])

    # source_id 呈现作标记 id。
    assert "s1" in prompt
    # 指示产出文本内嵌 [[source_id]] 中性双括号标记。
    assert "[[source_id]]" in prompt or "[[" in prompt
    # 指示仅可用池内 id（禁止杜撰/篡改来源）。
    assert "池内" in prompt or "禁止" in prompt or "不得" in prompt


# --------------------------------------------------------------------------- #
# Slice 2：snippet 摘录 —— 不依赖 Source 不存在的 bibliographic 字段
# --------------------------------------------------------------------------- #


def test_prompt_uses_source_snippet_not_missing_bibliographic_fields():
    """citation 用 ``Source.snippet`` 作摘录；HypoArgus ``Source`` 无
    ``formatted_text`` / ``link`` / ``summary`` / ``verbatim_excerpt``，prompt 不引用这些
    字段名（构造侧不退回对主图新增 bibliographic 字段的依赖）。
    """

    src = _source("s1", snippet="本专业面向新一代信息技术产业人才需求。")
    prompt = _prompt(citations=[src])

    # snippet 摘录在场。
    assert "本专业面向新一代信息技术产业人才需求。" in prompt
    # 不引用 Source 不存在的 bibliographic 字段（防退回依赖主图新增字段）。
    for absent in ("formatted_text", "verbatim_excerpt", "link", "summary"):
        # ``summary`` 字段名易与「段落摘要」措辞冲突——此处只锁 citation 渲染不出现该标识。
        assert f"{absent}=" not in prompt


# --------------------------------------------------------------------------- #
# Slice 3：hypotheses 回归锁 —— hypothesis_id / relation / text
# --------------------------------------------------------------------------- #


def test_prompt_renders_hypothesis_id_relation_text_from_candidate_hypotheses():
    """hypotheses 取 ``Argument.candidate_hypotheses`` 的 ``hypothesis_id`` / ``text`` /
    ``relation``，prompt 三者俱在。
    """

    arg = _argument(
        "n1",
        candidates=[_hyp("h1", relation=HypothesisRelation.ADVANCE, text="递进假设正文。")],
    )
    prompt = _prompt(arguments=[arg])

    assert "h1" in prompt
    assert "advance" in prompt
    assert "递进假设正文。" in prompt


# --------------------------------------------------------------------------- #
# Slice 4：链式承接（tier 链式）—— prev_paragraph_text 织入 / 省略
# --------------------------------------------------------------------------- #


def test_prompt_weaves_prev_paragraph_text_when_provided():
    """``prev_paragraph_text`` 非空 → 织入承接块（上一段终稿真实文本），保证逐段连贯。

    链式承接（S2 running 值）在 prompt 侧落地：触达段调 seam 时多带 running 值，真实
    adapter 须把它喂进 prompt 作承接参考。tier 经此链式传播（层次口径延续）。
    """

    prompt = _prompt(prev_paragraph_text="上一段终稿文本。")
    assert "上一段终稿文本。" in prompt
    assert "承上启下" in prompt


def test_prompt_omits_prev_block_when_none():
    """首触达段前无可承接段 → ``prev_paragraph_text is None`` → 不出现承接块。

    避免给模型虚假的「上一段」参考（首段无承接语义）。
    """

    prompt = _prompt(prev_paragraph_text=None)
    assert "承上启下" not in prompt


# --------------------------------------------------------------------------- #
# Slice 5：tier 忠实 —— 忠实于 original_content 既有层次结构
# --------------------------------------------------------------------------- #


def test_prompt_instructs_tier_faithfulness_to_original_content():
    """tier 不经 seam 显式传入——其源为 ``original_content``。prompt 指示忠实于原文既有
    层次 / 章型结构（重写保真、非从零强制 tier）。

    对应 S4 acceptance #5 的 prompt 侧口径；linter 「重写保真」作用模式本体在 S5 落地。
    """

    prompt = _prompt(original_content="### （二）培养规格\n#### 1.思政要求\n…")
    # 原文在场（tier 源）。
    assert "培养规格" in prompt
    # tier 忠实指示在场。
    assert "忠实" in prompt or "保真" in prompt


# --------------------------------------------------------------------------- #
# Slice 6：wiring —— propose_rewrite 透传 prev_paragraph_text 进 prompt
# --------------------------------------------------------------------------- #


class _CapturingChat:
    """duck-typed fake chat：记录 ``invoke`` 收到的 prompt 串、返回固定信封。

    不 import ``BaseChatModel``——``QwenRewriteLlmClient`` 只经
    ``with_structured_output(...).invoke(prompt)`` 用它，故鸭子类型足矣。捕获的 prompt
    供断言 ``prev_paragraph_text`` 真被透传进 ``_build_rewrite_prompt``（而非被丢弃）。
    """

    def __init__(self, rewritten_text: str) -> None:
        self._rewritten_text = rewritten_text
        self.captured_prompt: str | None = None

    def with_structured_output(self, schema: type, **kwargs: object) -> object:
        fake = self

        class _Chain:
            def invoke(self_inner, prompt, **kw):  # type: ignore[no-untyped-def]
                # 只锁首次（draft）invoke 的 prompt——full loop 后续 audit invoke 不覆盖。
                if fake.captured_prompt is None:
                    fake.captured_prompt = prompt
                return RewriteDraftEnvelope(rewritten_text=fake._rewritten_text)

        return _Chain()


def test_propose_rewrite_wires_prev_paragraph_text_into_prompt():
    """``QwenRewriteLlmClient.propose_rewrite`` 把 ``prev_paragraph_text`` 透传进
    ``_build_rewrite_prompt``——经 capturing fake chat 锁，不触真实 provider。

    wiring 回归：S1 薄路径曾 ``_ = prev_paragraph_text`` 丢弃之；S4 改为透传。本测锁
    「prev 真进 prompt」（链式承接核心断言不退化成无状态）。
    """

    src = _source("s1", snippet="素材摘录。")
    fake = _CapturingChat(rewritten_text="重写文本[[s1]]。")
    client = QwenRewriteLlmClient(fake)

    result = client.propose_rewrite(
        paragraph_id="p0002",
        paragraph_summary="分论点摘要。",
        original_content="分论点原文。",
        arguments=[],
        citations=[src],
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        prev_paragraph_text="上一段终稿文本。",
    )

    # 返回信封的 rewritten_text（emit 边界 str | None）。
    assert result == "重写文本[[s1]]。"
    # prev 真透传进 prompt（承接块在场）。
    assert fake.captured_prompt is not None
    assert "上一段终稿文本。" in fake.captured_prompt
    # source_id 标记 id 亦在场（wiring 不丢 citation 映射）。
    assert "s1" in fake.captured_prompt


def test_propose_rewrite_omits_prev_block_when_none_in_prompt():
    """``prev_paragraph_text is None`` → ``propose_rewrite`` 构造的 prompt 不含承接块。"""

    fake = _CapturingChat(rewritten_text="重写文本。")
    client = QwenRewriteLlmClient(fake)

    client.propose_rewrite(
        paragraph_id="p0001",
        paragraph_summary="摘要。",
        original_content="原文。",
        arguments=[],
        citations=[],
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        prev_paragraph_text=None,
    )

    assert fake.captured_prompt is not None
    # prev=None → 不织入承接块（``上一段终稿文本`` 块前缀缺席；style_guide 散文不含此串）。
    assert "上一段终稿文本" not in fake.captured_prompt


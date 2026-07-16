"""``QwenRewriteLlmClient`` 观测接线单测：callbacks 经 ``RunnableConfig`` 透传至
``invoke``（**非** ``chat.bind(callbacks=...)``）。

langfuse tracing 验证的离线、provider-free、确定性回归锁。端到端「真跑 generation 落 langfuse」
由 ``tests/test_real_llm_rewrite.py::test_real_rewrite_lands_langfuse_generation`` 真网冒烟覆盖；本测只锁承载性接线
「callbacks 经 config、非 bind」——防迁移后「promptfoo 绿但 langfuse 空」复发（根因曾为
callback 经 ``chat.bind(callbacks=...)`` 绑到模型，langfuse v4 LangChain CallbackHandler 在
``with_structured_output().invoke()`` 时找不到 ``@observe`` span、GENERATION 被跳过）。

按主智能体「deep-module 两-adapter」原则，真实 adapter 在注入期决定 provider：构造器收任意
:class:`langchain_core.language_models.BaseChatModel`。本测注入鸭子类型化的
``_ScriptedChatModel``——其 ``with_structured_output`` 按信封类型返回脚本链、链的 ``invoke``
记录收到的 ``config``——以驱动 ``draft`` / ``audit`` 的 callbacks 透传断言，不触真实网络、
不触 SDK tool-call 解析、不触私有 client 对象。
"""

from __future__ import annotations

from agents.rewrite_loop.loop import (
    AuditEnvelope,
    RewriteDraftEnvelope,
    RewriteLoopInput,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
)
from infra.llm_adapters import QwenRewriteLlmClient
from infra.retrieval import RetrievalKind, Source

STYLE_GUIDE_PROSE = "（测试风格指南散文——仅占位，不进真实模型）"


# --------------------------------------------------------------------------- #
# 构造小工具（与 test_rewrite_full_loop / test_rewrite_prompt 同形）
# --------------------------------------------------------------------------- #


def _inp() -> RewriteLoopInput:
    hyp = Hypothesis(
        hypothesis_id="h1",
        text="假设-h1",
        relation=HypothesisRelation.ADVANCE,
        status=HypothesisStatus.SUPPORTED,
    )
    arg = Argument(
        argument_id="a1",
        argument_type=ArgumentType.EVIDENCE,
        candidate_hypotheses=[hyp],
    )
    src = Source(
        source_id="s1",
        kind=RetrievalKind.NETWORK,
        origin="https://example.org",
        title="素材",
        snippet="素材正文。",
    )
    return RewriteLoopInput(
        paragraph_id="p0002",
        original_content="## 五、培养目标与培养规格\n\n践行社会主义核心价值观。",
        paragraph_summary="培养规格段。",
        arguments=[arg],
        citations=[src],
        prev_paragraph_text="上一段终稿文本。",
        tier="本科",
        domain=None,
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
    )


# --------------------------------------------------------------------------- #
# 鸭子类型 fake chat model：记录 bind / with_structured_output / invoke(config)
# --------------------------------------------------------------------------- #


class _ScriptedChain:
    """``with_structured_output`` 返回的脚本链：``invoke`` 弹出下一项并记录 config。

    脚本项为信封实例（原样返回）或 ``BaseException`` 实例 / 异常类（invoke 时抛出）。序列耗尽再
    invoke 抛 ``IndexError``——测试须显式提供足够项，避免假阴性（与 ``FakeRewriteDraftClient``
    同约定）。记录每次 invoke 收到的 ``config``，供断言 callbacks 经 ``RunnableConfig`` 透传。
    """

    def __init__(self, script: list) -> None:
        self._script = list(script)
        self.configs: list = []  # 每次 invoke 收到的 RunnableConfig

    def invoke(self, prompt, config=None, **kwargs):  # noqa: ARG002
        self.configs.append(config)
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item("scripted failure")
        return item


class _Bound:
    """``chat.bind(extra_body=...)`` 的返回：记录 extra_body 并转发 ``with_structured_output``。"""

    def __init__(self, parent: _ScriptedChatModel, extra_body: dict) -> None:
        self._parent = parent
        self.extra_body = dict(extra_body)
        parent.bound_extra_bodies.append(self.extra_body)

    def with_structured_output(self, envelope_cls, *, method=None):  # noqa: ARG002
        return self._parent._make_chain(envelope_cls, self.extra_body)


class _ScriptedChatModel:
    """鸭子类型 fake of :class:`BaseChatModel`。

    - ``bind(**kw)``：记录 kw（thinking 旋钮经 ``extra_body`` 注入），返回 :class:`_Bound`。
    - ``with_structured_output(envelope_cls, method=...)``：按信封类型返回脚本链，并记录
      ``(envelope_cls, extra_body | None)``，供「callbacks 不进 bind」断言。
    """

    def __init__(
        self, draft_script: list | None = None, audit_script: list | None = None
    ) -> None:
        self._draft_script = list(draft_script or [])
        self._audit_script = list(audit_script or [])
        self.bound_extra_bodies: list[dict] = []
        self.wso_calls: list[tuple[type, dict | None]] = []
        self._draft_chain: _ScriptedChain | None = None
        self._audit_chain: _ScriptedChain | None = None

    def bind(self, **kwargs):
        return _Bound(self, kwargs)

    def with_structured_output(self, envelope_cls, *, method=None):  # noqa: ARG002
        return self._make_chain(envelope_cls, None)

    def _make_chain(self, envelope_cls, extra_body) -> _ScriptedChain:
        self.wso_calls.append((envelope_cls, extra_body))
        if envelope_cls is RewriteDraftEnvelope:
            if self._draft_chain is None:
                self._draft_chain = _ScriptedChain(self._draft_script)
            return self._draft_chain
        if envelope_cls is AuditEnvelope:
            if self._audit_chain is None:
                self._audit_chain = _ScriptedChain(self._audit_script)
            return self._audit_chain
        raise AssertionError(f"unexpected envelope: {envelope_cls!r}")


def _marker_callback():
    """一个可识别的伪 callback 对象——仅用于断言它被原样透传到 invoke 的 config。"""
    return object()


# --------------------------------------------------------------------------- #
# callbacks 经 RunnableConfig 透传至 invoke（非 chat.bind）
# --------------------------------------------------------------------------- #


def test_draft_threads_callbacks_via_invoke_config():
    """注入的 callbacks 经 ``config={"callbacks": ...}`` 透传到 draft 的 invoke。"""
    marker = _marker_callback()
    good = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观。[[s1]]")
    chat = _ScriptedChatModel(draft_script=[good])
    client = QwenRewriteLlmClient(chat, callbacks=[marker], max_attempts=1)

    out = client.draft(_inp(), STYLE_GUIDE_PROSE)

    assert out is good
    assert chat._draft_chain is not None
    cfg = chat._draft_chain.configs[0]
    assert cfg is not None and cfg.get("callbacks") == [marker]


def test_audit_threads_callbacks_via_invoke_config():
    """注入的 callbacks 经 ``config={"callbacks": ...}`` 透传到 audit 的 invoke。"""
    marker = _marker_callback()
    chat = _ScriptedChatModel(audit_script=[AuditEnvelope(violations=[])])
    client = QwenRewriteLlmClient(chat, callbacks=[marker], max_attempts=1)

    env = client.audit("占位重写正文。", _inp())

    assert env.violations == []
    assert chat._audit_chain is not None
    cfg = chat._audit_chain.configs[0]
    assert cfg is not None and cfg.get("callbacks") == [marker]


def test_callbacks_default_empty_threads_empty_list_via_invoke_config():
    """不传 callbacks 时：invoke 仍收到含空 callbacks 列表的 config（非 ``None``）。"""
    good = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观。[[s1]]")
    chat = _ScriptedChatModel(draft_script=[good])
    client = QwenRewriteLlmClient(chat, max_attempts=1)  # 无 callbacks

    client.draft(_inp(), STYLE_GUIDE_PROSE)

    cfg = chat._draft_chain.configs[0]
    assert cfg is not None
    assert cfg.get("callbacks") == []


def test_callbacks_never_bound_via_chat_bind():
    """callbacks 不经 ``chat.bind(callbacks=...)`` 绑到模型——即便 thinking 旋钮开。

    thinking 经 ``extra_body`` 注入会触发一次 ``chat.bind(extra_body=...)``；callbacks 须**不**
    进入该 bind（否则 langfuse handler 在 ``with_structured_output().invoke()`` 时找不到
    ``@observe`` span、GENERATION 被跳过）。本测开 thinking 以 exercising bind 路径，断言绑定的
    extra_body 中无 callbacks 键。
    """
    good = RewriteDraftEnvelope(rewritten_text="重写段含社会主义核心价值观。[[s1]]")
    chat = _ScriptedChatModel(draft_script=[good])
    # 开 thinking → _get_draft_chain 会 chat.bind(extra_body=...)；callbacks 仍只经 config 透传。
    client = QwenRewriteLlmClient(
        chat, callbacks=[_marker_callback()], enable_thinking=True, max_attempts=1
    )

    client.draft(_inp(), STYLE_GUIDE_PROSE)

    # bind 路径被 exercising（thinking extra_body 在场），但其中无 callbacks 键。
    assert chat.bound_extra_bodies, "thinking 开启应触发一次 chat.bind(extra_body=...)"
    for eb in chat.bound_extra_bodies:
        assert "callbacks" not in eb
    # callbacks 仍经 config 透传到 invoke。
    cfg = chat._draft_chain.configs[0]
    assert cfg is not None and cfg.get("callbacks") is not None

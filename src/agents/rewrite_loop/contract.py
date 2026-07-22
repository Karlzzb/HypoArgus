"""逐段重写提议 Agent 契约：rewrite_loop seam + LLM Protocol + 离线 Fake 桩
（PRD §12、ADR-0017）。

ADR-0014 子包拆分：``contract.py`` 放 Protocol + Fake 桩 + outcome 模型，``agent.py``
放逐段提议纯函数。``RewriteLlmClient`` 为注入 seam：真实适配器用
``with_structured_output`` 或直 ``str`` 输出（DEVELOPMENT.md §11）；本切片提供
``FakeRewriteLoopLlmClient`` 供离线单测——provider-free、确定、可断言。

ADR-0017：judgment 之后、hitl2 之前新增 ``rewrite_loop`` 节点。对
``rewrite_eligibilities`` 明确批准的段由 LLM 提议一版重写文本；未批准段不进
``proposed_rewrites``（→ hitl2 逐字节拷回）。本 seam 逐段调 ``propose_rewrite``——吃
``paragraph_summary`` + 该段 ``original_content``（段落聚合根 ``ParagraphRecord`` 单份原文，
T-02 取代原先每个节点各拷一份的 ``Argument.content``）+ 段内 ``Argument``（含
``candidate_hypotheses``）+ 段聚合 ``citations`` + 背景；产提议重写文本（``str | None``，
``None`` = 选择不提议）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from domain import Argument, SessionContext, TimeRange
from infra.retrieval import Source

__all__ = [
    "RewriteLlmClient",
    "FakeRewriteLlmClient",
    "RewriteLlmCall",
    "SafeEditorialLlmCall",
    "RewriteLoopOutcome",
    "RewriteMetadata",
]


# --------------------------------------------------------------------------- #
# outcome 模型（rewrite_loop 节点的产出）
# --------------------------------------------------------------------------- #


class RewriteMetadata(BaseModel):
    """Product/audit metadata for one generated paragraph rewrite."""

    paragraph_id: str
    rewrite_type: str
    hypothesis_ids: list[str] = Field(default_factory=list)
    diagnosis_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    argument_ids: list[str] = Field(default_factory=list)
    decision_reason: str = ""


class RewriteLoopOutcome(BaseModel):
    """rewrite_loop 节点写回 state 的产出：提议重写表 + per-段失败日志。

    ``proposed_rewrites`` 仅含**资格通过且 LLM 成功提议**的段（``paragraph_id → 提议文本``），
    写回 ``proposed_rewrites`` channel（单写者=rewrite_loop、读者=hitl2）。``errors`` 为
    per-段 LLM 抛错日志（``[rewrite_loop] {pid}: ExcType: msg``），由 build 闭包并入
    ``errors`` channel——rewrite_loop **不碰 ``argument_tree``**（新流程按段/文本工作，
    与 argument 的 ``status`` / ``merge_decision`` 解耦；``argument_tree`` 在 judgment 之后
    仍是 judgment 唯一写者）。
    """

    proposed_rewrites: dict[str, str] = Field(default_factory=dict)
    rewrite_metadata: dict[str, RewriteMetadata] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    paragraph_count: int = 0
    argument_count: int = 0
    hypothesis_count: int = 0
    reverse_item_count: int = 0
    task_decision_count: int = 0
    hypothesis_decision_count: int = 0
    supported_decision_count: int = 0
    refuted_decision_count: int = 0
    conflict_decision_count: int = 0
    inconclusive_decision_count: int = 0
    supporting_citation_id_count: int = 0
    mapped_source_count: int = 0
    admitted_citation_count: int = 0
    supported_hypothesis_count: int = 0
    supported_hypothesis_count_after_apply: int = 0
    pending_hypothesis_count: int = 0
    pending_hypothesis_count_after_apply: int = 0
    refuted_hypothesis_count: int = 0
    refuted_hypothesis_count_after_apply: int = 0
    doubtful_hypothesis_count: int = 0
    doubtful_hypothesis_count_after_apply: int = 0
    rewritable_merge_action_count: int = 0
    replace_merge_action_count: int = 0
    rewrite_merge_action_count: int = 0
    supplement_merge_action_count: int = 0
    keep_merge_action_count: int = 0
    conflict_merge_action_count: int = 0
    activated_hypothesis_count: int = 0
    eligible_hypothesis_count: int = 0
    eligible_paragraph_count: int = 0
    llm_call_count: int = 0
    rewrite_llm_call_count: int = 0
    generated_rewrite_count: int = 0
    evidence_backed_rewrite_count: int = 0
    safe_editorial_rewrite_count: int = 0
    safe_rewrite_llm_call_count: int = 0
    safe_generated_rewrite_count: int = 0
    safe_candidate_paragraph_count: int = 0
    skipped_paragraph_count: int = 0
    blocked_reason_counts: dict[str, int] = Field(default_factory=dict)
    empty_generation_paragraph_ids: list[str] = Field(default_factory=list)
    empty_generation_count: int = 0
    retry_attempted_paragraph_ids: list[str] = Field(default_factory=list)
    failed_paragraph_ids: list[str] = Field(default_factory=list)
    fallback_generated_paragraph_ids: list[str] = Field(default_factory=list)
    failure_reasons: dict[str, str] = Field(default_factory=dict)
    evidence_backed_rewrite_ms: int = 0
    safe_editorial_rewrite_ms: int = 0


# --------------------------------------------------------------------------- #
# LLM seam + 离线桩（provider-free，供单测）
# --------------------------------------------------------------------------- #


class RewriteLlmClient(Protocol):
    """逐段重写提议 LLM seam。

    - :meth:`propose_rewrite`：吃单段输入（``paragraph_id`` + ``paragraph_summary`` +
      该段 ``original_content``（段落聚合根单份原文，T-02 取代逐节点 ``Argument.content``）+
      段内 ``Argument``（含 ``candidate_hypotheses``）+ 段聚合 ``citations`` + 贯穿背景
      ``session_context`` / ``query_time_range`` + 链式承接 ``prev_paragraph_text``），
      产该段提议重写文本。返回 ``None`` /
      空串 = 该段不提议（hitl2 见无提议 → 逐字节拷回原文）。

      ``prev_paragraph_text`` 为子智能体契约参数（主图不可见）：链式承接上一段在终稿里的
      真实文本（上一触达段的重写产出 / 上一未触达段的 ``original_content``），首段为 ``None``
      （S1 薄路径恒 ``None``；链式多段承接见 S2）。真实适配器据此构造连贯重写 prompt，
      但参数本身不进主图 / manifest（``partial(propose_rewrites, llm=...)`` 闭包不感知）。

    真实适配器只把 ``paragraph_summary`` + 段 ``original_content`` + argument
    ``argument_type`` + 假说 ``text`` / ``relation`` + citation 片段 + 背景喂 LLM（输入压缩
    铁律，PRD §7）；**不回灌** ``status`` / ``argument_weight`` / ``parent_id`` /
    ``children_ids`` / ``issue_tags`` / ``merge_decision``——这些不进 prompt。本 seam 不绑任何
    provider。T-04：``Argument`` 不存原文字段，段原文取自 ``ParagraphRecord.original_content``。
    """

    def propose_rewrite(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str] | None = None,
    ) -> str | None: ...

    def propose_safe_editorial(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        diagnosis: str,
        decision_reason: str,
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
    ) -> str | None: ...


@dataclass(frozen=True)
class RewriteLlmCall:
    """单次 ``propose_rewrite`` 调用的 spy 快照（``FakeRewriteLlmClient.calls`` 元素）。

    逐字段记录 seam 收到的入参，供链式承接 / 触达判定回归断言（S1：``prev_paragraph_text
    is None``；S2：``prev_paragraph_text`` == 上一段终稿文本）。``arguments`` / ``citations``
    为调用方传入的快照引用（agent 端已 ``model_copy`` / ``list(...)`` 隔离，原样留存即可）。
    """

    paragraph_id: str
    paragraph_summary: str
    original_content: str
    arguments: list[Argument]
    citations: list[Source]
    session_context: SessionContext
    query_time_range: TimeRange
    prev_paragraph_text: str | None
    decision_reasons: dict[str, str]


@dataclass(frozen=True)
class SafeEditorialLlmCall:
    paragraph_id: str
    paragraph_summary: str
    original_content: str
    arguments: list[Argument]
    diagnosis: str
    decision_reason: str
    session_context: SessionContext
    query_time_range: TimeRange
    prev_paragraph_text: str | None


class FakeRewriteLlmClient:
    """离线逐段重写 LLM 桩。provider-free、确定（供单测）。

    - ``propose_factory``：``callable(paragraph_id, paragraph_summary, original_content,
      arguments, citations, session_context, query_time_range) -> str | None``，可据段输入
      动态决策（亦供 T-02 spy 断言「改写 seam 收到该段 original_content」回归锁）。工厂
      不收 ``prev_paragraph_text``——链式承接断言经 ``calls`` spy 落地，与返回值决策解耦。
    - 无 → 返回 ``None``（不提议；桩路径无触达段 → 永不被调 → ``proposed_rewrites={}``
      → 字节一致）。
    - ``calls``：每次 ``propose_rewrite`` 收到的入参快照（含 ``prev_paragraph_text`` 与段
      上下文），按调用顺序追加——供 S1/S2 spy 断言。无调用时为空。
    """

    def __init__(
        self,
        *,
        propose_factory: Callable[
            [str, str, str, list[Argument], list[Source], SessionContext, TimeRange],
            str | None,
        ]
        | None = None,
        safe_propose_factory: Callable[
            [str, str, str, list[Argument], str, str, SessionContext, TimeRange],
            str | None,
        ]
        | None = None,
    ) -> None:
        self._propose_factory = propose_factory
        self._safe_propose_factory = safe_propose_factory
        self.calls: list[RewriteLlmCall] = []
        self.safe_calls: list[SafeEditorialLlmCall] = []

    def propose_rewrite(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str] | None = None,
    ) -> str | None:
        decision_reasons = dict(decision_reasons or {})
        self.calls.append(
            RewriteLlmCall(
                paragraph_id=paragraph_id,
                paragraph_summary=paragraph_summary,
                original_content=original_content,
                arguments=arguments,
                citations=citations,
                session_context=session_context,
                query_time_range=query_time_range,
                prev_paragraph_text=prev_paragraph_text,
                decision_reasons=decision_reasons,
            )
        )
        if self._propose_factory is not None:
            return self._propose_factory(
                paragraph_id,
                paragraph_summary,
                original_content,
                arguments,
                citations,
                session_context,
                query_time_range,
            )
        return None

    def propose_safe_editorial(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        diagnosis: str,
        decision_reason: str,
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
    ) -> str | None:
        self.safe_calls.append(
            SafeEditorialLlmCall(
                paragraph_id=paragraph_id,
                paragraph_summary=paragraph_summary,
                original_content=original_content,
                arguments=arguments,
                diagnosis=diagnosis,
                decision_reason=decision_reason,
                session_context=session_context,
                query_time_range=query_time_range,
                prev_paragraph_text=prev_paragraph_text,
            )
        )
        if self._safe_propose_factory is not None:
            return self._safe_propose_factory(
                paragraph_id,
                paragraph_summary,
                original_content,
                arguments,
                diagnosis,
                decision_reason,
                session_context,
                query_time_range,
            )
        return None

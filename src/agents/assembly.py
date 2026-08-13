"""智能体装配与 stage 装配（ADR-0014 · manifest 驱动）。

本模块是「agent → pipeline stage」的 wiring 模块：把每个 Agent 的桩/真实工厂与其
stage 拓扑（deps + 落图闭包含降级兜底）收口为**单一 manifest**（:data:`MANIFEST`），
同时驱动 typed :class:`Agents` 构造（:func:`create_stub_agents` /
:func:`create_real_agents`）与 :func:`runtime.orchestrator.default_pipeline`。

加一个 Agent 的触点因此从 7 降至 3（新子包 + :class:`Agents` 字段 + manifest 条目）。
保 typed :class:`Agents` dataclass（字段访问 ``agents.parse: ParseFn`` 全 typed），
不取动态 ``dict[str, AgentEntry]`` registry——后者虽能把触点降到 2，但令
``agents.parse`` 失去 typed access，在 ``mypy --strict`` 项目中得不偿失（ADR-0014）。

桩的行为：不生产任何真实变更、不读写原文全文、绝不打回或重调度——
确保「无采纳改动 → 终稿逐字节等于原文」这一 tracer bullet 承诺。

**stage 降级兜底**（issue #11 · PRD §13）随 build 闭包落于此：每个下游 stage 经
:func:`_guarded` 统一兜底，任一智能体异常 / 超时即「就地置目标节点错误状态 + 附日志 +
单向向前推进」，绝不因单点波动卡死整篇。无复杂分布式重试降级与跨模块挂起——异常即记
日志、就地降级、继续向前。:class:`agents.hitl2.Hitl2GateError` 为硬闸门正确性硬停
（绝不无人拍板自动采纳，ADR-0010），非单点波动，**不兜底、原样上抛**。
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any, Protocol

from langgraph.errors import GraphBubbleUp

from agents.credibility_judge import judge_credibility
from agents.document_summarize import summarize_document
from agents.hitl1 import Hitl1Gate
from agents.hitl1 import confirm_partition as hitl1_confirm_partition
from agents.hitl1.contract import (
    Hitl1Outcome,
    Hitl1Route,
)
from agents.hitl2 import ConservativeHitl2Gate, Hitl2Confirmation, Hitl2Gate, Hitl2GateError
from agents.hitl2 import confirm as hitl2_confirm
from agents.judgment import (
    FakeParagraphJudgmentLlmClient,
    JudgmentOutcome,
    ParagraphJudgmentLlmClient,
    apply_evidence_decisions,
    judge_paragraphs,
)
from agents.paragraph_planner import plan_paragraphs
from agents.parser import ArgumentLocationError, LlmClient
from agents.parser import parse as parse_fn
from agents.parser.contract import ParseOutput
from agents.prefetch import (
    PrefetchOutcome,
    ScenarioSelectorLlmClient,
    StructuredPrefetchClient,
    StructuredPrefetchSelector,
)
from agents.rewrite import rewrite_paragraphs
from agents.rewrite.agent import (
    ParagraphRewriteOutcome,
)
from agents.rewrite_loop import (
    FakeRewriteLlmClient,
    RewriteAcceptanceError,
    RewriteLlmClient,
    RewriteLoopOutcome,
)
from agents.rewrite_loop import (
    propose_rewrites as propose_rewrites_fn,
)
from agents.verification import check_internal_arithmetic
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    AISearchEvidenceBundle,
    AlignmentStatus,
    Argument,
    ArgumentStatus,
    ArgumentType,
    ClaimProvenance,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    HypothesisOrigin,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    ProgramContext,
    RewriteEligibility,
    SearchRewriteDecision,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.retrieval import Source
from original_paragraphs import OriginalParagraphs
from planner_model import KeepPoint, ParagraphPlans
from status_machine import mark_argument_error
from tree_invariants import TreeInvariantError

_logger = logging.getLogger(__name__)


class RetrievalFlowError(RuntimeError):
    """Full-document retrieval failed and must not be reported as RESULT_READY."""


if TYPE_CHECKING:
    # 仅类型：build 闭包返回 ``NodeFn``、``state: PipelineState`` 注解在
    # ``from __future__ import annotations`` 下为字符串、运行时不求值。运行时无
    # agents→runtime 依赖（依赖方向保持 runtime→agents），故用 TYPE_CHECKING 破环。
    # RetrievalRuntime 仅类型——真实检索后端注入 seam；避免桩路径 eager import
    # vendored search_agent 栈（``create_real_agents(retrieval_runtime=...)`` 时才 lazy import）。
    from agents.credibility_judge.contract import CredibilityJudgeLlmClient
    from agents.document_summarize.contract import DocumentSummarizeLlmClient
    from agents.paragraph_planner.contract import ParagraphPlannerLlmClient
    from agents.retrieval import RetrievalOutcome, RetrievalRuntime
    from runtime.orchestrator import NodeFn, PipelineState

__all__ = [
    "ParseFn",
    "Hitl1Fn",
    "StructuredPrefetchFn",
    "DocumentSummarizeFn",
    "ParagraphPlannerFn",
    "CredibilityJudgeFn",
    "RetrievalFn",
    "JudgmentFn",
    "RewriteLoopFn",
    "ParagraphJudgmentFn",
    "ParagraphRewriteFn",
    "Hitl2Fn",
    "Agents",
    "AgentEntry",
    "RealDeps",
    "MANIFEST",
    "create_stub_agents",
    "create_real_agents",
]


class ParseFn(Protocol):
    """论证结构解析（#2 接入真实 LLM 解析）。返回初始论证树 + 时间范围（桩）+ 段落摘要。

    partition + parse 合并为单一 ``parse+partition`` 节点（PRD §1 / ADR-0017 / ）：
    partition 的纯代码切分 + 字节级自检由 build 闭包承担，本 Protocol 承载 parse 语义——
    产 ``ParseOutput``（argument_tree + query_time_range 桩 + paragraph_list（含 summary））。
    """

    def __call__(self, original_paragraphs: OriginalParagraphs) -> ParseOutput: ...


class Hitl1Fn(Protocol):
    """HITL-1 partition 确认闸门（ADR-0017·重定义）。

    读 ``argument_tree`` + ``paragraph_list`` + 打回计数 ``retry_count``，经
    :func:`agents.hitl1.confirm_partition` 产 :class:`agents.hitl1.Hitl1Outcome`（确认后的树 +
    同步后的 paragraph_list + 路由 CONTINUE/REPLAY + 计数 + 耗尽标签）。T-02：EDIT 时随
    merge/split/mark_no_op 同步 ``argument_tree_ids``。确认继续（SKIP/ACCEPT/EDIT）→ 下游；
    打回重跑（REPLAY）→ 重跑 parse+partition（按 user prompt，当前伪代码桩）；打回有界，超限
    向前 + 贴 partition_retry_exhausted（受控分支、非异常降级）。既有结构编辑
    （reparent/merge/split/...）收编于「确认继续」语义。
    """

    def __call__(
        self,
        argument_tree: list[Argument],
        paragraph_list: list[ParagraphRecord],
        retry_count: int,
    ) -> Hitl1Outcome: ...


class JudgmentFn(Protocol):
    """裁决五合一节点（#4 取证 + #5 取证 + #6 merge + #7 impact + #8 consistency）。

    吃 ``citations`` 判 per-argument / per-hypothesis 终态、再按序调 merge/impact/consistency
    纯函数、整树写回 ``argument_tree``（单写者，故裁撤 ``argument_credibility`` partial channel）。
    T-02：裁决 prompt 按段聚合节点 + 段原文一次、consistency 按 ``argument_tree_ids`` 分组去重，
    故本 Protocol 载 ``paragraph_list``。输入压缩铁律见 :mod:`agents.judgment`：只喂段
    ``original_content`` + 假说 ``text`` + citation 片段 + 背景；不回灌
    status/weight/parent_id/children_ids/issue_tags/merge_decision。
    """

    def __call__(
        self,
        argument_tree: list[Argument],
        hypotheses: dict[str, list[Hypothesis]],
        citations: dict[str, list[Source]],
        decisions: dict[str, EvidenceDecision],
        paragraph_list: list[ParagraphRecord],
    ) -> JudgmentOutcome: ...


class StructuredPrefetchFn(Protocol):
    """结构化预取（issue #15 · D2）：假说生成之前的确定性 program_context 预取。

    接 ``program_context``（major/region/year）+ ``query_time_range`` + ``document_summary``
    （文档摘要，供 LLM scenario 选择），跑一轮场景选择器（注入 selector LLM 时走
    LLM 选择，否则规则式降级），产 :class:`PrefetchOutcome`（``snapshots`` 注入六角度
    prompt 作锚点段、``diagnostics`` 供观测）。无 DB / 失败 → 空锚点（grounding 留空、
    web_query 仍驱动检索），不抛错、不阻塞假说生成。真实实现经
    :class:`DorisStructuredPrefetchClient` 桥接 worker loop；桩返回空 outcome。
    """

    def __call__(
        self,
        program_context: ProgramContext | None,
        query_time_range: TimeRange | None,
        job_id: str,
        document_summary: str,
    ) -> PrefetchOutcome: ...


class RetrievalFn(Protocol):
    """批量检索（PRD §8 / ADR-0017 / ADR-0026）。

    批量接收 ``argument_tree`` + ``hypotheses``（含假说文本，作查询输入）+ ``query_time_range``
    + ``session_context`` + ``paragraph_list``，统一返回 citations（key 为 ``argument_id``——
    真实解析路径沿用 agentkit ``node_001`` 式 id、占位实现路径为 ``n-{paragraph_id}``——或
    ``hypothesis_id`` 如 ``h-...``，两套 id 不冲突）。真实后端由 SearchAgent V12 适配器提供
    （``agents.retrieval``，见 ADR-0026）；占位实现（stub）不联网、产空 citations。
    ``paragraph_list`` 是 PRD §Q2 最小放宽：补回段原文通道（``Argument`` 无文本字段，
    ADR-0025 代价），forward ``target_text`` 取段 ``original_content`` 属适配器侧构造，
    本 Protocol 只透传；与 judgment / rewrite 同 family。

    Issue #25: 支持 ``paragraph_edit_points`` 作为可选输入，用于新架构（paragraph planner）。
    优先使用 paragraph_edit_points，如果为空则回退到 hypotheses（向后兼容）。
    """

    def __call__(
        self,
        argument_tree: list[Argument],
        hypotheses: dict[str, list[Hypothesis]],
        query_time_range: TimeRange,
        session_context: SessionContext,
        paragraph_list: list[ParagraphRecord],
        paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
    ) -> RetrievalOutcome: ...


class RewriteRecoveryFn(Protocol):
    """One-shot targeted evidence retrieval for selected hypotheses only."""

    def __call__(
        self,
        argument_tree: list[Argument],
        hypotheses: dict[str, list[Hypothesis]],
        query_time_range: TimeRange,
        session_context: SessionContext,
        paragraph_list: list[ParagraphRecord],
        hypothesis_ids: list[str],
    ) -> RetrievalOutcome: ...


class RewriteLoopFn(Protocol):
    """逐段重写提议（#10·ADR-0017）。返回提议重写表 + per-段失败日志。

    对被触达段（supported 假说 / 命中 citations）由 LLM 提议重写文本、未触达段省略；
    产 ``proposed_rewrites``（仅触达段）+ per-段 LLM 失败日志（``errors``）。rewrite_loop
    **不碰 ``argument_tree``**（新流程按段/文本工作，与 argument 状态解耦）；失败段记日志 +
    回退原文（信号在 ``errors`` channel、不写 ``argument_tree``）。T-02：直接遍历
    ``paragraph_list``、按 ``argument_tree_ids`` 正向解析节点、取该段 ``original_content``，
    不再反向 join ``Argument.paragraph_id`` / 读 ``Argument.content``。输入压缩铁律见
    :mod:`agents.rewrite_loop`：只喂 ``paragraph_summary`` + 段 ``original_content`` +
    argument ``argument_type`` + 假说 ``text`` + citation 片段 + 背景；不回灌内部状态字段。

    LLM seam 经 :func:`create_real_agents` 的 ``rewrite_llm`` 注入（``real`` 工厂以
    ``partial(propose_rewrites, llm=...)`` 预绑定）；桩（``_stub_rewrite_loop``）内部构造
    :class:`FakeRewriteLlmClient`。故本 Protocol 不显式载 ``llm`` 参数。
    """

    def __call__(
        self,
        argument_tree: list[Argument],
        citations: dict[str, list[Source]],
        evidence_decisions: dict[str, EvidenceDecision],
        ai_search_bundles: dict[str, AISearchEvidenceBundle],
        search_rewrite_decisions: dict[str, SearchRewriteDecision],
        paragraph_list: list[ParagraphRecord],
        session_context: SessionContext,
        query_time_range: TimeRange,
        *,
        rewrite_eligibilities: list[RewriteEligibility],
    ) -> RewriteLoopOutcome: ...


class ParagraphJudgmentFn(Protocol):
    """Full-document paragraph aggregation and non-generative judgment."""

    def __call__(
        self,
        *,
        paragraph_list: list[ParagraphRecord],
        internal_claims: dict[str, list[Hypothesis]],
        external_search_tasks: dict[str, list[Hypothesis]],
        ai_search_bundles: dict[str, AISearchEvidenceBundle],
        structured_snapshots: list[dict[str, object]],
        session_context: SessionContext,
        query_time_range: TimeRange,
        paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
        credibility_judgments: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, ParagraphJudgmentDecision]: ...


class ParagraphRewriteFn(Protocol):
    """The single prose-generating full-document stage."""

    def __call__(
        self,
        *,
        decisions: dict[str, ParagraphJudgmentDecision],
        paragraph_list: list[ParagraphRecord],
        argument_tree: list[Argument],
        ai_search_bundles: dict[str, AISearchEvidenceBundle],
        session_context: SessionContext,
        query_time_range: TimeRange,
        paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
        credibility_judgments: dict[str, dict[str, Any]] | None = None,
        arithmetic_errors: dict[str, Any] | None = None,
    ) -> Any: ...


class StructuredSelectionPersistFn(Protocol):
    """Judgment-to-Redis closure; implemented by the retrieval runtime owner."""

    def __call__(
        self,
        *,
        job_id: str,
        provisional_results: list[dict[str, object]],
        selected_result_ids: list[str],
    ) -> dict[str, Any]: ...


class Hitl2Fn(Protocol):
    """HITL-2 终稿文本确认闸门（#9 接入，不可跳过硬闸门·重定位）。

    接收只读原文表 + rewrite_loop 的 ``proposed_rewrites``，逐段确认 / 编辑 / 驳回，
    拼装 ``final_document``（确认→提议文本、编辑→编辑文本、驳回 / 未触达→逐字节原文），
    返回 :class:`Hitl2Confirmation`（终稿 bytes + resolved_rewrites）。绝不替人拍板
    （ADR-0010）；``Hitl2GateError`` 原样上抛。
    """

    def __call__(
        self,
        original_paragraphs: OriginalParagraphs,
        proposed_rewrites: dict[str, str],
        paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
        credibility_judgments: dict[str, dict[str, Any]] | None = None,
        ai_search_bundles: dict[str, Any] | None = None,
    ) -> Hitl2Confirmation: ...


class DocumentSummarizeFn(Protocol):
    """文档摘要生成（issue #22）。

    读取 paragraph_list 生成 150-250 字的中文文档摘要，供 paragraph_planner 节点
    理解文档整体语境。桩实现返回固定占位文本；真实实现调用 LLM。
    """

    def __call__(self, paragraph_list: list[ParagraphRecord]) -> str: ...


class ParagraphPlannerFn(Protocol):
    """段落改写规划（issue #24 / #34）。

    对所有非结构性段落并发生成改写计划，每段输出 1-5 个 EditPoint
    （判别联合：KEEP/EDITORIAL/RETRIEVAL_AUGMENTED）与零到多条疑似算术声明。
    桩实现对每段返回单个 KEEP EditPoint；真实实现调用 LLM。
    """

    def __call__(
        self,
        paragraph_records: list[ParagraphRecord],
        argument_tree: list[Any],
        document_summary: str,
        structured_snapshots: list[Any],
        valid_prefetch_ids: frozenset[str],
    ) -> ParagraphPlans: ...


class CredibilityJudgeFn(Protocol):
    """可信度判断（issue #26）。

    对所有段落并发做质量闸门判断，输出每段的 ParagraphCredibilityJudgment。
    桩实现对所有 edit_point 返回 KEEP；真实实现调用 LLM。
    """

    def __call__(
        self,
        paragraph_records: list[ParagraphRecord],
        paragraph_edit_points: dict[str, list[dict[str, Any]]],
        ai_search_bundles: dict[str, Any],
        valid_citation_ids: dict[str, frozenset[str]],
        document_summary: str,
        arithmetic_errors: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


@dataclass
class Agents:
    """一组可注入的子智能体契约。

    中枢按固定顺序调用这些契约；每个契约在本切片都可用桩占位，后续切片逐个替换。
    typed dataclass 保字段访问类型安全（ADR-0014：不取 dict registry）。
    """

    parse: ParseFn
    hitl1: Hitl1Fn
    structured_prefetch: StructuredPrefetchFn
    document_summarize: DocumentSummarizeFn
    retrieval: RetrievalFn
    judgment: JudgmentFn
    rewrite_loop: RewriteLoopFn
    hitl2: Hitl2Fn
    rewrite_recovery: RewriteRecoveryFn | None = None
    # These three seams are used only by the simplified full-document graph.
    # Legacy seams above remain injectable for the two non-document APIs.
    parallel_retrieval: RetrievalFn | None = None
    paragraph_judgment: ParagraphJudgmentFn | None = None
    rewrite: ParagraphRewriteFn | None = None
    structured_selection_persist: StructuredSelectionPersistFn | None = None
    paragraph_planner: ParagraphPlannerFn | None = None
    credibility_judge: CredibilityJudgeFn | None = None


# --------------------------------------------------------------------------- #
# 桩实现
# --------------------------------------------------------------------------- #


def _stub_parse(original_paragraphs: OriginalParagraphs) -> ParseOutput:
    """解析桩：每段一个只读 background 影子节点 + 桩 query_time_range +
    paragraph_list（每段一条聚合根，含 original_content 与 argument_tree_ids）。

    影子节点不参与校验与传导、状态恒 ``unverified``、永不进入 ``adopted``，
    故回写对每段都走逐字节拷回通道——tracer bullet 的字节级承诺由此成立。
    真实解析（#2）将在此识别 main_claim/sub_claim/evidence/qualification 并建父子树、
    并顺产段落摘要（折叠进 paragraph_list.summary）。query_time_range 恒为桩（真实 LLM 时间识别属后续切片）。
    paragraph_list 与真实 parse 同形：按规范段序每段一条、original_content 取自该段 bytes
    解码、argument_tree_ids 为该段影子节点 id（PRD §22）。Argument 同时携带 canonical
    paragraph_id 与可定位的 source_anchor；桩不产 paragraph_summaries。
    """

    pids = list(original_paragraphs.paragraph_ids())
    contents = {
        pid: original_paragraphs.get(pid).decode("utf-8", errors="surrogateescape")
        for pid in pids
    }
    argument_tree = [
        Argument(
            argument_id=f"n-{pid}",
            paragraph_id=pid,
            source_anchor=contents[pid],
            source_text=contents[pid],
            alignment_status=AlignmentStatus.EXACT_ANCHOR,
            alignment_confidence=1.0,
            claim_provenance=ClaimProvenance.VERBATIM,
            argument_type=ArgumentType.BACKGROUND,
        )
        for pid in pids
    ]
    paragraph_list = [
        ParagraphRecord(
            paragraph_id=pid,
            summary="",
            original_content=contents[pid],
            argument_tree_ids=[f"n-{pid}"],
            is_structural=original_paragraphs.is_structural(pid),
        )
        for pid in pids
    ]
    return ParseOutput(
        argument_tree=argument_tree,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        paragraph_list=paragraph_list,
    )


def _stub_hitl1(
    argument_tree: list[Argument],
    paragraph_list: list[ParagraphRecord],
    retry_count: int,
) -> Hitl1Outcome:
    """HITL-1 桩：partition 确认闸门保守继续（不打回）。

    恒返回 CONTINUE、计数不变、不 exhausted——桩路径下不触发打回循环、parse+partition
    仅运行一次，「无触达段终稿逐字节等于原文」承诺由此成立。真实闸门为
    :class:`runtime.gates.InterruptHitl1Gate`（``interrupt`` + ``Command(resume)``，ADR-0022）。
    """

    return Hitl1Outcome(
        argument_tree=[n.model_copy(deep=True) for n in argument_tree],
        paragraph_list=[r.model_copy(deep=True) for r in paragraph_list],
        route=Hitl1Route.CONTINUE,
        retry_count=retry_count,
        exhausted=False,
    )


def _stub_structured_prefetch(
    program_context: ProgramContext | None,
    query_time_range: TimeRange | None,
    job_id: str,
    document_summary: str,
) -> PrefetchOutcome:
    """预取桩（issue #15）：不联网、产空锚点。

    假说生成仍由 ``web_query`` 驱动检索（grounding 留空）。真实实现经
    :class:`DorisStructuredPrefetchClient` 在 ``create_real_agents`` 注入。
    """

    return PrefetchOutcome(
        snapshots=[],
        diagnostics={"stub": True, "degraded": True, "reason": "STUB"},
    )


def _stub_document_summarize(paragraph_list: list[ParagraphRecord]) -> str:
    """文档摘要桩（issue #22）：返回占位文本。

    真实实现调用 LLM 生成 150-250 字摘要，供 paragraph_planner 理解文档语境。
    """
    return "[文档摘要占位]"


def _stub_paragraph_planner(
    paragraph_records: list[ParagraphRecord],
    argument_tree: list[Any],
    document_summary: str,
    structured_snapshots: list[Any],
    valid_prefetch_ids: frozenset[str],
) -> ParagraphPlans:
    """paragraph_planner 桩（issue #24 / #34）：每段返回单个 KEEP EditPoint。

    结构性段落（分段器结构判定，issue #34）不产改写点；桩不上报疑似算术声明。
    """
    return ParagraphPlans(
        edit_points={
            record.paragraph_id: [
                KeepPoint(
                    paragraph_id=record.paragraph_id,
                    edit_class="KEEP",
                    scope_description="桩实现，保持原文",
                )
            ]
            for record in paragraph_records
            if not record.is_structural
        },
        suspected_arithmetic_claims={},
    )


def _stub_credibility_judge(
    paragraph_records: list[ParagraphRecord],
    paragraph_edit_points: dict[str, list[dict[str, Any]]],
    ai_search_bundles: dict[str, Any],
    valid_citation_ids: dict[str, frozenset[str]],
    document_summary: str,
    arithmetic_errors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """credibility_judge 桩（issue #26）：对所有 edit_point 返回防御性 KEEP。"""
    from planner_model import ParagraphCredibilityJudgment

    result: dict[str, Any] = {}
    for paragraph_id, edit_points in paragraph_edit_points.items():
        result[paragraph_id] = ParagraphCredibilityJudgment(
            paragraph_id=paragraph_id,
            paragraph_credibility="credible",
            edit_point_judgments=[
                {
                    "edit_point_index": i,
                    "citation_quality": None,
                    "rewrite_signal": "KEEP",
                    "rewrite_reason": "桩实现，保持原文",
                    "refined_rewrite_instruction": None,
                }
                for i in range(len(edit_points))
            ],
        )
    return result


def _structured_prefetch_fn(
    program_context: ProgramContext | None,
    query_time_range: TimeRange | None,
    job_id: str,
    document_summary: str,
    *,
    client: StructuredPrefetchClient,
    scenario_selector_llm: ScenarioSelectorLlmClient | None = None,
) -> PrefetchOutcome:
    """Manifest ``real`` body for the structured-prefetch stage (issue #15).

    Wraps a :class:`StructuredPrefetchClient` in a :class:`StructuredPrefetchSelector`
    so plan building + graceful degradation live in the provider-free selector
    and this thin closure only binds the injected clients. When
    ``scenario_selector_llm`` is injected the selector picks 3-5 of the 18
    scenarios via the LLM from ``document_summary`` (issue #32); any LLM
    failure falls back to the rule-based plans. The selector never raises; an
    unconfigured/failed client degrades to empty grounding.
    """

    return StructuredPrefetchSelector(
        client, scenario_selector_llm=scenario_selector_llm
    ).select(
        program_context, query_time_range, job_id=job_id, document_summary=document_summary
    )


def _stub_retrieval(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    query_time_range: TimeRange,
    session_context: SessionContext,
    paragraph_list: list[ParagraphRecord],
    paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
) -> RetrievalOutcome:
    """检索桩（PRD §8 / ）：不真实检索、只穿 state、产空 citations。

    ``session_context`` / ``query_time_range`` / ``paragraph_list`` 被读取（穿至 seam、供真实
    后端就位）但不触发联网；``argument_tree`` / ``hypotheses`` 接过但不发起查询。返回空 citations
    → 下游 judgment / rewrite_loop 见无素材、不触达任何段，「无触达段终稿逐字节等于原文」
    承诺继续成立。真实后端（批量循环 ``RetrievalLayer.retrieve``）后续切片接入，
    ``infra.retrieval`` 接口层不变。

    Issue #25: 支持 paragraph_edit_points 参数（向后兼容）。
    """

    from agents.retrieval import RetrievalOutcome

    return RetrievalOutcome()


def _stub_judgment(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    citations: dict[str, list[Source]],
    decisions: dict[str, EvidenceDecision],
    paragraph_list: list[ParagraphRecord],
) -> JudgmentOutcome:
    """确定性证据整合：EvidenceDecision 映射后串联 Merge/Impact/Consistency。

    空 decisions 或 ``INCONCLUSIVE`` 均 fail closed：不产生可修改动作。事实裁决由
    SearchAgent Evidence Judge 完成；此处不调用 LLM，桩路径与真实装配共用同一实现。
    """

    return apply_evidence_decisions(
        argument_tree,
        hypotheses,
        citations,
        decisions,
        paragraph_list,
    )


def _stub_hitl2(
    original_paragraphs: OriginalParagraphs,
    proposed_rewrites: dict[str, str],
    paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
    credibility_judgments: dict[str, dict[str, Any]] | None = None,
    ai_search_bundles: dict[str, Any] | None = None,
) -> Hitl2Confirmation:
    """HITL-2 桩（委托保守默认闸门 :class:`ConservativeHitl2Gate`）。

    无提议重写时一键通过（PASS）；桩路径下 rewrite_loop 产空 ``proposed_rewrites``
    （无触达段）→ 一律 PASS、无人确认 → 终稿逐字节等于原文。真实人判为
    :class:`runtime.gates.InterruptHitl2Gate`（``interrupt`` + checkpointer，ADR-0022）。
    edit_point 细粒度数据原样透传，保持与真实路径一致的呈现（issue #27）。
    """

    return hitl2_confirm(
        original_paragraphs,
        proposed_rewrites,
        ConservativeHitl2Gate(),
        paragraph_edit_points=paragraph_edit_points,
        credibility_judgments=credibility_judgments,
        ai_search_bundles=ai_search_bundles,
    )


def _stub_rewrite_loop(
    argument_tree: list[Argument],
    citations: dict[str, list[Source]],
    evidence_decisions: dict[str, EvidenceDecision],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    search_rewrite_decisions: dict[str, SearchRewriteDecision],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
    *,
    rewrite_eligibilities: list[RewriteEligibility],
) -> RewriteLoopOutcome:
    """逐段重写提议桩（委托 :func:`agents.rewrite_loop.propose_rewrites` + :class:`FakeRewriteLlmClient`）。

    桩路径下解析产出每段一个 ``background`` 影子节点、无 supported 假说、无 citations →
    无触达段 → ``propose_rewrites`` 永不调 LLM、产空 ``proposed_rewrites`` → hitl2 PASS →
    终稿逐字节等于原文。真实重写（触达段 LLM 提议）由 :func:`create_real_agents` 注入
    ``rewrite_llm`` 时启用。
    """

    return propose_rewrites_fn(
        argument_tree,
        citations,
        evidence_decisions,
        ai_search_bundles,
        search_rewrite_decisions,
        paragraph_list,
        session_context,
        query_time_range,
        llm=FakeRewriteLlmClient(),
        rewrite_eligibilities=rewrite_eligibilities,
    )


def _stub_paragraph_judgment(
    *,
    paragraph_list: list[ParagraphRecord],
    internal_claims: dict[str, list[Hypothesis]],
    external_search_tasks: dict[str, list[Hypothesis]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    structured_snapshots: list[dict[str, object]],
    session_context: SessionContext,
    query_time_range: TimeRange,
    paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
    credibility_judgments: dict[str, dict[str, Any]] | None = None,
) -> dict[str, ParagraphJudgmentDecision]:
    return judge_paragraphs(
        paragraph_list=paragraph_list,
        internal_claims=internal_claims,
        external_search_tasks=external_search_tasks,
        ai_search_bundles=ai_search_bundles,
        structured_snapshots=structured_snapshots,
        session_context=session_context,
        query_time_range=query_time_range,
        llm=FakeParagraphJudgmentLlmClient(),
        paragraph_edit_points=paragraph_edit_points,
        credibility_judgments=credibility_judgments,
    )


def _stub_paragraph_rewrite(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
    credibility_judgments: dict[str, dict[str, Any]] | None = None,
    arithmetic_errors: dict[str, Any] | None = None,
) -> Any:
    return rewrite_paragraphs(
        decisions=decisions,
        paragraph_list=paragraph_list,
        argument_tree=argument_tree,
        ai_search_bundles=ai_search_bundles,
        session_context=session_context,
        query_time_range=query_time_range,
        llm=None,
        paragraph_edit_points=paragraph_edit_points,
        credibility_judgments=credibility_judgments,
        arithmetic_errors=arithmetic_errors,
    )


# --------------------------------------------------------------------------- #
# stage 降级兜底（issue #11 · PRD §13；随 build 闭包落于本 wiring 模块）
# --------------------------------------------------------------------------- #

# 体检覆盖范围（PRD §5）：claim & evidence。整体异常时把范围内未判决节点就地置 error。
_VERIFY_SCOPE: frozenset[ArgumentType] = frozenset(
    {ArgumentType.MAIN_CLAIM, ArgumentType.SUB_CLAIM, ArgumentType.EVIDENCE}
)


def _log_error_patch(stage: str, exc: BaseException) -> dict[str, list[str]]:
    """构造异常兜底日志 patch：``{"errors": ["[stage] ExcType: msg"]}``。"""

    return {"errors": [f"[{stage}] {type(exc).__name__}: {exc}"]}


def _mark_verify_scope_error(argument_tree: list[Argument], reason: str) -> list[Argument]:
    """体检整体异常时把覆盖范围内、仍处未判决态的节点就地置 error（PRD §13）。

    ``claim`` / ``evidence`` 节点若仍 ``unverified`` / ``pending_verification``（体检本应
    判决却整体失败），就地置 ``error`` + 贴 ``orchestrator_error`` 标签——既兑现「目标节点
    置错误状态」，又使这些节点以 ``error``（待决）态流入 HITL-2 被驳回 → 原文逐字节还原。
    已判决（``credible`` / ``doubtful`` / ``error``）或非覆盖节点不动。
    """

    out: list[Argument] = []
    for argument in argument_tree:
        if argument.argument_type in _VERIFY_SCOPE and argument.status in (
            ArgumentStatus.UNVERIFIED,
            ArgumentStatus.PENDING_VERIFICATION,
        ):
            out.append(mark_argument_error(argument, reason=reason))
        else:
            out.append(argument.model_copy())
    return out


def _is_fatal_provider_configuration_error(exc: Exception) -> bool:
    """Return True for provider/auth/model configuration failures.

    These errors are not transient stage-quality failures.  Falling back after
    an invalid model ID or credential hides the real cause and can leave stale
    provisional state for result projection, so they must fail the job with the
    original exception.
    """

    status_code = getattr(exc, "status_code", None)
    message = str(exc).lower()
    if status_code in {401, 403}:
        return True
    if status_code == 404 and (
        "model" in message or "model_not_found" in message or "not found" in message
    ):
        return True
    return any(
        token in message
        for token in (
            "model_not_found",
            "model does not exist",
            "invalid api key",
            "incorrect api key",
            "authenticationerror",
            "permissiondenied",
        )
    )


def _guarded(
    stage: str,
    body: Callable[[], dict[str, object]],
    fallback: Callable[[], dict[str, object]],
) -> dict[str, object]:
    """stage 异常兜底：``body()`` 正常返回 patch；异常（非 :class:`Hitl2GateError`、非
    :class:`GraphBubbleUp`）→ ``fallback()`` + 日志、单向向前推进（PRD §13）。

    各下游 stage 的兜底形状此前各自重复 ``try / except Hitl2GateError: raise /
    except Exception: log + fallback``——收口于此：各 stage 只声明「正常返回」与
    「降级 patch」两件本质之事，样板集中一处（locality）。``Hitl2GateError`` 为硬闸门
    正确性硬停，**原样上抛、不兜底**（绝不无人拍板自动采纳，ADR-0010）。

    :class:`GraphBubbleUp`（``GraphInterrupt`` 的基类）是 langgraph 控制流异常族——
    T-03 后 hitl1/hitl2 节点经 ``_guarded`` 包裹 ``gate.review()``（其内 ``interrupt()`` 抛
    ``GraphInterrupt`` 暂停）。若 ``except Exception`` 吞之，interrupt 被静默兜底、图不暂停
    ——破坏异步 HITL spine。故 ``GraphBubbleUp`` 与 ``Hitl2GateError`` 同级：原样放行、不走
    fallback。普通异常仍兜底（既有降级语义不动）。
    """

    try:
        return body()
    except (
        ArgumentLocationError,
        TreeInvariantError,
        RewriteAcceptanceError,
        RetrievalFlowError,
        Hitl2GateError,
        GraphBubbleUp,
    ):
        raise
    except Exception as exc:
        if _is_fatal_provider_configuration_error(exc):
            _logger.exception(
                "[retrieval-diag] stage=%s provider configuration failure; aborting job",
                stage,
                exc_info=exc,
            )
            raise
        # 完整 traceback 落日志——stage 异常兜底不可静默（PRD §13 / e2e 不吞错），
        # 仅响应里塞一行摘要（``_log_error_patch``），但服务端日志必须保留根因可溯。
        _logger.exception("[retrieval-diag] stage=%s 兜底降级", stage, exc_info=exc)
        return {**_log_error_patch(stage, exc), **fallback()}


# --------------------------------------------------------------------------- #
# build 闭包：Agents 字段 → NodeFn（含 _guarded 兜底；拓扑 seam 的实现层）
# --------------------------------------------------------------------------- #


def _parse_partition_node(agents: Agents) -> NodeFn:
    def parse_partition_node(state: PipelineState) -> dict[str, object]:
        """Create and verify the immutable source-paragraph table only."""

        started = perf_counter()
        original_doc: bytes = state["original_doc"]
        original_paragraphs = OriginalParagraphs.from_sections(original_doc)
        # original_paragraphs 自检：分区不变式（字节级还原是代码级确定的，不依赖任何模型）。
        rebuilt = b"".join(
            original_paragraphs.get(pid) for pid in original_paragraphs.paragraph_ids()
        )
        assert rebuilt == original_doc, "分区不变式自检失败：拼接 ≠ 原始输入"

        return {
            "original_paragraphs": original_paragraphs,
            "timings_ms": {"partition_ms": int((perf_counter() - started) * 1000)},
        }

    return parse_partition_node


def _parse_tree_node(agents: Agents) -> NodeFn:
    """Build the argument tree after source partitioning has completed."""

    def parse_tree_node(state: PipelineState) -> dict[str, object]:
        started = perf_counter()
        patch = _guarded(
            "parse_tree",
            lambda: _parse_output_patch(agents.parse(state["original_paragraphs"])),
            lambda: _parse_output_patch(ParseOutput()),
        )
        timings = dict(state.get("timings_ms", {}))
        timings["parse_tree_ms"] = int((perf_counter() - started) * 1000)
        return {**patch, "timings_ms": timings}

    return parse_tree_node


def _repair_anchors_node(_agents: Agents) -> NodeFn:
    """Keep only canonical paragraph bindings before human review.

    The parser already repairs its detailed anchors internally.  This top-level
    stage verifies the public state contract and repairs a missing paragraph id
    only when its source anchor maps to exactly one immutable paragraph.
    """

    def repair_anchors_node(state: PipelineState) -> dict[str, object]:
        paragraphs = {row.paragraph_id: row for row in state.get("paragraph_list", [])}
        repaired: list[Argument] = []
        errors: list[str] = []
        for argument in state.get("argument_tree", []):
            if argument.paragraph_id in paragraphs:
                paragraph = paragraphs[argument.paragraph_id]
                anchor = re.sub(r"\s+", "", argument.source_anchor or argument.content or "")
                if anchor and anchor in re.sub(r"\s+", "", paragraph.original_content):
                    repaired.append(
                        argument.model_copy(
                            update={
                                "alignment_status": AlignmentStatus.EXACT_ANCHOR,
                                "alignment_confidence": 1.0,
                                "claim_provenance": ClaimProvenance.VERBATIM,
                            }
                        )
                    )
                else:
                    repaired.append(argument)
                continue
            anchor = re.sub(r"\s+", "", argument.source_anchor or argument.content or "")
            matches = [
                paragraph_id
                for paragraph_id, paragraph in paragraphs.items()
                if anchor and anchor in re.sub(r"\s+", "", paragraph.original_content)
            ]
            if len(matches) == 1:
                repaired.append(argument.model_copy(update={"paragraph_id": matches[0]}))
            else:
                repaired.append(argument)
                errors.append(f"ANCHOR_UNRESOLVED:{argument.argument_id}")
        patch: dict[str, object] = {"argument_tree": repaired}
        if errors:
            patch["errors"] = errors
        return patch

    return repair_anchors_node


def _configured_concurrency(environment_variable: str) -> int:
    try:
        return max(1, min(32, int(os.getenv(environment_variable, "8"))))
    except ValueError:
        return 8


def _parse_output_patch(out: ParseOutput) -> dict[str, object]:
    """把 ParseOutput 摊成写回 PipelineState 的 patch（三 channel，含 paragraph_list）。"""

    return {
        "argument_tree": out.argument_tree,
        "query_time_range": out.query_time_range,
        "paragraph_list": out.paragraph_list,
    }


def _hitl1_outcome_patch(outcome: Hitl1Outcome) -> dict[str, object]:
    """把 :class:`Hitl1Outcome` 摊成写回 PipelineState 的 patch（route + 计数 + 树 +
    paragraph_list + 耗尽标签）。"""

    patch: dict[str, object] = {
        "argument_tree": outcome.argument_tree,
        "paragraph_list": outcome.paragraph_list,
        "hitl1_route": outcome.route.value,
        "partition_retry_count": outcome.retry_count,
    }
    if outcome.exhausted:
        # 受控分支（非异常降级）：贴 partition_retry_exhausted、向前推进。
        patch["errors"] = ["[hitl1] partition_retry_exhausted: 打回超 max retries，向前推进"]
    return patch


def _hitl1_node(agents: Agents) -> NodeFn:
    def hitl1_node(state: PipelineState) -> dict[str, object]:
        """HITL-1 partition 确认闸门（ADR-0017）。

        人确认段落切分是否合理：确认继续（skip/accept/edit）→ 条件边走默认下游；
        打回重跑（replay）→ 条件边路由回 ``parse+partition``（按 user prompt，当前伪代码桩、
        重切原样不触达原文）。打回有界（``max_retries`` 默认 3，ADR-0017）；超限向前推进 +
        贴 ``partition_retry_exhausted``（受控分支、**不**经 ``_guarded`` 异常降级）。
        ``agents.hitl1`` 异常仍经 ``_guarded``：记日志 + 保留 stale 树 + route=continue 向前。
        """

        argument_tree = state["argument_tree"]
        paragraph_list = state.get("paragraph_list", [])
        retry_count = int(state.get("partition_retry_count", 0))
        return _guarded(
            "hitl1",
            lambda: _hitl1_outcome_patch(agents.hitl1(argument_tree, paragraph_list, retry_count)),
            lambda: {
                "argument_tree": argument_tree,
                "hitl1_route": Hitl1Route.CONTINUE.value,
                "partition_retry_count": retry_count,
            },
        )

    return hitl1_node


_RECOVERY_FACT_RE = re.compile(
    r"(?:政策|标准|规范|法规|指南|教育部|人社部|国家|行业|官方|"
    r"不低于|不少于|不得|必须|OWASP|ISO|GB/T)"
)
_RECOVERY_NUMERIC_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|学时|年|人|门|项|个|万元?|亿元?)")
_RECOVERY_NORMATIVE_RE = re.compile(
    r"(?:建议|可以适当|应当取消|应该取消|取消|移除|替换为|调整为|转为选修|"
    r"以便|以增强|以提高|以减少)"
)


def _select_rewrite_recovery_hypotheses(
    hypotheses: dict[str, list[Hypothesis]],
    decisions: dict[str, EvidenceDecision],
    *,
    limit: int = 3,
) -> list[str]:
    """Pick a small deterministic set of still-inconclusive factual hypotheses."""

    ranked: list[tuple[int, int, int, str]] = []
    order = 0
    for rows in hypotheses.values():
        for hypothesis in rows:
            if hypothesis.verification_route is not VerificationRoute.EXTERNAL_SEARCH:
                continue
            decision = decisions.get(hypothesis.hypothesis_id)
            # A missing decision is itself recoverable: the first retrieval may
            # have returned no task result for one item (timeout/partial batch).
            # Previously those hypotheses were skipped, so a report with no
            # mapped reverse decisions could never enter the only recovery pass.
            if (
                decision is not None
                and decision.effective_verdict is not EvidenceVerdict.INCONCLUSIVE
            ):
                order += 1
                continue
            text = hypothesis.text.strip()
            score = 0
            if _RECOVERY_FACT_RE.search(text):
                score += 6
            if _RECOVERY_NUMERIC_RE.search(text):
                score += 2
            if re.search(r"(?:19|20)\d{2}", text):
                score += 2
            if hypothesis.relation.value == "expand":
                score += 1
            elif hypothesis.relation.value == "oppose":
                score -= 2
            if _RECOVERY_NORMATIVE_RE.search(text):
                score -= 4
            if len(text) >= 16:
                score += 1
            # Prefer an inconclusive decision over a completely missing one when
            # scores tie: it proves the item reached Evidence Judge.  Missing
            # items remain eligible for recovery instead of becoming a dead end.
            missing_penalty = 1 if decision is None else 0
            ranked.append((-score, missing_penalty, order, hypothesis.hypothesis_id))
            order += 1
    ranked.sort()
    return [hypothesis_id for _, _, _, hypothesis_id in ranked[: max(1, limit)]]


def _merge_citation_maps(
    left: dict[str, list[Source]], right: dict[str, list[Source]]
) -> dict[str, list[Source]]:
    merged = {item_id: list(rows) for item_id, rows in left.items()}
    for item_id, rows in right.items():
        existing = {source.source_id for source in merged.get(item_id, [])}
        target = merged.setdefault(item_id, [])
        for source in rows:
            if source.source_id not in existing:
                target.append(source)
                existing.add(source.source_id)
    return merged


def _merge_retrieval_diagnostics(initial: dict[str, Any], recovery: Any) -> dict[str, Any]:
    merged = dict(initial)
    recovery_values = recovery.model_dump(mode="json")
    count_fields = {
        "active_paragraph_count",
        "task_count",
        "web_search_call_count",
        "web_fetch_call_count",
        "kb_call_count",
        "structured_intent_call_count",
        "structured_tool_call_count",
        "judge_batch_count",
        "gap_retrieval_count",
        "web_candidate_count",
        "kb_candidate_count",
        "structured_candidate_count",
        "candidate_count_before_dedup",
        "candidate_count_after_dedup",
        "candidate_count_before_judge",
        "accepted_citation_count",
        "citation_accepted_count",
        "citation_degraded_count",
        "citation_audit_count",
        "retrieval_candidate_count",
        "raw_citation_record_count",
        "citation_with_task_ids_count",
        "task_to_item_mapping_count",
        "unmatched_citation_task_id_count",
        "decision_supporting_citation_id_count",
        "missing_supporting_source_id_count",
        "mapped_source_count",
        "admitted_citation_count",
        "cache_hit_count",
        "singleflight_hit_count",
    }
    for key, value in recovery_values.items():
        if key in count_fields:
            merged[key] = int(merged.get(key, 0)) + int(value or 0)
        elif key in {
            "warnings",
            "errors",
            "gap_retrieval_reasons",
            "unmatched_citation_task_ids",
            "missing_supporting_source_ids",
        }:
            merged[key] = list(dict.fromkeys([*(merged.get(key) or []), *(value or [])]))
        elif isinstance(value, dict):
            if key == "citation_rejection_reason_counts":
                current = dict(merged.get(key) or {})
                for reason, count in value.items():
                    current[str(reason)] = int(current.get(str(reason), 0)) + int(count or 0)
                merged[key] = current
            else:
                merged[key] = {**dict(merged.get(key) or {}), **value}
        elif value not in (None, "", []):
            merged[key] = value
    return merged


def _decision_apply_node(agents: Agents) -> NodeFn:
    def decision_apply_node(state: PipelineState) -> dict[str, object]:
        """裁决五合一节点（ADR-0017）。异常 → 覆盖范围内未判决节点置 error + 日志。

        吃 ``citations`` 判 per-argument / per-hypothesis 终态、再按序调 merge/impact/
        consistency 纯函数、整树写回 ``argument_tree``（单写者，故裁撤
        ``argument_credibility`` partial channel）；终态化后的假说写回 ``hypotheses``
        channel。整体异常时把 ``claim`` / ``evidence`` 范围内仍 ``unverified`` / ``pending``
        的节点就地置 ``error``（PRD §13「目标节点置错误状态」），整树写入；``hypotheses``
        保持 ``pending`` 不动（裁决失败不伪造终态）——下游 HITL-2 见 ``error`` 待决 → 原文
        逐字节还原。
        """

        argument_tree = state["argument_tree"]
        hypotheses = state.get("hypotheses", {})
        citations = state.get("citations", {})
        decisions = state.get("evidence_decisions", {})
        paragraph_list = state.get("paragraph_list", [])

        def body() -> dict[str, object]:
            outcome = agents.judgment(
                argument_tree,
                hypotheses,
                citations,
                decisions,
                paragraph_list,
            )
            recovery_ids: list[str] = []
            recovery_decision_count = 0
            recovery_supported_count = 0
            recovery_candidate_count = 0
            recovery_raw_citation_record_count = 0
            recovery_accepted_citation_count = 0
            recovery_error: str | None = None
            recovery_ms = 0
            combined_citations = citations
            combined_diagnostics = dict(state.get("retrieval_diagnostics") or {})
            if (
                agents.rewrite_recovery is not None
                and not bool(state.get("rewrite_recovery_attempted", False))
                and sum(len(rows) for rows in outcome.hypotheses.values()) > 0
                and outcome.rewrite_eligibility_summary.eligible_paragraphs == 0
            ):
                recovery_ids = _select_rewrite_recovery_hypotheses(
                    outcome.hypotheses,
                    outcome.evidence_decisions,
                )
                if recovery_ids:
                    recovery_started = perf_counter()
                    try:
                        recovery = agents.rewrite_recovery(
                            argument_tree,
                            outcome.hypotheses,
                            state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE),
                            state["session_context"],
                            paragraph_list,
                            recovery_ids,
                        )
                        combined_citations = _merge_citation_maps(citations, recovery.citations)
                        combined_decisions = {
                            **outcome.evidence_decisions,
                            **recovery.decisions,
                        }
                        recovery_decision_count = len(recovery.decisions)
                        recovery_candidate_count = recovery.diagnostics.retrieval_candidate_count
                        recovery_raw_citation_record_count = (
                            recovery.diagnostics.raw_citation_record_count
                        )
                        recovery_accepted_citation_count = (
                            recovery.diagnostics.citation_accepted_count
                        )
                        outcome = agents.judgment(
                            argument_tree,
                            outcome.hypotheses,
                            combined_citations,
                            combined_decisions,
                            paragraph_list,
                        )
                        recovery_supported_count = sum(
                            decision.effective_verdict is EvidenceVerdict.SUPPORTED
                            for item_id, decision in outcome.evidence_decisions.items()
                            if item_id in set(recovery_ids)
                        )
                        combined_diagnostics = _merge_retrieval_diagnostics(
                            combined_diagnostics,
                            recovery.diagnostics,
                        )
                    except Exception as exc:  # noqa: BLE001 - one-shot recovery is fail-closed
                        # Recovery is optional remediation, not permission to
                        # discard the valid first-pass decision/apply result.
                        # Keep the original INCONCLUSIVE outcome and make the
                        # failed attempt explicit for API/WS/trace diagnostics.
                        recovery_error = f"[rewrite_recovery] {type(exc).__name__}: {exc}"
                        combined_diagnostics = dict(combined_diagnostics)
                        combined_diagnostics["warnings"] = list(
                            dict.fromkeys(
                                [
                                    *(combined_diagnostics.get("warnings") or []),
                                    recovery_error,
                                ]
                            )
                        )
                    finally:
                        recovery_ms = int((perf_counter() - recovery_started) * 1000)
            patch: dict[str, object] = {
                "argument_tree": outcome.argument_tree,
                "hypotheses": outcome.hypotheses,
                "citations": combined_citations,
                "evidence_decisions": outcome.evidence_decisions,
                "retrieval_diagnostics": combined_diagnostics,
                "rewrite_eligibilities": outcome.rewrite_eligibilities,
                "rewrite_eligibility_summary": outcome.rewrite_eligibility_summary,
                "rewrite_recovery_attempted": bool(recovery_ids),
                "rewrite_recovery_hypothesis_ids": recovery_ids,
                "rewrite_recovery_decision_count": recovery_decision_count,
                "rewrite_recovery_supported_count": recovery_supported_count,
                "recovery_candidate_count": recovery_candidate_count,
                "recovery_raw_citation_record_count": recovery_raw_citation_record_count,
                "recovery_accepted_citation_count": recovery_accepted_citation_count,
                "recovery_supported_decision_count": recovery_supported_count,
                "timings_ms": {"recovery_ms": recovery_ms},
            }
            if recovery_error is not None:
                patch["errors"] = [recovery_error]
            return patch

        return _guarded(
            "decision_apply",
            body,
            lambda: {
                "argument_tree": _mark_verify_scope_error(argument_tree, reason="decision_apply")
            },
        )

    return decision_apply_node


def _structured_prefetch_node(agents: Agents) -> NodeFn:
    def structured_prefetch_node(state: PipelineState) -> dict[str, object]:
        """结构化预取（issue #15 · D2）：假说生成之前的 program_context 预取。

        读 ``session_context.program_context`` + ``query_time_range`` + ``document_summary``
        （文档摘要，供 LLM scenario 选择；缺省空串走规则式降级），调
        ``agents.structured_prefetch`` 产 ``PrefetchOutcome``；``diagnostics`` 落
        ``prefetch_diagnostics``。异常 / 降级 → 空列表（不阻塞后续流程）。
        """

        session_context = state.get("session_context")
        program_context = (
            session_context.program_context if session_context is not None else None
        )
        query_time_range = state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE)
        job_id = session_context.session_id if session_context is not None else ""
        document_summary = state.get("document_summary", "")
        started = perf_counter()

        def body() -> dict[str, object]:
            outcome = agents.structured_prefetch(
                program_context, query_time_range, job_id, document_summary
            )
            # 生成 valid_prefetch_ids（issue #23）
            valid_prefetch_ids = frozenset(
                snapshot.structured_result_id
                for snapshot in outcome.snapshots
                if snapshot.structured_result_id
            )
            return {
                "prefetch_diagnostics": outcome.diagnostics,
                "valid_prefetch_ids": valid_prefetch_ids,
                # 预取快照落 channel 供 paragraph_planner 消费（issue #24 输入：
                # 预取数据）；retrieval 节点后续会以其运行期快照覆盖本 channel。
                "structured_snapshots": [
                    snapshot.model_dump(mode="json") for snapshot in outcome.snapshots
                ],
            }

        patch = _guarded(
            "structured_prefetch",
            body,
            lambda: {
                "prefetch_diagnostics": {
                    "degraded": True,
                    "reason": "PREFETCH_STAGE_FAILED",
                },
                "valid_prefetch_ids": frozenset(),
                "structured_snapshots": [],
            },
        )
        return {
            **patch,
            "timings_ms": {
                "structured_prefetch_ms": int((perf_counter() - started) * 1000)
            },
        }

    return structured_prefetch_node


def _document_summarize_node(agents: Agents) -> NodeFn:
    def document_summarize_node(state: PipelineState) -> dict[str, object]:
        """文档摘要生成（issue #22）。

        读 ``paragraph_list`` 调 ``agents.document_summarize`` 产文档摘要，
        写入 ``document_summary`` state channel。异常 → 降级占位文本。
        """
        paragraph_list = state.get("paragraph_list", [])
        started = perf_counter()

        def body() -> dict[str, object]:
            summary = agents.document_summarize(paragraph_list)
            return {"document_summary": summary}

        patch = _guarded(
            "document_summarize",
            body,
            lambda: {"document_summary": "[摘要生成失败]"},
        )
        return {
            **patch,
            "timings_ms": {
                "document_summarize_ms": int((perf_counter() - started) * 1000)
            },
        }

    return document_summarize_node


def _internal_arithmetic_check_node(_agents: Agents) -> NodeFn:
    def internal_arithmetic_check_node(state: PipelineState) -> dict[str, object]:
        """段落级内部算术核验（issue #29 / #34）。

        在 paragraph_planner **之后**运行（issue #34 算术权责倒置）：裁决
        planner 上报的疑似算术声明（``paragraph_arithmetic_claims`` channel，
        确定性重算），关键词触发探测器保留为独立信号。``INCONSISTENT`` 段落
        写入 ``arithmetic_errors`` channel，供 credibility_judge / rewrite
        渲染真实错误详情。异常 → 降级空映射。
        """
        paragraph_list = state.get("paragraph_list", [])
        suspected_claims = state.get("paragraph_arithmetic_claims", {})
        started = perf_counter()

        def body() -> dict[str, object]:
            return {
                "arithmetic_errors": check_internal_arithmetic(
                    paragraph_list,
                    suspected_claims=suspected_claims,
                )
            }

        patch = _guarded(
            "internal_arithmetic_check",
            body,
            lambda: {"arithmetic_errors": {}},
        )
        return {
            **patch,
            "timings_ms": {
                "internal_arithmetic_check_ms": int((perf_counter() - started) * 1000)
            },
        }

    return internal_arithmetic_check_node


def _paragraph_planner_node(agents: Agents) -> NodeFn:
    def paragraph_planner_node(state: PipelineState) -> dict[str, object]:
        """段落改写规划（issue #24 / #34）。

        读 ``paragraph_list`` + ``argument_tree`` + ``document_summary`` +
        ``structured_snapshots`` + ``valid_prefetch_ids``，调
        ``agents.paragraph_planner``，写入 ``paragraph_edit_points`` 与
        ``paragraph_arithmetic_claims``（疑似算术声明，issue #34）。
        异常 → 降级空映射（不阻塞后续流程）。
        """
        paragraph_list = state.get("paragraph_list", [])
        argument_tree = state.get("argument_tree", [])
        document_summary = state.get("document_summary", "[摘要生成失败]")
        structured_snapshots = state.get("structured_snapshots", [])
        valid_prefetch_ids = state.get("valid_prefetch_ids", frozenset())
        started = perf_counter()

        planner = agents.paragraph_planner or _stub_paragraph_planner

        def body() -> dict[str, object]:
            result = planner(
                paragraph_records=paragraph_list,
                argument_tree=argument_tree,
                document_summary=document_summary,
                structured_snapshots=structured_snapshots,
                valid_prefetch_ids=valid_prefetch_ids,
            )
            return {
                "paragraph_edit_points": result["edit_points"],
                "paragraph_arithmetic_claims": result["suspected_arithmetic_claims"],
            }

        patch = _guarded(
            "paragraph_planner",
            body,
            lambda: {"paragraph_edit_points": {}, "paragraph_arithmetic_claims": {}},
        )
        return {
            **patch,
            "timings_ms": {
                "paragraph_planner_ms": int((perf_counter() - started) * 1000)
            },
        }

    return paragraph_planner_node


def _credibility_judge_node(agents: Agents) -> NodeFn:
    def credibility_judge_node(state: PipelineState) -> dict[str, object]:
        """可信度判断（issue #26）。

        读 ``paragraph_list`` + ``paragraph_edit_points`` + ``ai_search_bundles`` +
        ``valid_citation_ids`` + ``document_summary``，调
        ``agents.credibility_judge``，写入 ``credibility_judgments``。
        异常 → 降级空映射。
        """
        paragraph_list = state.get("paragraph_list", [])
        paragraph_edit_points = state.get("paragraph_edit_points", {})
        ai_search_bundles = state.get("ai_search_bundles", {})
        valid_citation_ids = state.get("valid_citation_ids", {})
        document_summary = state.get("document_summary", "[摘要生成失败]")
        arithmetic_errors = state.get("arithmetic_errors", {})
        started = perf_counter()

        judge = agents.credibility_judge or _stub_credibility_judge

        def body() -> dict[str, object]:
            result = judge(
                paragraph_records=paragraph_list,
                paragraph_edit_points=paragraph_edit_points,
                ai_search_bundles=ai_search_bundles,
                valid_citation_ids=valid_citation_ids,
                document_summary=document_summary,
                arithmetic_errors=arithmetic_errors,
            )
            return {"credibility_judgments": result}

        patch = _guarded(
            "credibility_judge",
            body,
            lambda: {"credibility_judgments": {}},
        )
        return {
            **patch,
            "timings_ms": {
                "credibility_judge_ms": int((perf_counter() - started) * 1000)
            },
        }

    return credibility_judge_node


def _retrieval_node(agents: Agents) -> NodeFn:
    def retrieval_node(state: PipelineState) -> dict[str, object]:
        """批量检索节点（PRD §8 / ADR-0017 / ADR-0026）。异常 → 降级空
        citations + 日志、单向向前（PRD §13）。

        读 ``argument_tree`` + ``hypotheses`` + ``query_time_range`` + ``session_context`` +
        ``paragraph_list``，调 ``agents.retrieval`` 批量检索、统一写回 ``citations`` channel
        （单写者=retrieval、reducer=_merge_dict）。占位实现（``_stub_retrieval``）不联网、
        返回空 citations；注入 ``retrieval_runtime`` 后为 vendored SearchAgent V12 真实后端
        （``infra.retrieval`` 接口层不变）。检索 fn 异常即「本轮
        无 citations」——不卡死，记日志、空 citations 向前，下游见无素材、不触达任何段，
        终稿逐字节等于原文。
        """

        argument_tree = state["argument_tree"]
        hypotheses = state.get("hypotheses", {})
        query_time_range = state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE)
        session_context = state["session_context"]
        paragraph_list = state.get("paragraph_list", [])
        return _guarded(
            "retrieval",
            lambda: _retrieval_outcome_patch(
                agents.retrieval(
                    argument_tree,
                    hypotheses,
                    query_time_range,
                    session_context,
                    paragraph_list,
                )
            ),
            lambda: {
                "citations": {},
                "evidence_decisions": {},
                "retrieval_diagnostics": {},
            },
        )

    return retrieval_node


def _retrieval_outcome_patch(outcome: RetrievalOutcome) -> dict[str, object]:
    """Split the report-level retrieval outcome into independent state channels."""

    return {
        "citations": outcome.citations,
        "evidence_decisions": outcome.decisions,
        "ai_search_bundles": outcome.ai_search_bundles,
        "search_rewrite_decisions": outcome.search_rewrite_decisions,
        "retrieval_diagnostics": outcome.diagnostics.model_dump(mode="json"),
    }


def _split_full_document_tasks(
    hypotheses: dict[str, list[Hypothesis]],
) -> tuple[dict[str, list[Hypothesis]], dict[str, list[Hypothesis]]]:
    """Keep internal claims in state and expose only external tasks to retrieval."""

    internal_claims: dict[str, list[Hypothesis]] = {}
    external_tasks: dict[str, list[Hypothesis]] = {}
    for owner_id, rows in hypotheses.items():
        internal = [
            row for row in rows if row.verification_route is not VerificationRoute.EXTERNAL_SEARCH
        ]
        external = [
            row for row in rows if row.verification_route is VerificationRoute.EXTERNAL_SEARCH
        ]
        if internal:
            internal_claims[owner_id] = internal
        if external:
            external_tasks[owner_id] = external
    return internal_claims, external_tasks


def _batch_prepare_node(_agents: Agents) -> NodeFn:
    """Materialize the two full-document task families before retrieval."""

    def batch_prepare_node(state: PipelineState) -> dict[str, object]:
        internal_claims, external_tasks = _split_full_document_tasks(
            state.get("hypotheses", {})
        )
        diagnostics = dict(state.get("retrieval_diagnostics", {}))
        diagnostics.update(
            {
                "internal_claim_count": sum(len(rows) for rows in internal_claims.values()),
                "external_search_task_count": sum(len(rows) for rows in external_tasks.values()),
            }
        )
        return {
            "internal_claims": internal_claims,
            "external_search_tasks": external_tasks,
            "task_validation_errors": [],
            "retrieval_diagnostics": diagnostics,
        }

    return batch_prepare_node


def _batch_validate_node(_agents: Agents) -> NodeFn:
    """Record invalid external task bindings before anchor repair.

    This stage does not silently discard a task: ``repair_task_anchors`` gets a
    chance to recover an unambiguous stale identifier and records any final
    rejection.  Internal claims are intentionally outside this validation
    boundary because they never enter a retrieval provider.
    """

    def batch_validate_node(state: PipelineState) -> dict[str, object]:
        arguments = {row.argument_id: row for row in state.get("argument_tree", [])}
        paragraphs = {row.paragraph_id for row in state.get("paragraph_list", [])}
        errors: list[str] = []
        for rows in state.get("external_search_tasks", {}).values():
            for task in rows:
                if task.paragraph_id not in paragraphs:
                    errors.append(f"UNKNOWN_PARAGRAPH_ID:{task.hypothesis_id}:{task.paragraph_id}")
                if task.origin is HypothesisOrigin.PARAGRAPH:
                    continue
                argument = arguments.get(task.argument_id)
                if argument is None:
                    errors.append(f"UNKNOWN_ARGUMENT_ID:{task.hypothesis_id}:{task.argument_id}")
                elif argument.paragraph_id != task.paragraph_id:
                    errors.append(
                        f"CROSS_PARAGRAPH_ARGUMENT:{task.hypothesis_id}:{task.argument_id}"
                    )
        diagnostics = dict(state.get("retrieval_diagnostics", {}))
        diagnostics["task_validation_error_count"] = len(errors)
        return {
            "task_validation_errors": errors,
            "retrieval_diagnostics": diagnostics,
        }

    return batch_validate_node


def _repair_task_anchors_node(_agents: Agents) -> NodeFn:
    """Repair only unambiguous external task bindings and reject the rest."""

    def repair_task_anchors_node(state: PipelineState) -> dict[str, object]:
        arguments = {row.argument_id: row for row in state.get("argument_tree", [])}
        paragraph_argument_ids = {
            row.paragraph_id: list(row.argument_tree_ids)
            for row in state.get("paragraph_list", [])
        }
        repaired_tasks: dict[str, list[Hypothesis]] = {}
        errors = list(state.get("task_validation_errors", []))
        repaired_count = 0
        rejected_count = 0
        for owner_id, rows in state.get("external_search_tasks", {}).items():
            for task in rows:
                if task.origin is HypothesisOrigin.PARAGRAPH:
                    repaired_tasks.setdefault(owner_id, []).append(task)
                    continue
                argument = arguments.get(task.argument_id)
                if argument is not None and argument.paragraph_id == task.paragraph_id:
                    repaired_tasks.setdefault(owner_id, []).append(task)
                    continue
                candidate_ids = [
                    argument_id
                    for argument_id in paragraph_argument_ids.get(task.paragraph_id, [])
                    if argument_id in arguments
                ]
                task_anchor = re.sub(r"\s+", "", task.source_claim or task.text)
                exact_candidates = [
                    argument_id
                    for argument_id in candidate_ids
                    if task_anchor
                    and task_anchor
                    in re.sub(
                        r"\s+",
                        "",
                        arguments[argument_id].source_anchor
                        or arguments[argument_id].content
                        or "",
                    )
                ]
                candidate_ids = exact_candidates or candidate_ids
                if len(candidate_ids) == 1:
                    repaired = task.model_copy(update={"argument_id": candidate_ids[0]})
                    repaired_tasks.setdefault(candidate_ids[0], []).append(repaired)
                    repaired_count += 1
                else:
                    errors.append(
                        f"UNREPAIRED_TASK_ANCHOR:{task.hypothesis_id}:{task.argument_id}"
                    )
                    rejected_count += 1
        diagnostics = dict(state.get("retrieval_diagnostics", {}))
        diagnostics.update(
            {
                "task_anchor_repaired_count": repaired_count,
                "task_anchor_rejected_count": rejected_count,
                "task_validation_error_count": len(errors),
            }
        )
        return {
            "external_search_tasks": repaired_tasks,
            "task_validation_errors": errors,
            "retrieval_diagnostics": diagnostics,
        }

    return repair_task_anchors_node


def _parallel_retrieval_outcome_patch(
    outcome: RetrievalOutcome,
    *,
    internal_claims: dict[str, list[Hypothesis]],
    external_search_tasks: dict[str, list[Hypothesis]],
) -> dict[str, object]:
    diagnostics = outcome.diagnostics.model_dump(mode="json")
    diagnostics["web_search_success_count"] = int(
        diagnostics.get("web_search_success_count", diagnostics.get("ai_search_success_count", 0))
    )
    diagnostics["web_search_call_count"] = max(
        int(diagnostics.get("web_search_call_count", 0)),
        int(diagnostics["web_search_success_count"]),
    )
    return {
        "internal_claims": internal_claims,
        "external_search_tasks": external_search_tasks,
        "ai_search_bundles": outcome.ai_search_bundles,
        # Retain legacy report channels only as raw retrieval compatibility
        # data.  No retrieval-internal judgment output enters this graph.
        "citations": outcome.citations,
        "evidence_decisions": outcome.decisions,
        "structured_snapshots": list(outcome.diagnostics.structured_snapshots),
        "valid_citation_ids": outcome.valid_citation_ids,  # Issue #25
        "retrieval_diagnostics": diagnostics,
    }


def _parallel_retrieval_node(agents: Agents) -> NodeFn:
    """Retrieve WEB + Structured for external tasks only, in one graph node."""

    def parallel_retrieval_node(state: PipelineState) -> dict[str, object]:
        started = perf_counter()
        if "internal_claims" in state or "external_search_tasks" in state:
            internal_claims = state.get("internal_claims", {})
            external_tasks = state.get("external_search_tasks", {})
        else:
            # Direct unit callers retain the pre-refactor input shape.  The
            # formal graph always arrives through batch_prepare/validate/repair.
            internal_claims, external_tasks = _split_full_document_tasks(
                state.get("hypotheses", {})
            )
        retrieval = agents.parallel_retrieval or agents.retrieval
        query_time_range = state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE)
        session_context = state["session_context"]
        paragraph_list = state.get("paragraph_list", [])
        # Issue #25: 读取 paragraph_edit_points（新架构）
        paragraph_edit_points = state.get("paragraph_edit_points", None)
        if not external_tasks and not paragraph_edit_points:
            return {
                "internal_claims": internal_claims,
                "external_search_tasks": {},
                "ai_search_bundles": {},
                "citations": {},
                "evidence_decisions": {},
                "structured_snapshots": [],
                "valid_citation_ids": {},
                "retrieval_diagnostics": {
                    "external_search_task_count": 0,
                    "web_search_call_count": 0,
                    "structured_scene_llm_call_count": 0,
                    "structured_tool_call_count": 0,
                    "structured_snapshot_count": 0,
                    "structured_no_match_count": 0,
                    "structured_no_data_count": 0,
                    "parallel_retrieval_ms": 0,
                },
                "timings_ms": {"parallel_retrieval_ms": 0},
            }
        def body() -> dict[str, object]:
            try:
                outcome = retrieval(
                    state.get("argument_tree", []),
                    external_tasks,
                    query_time_range,
                    session_context,
                    paragraph_list,
                    paragraph_edit_points,
                )
            except Exception as exc:  # noqa: BLE001
                raise RetrievalFlowError(
                    f"parallel_retrieval failed: {type(exc).__name__}: {exc}"
                ) from exc
            has_retrieval_signal = bool(
                outcome.ai_search_bundles
                or outcome.citations
                or outcome.diagnostics.structured_snapshots
            )
            if external_tasks and not has_retrieval_signal:
                raise RetrievalFlowError(
                    "parallel_retrieval produced no WEB/Structured evidence "
                    "for external_search_tasks"
                )
            patch = _parallel_retrieval_outcome_patch(
                outcome,
                internal_claims=internal_claims,
                external_search_tasks=external_tasks,
            )
            elapsed_ms = int((perf_counter() - started) * 1000)
            diagnostics = dict(patch["retrieval_diagnostics"])
            diagnostics["parallel_retrieval_ms"] = elapsed_ms
            patch["retrieval_diagnostics"] = diagnostics
            patch["timings_ms"] = {
                **dict(state.get("timings_ms", {})),
                "parallel_retrieval_ms": elapsed_ms,
            }
            return patch

        # Retrieval failure is a job-level failure.  Swallowing it here would
        # incorrectly let a normal external-evidence workflow reach RESULT_READY.
        return body()

    return parallel_retrieval_node


def _paragraph_judgment_node(agents: Agents) -> NodeFn:
    """Aggregate once per paragraph; this node never produces prose."""

    def paragraph_judgment_node(state: PipelineState) -> dict[str, object]:
        judge = agents.paragraph_judgment or _stub_paragraph_judgment
        def body() -> dict[str, object]:
            started = perf_counter()
            decisions = judge(
                paragraph_list=state.get("paragraph_list", []),
                internal_claims=state.get("internal_claims", {}),
                external_search_tasks=state.get("external_search_tasks", {}),
                ai_search_bundles=state.get("ai_search_bundles", {}),
                structured_snapshots=state.get("structured_snapshots", []),
                session_context=state["session_context"],
                query_time_range=state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE),
                paragraph_edit_points=state.get("paragraph_edit_points"),
                credibility_judgments=state.get("credibility_judgments"),
            )
            actionable_internal_item_ids = {
                item_id
                for decision in decisions.values()
                if decision.rewrite_type is not None
                for item_id in decision.internal_claim_ids
            }
            actionable_external_item_ids = {
                item_id
                for decision in decisions.values()
                if decision.rewrite_type is not None
                and bool(decision.source_ids or decision.structured_result_ids)
                for item_id in decision.external_task_ids
            }
            provisional_results = list(state.get("structured_snapshots", []))
            selected_result_ids = list(
                dict.fromkeys(
                    result_id
                    for decision in decisions.values()
                    for result_id in decision.structured_result_ids
                )
            )
            persistence: dict[str, Any] = {
                "selected_count": len(selected_result_ids),
                "attempt_count": 0,
                "success_count": 0,
                "failure_count": 0,
                "final_snapshots": [],
                "warnings": [],
            }
            if selected_result_ids:
                if agents.structured_selection_persist is None:
                    persistence.update(
                        {
                            "attempt_count": len(selected_result_ids),
                            "failure_count": len(selected_result_ids),
                            "warnings": [
                                f"STRUCTURED_REDIS_NOT_CONFIGURED:{result_id}"
                                for result_id in selected_result_ids
                            ],
                        }
                    )
                else:
                    try:
                        persistence = agents.structured_selection_persist(
                            job_id=str(state["session_context"].session_id),
                            provisional_results=provisional_results,
                            selected_result_ids=selected_result_ids,
                        )
                    except Exception as exc:  # Redis degradation must not fail the job
                        persistence.update(
                            {
                                "attempt_count": len(selected_result_ids),
                                "failure_count": len(selected_result_ids),
                                "warnings": [
                                    f"STRUCTURED_REDIS_WRITE_FAILED:{result_id}:{type(exc).__name__}"
                                    for result_id in selected_result_ids
                                ],
                            }
                        )
            final_snapshots = list(persistence.get("final_snapshots") or [])
            final_by_id = {
                str(row.get("structured_result_id")): row
                for row in final_snapshots
                if row.get("structured_result_id") and row.get("redis_key")
            }
            internal_claim_text_by_id = {
                hypothesis.hypothesis_id: hypothesis.text
                for rows in state.get("internal_claims", {}).values()
                for hypothesis in rows
            }
            paragraph_text_by_id = {
                paragraph.paragraph_id: paragraph.original_content
                for paragraph in state.get("paragraph_list", [])
            }
            finalized_decisions: dict[str, ParagraphJudgmentDecision] = {}
            # issue #21 拓扑下 credibility_judge 已带 citation 白名单完成质量
            # 闸门，judgment 的裁决不再依赖 legacy 结构化结果持久化；只有
            # legacy hypothesis 路径（credibility_judgments 缺失）才执行
            # 「证据型裁决但证据未持久化 → 降级」守卫。
            legacy_persistence_gate = not state.get("credibility_judgments")
            for paragraph_id, decision in decisions.items():
                surviving_ids = [
                    result_id
                    for result_id in decision.structured_result_ids
                    if result_id in final_by_id
                ]
                update: dict[str, Any] = {
                    "structured_result_ids": surviving_ids,
                    "metadata": {
                        **decision.metadata,
                        "structured_evidence": [
                            final_by_id[result_id] for result_id in surviving_ids
                        ],
                    },
                }
                if (
                    legacy_persistence_gate
                    and decision.rewrite_type
                    in {
                        ParagraphJudgmentRewriteType.FACT_CORRECTION,
                        ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
                    }
                    and not decision.source_ids
                    and not surviving_ids
                ):
                    reason = " | ".join(
                        part
                        for part in (
                            decision.reason,
                            "STRUCTURED_PERSISTENCE_UNAVAILABLE",
                        )
                        if part
                    )
                    internal_items = [
                        internal_claim_text_by_id[item_id]
                        for item_id in decision.internal_claim_ids
                        if item_id in internal_claim_text_by_id
                    ]
                    if internal_items:
                        clean_items = [
                            re.sub(r"\s+", " ", text).strip(" ，。；：")
                            for text in internal_items
                            if str(text).strip()
                        ]
                        internal_plan = "；".join(clean_items[:3])
                        paragraph_text = paragraph_text_by_id.get(paragraph_id, "")
                        heading = next(
                            (
                                re.sub(r"^#{1,6}\s*", "", line.strip())
                                for line in paragraph_text.splitlines()
                                if line.strip().startswith("#")
                            ),
                            "本段内容",
                        )
                        diagnosis_title = f"{heading[:14]}内部表达需理顺"
                        update.update(
                            {
                                "rewrite_required": True,
                                "rewrite_type": ParagraphJudgmentRewriteType.EDITORIAL_REWRITE,
                                "reason": f"{reason} | INTERNAL_CLAIM_REWRITE",
                                "basis": "原文内部工作项与段落一致性检查",
                                "rewrite_instruction": (
                                    f"仅依据原文处理全部内部事项：{internal_plan}。"
                                    "不得使用未持久化的结构化结果，不新增外部事实，并保留其余内容。"
                                ),
                                "diagnosis_title": diagnosis_title,
                                "diagnosis_content": (
                                    f"原文在“{heading}”部分仍存在可直接依据现有文本处理的表达问题："
                                    f"{internal_plan}。本次仅整理这些既有内容的句式、层次或衔接，"
                                    "不采用未持久化的数据结果，也不改变原有主体、数值、职责和规范强度。"
                                ),
                                "revision_reason_plan": (
                                    f"依据原文处理以下表达问题：{internal_plan}；保留未受影响内容及原有事实边界。"
                                ),
                                "revision_basis": (
                                    f"依据“{heading}”原文中已经出现的具体表达问题进行内部一致性检查："
                                    f"{internal_plan}。本次不使用外部资料或未持久化数据，只调整原文已有内容的组织与表达。"
                                ),
                            }
                        )
                    else:
                        update.update(
                            {
                                "rewrite_required": False,
                                "rewrite_type": None,
                                "reason": reason,
                            }
                        )
                finalized_decisions[paragraph_id] = decision.model_copy(update=update)
            decisions = finalized_decisions
            surviving_actionable_item_ids = {
                item_id
                for decision in decisions.values()
                if decision.rewrite_type is not None
                for item_id in (
                    *decision.internal_claim_ids,
                    *(
                        decision.external_task_ids
                        if decision.source_ids or decision.structured_result_ids
                        else []
                    ),
                )
            }
            # Explicitly classified non-executable work is accounted for, not
            # silently dropped.  It must not be forced through Rewrite merely
            # to keep this metric at zero.
            for decision in decisions.values():
                metadata = dict(decision.metadata or {})
                surviving_actionable_item_ids.update(
                    str(value)
                    for value in metadata.get(
                        "non_executable_internal_claim_ids", []
                    )
                    if value
                )
                if metadata.get("external_no_safe_allowed_claim"):
                    surviving_actionable_item_ids.update(decision.external_task_ids)
            actionable_item_ids = (
                actionable_internal_item_ids | actionable_external_item_ids
            )
            elapsed_ms = int((perf_counter() - started) * 1000)
            retrieval_diagnostics = dict(state.get("retrieval_diagnostics", {}))
            structured_warnings = list(persistence.get("warnings") or [])
            retrieval_diagnostics.update(
                {
                    "internal_claim_count": sum(
                        len(rows) for rows in state.get("internal_claims", {}).values()
                    ),
                    "external_search_task_count": sum(
                        len(rows)
                        for rows in state.get("external_search_tasks", {}).values()
                    ),
                    "judgment_decision_count": len(decisions),
                    "judgment_call_count": len(decisions),
                    "judgment_keep_count": sum(
                        decision.rewrite_type is None for decision in decisions.values()
                    ),
                    "judgment_rewrite_count": sum(
                        decision.rewrite_type is not None for decision in decisions.values()
                    ),
                    "actionable_internal_item_count": len(
                        actionable_internal_item_ids
                    ),
                    "actionable_external_item_count": len(
                        actionable_external_item_ids
                    ),
                    "actionable_item_to_rewrite_paragraph_count": sum(
                        (decision.rewrite_type is not None)
                        and bool(
                            set(decision.internal_claim_ids)
                            | set(decision.external_task_ids)
                        )
                        for decision in decisions.values()
                    ),
                    "judgment_actionable_item_drop_count": len(
                        actionable_item_ids - surviving_actionable_item_ids
                    ),
                    "judgment_max_concurrency": _configured_concurrency(
                        "HYPOARGUS_JUDGMENT_CONCURRENCY"
                    ),
                    "judgment_ms": elapsed_ms,
                    "structured_judgment_selected_count": int(
                        persistence.get("selected_count", len(selected_result_ids))
                    ),
                    "structured_redis_write_attempt_count": int(
                        persistence.get("attempt_count", 0)
                    ),
                    "structured_redis_write_success_count": int(
                        persistence.get("success_count", 0)
                    ),
                    "structured_redis_write_failure_count": int(
                        persistence.get("failure_count", 0)
                    ),
                    "structured_final_snapshot_count": len(final_snapshots),
                    "structured_snapshot_count": len(final_snapshots),
                    "structured_snapshots": final_snapshots,
                    "warnings": list(
                        dict.fromkeys(
                            [
                                *list(retrieval_diagnostics.get("warnings") or []),
                                *structured_warnings,
                            ]
                        )
                    ),
                }
            )
            timings = dict(state.get("timings_ms", {}))
            timings["judgment_ms"] = elapsed_ms
            return {
                "judgment_decisions": decisions,
                "structured_snapshots": final_snapshots,
                "retrieval_diagnostics": retrieval_diagnostics,
                "timings_ms": timings,
            }
        # Judgment owns final KEEP/REWRITE decisions.  Provider/runtime errors
        # are retried at paragraph granularity inside ``judge_paragraphs``; if
        # those targeted retries are exhausted, fail the job visibly instead
        # of publishing an empty/degraded Judgment result.
        return body()

    return paragraph_judgment_node


def _rewrite_node(agents: Agents) -> NodeFn:
    """The only full-document prose generation node (one call per paragraph)."""

    def rewrite_node(state: PipelineState) -> dict[str, object]:
        rewrite = agents.rewrite or _stub_paragraph_rewrite

        def body() -> dict[str, object]:
            started = perf_counter()
            decisions = state.get("judgment_decisions", {})
            paragraph_list = state.get("paragraph_list", [])
            outcome = rewrite(
                decisions=decisions,
                paragraph_list=paragraph_list,
                argument_tree=state.get("argument_tree", []),
                ai_search_bundles=state.get("ai_search_bundles", {}),
                session_context=state["session_context"],
                query_time_range=state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE),
                paragraph_edit_points=state.get("paragraph_edit_points"),
                credibility_judgments=state.get("credibility_judgments"),
                arithmetic_errors=state.get("arithmetic_errors"),
            )
            # No ensure_zero_drop_rewrites call (issue #14): empty output → KEEP, not secret backfill.
            elapsed_ms = int((perf_counter() - started) * 1000)
            diagnostics = dict(state.get("retrieval_diagnostics", {}))
            diagnostics.update(outcome.diagnostics)
            diagnostics.update(
                {
                    "user_prompt_present": bool(
                        state["session_context"].user_prompt
                    ),
                    "user_prompt_length": len(
                        state["session_context"].user_prompt
                    ),
                    "user_prompt_present_count": int(
                        bool(state["session_context"].user_prompt)
                    ),
                    "judgment_decision_count": len(decisions),
                    "rewrite_required_paragraph_count": sum(
                        int(value.rewrite_type is not None) for value in decisions.values()
                    ),
                    "external_evidence_rewrite_count": sum(
                        (value.rewrite_type is not None)
                        and bool(value.source_ids or value.structured_result_ids)
                        for value in decisions.values()
                    ),
                    "internal_claim_rewrite_count": sum(
                        (value.rewrite_type is not None)
                        and bool(value.internal_claim_ids)
                        and not bool(value.source_ids or value.structured_result_ids)
                        for value in decisions.values()
                    ),
                    "external_search_task_count": sum(
                        len(rows) for rows in state.get("external_search_tasks", {}).values()
                    ),
                    "internal_claim_count": sum(
                        len(rows) for rows in state.get("internal_claims", {}).values()
                    ),
                    "repair_call_count": 0,
                    "legacy_draft_call_count": 0,
                    "action_executor_call_count": 0,
                    "safe_editorial_call_count": 0,
                    "unified_first_apply_count": 0,
                    "rewrite_ms": elapsed_ms,
                }
            )
            timings = dict(state.get("timings_ms", {}))
            timings["rewrite_ms"] = elapsed_ms
            patch: dict[str, object] = {
                "proposed_rewrites": outcome.proposed_rewrites,
                "rewrite_metadata": {
                    key: value.model_dump(mode="json")
                    for key, value in outcome.rewrite_metadata.items()
                },
                "rewrite_diagnostics": diagnostics,
                "timings_ms": timings,
            }
            if outcome.errors:
                patch["errors"] = list(outcome.errors)
            return patch

        def zero_drop_fallback() -> dict[str, object]:
            # Empty outcome — no secret punctuation fallback (issue #14).
            # Paragraphs without a proposal remain as KEEP (not in proposed_rewrites).
            outcome = ParagraphRewriteOutcome(
                diagnostics={
                    "rewrite_llm_call_count": 0,
                    "rewrite_call_count": 0,
                    "rewrite_success_count": 0,
                    "rewrite_validation_rejection_count": 0,
                    "rewrite_result_drop_count": 0,
                    "rewrite_fallback_count": 0,
                    "rewrite_validator_warning_count": 0,
                    "rewrite_candidate_corrected_count": 0,
                    "rewrite_candidate_preserved_after_warning_count": 0,
                    "rewrite_zero_drop_invariant_violation_count": 0,
                }
            )
            diagnostics = {
                **dict(state.get("retrieval_diagnostics", {})),
                **outcome.diagnostics,
            }
            return {
                "proposed_rewrites": outcome.proposed_rewrites,
                "rewrite_metadata": {
                    key: value.model_dump(mode="json")
                    for key, value in outcome.rewrite_metadata.items()
                },
                "rewrite_diagnostics": diagnostics,
            }

        return _guarded(
            "rewrite",
            body,
            zero_drop_fallback,
        )

    return rewrite_node


def _post_process_node(_agents: Agents) -> NodeFn:
    """Finalize new-flow metrics after HITL-2 has produced the document."""

    def post_process_node(state: PipelineState) -> dict[str, object]:
        diagnostics = dict(state.get("retrieval_diagnostics", {}))
        timings = dict(state.get("timings_ms", {}))
        diagnostics.setdefault("parallel_retrieval_ms", timings.get("parallel_retrieval_ms", 0))
        diagnostics.setdefault("judgment_ms", timings.get("judgment_ms", 0))
        diagnostics.setdefault("rewrite_ms", timings.get("rewrite_ms", 0))
        total_ms = sum(
            int(value)
            for key, value in timings.items()
            if key.endswith("_ms")
            and key != "total_ms"
            and isinstance(value, (int, float))
        )
        timings["total_ms"] = total_ms
        diagnostics["total_ms"] = total_ms
        return {
            "retrieval_diagnostics": diagnostics,
            "rewrite_diagnostics": {
                **dict(state.get("rewrite_diagnostics", {})),
                **diagnostics,
            },
            "timings_ms": timings,
        }

    return post_process_node


def _hitl2_node(agents: Agents) -> NodeFn:
    def hitl2_node(state: PipelineState) -> dict[str, object]:
        """HITL-2 终稿文本确认闸门（#9·重定位·不可跳过硬闸门）。

        接收只读原文表 + rewrite_loop 的 ``proposed_rewrites``，逐段确认 / 编辑 / 驳回，
        拼装 ``final_document``（确认→提议文本、编辑→编辑文本、驳回 / 未触达→逐字节原文）。
        :class:`Hitl2GateError`（含硬闸门拒绝越权 PASS）为正确性硬停，**原样上抛、不兜底**
        （绝不无人拍板自动采纳，ADR-0010）；其余异常兜底：记日志 + 回退原文 bytes 拼接
        （保护原文底线）向前。
        """

        original_paragraphs = state["original_paragraphs"]
        proposed_rewrites = state.get("proposed_rewrites", {})

        def body() -> dict[str, object]:
            # Issue #27: 传入 edit_point 数据以支持细粒度展示
            paragraph_edit_points = state.get("paragraph_edit_points")
            credibility_judgments = state.get("credibility_judgments")
            ai_search_bundles = state.get("ai_search_bundles")

            confirmation = agents.hitl2(
                original_paragraphs,
                proposed_rewrites,
                paragraph_edit_points=paragraph_edit_points,
                credibility_judgments=credibility_judgments,
                ai_search_bundles=ai_search_bundles,
            )
            return {"final_document": confirmation.final_document}

        return _guarded(
            "hitl2",
            body,
            # 回退原文 bytes（保护原文底线）；无确认 → 逐字节等于原文。
            lambda: {
                "final_document": b"".join(
                    original_paragraphs.get(pid) for pid in original_paragraphs.paragraph_ids()
                )
            },
        )

    return hitl2_node


def _rewrite_loop_node(agents: Agents) -> NodeFn:
    def rewrite_loop_node(state: PipelineState) -> dict[str, object]:
        """逐段重写提议（#10·ADR-0017）。异常 → 降级空 proposed_rewrites + 日志、
        单向向前（PRD §13）。

        T-02：读 ``paragraph_list``（段落聚合根），逐段按 ``argument_tree_ids`` 正向解析节点、
        取该段 ``original_content`` 调 ``agents.rewrite_loop``——不再反向 join
        ``Argument.paragraph_id`` / 读 ``Argument.content``。读 ``argument_tree``（触达判定：
        段内有 supported 假说 / 命中 citations）+ ``citations`` + ``paragraph_list`` + 贯穿背景
        （``session_context`` / ``query_time_range``），写回 ``proposed_rewrites`` channel
        （单写者=rewrite_loop、读者=hitl2、reducer=_merge_dict）。per-段 LLM 失败由
        :func:`agents.rewrite_loop.propose_rewrites` 捕获、记入 ``outcome.errors``（该段省略、
        回退原文）；整体异常 → ``_guarded`` 降级空 proposed_rewrites + 日志向前——
        rewrite_loop **不碰 ``argument_tree``**（信号在 errors channel、不写树）。
        """

        argument_tree = state["argument_tree"]
        citations = state.get("citations", {})
        evidence_decisions = state.get("evidence_decisions", {})
        ai_search_bundles = state.get("ai_search_bundles", {})
        search_rewrite_decisions = state.get("search_rewrite_decisions", {})
        rewrite_eligibilities = state.get("rewrite_eligibilities", [])
        paragraph_list = state.get("paragraph_list", [])
        session_context = state["session_context"]
        query_time_range = state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE)

        def body() -> dict[str, object]:
            outcome = agents.rewrite_loop(
                argument_tree,
                citations,
                evidence_decisions,
                ai_search_bundles,
                search_rewrite_decisions,
                paragraph_list,
                session_context,
                query_time_range,
                rewrite_eligibilities=rewrite_eligibilities,
            )
            diagnostics = outcome.model_dump(mode="json")
            # Retrieval and rewrite diagnostics answer different questions.
            # Carry the ID/citation funnel into the rewrite node output so a
            # zero-rewrite run can be located without correlating two panels.
            retrieval_diagnostics = dict(state.get("retrieval_diagnostics") or {})
            hypothesis_generation_diagnostics = dict(
                state.get("hypothesis_generation_diagnostics") or {}
            )
            diagnostics["hypothesis_generation_diagnostics"] = (
                hypothesis_generation_diagnostics
            )
            for field in (
                "retrieval_candidate_count",
                "raw_citation_record_count",
                "citation_with_task_ids_count",
                "task_to_item_mapping_count",
                "unmatched_citation_task_id_count",
                "unmatched_citation_task_ids",
                "decision_supporting_citation_id_count",
                "missing_supporting_source_id_count",
                "missing_supporting_source_ids",
                "citation_accepted_count",
                "citation_degraded_count",
                "citation_rejection_reason_counts",
                "citation_audit_count",
                "accepted_citation_count",
                "mapped_source_count",
                "admitted_citation_count",
            ):
                diagnostics[field] = retrieval_diagnostics.get(
                    field,
                    []
                    if field.endswith("_ids")
                    else {}
                    if field.endswith("_counts")
                    else 0,
                )
            for field in (
                "eligible_argument_count",
                "argument_proposal_attempted_count",
                "argument_proposal_raw_count",
                "argument_proposal_accepted_count",
                "argument_proposal_error_count",
                "paragraph_proposal_attempted_count",
                "paragraph_proposal_llm_accepted_count",
                "paragraph_rule_fallback_count",
                "paragraph_rule_primary_fallback_count",
                "content_paragraph_count",
                "total_paragraph_count",
                "target_min_count",
                "target_max_count",
                "target_count",
                "target_external_hypothesis_count",
                "primary_hypothesis_count",
                "primary_external_hypothesis_count",
                "primary_eligible_paragraph_count",
                "primary_covered_paragraph_count",
                "primary_uncovered_paragraph_count",
                "primary_uncovered_paragraph_ids",
                "primary_uncovered_reasons",
                "alternative_external_hypothesis_count",
                "generated_external_hypothesis_count",
                "generated_external_hypothesis_paragraph_count",
                "generated_internal_hypothesis_count",
                "generated_internal_hypothesis_paragraph_count",
                "proposal_rejection_reason_counts",
            ):
                if field in hypothesis_generation_diagnostics:
                    diagnostics[field] = hypothesis_generation_diagnostics[field]
            diagnostics["hypothesis_generation_errors"] = list(
                hypothesis_generation_diagnostics.get("errors") or []
            )

            diagnostics.update(
                {
                    "rewrite_recovery_attempted": bool(
                        state.get("rewrite_recovery_attempted", False)
                    ),
                    "rewrite_recovery_hypothesis_ids": list(
                        state.get("rewrite_recovery_hypothesis_ids", [])
                    ),
                    "rewrite_recovery_decision_count": int(
                        state.get("rewrite_recovery_decision_count", 0)
                    ),
                    "rewrite_recovery_supported_count": int(
                        state.get("rewrite_recovery_supported_count", 0)
                    ),
                    "recovery_candidate_count": int(
                        state.get("recovery_candidate_count", 0)
                    ),
                    "recovery_raw_citation_record_count": int(
                        state.get("recovery_raw_citation_record_count", 0)
                    ),
                    "recovery_accepted_citation_count": int(
                        state.get("recovery_accepted_citation_count", 0)
                    ),
                    "recovery_supported_decision_count": int(
                        state.get("recovery_supported_decision_count", 0)
                    ),
                }
            )
            patch: dict[str, object] = {
                "proposed_rewrites": outcome.proposed_rewrites,
                "rewrite_metadata": {
                    key: value.model_dump(mode="json")
                    for key, value in outcome.rewrite_metadata.items()
                },
                "rewrite_diagnostics": diagnostics,
                "timings_ms": {
                    "evidence_backed_rewrite_ms": outcome.evidence_backed_rewrite_ms,
                    "safe_editorial_rewrite_ms": outcome.safe_editorial_rewrite_ms,
                },
            }
            if outcome.errors:
                patch["errors"] = outcome.errors
            return patch

        return _guarded(
            "rewrite_loop",
            body,
            lambda: {
                "proposed_rewrites": {},
                "rewrite_metadata": {},
                "rewrite_diagnostics": RewriteLoopOutcome(
                    errors=["[rewrite_loop] node failed before outcome"]
                ).model_dump(mode="json"),
            },
        )

    return rewrite_loop_node


# --------------------------------------------------------------------------- #
# manifest：单一数据源驱动 Agents 构造 + default_pipeline（ADR-0014）
# --------------------------------------------------------------------------- #


def _hitl1_route(state: PipelineState) -> str | list[str] | None:
    """hitl1 条件路由（ADR-0017 受控打回边 ``hitl1 → parse+partition``）。

    读 ``hitl1_route`` channel：``"replay"`` → 返回 ``"parse+partition"``（重跑上游、
    有界）；其余（``"continue"`` / 缺省）→ 返回 ``None`` 走默认下游（依赖 hitl1 的节点们）。
    超限打回由 :func:`_hitl1_outcome_patch` 改写为 ``"continue"`` + 贴标签，故此处不会
    再路由到上游。
    """

    if state.get("hitl1_route") == Hitl1Route.REPLAY.value:
        return "parse+partition"
    return None


@dataclass(frozen=True)
class RealDeps:
    """``create_real_agents`` 的注入参数包，供 manifest 条目的 ``real`` 工厂按需取用。"""

    llm: LlmClient
    hitl1_gate: Hitl1Gate
    rewrite_llm: RewriteLlmClient | None = None
    paragraph_judgment_llm: ParagraphJudgmentLlmClient | None = None
    search_rewrite_llm: Any | None = None
    hitl2_gate: Hitl2Gate | None = None
    retrieval_runtime: RetrievalRuntime | None = None
    structured_prefetch_client: StructuredPrefetchClient | None = None
    scenario_selector_llm: ScenarioSelectorLlmClient | None = None
    document_summarize_llm: DocumentSummarizeLlmClient | None = None
    paragraph_planner_llm: ParagraphPlannerLlmClient | None = None
    credibility_judge_llm: CredibilityJudgeLlmClient | None = None


def _real_retrieval_factory(deps: RealDeps) -> Any:
    """manifest retrieval ``real`` 工厂（PRD §Solution / §定位线索）。

    ``retrieval_runtime`` 给出时返回绑定 runtime 的 :class:`RetrievalFn`（
    ``partial(real_retrieval, runtime=...)``）替换桩；为 ``None`` 时返 ``None`` 保留桩
    （真实后端未配置 → 空 citations / decisions）。事实 Evidence Judge 位于 SearchAgent
    runtime，HypoArgus 不再注入独立 Judgment LLM。
    延迟 :func:`import agents.retrieval` 以免桩路径 eager 拉起 vendored search_agent 栈
    （langgraph / langchain）；仅真实装配路径触发。
    """

    if deps.retrieval_runtime is None:
        return None
    from agents.retrieval import build_real_retrieval

    return build_real_retrieval(deps.retrieval_runtime)


def _real_paragraph_judgment_factory(deps: RealDeps) -> Any:
    if deps.paragraph_judgment_llm is None:
        return None
    return partial(judge_paragraphs, llm=deps.paragraph_judgment_llm)


def _real_paragraph_rewrite_factory(deps: RealDeps) -> Any:
    if deps.rewrite_llm is None:
        return None
    return partial(rewrite_paragraphs, llm=deps.rewrite_llm)


def _real_document_summarize_factory(deps: RealDeps) -> Any:
    if deps.document_summarize_llm is None:
        return None
    return partial(summarize_document, llm_client=deps.document_summarize_llm)


def _real_paragraph_planner_factory(deps: RealDeps) -> Any:
    if deps.paragraph_planner_llm is None:
        return None
    return partial(plan_paragraphs, llm_client=deps.paragraph_planner_llm)


def _real_credibility_judge_factory(deps: RealDeps) -> Any:
    if deps.credibility_judge_llm is None:
        return None
    return partial(judge_credibility, llm_client=deps.credibility_judge_llm)


@dataclass(frozen=True)
class AgentEntry:
    """manifest 条目：一个 stage / Agent 的装配描述（ADR-0014）。

    :attr:`name` 为图节点名 / stage 名；:attr:`field` 为 :class:`Agents` dataclass 字段名
    （``partition`` 无 Agent 字段 → ``None``）；:attr:`stub` 为桩 fn（``partition`` → ``None``），
    异质 callable 故标 ``Any``——**字段访问**仍经 typed :class:`Agents` 保类型安全；
    :attr:`real` 为条件替换工厂（``RealDeps → fn | None``，返回 ``None`` 即保留桩；纯函数
    Agent 与 ``partition`` 为 ``None``）；:attr:`deps` 为上游 stage 名（``()`` 接 START）；
    :attr:`build` 据 :class:`Agents` 产出 :data:`runtime.orchestrator.NodeFn`（含
    :func:`_guarded` 兜底）；:attr:`route` / :attr:`max_replays` 见 :class:`runtime.orchestrator.StageSpec`
    （条件路由 seam + 循环预算，ADR-0017；多数 stage 为 ``None`` / ``0``）。

    展示元数据（PRD §10.1 / §7.3 · T-02）：:attr:`label` / :attr:`node_type` /
    :attr:`color` / :attr:`desc` / :attr:`visible` / :attr:`interrupt` 供
    :func:`api_layer.graph_view.build_graph_view` 单一源摊成 ``GraphView``——
    供后续 ``GET /api/agent/graph``（T-04）与 WS ``graph_static``（T-06）共享，避免漂移。
    :attr:`label` 缺省从 :attr:`name` 推导；:attr:`visible` 为单一可见性旋钮（缺省 ``True``）；
    :attr:`interrupt` 标 HITL 硬闸门节点（``hitl1`` / ``hitl2``），由
    :func:`api_layer.graph_view.build_graph_view` 强制 ``visible=True``——配置 override
    隐藏 interrupt 节点会被忽略并告警（HITL 不可对前端隐身）。
    """

    name: str
    field: str | None
    stub: Any
    real: Callable[[RealDeps], Any] | None
    deps: tuple[str, ...]
    build: Callable[[Agents], NodeFn]
    route: Callable[[PipelineState], str | list[str] | None] | None = None
    max_replays: int = 0
    label: str | None = None
    node_type: str | None = None
    color: str | None = None
    desc: str | None = None
    visible: bool = True
    interrupt: bool = False


MANIFEST: tuple[AgentEntry, ...] = (
    AgentEntry(
        name="parse+partition",
        field="parse",
        stub=_stub_parse,
        real=lambda d: partial(parse_fn, llm=d.llm),
        deps=(),
        build=_parse_partition_node,
        label="解析+切分",
        node_type="parse",
        color="#4A90D9",
        desc="原文切分为只读段落表，并执行字节级还原校验。",
    ),
    AgentEntry(
        name="parse_tree",
        field=None,
        stub=None,
        real=None,
        deps=("parse+partition",),
        build=_parse_tree_node,
        label="解析论证树",
        node_type="parse_tree",
        color="#4A90D9",
        desc="在已确认的原文段落表上构建论证树、段落映射和检索时间范围。",
    ),
    AgentEntry(
        name="repair_anchors",
        field=None,
        stub=None,
        real=None,
        deps=("parse_tree",),
        build=_repair_anchors_node,
        label="修复锚点",
        node_type="anchor_repair",
        color="#4A90D9",
        desc="验证并仅在唯一匹配时修复论证节点的段落锚点。",
    ),
    AgentEntry(
        name="hitl1",
        field="hitl1",
        stub=_stub_hitl1,
        real=lambda d: partial(hitl1_confirm_partition, gate=d.hitl1_gate),
        deps=("repair_anchors",),
        build=_hitl1_node,
        label="HITL-1 切分确认",
        node_type="hitl1",
        color="#D97706",
        desc="人确认段落切分后进入唯一的后续业务链。",
        interrupt=True,
    ),
    AgentEntry(
        name="structured_prefetch",
        field="structured_prefetch",
        stub=_stub_structured_prefetch,
        real=lambda d: (
            partial(
                _structured_prefetch_fn,
                client=d.structured_prefetch_client,
                scenario_selector_llm=d.scenario_selector_llm,
            )
            if d.structured_prefetch_client is not None
            else None
        ),
        deps=("document_summarize",),
        build=_structured_prefetch_node,
        label="结构化预取",
        node_type="structured_prefetch",
        color="#5B8C5A",
        desc=(
            "假说前 program_context 预取：LLM 依 document_summary 从 18 场景选 3-5 个"
            "（未注入 selector LLM 时降级规则式）；无 DB 优雅降级（grounding 留空）。"
        ),
    ),
    AgentEntry(
        name="document_summarize",
        field="document_summarize",
        stub=_stub_document_summarize,
        real=_real_document_summarize_factory,
        deps=("hitl1",),
        build=_document_summarize_node,
        label="文档摘要",
        node_type="document_summarize",
        color="#3498DB",
        desc="生成 150-250 字文档摘要，供 structured_prefetch 与 paragraph_planner 理解文档语境（issue #22）。",
    ),
    AgentEntry(
        name="internal_arithmetic_check",
        field=None,
        stub=None,
        real=None,
        deps=("paragraph_planner",),
        build=_internal_arithmetic_check_node,
        label="内部算术核验",
        node_type="internal_arithmetic_check",
        color="#3498DB",
        desc=(
            "确定性逐段文内算术核验（无 LLM）：裁决 planner 上报的疑似算术声明"
            "（issue #34 算术权责倒置），关键词探测器为独立信号；收敛 "
            "INCONSISTENT 段落为 arithmetic_errors，供 judge / rewrite 可见。"
        ),
    ),
    AgentEntry(
        name="paragraph_planner",
        field="paragraph_planner",
        stub=_stub_paragraph_planner,
        real=_real_paragraph_planner_factory,
        # 单父依赖是有意设计：langgraph 对同 superstep 的多父触发合并为单次执行，
        # 但不同深度的多父会让节点执行多次（本流水线 LastValue channel 会并发写冲突）。
        # structured_prefetch 已依赖 document_summarize，两者输出经此单链传递覆盖，
        # planner 恰好在 prefetch 之后执行一次。
        deps=("structured_prefetch",),
        build=_paragraph_planner_node,
        label="段落改写规划",
        node_type="paragraph_planner",
        color="#8E44AD",
        desc="对每段并发生成 1-5 个 EditPoint（KEEP/EDITORIAL/RETRIEVAL_AUGMENTED），含 ID 防幻觉（issue #24）。",
    ),
    AgentEntry(
        name="batch_prepare",
        field=None,
        stub=None,
        real=None,
        deps=("internal_arithmetic_check",),
        build=_batch_prepare_node,
        label="准备任务批次",
        node_type="task_batch_prepare",
        color="#16A085",
        desc="将内部主张和外部检索任务分为独立的状态通道。",
    ),
    AgentEntry(
        name="batch_validate",
        field=None,
        stub=None,
        real=None,
        deps=("batch_prepare",),
        build=_batch_validate_node,
        label="校验任务批次",
        node_type="task_batch_validate",
        color="#16A085",
        desc="在检索前记录未知、跨段和失效的外部任务引用。",
    ),
    AgentEntry(
        name="repair_task_anchors",
        field=None,
        stub=None,
        real=None,
        deps=("batch_validate",),
        build=_repair_task_anchors_node,
        label="修复任务锚点",
        node_type="task_anchor_repair",
        color="#16A085",
        desc="仅修复无歧义的外部任务锚点，并拦截无法修复的任务。",
    ),
    AgentEntry(
        name="parallel_retrieval",
        field="parallel_retrieval",
        stub=_stub_retrieval,
        real=_real_retrieval_factory,
        deps=("repair_task_anchors",),
        build=_parallel_retrieval_node,
        label="Parallel Retrieval",
        node_type="parallel_retrieval",
        color="#16A085",
        desc="对外部检索任务并行执行 WEB 与 Structured，并汇总真实证据。",
    ),
    AgentEntry(
        name="credibility_judge",
        field="credibility_judge",
        stub=_stub_credibility_judge,
        real=_real_credibility_judge_factory,
        deps=("parallel_retrieval",),
        build=_credibility_judge_node,
        label="可信度判断",
        node_type="credibility_judge",
        color="#C0392B",
        desc="质量闸门：对每个 edit_point 做可信度判断，含 citation ID 防幻觉（issue #26）。",
    ),
    AgentEntry(
        name="judgment",
        field="paragraph_judgment",
        stub=_stub_paragraph_judgment,
        real=_real_paragraph_judgment_factory,
        deps=("credibility_judge",),
        build=_paragraph_judgment_node,
        label="Judgment",
        node_type="paragraph_judgment",
        color="#C0392B",
        desc="每段只生成一个非生成式裁决，汇总内部主张与外部证据。",
    ),
    AgentEntry(
        name="rewrite",
        field="rewrite",
        stub=_stub_paragraph_rewrite,
        real=_real_paragraph_rewrite_factory,
        deps=("judgment",),
        build=_rewrite_node,
        label="重写",
        node_type="rewrite",
        color="#8E44AD",
        desc="每个需要改写的段落最多进行一次生成，随后执行确定性校验。",
    ),
    AgentEntry(
        name="hitl2",
        field="hitl2",
        stub=_stub_hitl2,
        real=lambda d: partial(hitl2_confirm, gate=d.hitl2_gate or ConservativeHitl2Gate()),
        deps=("rewrite",),
        build=_hitl2_node,
        label="HITL-2 终稿确认",
        node_type="hitl2",
        color="#D97706",
        desc="逐段确认 / 编辑 / 驳回 proposed_rewrites 后拼装终稿 final_document（不可跳过）",
        interrupt=True,
    ),
    AgentEntry(
        name="post_process",
        field=None,
        stub=None,
        real=None,
        deps=("hitl2",),
        build=_post_process_node,
        label="后处理",
        node_type="post_process",
        color="#4A90D9",
        desc="在 HITL-2 后汇总新流程指标并完成任务。",
    ),
)


def create_stub_agents() -> Agents:
    """返回全套桩智能体，用于 tracer bullet 端到端回路。

    manifest 驱动：遍历 :data:`MANIFEST`，按 ``field`` 名把 ``stub`` 装入 typed
    :class:`Agents` dataclass（``partition`` 无 field、跳过）。异质 callable 以 ``Any``
    splat 装入——**字段访问** ``agents.parse: ParseFn`` 仍 typed（ADR-0014：保 typed
    Agents，不取 dict registry；Any-splat 在 ``mypy --strict`` 下允许，被否决的
    dict registry 问题是访问无类型，本方案保访问 typed）。
    """

    values = {e.field: e.stub for e in MANIFEST if e.field is not None}
    # Legacy seams remain injectable by the single-paragraph and selection
    # APIs, but no longer appear in the full-document graph.
    values.update(
        {
            "retrieval": _stub_retrieval,
            "judgment": _stub_judgment,
            "rewrite_loop": _stub_rewrite_loop,
        }
    )
    return Agents(**values)


def create_real_agents(
    *,
    llm: LlmClient,
    hitl1_gate: Hitl1Gate,
    rewrite_llm: RewriteLlmClient | None = None,
    paragraph_judgment_llm: ParagraphJudgmentLlmClient | None = None,
    search_rewrite_llm: Any | None = None,
    hitl2_gate: Hitl2Gate | None = None,
    retrieval_runtime: RetrievalRuntime | None = None,
    structured_prefetch_client: StructuredPrefetchClient | None = None,
    scenario_selector_llm: ScenarioSelectorLlmClient | None = None,
    document_summarize_llm: DocumentSummarizeLlmClient | None = None,
    paragraph_planner_llm: ParagraphPlannerLlmClient | None = None,
    credibility_judge_llm: CredibilityJudgeLlmClient | None = None,
) -> Agents:
    """返回「真实解析 + 真实 HITL-1 + SearchAgent 裁决 +（可选）真实重写提议 +
    真实 HITL-2」的智能体组。

    在 :func:`create_stub_agents` 基础上替换桩为真实实现。``llm`` 为解析 seam（具体 provider
    适配器属生产装配）；``hitl1_gate`` 为 HITL-1 注入闸门（真实 interrupt+checkpointer
    属后续切片）。``retrieval_runtime`` 给出时 SearchAgent 完成三路检索、候选治理和 Evidence Judge，
    产 ``citations + EvidenceDecision``；固定的 ``decision_apply`` 再按序调用
    merge/impact/consistency 纯函数、整树写回
    ``argument_tree``（单写者，裁撤 ``argument_credibility`` partial channel）；merge/impact/
    consistency 为确定性纯函数、无 LLM/检索依赖（桩路径与真实装配共用同一串联、逻辑不动），
    故无独立 LLM ``real`` 工厂；整合只写回 ``status`` / ``merge_decision`` / ``issue_tags`` /
    裁剪假设、不改 ``content``、不置 ``adopted``，字节级承诺依然成立。``rewrite_llm`` 给出时
    重写桩（#10·ADR-0017）替换为真实逐段提议重写实现——只对通过事实裁决、业务动作和
    Citation 准入三重门控的段落调 ``propose_rewrite`` 产 ``proposed_rewrites``、未触达段省略，**不碰
    ``argument_tree``**（按段 / 文本工作、与 argument 状态解耦）。HITL-2（#9·重定位
    为终稿文本确认闸门）为不可跳过的硬闸门：``hitl2_gate`` 缺省时用
    :class:`ConservativeHitl2Gate`（无提议重写→一键通过、有提议重写→全驳回、原文逐字节保留、
    绝不自动采纳，ADR-0010）；逐段确认 / 编辑 / 驳回 ``proposed_rewrites`` 后由
    ``assemble_final_document`` 拼装 ``final_document``（确认→提议文本、编辑→编辑文本、驳回 /
    未触达→逐字节原文）——故注入会确认的闸门时终稿不再逐字节等于原文（变更段用确认文本），
    未变更段仍逐字节还原。原独立 ``writeback`` 节点裁撤、终稿在 hitl2 落地；``adopted`` /
    ``corrected`` / ``adopted_hypothesis_id`` 在新流程不再被写（domain 字段保留不删）。真实
    人判 ``interrupt`` + ``Command(resume)`` + checkpointer 属后续切片；终稿拼装幂等续跑入口见
    :meth:`runtime.orchestrator.Orchestrator.resume_rewrite`（#11）。

    manifest 驱动：遍历 :data:`MANIFEST`，对有 ``real`` 工厂的条目调 ``real(deps)``，返回非
    ``None`` 者替换对应 ``field``；纯函数 Agent（``real=None``）与 ``partition`` 不替换。
    """

    deps = RealDeps(
        llm=llm,
        hitl1_gate=hitl1_gate,
        rewrite_llm=rewrite_llm,
        paragraph_judgment_llm=paragraph_judgment_llm,
        search_rewrite_llm=search_rewrite_llm,
        hitl2_gate=hitl2_gate,
        retrieval_runtime=retrieval_runtime,
        structured_prefetch_client=structured_prefetch_client,
        scenario_selector_llm=scenario_selector_llm,
        document_summarize_llm=document_summarize_llm,
        paragraph_planner_llm=paragraph_planner_llm,
        credibility_judge_llm=credibility_judge_llm,
    )
    agents = create_stub_agents()
    patches: dict[str, Any] = {}
    for entry in MANIFEST:
        if entry.real is None or entry.field is None:
            continue
        fn = entry.real(deps)
        if fn is not None:
            patches[entry.field] = fn
    structured_persist = getattr(
        retrieval_runtime,
        "persist_selected_structured_results_sync",
        None,
    )
    if structured_persist is not None:
        patches["structured_selection_persist"] = structured_persist
    return replace(agents, **patches)

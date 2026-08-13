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
from inspect import Parameter, signature
from time import perf_counter
from typing import TYPE_CHECKING, Any, Protocol

from langgraph.errors import GraphBubbleUp

from agents.hitl1 import Hitl1Gate
from agents.hitl1 import confirm_partition as hitl1_confirm_partition
from agents.hitl1.contract import (
    Hitl1Outcome,
    Hitl1Route,
)
from agents.hitl2 import ConservativeHitl2Gate, Hitl2Confirmation, Hitl2Gate, Hitl2GateError
from agents.hitl2 import confirm as hitl2_confirm
from agents.hypothesis import (
    HypothesisCoverageError,
    HypothesisGenerationOutcome,
    HypothesisLlmClient,
)
from agents.hypothesis import propose_hypotheses as propose_hypotheses_fn
from agents.judgment import (
    FakeParagraphJudgmentLlmClient,
    JudgmentOutcome,
    ParagraphJudgmentLlmClient,
    apply_evidence_decisions,
    judge_paragraphs,
)
from agents.parser import (
    ArgumentLocationError,
    LlmClient,
    build_deterministic_paragraph_list,
)
from agents.parser import parse as parse_fn
from agents.parser.contract import ParseOutput
from agents.rewrite import rewrite_paragraphs
from agents.rewrite.agent import (
    ParagraphRewriteOutcome,
    ensure_zero_drop_rewrites,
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
    HypothesisAdmissionStatus,
    HypothesisOrigin,
    HypothesisVerificationRoute,
    ParagraphJudgmentDecision,
    ParagraphJudgmentDecisionKind,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    RewriteActionOrigin,
    RewriteEligibility,
    SearchRewriteDecision,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.retrieval import Source
from original_paragraphs import OriginalParagraphs
from runtime.parse_cache import ParseCache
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
    from agents.retrieval import RetrievalOutcome, RetrievalRuntime
    from runtime.orchestrator import NodeFn, PipelineState

__all__ = [
    "ParseFn",
    "Hitl1Fn",
    "HypothesisProposeFn",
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


class HypothesisProposeFn(Protocol):
    """线路 2 · 开药（#5 · 重定义为仅 propose）。

    逐 argument 经 ``paragraph_id`` 从 ``paragraph_list`` 反查该段 ``original_content`` +
    ``summary`` 调 ``propose``（不读 ``Argument`` 原文字段；原文 / 摘要取自 ``paragraph_list``），
    产 pending 假设 partial（by ``argument_id``）。取证落终态属 judgment 节点。
    """

    def __call__(
        self,
        argument_tree: list[Argument],
        paragraph_list: list[ParagraphRecord],
        *,
        session_context: SessionContext | None = None,
    ) -> HypothesisGenerationOutcome: ...


class RetrievalFn(Protocol):
    """批量检索（PRD §8 / ADR-0017 / ADR-0026）。

    紧随 hypothesis_propose：批量接收 ``argument_tree`` + ``hypotheses``（含假说文本，作
    查询输入）+ ``query_time_range`` + ``session_context`` + ``paragraph_list``，统一返回 citations
    （key 为 ``argument_id``——真实解析路径沿用 agentkit ``node_001`` 式 id、占位实现
    路径为 ``n-{paragraph_id}``——或 ``hypothesis_id`` 如 ``h-...``，两套 id 不冲突）。
    真实后端由 SearchAgent V12 适配器提供（``agents.retrieval``，见 ADR-0026）；
    占位实现（stub）不联网、产空 citations。
    ``paragraph_list`` 是 PRD §Q2 最小放宽：补回段原文通道（``Argument`` 无文本字段，
    ADR-0025 代价），forward ``target_text`` 取段 ``original_content`` 属适配器侧构造，
    本 Protocol 只透传；与 judgment / hypothesis_propose / rewrite_loop 同 family。
    """

    def __call__(
        self,
        argument_tree: list[Argument],
        hypotheses: dict[str, list[Hypothesis]],
        query_time_range: TimeRange,
        session_context: SessionContext,
        paragraph_list: list[ParagraphRecord],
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
    ) -> dict[str, ParagraphJudgmentDecision]: ...


class ParagraphRewriteFn(Protocol):
    """The single prose-generating full-document stage."""

    def __call__(
        *,
        decisions: dict[str, ParagraphJudgmentDecision],
        paragraph_list: list[ParagraphRecord],
        argument_tree: list[Argument],
        ai_search_bundles: dict[str, AISearchEvidenceBundle],
        session_context: SessionContext,
        query_time_range: TimeRange,
        external_search_tasks: dict[str, list[Hypothesis]] | None = None,
        evidence_repair: RewriteRecoveryFn | None = None,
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
    ) -> Hitl2Confirmation: ...


@dataclass
class Agents:
    """一组可注入的子智能体契约。

    中枢按固定顺序调用这些契约；每个契约在本切片都可用桩占位，后续切片逐个替换。
    typed dataclass 保字段访问类型安全（ADR-0014：不取 dict registry）。
    """

    parse: ParseFn
    hitl1: Hitl1Fn
    hypothesis_propose: HypothesisProposeFn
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


def _stub_hypothesis_propose(
    argument_tree: list[Argument],
    paragraph_list: list[ParagraphRecord],
    *,
    session_context: SessionContext | None = None,
) -> HypothesisGenerationOutcome:
    """开药桩：不生成假设。"""

    return HypothesisGenerationOutcome(hypotheses={}, diagnostics={"stub": True})


def _stub_retrieval(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    query_time_range: TimeRange,
    session_context: SessionContext,
    paragraph_list: list[ParagraphRecord],
) -> RetrievalOutcome:
    """检索桩（PRD §8 / ）：不真实检索、只穿 state、产空 citations。

    ``session_context`` / ``query_time_range`` / ``paragraph_list`` 被读取（穿至 seam、供真实
    后端就位）但不触发联网；``argument_tree`` / ``hypotheses`` 接过但不发起查询。返回空 citations
    → 下游 judgment / rewrite_loop 见无素材、不触达任何段，「无触达段终稿逐字节等于原文」
    承诺继续成立。真实后端（批量循环 ``RetrievalLayer.retrieve``）后续切片接入，
    ``infra.retrieval`` 接口层不变。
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
    original_paragraphs: OriginalParagraphs, proposed_rewrites: dict[str, str]
) -> Hitl2Confirmation:
    """HITL-2 桩（委托保守默认闸门 :class:`ConservativeHitl2Gate`）。

    无提议重写时一键通过（PASS）；桩路径下 rewrite_loop 产空 ``proposed_rewrites``
    （无触达段）→ 一律 PASS、无人确认 → 终稿逐字节等于原文。真实人判为
    :class:`runtime.gates.InterruptHitl2Gate`（``interrupt`` + checkpointer，ADR-0022）。
    """

    return hitl2_confirm(original_paragraphs, proposed_rewrites, ConservativeHitl2Gate())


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
    )


def _stub_paragraph_rewrite(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    external_search_tasks: dict[str, list[Hypothesis]] | None = None,
    evidence_repair: RewriteRecoveryFn | None = None,
) -> Any:
    return rewrite_paragraphs(
        decisions=decisions,
        paragraph_list=paragraph_list,
        argument_tree=argument_tree,
        ai_search_bundles=ai_search_bundles,
        session_context=session_context,
        query_time_range=query_time_range,
        llm=FakeRewriteLlmClient(),
        external_search_tasks=external_search_tasks,
        evidence_repair=evidence_repair,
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
        HypothesisCoverageError,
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
        """Create the immutable source table and deterministic layout skeleton."""

        started = perf_counter()
        original_doc: bytes = state["original_doc"]
        original_paragraphs = OriginalParagraphs.from_sections(original_doc)
        # original_paragraphs 自检：分区不变式（字节级还原是代码级确定的，不依赖任何模型）。
        rebuilt = b"".join(
            original_paragraphs.get(pid) for pid in original_paragraphs.paragraph_ids()
        )
        assert rebuilt == original_doc, "分区不变式自检失败：拼接 ≠ 原始输入"
        paragraph_list = build_deterministic_paragraph_list(original_paragraphs)

        return {
            "original_paragraphs": original_paragraphs,
            "paragraph_list": paragraph_list,
            "timings_ms": {"partition_ms": int((perf_counter() - started) * 1000)},
        }

    return parse_partition_node


def _parse_tree_node(agents: Agents) -> NodeFn:
    """Build the argument tree after source partitioning has completed."""

    def parse_tree_node(state: PipelineState) -> dict[str, object]:
        started = perf_counter()
        original_doc = bytes(state.get("original_doc") or b"")
        cache = ParseCache()
        source_skeleton = [
            record.model_copy(deep=True) for record in state.get("paragraph_list", [])
        ]
        if not source_skeleton:
            source_skeleton = build_deterministic_paragraph_list(
                state["original_paragraphs"]
            )

        def build() -> dict[str, object]:
            if original_doc:
                cached = cache.load_snapshot(original_doc, filename="pipeline.md")
                if cached is not None:
                    parsed = _merge_parse_output_with_source_skeleton(
                        ParseOutput.model_validate(cached["parse_output"]),
                        source_skeleton,
                    )
                    patch = _parse_output_patch(parsed)
                    patch["parse_tree_cache_hit"] = True
                    patch["parse_tree_cache_key"] = cache.snapshot_key(
                        original_doc, filename="pipeline.md"
                    )
                    return patch
            parsed = _merge_parse_output_with_source_skeleton(
                agents.parse(state["original_paragraphs"]),
                source_skeleton,
            )
            if original_doc:
                cache.store_snapshot(
                    original_doc,
                    filename="pipeline.md",
                    parse_output=parsed.model_dump(mode="json"),
                )
            patch = _parse_output_patch(parsed)
            patch["parse_tree_cache_hit"] = False
            if original_doc:
                patch["parse_tree_cache_key"] = cache.snapshot_key(
                    original_doc, filename="pipeline.md"
                )
            return patch

        patch = _guarded(
            "parse_tree",
            build,
            lambda: {
                **_parse_output_patch(ParseOutput(paragraph_list=source_skeleton)),
                "parse_tree_cache_hit": False,
            },
        )
        timings = dict(state.get("timings_ms", {}))
        timings["parse_tree_ms"] = int((perf_counter() - started) * 1000)
        cache_hit = bool(patch.pop("parse_tree_cache_hit", False))
        cache_key = patch.pop("parse_tree_cache_key", None)
        diagnostics = dict(state.get("parse_diagnostics", {}))
        diagnostics.update(
            {
                "parse_tree_cache_hit": cache_hit,
                "parse_tree_cache_key": cache_key,
                "parse_tree_source": "cache" if cache_hit else "llm",
            }
        )
        return {**patch, "parse_diagnostics": diagnostics, "timings_ms": timings}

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


def _configured_concurrency(
    environment_variable: str,
    *,
    default: int = 8,
) -> int:
    try:
        return max(
            1,
            min(32, int(os.getenv(environment_variable, str(default)))),
        )
    except ValueError:
        return default


def _parse_output_patch(out: ParseOutput) -> dict[str, object]:
    """把 ParseOutput 摊成写回 PipelineState 的 patch（三 channel，含 paragraph_list）。"""

    return {
        "argument_tree": out.argument_tree,
        "query_time_range": out.query_time_range,
        "paragraph_list": out.paragraph_list,
    }


def _merge_parse_output_with_source_skeleton(
    out: ParseOutput,
    source_skeleton: list[ParagraphRecord],
) -> ParseOutput:
    """Merge model-owned Parse fields into the deterministic source skeleton.

    Parse may add only summaries and argument ownership.  Immutable text,
    paragraph roles and recovered table grids are always retained from the
    post-partition skeleton, including when a model or cached result omits a
    paragraph.
    """

    parsed_by_id = {record.paragraph_id: record for record in out.paragraph_list}
    paragraph_list: list[ParagraphRecord] = []
    for source in source_skeleton:
        parsed = parsed_by_id.get(source.paragraph_id)
        paragraph_list.append(
            source.model_copy(
                deep=True,
                update={
                    "summary": parsed.summary if parsed is not None else "",
                    "argument_tree_ids": (
                        list(parsed.argument_tree_ids) if parsed is not None else []
                    ),
                },
            )
        )
    return ParseOutput(
        argument_tree=[argument.model_copy(deep=True) for argument in out.argument_tree],
        query_time_range=out.query_time_range.model_copy(deep=True),
        paragraph_list=paragraph_list,
    )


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


def _hypothesis_propose_node(agents: Agents) -> NodeFn:
    def hypothesis_propose_node(state: PipelineState) -> dict[str, object]:
        """线路 2 · 开药（#5 · 重定义为仅 propose）。异常 → 记日志 + 无假设向前。

        T-02：逐 argument 经 ``paragraph_id`` 从 ``paragraph_list`` 反查该段 ``original_content``
        + ``summary`` 调 ``propose``（原文 / 摘要取自 ``paragraph_list``，不读 ``Argument`` 原文字段），
        产 pending 假设 partial。开药不持有节点 ``status``（只产 ``candidate_hypotheses``），整体
        异常即「本轮无假设」——不置节点 ``error``（避免覆盖体检判决），记日志、空 partial 向前。
        """

        argument_tree = state["argument_tree"]
        paragraph_list = state.get("paragraph_list", [])
        started = perf_counter()

        def body() -> dict[str, object]:
            propose = agents.hypothesis_propose
            try:
                parameters = signature(propose).parameters.values()
                accepts_session_context = any(
                    parameter.kind is Parameter.VAR_KEYWORD
                    or parameter.name == "session_context"
                    for parameter in parameters
                )
            except (TypeError, ValueError):
                # Built-in/third-party callables rarely expose a signature;
                # treat them as current-contract implementations.
                accepts_session_context = True
            kwargs = (
                {"session_context": state.get("session_context")}
                if accepts_session_context
                else {}
            )
            outcome = propose(argument_tree, paragraph_list, **kwargs)
            if isinstance(outcome, dict):
                # Keep legacy test/integration adapters usable while the
                # built-in adapter exposes the richer outcome contract.
                return {
                    "hypotheses": outcome,
                    "hypothesis_generation_diagnostics": {
                        "generated_external_hypothesis_count": sum(
                            len(rows) for rows in outcome.values()
                        ),
                        "user_prompt_present": bool(
                            getattr(
                                state.get("session_context"), "user_prompt", ""
                            )
                        ),
                    },
                }
            return {
                "hypotheses": outcome.hypotheses,
                "hypothesis_coverage_ledger": outcome.coverage_ledger,
                "hypothesis_generation_diagnostics": outcome.diagnostics,
            }

        patch = _guarded(
            "hypothesis_propose",
            body,
            lambda: {
                "hypotheses": {},
                "hypothesis_coverage_ledger": [],
                "hypothesis_generation_diagnostics": {
                    "generated_external_hypothesis_count": 0,
                    "errors": ["HYPOTHESIS_STAGE_FAILED"],
                },
            },
        )
        return {
            **patch,
            "timings_ms": {"hypothesis_generation_ms": int((perf_counter() - started) * 1000)},
        }

    return hypothesis_propose_node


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
            row
            for row in rows
            if row.verification_route is not VerificationRoute.EXTERNAL_SEARCH
            and row.contract is not None
            and row.contract.admission_status
            in {
                HypothesisAdmissionStatus.ADMITTED,
                HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
            }
        ]
        external = [
            row
            for row in rows
            if row.verification_route is VerificationRoute.EXTERNAL_SEARCH
            and row.contract is not None
            and row.contract.verification_route
            is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
            and row.contract.admission_status is HypothesisAdmissionStatus.ADMITTED
            and not row.contract.conflicts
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
        diagnostics.get("web_search_success_count", 0)
    )
    diagnostics["web_search_call_count"] = int(
        diagnostics.get("web_search_call_count", 0)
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
        if not external_tasks:
            return {
                "internal_claims": internal_claims,
                "external_search_tasks": {},
                "ai_search_bundles": {},
                "citations": {},
                "evidence_decisions": {},
                "structured_snapshots": [],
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
                )
            except Exception as exc:  # noqa: BLE001
                raise RetrievalFlowError(
                    f"parallel_retrieval failed: {type(exc).__name__}: {exc}"
                ) from exc
            retrieval_diagnostics = outcome.diagnostics.model_dump(mode="json")
            expected_task_ids = {
                task.hypothesis_id
                for tasks in external_tasks.values()
                for task in tasks
            }
            dispatch_task_ids = {
                str(row.get("task_id") or row.get("item_id") or "")
                for row in retrieval_diagnostics.get("query_handoff_ledger") or []
                if isinstance(row, dict)
            }
            retrieval_outcome_task_ids = {
                str(row.get("task_id") or row.get("item_id") or "")
                for row in retrieval_diagnostics.get(
                    "external_task_retrieval_outcomes"
                )
                or []
                if isinstance(row, dict)
            }
            terminal_no_candidate_signal = bool(
                expected_task_ids
                and expected_task_ids.issubset(dispatch_task_ids)
                and expected_task_ids.issubset(retrieval_outcome_task_ids)
            )
            has_retrieval_signal = bool(
                outcome.ai_search_bundles
                or outcome.citations
                or outcome.diagnostics.structured_snapshots
                or terminal_no_candidate_signal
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


def _legacy_paragraph_judgment_node_non_authoritative(agents: Agents) -> NodeFn:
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
            )
            actionable_internal_item_ids = {
                item_id
                for decision in decisions.values()
                if decision.rewrite_required
                for item_id in decision.internal_claim_ids
            }
            actionable_external_item_ids = {
                action.origin_task_id
                for decision in decisions.values()
                if decision.rewrite_required
                for action in decision.actions
                if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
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
                    decision.rewrite_type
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
                if decision.rewrite_required
                for item_id in (
                    *decision.internal_claim_ids,
                    *(
                        action.origin_task_id
                        for action in decision.actions
                        if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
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
            external_outcome_ids = {
                task_id
                for decision in decisions.values()
                for task_id in decision.external_task_outcomes
            }
            external_action_ids = [
                action.origin_task_id
                for decision in decisions.values()
                for action in decision.actions
                if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
            ]
            expected_external_ids = {
                task.hypothesis_id
                for rows in state.get("external_search_tasks", {}).values()
                for task in rows
            }
            external_planned_ids = set(external_action_ids)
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
                        not decision.rewrite_required for decision in decisions.values()
                    ),
                    "judgment_rewrite_count": sum(
                        decision.rewrite_required for decision in decisions.values()
                    ),
                    "actionable_internal_item_count": len(
                        actionable_internal_item_ids
                    ),
                    "actionable_external_item_count": len(
                        actionable_external_item_ids
                    ),
                    "external_task_outcome_count": len(external_outcome_ids),
                    "external_task_action_count": len(external_action_ids),
                    "external_task_applied_or_planned_count": len(
                        external_planned_ids
                    ),
                    "external_task_drop_count": len(
                        expected_external_ids - external_planned_ids
                    ),
                    "external_task_dropped_ids": sorted(
                        expected_external_ids - external_planned_ids
                    ),
                    "actionable_item_to_rewrite_paragraph_count": sum(
                        decision.rewrite_required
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
                    **{
                        field: sum(
                            int(decision.metadata.get(field, 0) or 0)
                            for decision in decisions.values()
                        )
                        for field in (
                            "query_restatement_used_as_evidence_count",
                            "scope_mismatch_used_as_writable_count",
                            "scope_mismatch_citation_obligation_count",
                            "ungrounded_external_claim_used_count",
                            "judgment_problem_pass_conflict_count",
                            "evidence_action_conflict_count",
                            "external_factual_action_missing_url_count",
                            "external_factual_action_count",
                        )
                    },
                    "grounded_external_task_count": len(
                        {
                            task_id
                            for decision in decisions.values()
                            for task_id in decision.metadata.get(
                                "grounded_external_task_ids", []
                            )
                        }
                    ),
                    "citation_obligation_count": sum(
                        len(decision.semantic_contract.plan.citation_obligations)
                        for decision in decisions.values()
                        if decision.semantic_contract is not None
                    ),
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


def _paragraph_judgment_node(agents: Agents) -> NodeFn:
    """Invoke paragraph-wide LLM Judgment and project only deterministic metadata."""

    def paragraph_judgment_node(state: PipelineState) -> dict[str, object]:
        if agents.paragraph_judgment is None:
            raise RuntimeError("production paragraph Judgment capability is required")
        started = perf_counter()
        decisions = agents.paragraph_judgment(
            paragraph_list=state.get("paragraph_list", []),
            internal_claims=state.get("internal_claims", {}),
            external_search_tasks=state.get("external_search_tasks", {}),
            ai_search_bundles=state.get("ai_search_bundles", {}),
            structured_snapshots=state.get("structured_snapshots", []),
            session_context=state["session_context"],
            query_time_range=state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE),
        )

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
                        provisional_results=list(state.get("structured_snapshots", [])),
                        selected_result_ids=selected_result_ids,
                    )
                except Exception as exc:  # persistence is not semantic Judgment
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

        expected_internal_ids = {
            item.hypothesis_id
            for rows in state.get("internal_claims", {}).values()
            for item in rows
        }
        expected_external_ids = {
            item.hypothesis_id
            for rows in state.get("external_search_tasks", {}).values()
            for item in rows
        }
        non_executable_internal_ids = {
            str(item_id)
            for decision in decisions.values()
            for item_id in (
                decision.metadata.get("non_executable_internal_claim_ids") or []
            )
            if item_id
        }
        actionable_internal_ids = (
            expected_internal_ids - non_executable_internal_ids
        )
        represented_item_ids = {
            str(item_id)
            for decision in decisions.values()
            for item_id in dict(decision.metadata.get("item_ref_map") or {}).values()
        }
        external_outcome_ids = {
            task_id
            for decision in decisions.values()
            for task_id in decision.external_task_outcomes
        }
        external_action_ids = [
            action.origin_task_id
            for decision in decisions.values()
            for action in decision.actions
            if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
        ]
        final_snapshots = list(persistence.get("final_snapshots") or [])
        elapsed_ms = int((perf_counter() - started) * 1000)
        retrieval_diagnostics = dict(state.get("retrieval_diagnostics", {}))
        structured_warnings = list(persistence.get("warnings") or [])
        rejected_judgments = {
            paragraph_id: {
                "code": str(
                    decision.metadata.get("judgment_contract_error_code") or ""
                ),
                "detail": str(
                    decision.metadata.get("judgment_contract_error_detail") or ""
                ),
                "llm_reported_decision": str(
                    decision.metadata.get("llm_reported_decision") or ""
                ),
            }
            for paragraph_id, decision in decisions.items()
            if decision.metadata.get("judgment_contract_rejected")
        }
        retrieval_diagnostics.update(
            {
                "internal_claim_count": len(expected_internal_ids),
                "external_search_task_count": len(expected_external_ids),
                "judgment_decision_count": len(decisions),
                "judgment_call_count": len(decisions),
                "judgment_keep_count": sum(
                    decision.decision is ParagraphJudgmentDecisionKind.KEEP
                    and not decision.metadata.get("judgment_contract_rejected")
                    for decision in decisions.values()
                ),
                "judgment_rewrite_count": sum(
                    decision.rewrite_required for decision in decisions.values()
                ),
                "judgment_contract_rejected_count": len(rejected_judgments),
                "judgment_contract_rejected_paragraph_ids": list(
                    rejected_judgments
                ),
                "judgment_contract_rejections": rejected_judgments,
                "actionable_internal_item_count": len(actionable_internal_ids),
                "non_executable_internal_diagnostic_count": len(
                    non_executable_internal_ids
                ),
                "actionable_external_item_count": len(expected_external_ids),
                "external_task_outcome_count": len(external_outcome_ids),
                "external_task_action_count": len(external_action_ids),
                "evidence_bundle_count": len(
                    state.get("ai_search_bundles", {})
                ),
                "evidence_bundle_source_count": sum(
                    len(bundle.sources)
                    for bundle in state.get("ai_search_bundles", {}).values()
                ),
                "evidence_bundle_unique_url_count": len(
                    {
                        str(source.url or "").strip()
                        for bundle in state.get("ai_search_bundles", {}).values()
                        for source in bundle.sources
                        if str(source.url or "").strip()
                    }
                ),
                "verified_claim_count_visible_to_judgment": sum(
                    len(bundle.verified_packet.claims)
                    for bundle in state.get("ai_search_bundles", {}).values()
                    if bundle.verified_packet is not None
                ),
                "hypothesis_coverage_ledger": [
                    row.model_dump(mode="json")
                    if hasattr(row, "model_dump")
                    else dict(row)
                    for row in state.get("hypothesis_coverage_ledger", [])
                ],
                # A task-level LLM item decision, not a Python-forced Action,
                # is the new no-drop unit.
                "external_task_applied_or_planned_count": len(external_outcome_ids),
                "external_task_drop_count": len(
                    expected_external_ids - external_outcome_ids
                ),
                "external_task_dropped_ids": sorted(
                    expected_external_ids - external_outcome_ids
                ),
                "actionable_item_to_rewrite_paragraph_count": sum(
                    decision.rewrite_required
                    and bool(decision.internal_claim_ids or decision.external_task_ids)
                    for decision in decisions.values()
                ),
                "judgment_actionable_item_drop_count": len(
                    (actionable_internal_ids | expected_external_ids)
                    - represented_item_ids
                ),
                "judgment_max_concurrency": _configured_concurrency(
                    "HYPOARGUS_JUDGMENT_CONCURRENCY"
                ),
                "judgment_ms": elapsed_ms,
                "citation_obligation_count": sum(
                    len(decision.semantic_contract.plan.citation_obligations)
                    for decision in decisions.values()
                    if decision.semantic_contract is not None
                ),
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

    return paragraph_judgment_node


def _rewrite_node(agents: Agents) -> NodeFn:
    """The only full-document prose generation node (one call per paragraph)."""

    def rewrite_node(state: PipelineState) -> dict[str, object]:
        rewrite = agents.rewrite or _stub_paragraph_rewrite

        def body() -> dict[str, object]:
            started = perf_counter()
            decisions = state.get("judgment_decisions", {})
            paragraph_list = state.get("paragraph_list", [])
            rewrite_kwargs: dict[str, Any] = dict(
                decisions=decisions,
                paragraph_list=paragraph_list,
                argument_tree=state.get("argument_tree", []),
                ai_search_bundles=state.get("ai_search_bundles", {}),
                session_context=state["session_context"],
                query_time_range=state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE),
            )
            parameters = signature(rewrite).parameters.values()
            accepts_extra = any(
                parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters
            )
            parameter_names = {parameter.name for parameter in parameters}
            if accepts_extra or "external_search_tasks" in parameter_names:
                rewrite_kwargs["external_search_tasks"] = state.get(
                    "external_search_tasks", {}
                )
            if accepts_extra or "evidence_repair" in parameter_names:
                rewrite_kwargs["evidence_repair"] = agents.rewrite_recovery
            outcome = rewrite(**rewrite_kwargs)
            outcome = ensure_zero_drop_rewrites(
                outcome,
                decisions=decisions,
                paragraph_list=paragraph_list,
            )
            elapsed_ms = int((perf_counter() - started) * 1000)
            diagnostics = dict(state.get("retrieval_diagnostics", {}))
            diagnostics.update(outcome.diagnostics)
            hypothesis_rows = [
                hypothesis
                for rows in state.get("hypotheses", {}).values()
                for hypothesis in rows
            ]
            paragraph_count = len(paragraph_list)
            hypothesis_paragraph_ids = {
                str(hypothesis.paragraph_id)
                for hypothesis in hypothesis_rows
                if getattr(hypothesis, "paragraph_id", None)
            }
            external_hypotheses = [
                hypothesis
                for hypothesis in hypothesis_rows
                if hypothesis.verification_route is VerificationRoute.EXTERNAL_SEARCH
            ]
            internal_hypotheses = [
                hypothesis
                for hypothesis in hypothesis_rows
                if hypothesis.verification_route is not VerificationRoute.EXTERNAL_SEARCH
            ]
            # Project the real upstream counts into the public diagnostics
            # channel.  RewriteLoop historically overwrote these fields with
            # zero defaults, which made a healthy Hypothesis→Search handoff
            # appear empty in API metrics and audit reports.
            diagnostics.update(
                {
                    "generated_hypothesis_count": len(hypothesis_rows),
                    "generated_external_hypothesis_count": len(external_hypotheses),
                    "generated_internal_hypothesis_count": len(internal_hypotheses),
                    "generated_hypothesis_paragraph_count": len(hypothesis_paragraph_ids),
                    "hypothesis_paragraph_coverage": (
                        len(hypothesis_paragraph_ids) / paragraph_count
                        if paragraph_count
                        else 0.0
                    ),
                    "searched_hypothesis_count": sum(
                        len(rows)
                        for rows in state.get("external_search_tasks", {}).values()
                    ),
                    "internally_verified_hypothesis_count": sum(
                        len(rows) for rows in state.get("internal_claims", {}).values()
                    ),
                    "judged_hypothesis_count": len(
                        {
                            task_id
                            for decision in decisions.values()
                            for task_id in decision.external_task_outcomes
                        }
                    ),
                    "external_task_planned_count": sum(
                        len(rows)
                        for rows in state.get("external_search_tasks", {}).values()
                    ),
                }
            )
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
                        int(value.rewrite_required) for value in decisions.values()
                    ),
                    "external_evidence_rewrite_count": sum(
                        value.rewrite_required
                        and bool(value.source_ids or value.structured_result_ids)
                        for value in decisions.values()
                    ),
                    "internal_claim_rewrite_count": sum(
                        value.rewrite_required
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
                    "repair_call_count": int(
                        outcome.diagnostics.get("rewrite_repair_call_count", 0)
                    ),
                    "legacy_draft_call_count": 0,
                    "action_executor_call_count": int(
                        outcome.diagnostics.get("action_executor_call_count", 0)
                    ),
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
                "semantic_revision_contracts": {
                    key: value.semantic_contract.model_dump(mode="json")
                    for key, value in outcome.rewrite_metadata.items()
                    if value.semantic_contract is not None
                },
                "rewrite_route": dict(outcome.rewrite_route),
                "validation_route": dict(outcome.validation_route),
                "repair_reason_codes": dict(outcome.repair_reason_codes),
                "repair_action_ids": dict(outcome.repair_action_ids),
                "repair_origin_task_ids": dict(outcome.repair_origin_task_ids),
                "rewrite_repair_attempt_count": outcome.rewrite_repair_attempt_count,
                "evidence_repair_attempt_count": outcome.evidence_repair_attempt_count,
                "rewrite_diagnostics": diagnostics,
                "timings_ms": timings,
            }
            if outcome.errors:
                patch["errors"] = list(outcome.errors)
            if outcome.recovered_citations:
                patch["citations"] = dict(outcome.recovered_citations)
            return patch

        def zero_drop_fallback() -> dict[str, object]:
            decisions = state.get("judgment_decisions", {})
            paragraph_list = state.get("paragraph_list", [])
            outcome = ensure_zero_drop_rewrites(
                ParagraphRewriteOutcome(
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
                ),
                decisions=decisions,
                paragraph_list=paragraph_list,
            )
            diagnostics = {
                **dict(state.get("retrieval_diagnostics", {})),
                **outcome.diagnostics,
            }
            hard_routes = {
                paragraph_id: "HARD_ERROR"
                for paragraph_id in outcome.rewrite_metadata
            }
            return {
                "proposed_rewrites": outcome.proposed_rewrites,
                "rewrite_metadata": {
                    key: value.model_dump(mode="json")
                    for key, value in outcome.rewrite_metadata.items()
                },
                "rewrite_route": hard_routes,
                "validation_route": hard_routes,
                "repair_reason_codes": {
                    paragraph_id: ["ASSEMBLY_MISSING_REWRITE_RESULT"]
                    for paragraph_id in outcome.rewrite_metadata
                },
                "repair_action_ids": {},
                "repair_origin_task_ids": {
                    paragraph_id: list(decisions[paragraph_id].external_task_ids)
                    for paragraph_id in outcome.rewrite_metadata
                    if paragraph_id in decisions
                },
                "rewrite_repair_attempt_count": 0,
                "evidence_repair_attempt_count": 0,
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
            confirmation = agents.hitl2(original_paragraphs, proposed_rewrites)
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
                "proposal_candidate_count",
                "candidate_count",
                "atomic_candidate_count",
                "atomic_candidate_created_count",
                "relation_preserved_candidate_count",
                "relation_lost_candidate_count",
                "keyword_only_candidate_count",
                "internal_candidate_count",
                "external_candidate_count",
                "multi_intent_candidate_count",
                "multi_intent_split_success_count",
                "multi_intent_split_failure_count",
                "internal_atomic_candidate_count",
                "external_atomic_candidate_count",
                "no_actionable_candidate_count",
                "invalid_atomic_candidate_count",
                "invalid_candidate_count",
                "raw_query_rejection_count",
                "html_query_rejection_count",
                "writing_instruction_query_rejection_count",
                "predecided_answer_rejection_count",
                "hypothesis_candidate_count",
                "internal_hypothesis_count",
                "external_hypothesis_candidate_count",
                "external_hypothesis_admitted_count",
                "external_hypothesis_rejected_count",
                "external_hypothesis_admission_rate",
                "external_contract_count",
                "external_hypotheses_per_eligible_paragraph",
                "paragraph_external_coverage_rate",
                "paragraph_with_internal_contract_count",
                "paragraph_with_external_contract_count",
                "paragraph_with_mixed_contract_count",
                "paragraph_no_actionable_defect_count",
                "paragraph_invalid_unrecoverable_count",
                "paragraph_unclassified_count",
                "paragraph_no_candidate_count",
                "paragraph_no_actionable_count",
                "paragraph_invalid_count",
                "paragraph_resolution_reasons",
                "hypothesis_external_recall_collapse_count",
                "no_actionable_defect_count",
                "invalid_hypothesis_count",
                "hypothesis_rerouted_to_internal_count",
                "query_raw_copy_rejection_count",
                "query_html_rejection_count",
                "query_writing_instruction_rejection_count",
                "query_multi_intent_rejection_count",
                "missing_verification_question_count",
                "missing_scope_constraint_count",
                "missing_outcome_action_count",
                "hypothesis_contract_pass_count",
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
    hypothesis_llm: HypothesisLlmClient | None = None
    rewrite_llm: RewriteLlmClient | None = None
    paragraph_judgment_llm: ParagraphJudgmentLlmClient | None = None
    search_rewrite_llm: Any | None = None
    hitl2_gate: Hitl2Gate | None = None
    retrieval_runtime: RetrievalRuntime | None = None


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
        name="hypothesis_propose",
        field="hypothesis_propose",
        stub=_stub_hypothesis_propose,
        real=lambda d: (
            partial(
                propose_hypotheses_fn,
                llm=d.hypothesis_llm,
                max_concurrency=_configured_concurrency(
                    "HYPOARGUS_HYPOTHESIS_CONCURRENCY",
                    default=2,
                ),
            )
            if d.hypothesis_llm is not None
            else None
        ),
        deps=("hitl1",),
        build=_hypothesis_propose_node,
        label="假设生成",
        node_type="hypothesis",
        color="#9B59B6",
        desc="逐节点在原文边界内仅 propose pending 候选修订假说（取证与事实裁决交给 SearchAgent）",
    ),
    AgentEntry(
        name="batch_prepare",
        field=None,
        stub=None,
        real=None,
        deps=("hypothesis_propose",),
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
        name="judgment",
        field="paragraph_judgment",
        stub=_stub_paragraph_judgment,
        real=_real_paragraph_judgment_factory,
        deps=("parallel_retrieval",),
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
    hypothesis_llm: HypothesisLlmClient | None = None,
    rewrite_llm: RewriteLlmClient | None = None,
    paragraph_judgment_llm: ParagraphJudgmentLlmClient | None = None,
    search_rewrite_llm: Any | None = None,
    hitl2_gate: Hitl2Gate | None = None,
    retrieval_runtime: RetrievalRuntime | None = None,
) -> Agents:
    """返回「真实解析 + 真实 HITL-1 +（可选）真实开药 + SearchAgent 裁决 +（可选）真实重写提议 +
    真实 HITL-2」的智能体组。

    在 :func:`create_stub_agents` 基础上替换桩为真实实现。``llm`` 为解析 seam（具体 provider
    适配器属生产装配）；``hitl1_gate`` 为 HITL-1 注入闸门（真实 interrupt+checkpointer
    属后续切片）。``hypothesis_llm`` 给出时开药桩（#5 · 重定义为仅 propose）替换为真实
    「投机生成」实现——逐 argument 经 ``paragraph_list`` 反查段原文 / 摘要调 ``propose``、产 pending
    假说、只写回 ``candidate_hypotheses``、不改 ``status``，字节级承诺依然
    成立。``retrieval_runtime`` 给出时 SearchAgent 完成三路检索、候选治理和 Evidence Judge，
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
        hypothesis_llm=hypothesis_llm,
        rewrite_llm=rewrite_llm,
        paragraph_judgment_llm=paragraph_judgment_llm,
        search_rewrite_llm=search_rewrite_llm,
        hitl2_gate=hitl2_gate,
        retrieval_runtime=retrieval_runtime,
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
    if retrieval_runtime is not None:
        from agents.retrieval import build_real_rewrite_recovery

        patches["rewrite_recovery"] = build_real_rewrite_recovery(retrieval_runtime)
    return replace(agents, **patches)

"""真实 LLM adapter：三个 LLM seam 的第二 adapter（DashScope / qwen-max 等 OpenAI-compatible）。

contract 层（``LlmClient`` / ``JudgmentLlmClient`` / ``RewriteLlmClient`` Protocol）
provider-free；本模块把注入的 :class:`langchain_core.language_models.BaseChatModel` 经
``with_structured_output`` 绑到各 seam 的结构化输出契约（DEVELOPMENT.md §11）。

设计要点：

- **provider 无关**：构造器收任意 ``BaseChatModel``（DashScope / OpenAI / 自建网关 / 测试 fake）。
- **懒构建**：结构化链在首次 invoke 时才绑定，不在构造期触碰 provider 特性——故测试用 fake
  不会在构造期炸；真实 provider 在首次调用时绑定。
- 三个 seam 的 contract schema 均为扁平 BaseModel（``ParseResult`` / ``JudgmentResult`` / ``RewriteDraftEnvelope``、无判别联合 ``oneOf``）。
  judgment / rewrite 两 seam 直接用 contract schema 经 ``with_structured_output`` 绑定；**parse 拆两阶段**
  ——绑内部信封 ``_ParseTreeEnvelope``（proposals-only）+ ``_SummariesEnvelope``（按 8 段分块的
  ``ParagraphSummary``），再折成 ``ParseResult``（P-01：单绑定下大论文摘要被系统性少填）。
- 任何结构化失败（LLM 抛、schema 非法、provider 不支持 method）由各 stage 的 ``_guarded``
  兜底（单向向前、就地降级，见 DEVELOPMENT.md §5）。
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field
from search_agent.evidence_retrieval.structured.scenario_registry import SCENARIO_REGISTRY

from agents.judgment import JudgmentResult
from agents.parser import (
    WEIGHT_RUBRIC,
    ParagraphSummary,
    ParagraphView,
    ParsedNodeProposal,
    ParseResult,
)
from agents.rewrite_loop.contract import (
    JudgmentActionExecutionEnvelope,
    ParagraphRewritePlan,
    RewriteMap,
    RewriteMapEnvelope,
)
from agents.rewrite_loop.loop import (
    AuditEnvelope,
    RewriteDraftEnvelope,
    RewriteLoopInput,
    run_rewrite_full_loop,
)
from agents.rewrite_loop.quality import normalize_for_comparison
from agents.rewrite_loop.style_linter import STYLE_GUIDE_PATH, Violation
from agents.verification.internal_arithmetic_check import NO_ARITHMETIC_ERROR_TEXT
from domain import (
    DOCUMENT_SUMMARY_LENGTH_MAX,
    DOCUMENT_SUMMARY_LENGTH_MIN,
    PREFETCH_SCENARIO_COUNT_MAX,
    PREFETCH_SCENARIO_COUNT_MIN,
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSourceConfidence,
    Argument,
    ArgumentType,
    Hypothesis,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    ParagraphRewriteText,
    SearchRewriteDecision,
    SearchRewriteType,
    SessionContext,
    TimeRange,
)
from infra.retrieval import Source
from planner_model import (
    ArithmeticClaim,
    EditorialPoint,
    EditPoint,
    EditPointJudgment,
    KeepPoint,
    ParagraphCredibilityJudgment,
    ParagraphPlanResult,
    RetrievalPoint,
)

logger = logging.getLogger(__name__)

_REWRITE_RATE_LIMIT_LOCK = threading.Lock()
_REWRITE_RATE_LIMIT_UNTIL = 0.0


def _is_rate_limit_error(exc: BaseException) -> bool:
    value = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in value
        for marker in (
            "ratelimit",
            "rate limit",
            "429",
            "insufficient_quota",
            "token-limit",
            "tokens per minute",
            "tpm",
        )
    )


def _mark_rewrite_rate_limit() -> None:
    global _REWRITE_RATE_LIMIT_UNTIL
    delay = max(
        1.0,
        float(os.environ.get("HYPOARGUS_REWRITE_429_BACKOFF_SECONDS", "8")),
    )
    with _REWRITE_RATE_LIMIT_LOCK:
        _REWRITE_RATE_LIMIT_UNTIL = max(
            _REWRITE_RATE_LIMIT_UNTIL,
            time.monotonic() + delay,
        )


def _wait_for_rewrite_rate_limit_window() -> None:
    with _REWRITE_RATE_LIMIT_LOCK:
        remaining = _REWRITE_RATE_LIMIT_UNTIL - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)

__all__ = [
    "QwenParseLlmClient",
    "QwenJudgmentLlmClient",
    "QwenRewriteLlmClient",
    "QwenParagraphRewriteLlmClient",
    "QwenSearchRewriteJudgmentLlmClient",
    "QwenParagraphJudgmentLlmClient",
    "QwenDocumentSummarizeLlmClient",
    "QwenParagraphPlannerLlmClient",
    "QwenCredibilityJudgeLlmClient",
    "QwenScenarioSelectorLlmClient",
]


# --------------------------------------------------------------------------- #
# prompt 构造（纯函数）
# --------------------------------------------------------------------------- #


def _format_paragraphs(paragraphs: list[ParagraphView]) -> str:
    return "\n\n".join(f"[{p.paragraph_id}] {p.text}" for p in paragraphs)


def _message_text(value: Any) -> str:
    """Extract text from provider-specific chat responses without assuming AIMessage."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        # Some OpenAI-compatible gateways return the JSON object directly.
        try:
            return json.dumps(value, ensure_ascii=False)
        except TypeError:
            return str(value)
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content or value)


def _json_object_from_text(text: str) -> Any:
    """Parse the first complete JSON value from plain text or a fenced block."""

    value = (text or "").strip()
    if not value:
        raise ValueError("empty JSON fallback output")
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    decoder = json.JSONDecoder()
    starts = [index for index, char in enumerate(value) if char in "{["]
    last_error: Exception | None = None
    for start in starts:
        try:
            parsed, _ = decoder.raw_decode(value[start:])
            return parsed
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ValueError(f"no valid JSON object in fallback output: {last_error}")


def _invoke_json_fallback(
    chat_model: BaseChatModel,
    prompt: str,
    model_type: type[BaseModel],
    *,
    config: dict[str, Any] | None = None,
) -> BaseModel:
    """Fallback for gateways that return ``None`` from function_calling.

    The same Pydantic schema remains authoritative.  This path only changes the
    transport from tool/function calling to strict JSON text; it does not relax
    validation or manufacture a default model.
    """

    schema = json.dumps(model_type.model_json_schema(), ensure_ascii=False)
    fallback_prompt = (
        f"{prompt}\n\n"
        "结构化函数调用未返回有效对象。现在只输出一个严格 JSON 对象："
        "不要 Markdown 代码块，不要解释，不要输出 JSON 之外的文字。"
        f"必须满足以下 JSON Schema：\n{schema}"
    )
    try:
        raw = chat_model.invoke(fallback_prompt, config=config or {})
    except TypeError:
        raw = chat_model.invoke(fallback_prompt)
    payload = raw if isinstance(raw, dict) else _json_object_from_text(_message_text(raw))
    return model_type.model_validate(payload)


def _build_tree_prompt(paragraphs: list[ParagraphView]) -> str:
    """阶段一（树）prompt：识别每段论证节点 + 父子归属 + parent_index + WEIGHT_RUBRIC。

    与旧 ``_build_parse_prompt`` 的唯一区别是**移除摘要生成指令**——
    proposals-only 输出更小，大论文（paper_07 62 段）的树也装得进 8K 输出预算，
    摘要交由阶段二分块产出。
    """

    return (
        "你是论证结构解析器。下列文本已按段给出（形如 [paragraph_id] 文本）。"
        "识别每段内的论证节点及其父子归属，输出节点列表。\n"
        "规则：一节点不跨段（paragraph_id 取自其所在段）；parent_index 指向你输出列表"
        "中父节点的位置（根节点为 null）；argument_weight 按下方 rubric 赋值。\n\n"
        f"{WEIGHT_RUBRIC}\n\n"
        f"段落：\n{_format_paragraphs(paragraphs)}"
    )


def _build_summaries_prompt(batch: list[ParagraphView]) -> str:
    """阶段二（摘要）prompt：为 batch 内每个 [paragraph_id] 各产一句内容摘要。

    强调：batch 内每个 paragraph_id 恰一条摘要，不遗漏、不空——
    逐块产出（每块远低于输出预算）避免大论文顺序产摘要触顶截断。
    """

    return (
        "你是文档内容摘要器。下列文本已按段给出（形如 [paragraph_id] 文本）。"
        "为上述每一个 [paragraph_id] 各产出一句该段的内容摘要，"
        "不得遗漏任何一段、不得返回空摘要（数组逐元素必填）。\n\n"
        f"段落：\n{_format_paragraphs(batch)}"
    )


# --------------------------------------------------------------------------- #
# 信封 schema（扁平单 schema，provider 兼容）
# --------------------------------------------------------------------------- #


class _ParseTreeEnvelope(BaseModel):
    """阶段一解析树信封：仅包裹节点提议（无摘要字段），输出更小以适配大论文。

    与 ``ParseResult`` 的区别：去掉 ``paragraph_summaries`` / ``query_time_range``，
    让阶段一只产 proposals——树装得进 8K 输出预算（paper_07 62 段不再被摘要挤占）。
    """

    proposals: list[ParsedNodeProposal] = Field(default_factory=list)


class _SummariesEnvelope(BaseModel):
    """阶段二摘要信封：按 chunk 包裹段落摘要，逐段独立产出。

    与阶段一解耦——每块远低于输出预算，逐块重试瞬态抖动而不影响已建好的树。
    """

    summaries: list[ParagraphSummary] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# adapter（懒构建结构化链；构造期不触碰 provider 特性）
# --------------------------------------------------------------------------- #


class QwenParseLlmClient:
    """解析 LLM seam 的真实 adapter（``LlmClient`` Protocol 的第二 adapter）——两阶段解析。

    两阶段设计把树（proposals）与摘要（summaries）拆为两个 LLM 关注点：

    - **阶段一·树**：一次调用、所有段落同进——保留跨段父子链接（parent_index 可指向
      他段节点）；proposals-only 输出更小、大论文（paper_07 62 段）也装得进 8K 输出预算。
    - **阶段二·摘要**：按 ``summary_chunk_size`` 分块、逐块产出——每块远低于输出预算，
      逐块重试瞬态抖动（glitch）而不影响已建好的树。

    退化判定要求同时存在 main_claim 与 evidence 节点（真实多段论文二者皆有，否则重试）。
    全部尝试都退化（返回了 envelope 但缺节点）时返回最后一次诚实输出——
    parser / 测试看到诚实结果而非崩溃（contract 1 不抛）。
    但若每次尝试都抛异常（从未返回任何 envelope），则重新抛出最后一个异常——
    真实 provider 故障不被静默吞掉为空树，编排层的 ``_guarded`` 兜底会处理。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        method: str = "function_calling",
        max_attempts: int = 5,
        summary_chunk_size: int = 8,
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._max_attempts = max_attempts
        self._summary_chunk_size = summary_chunk_size
        self._tree_chain: Any = None
        self._summaries_chain: Any = None

    def _get_tree_chain(self) -> Any:
        if self._tree_chain is None:
            self._tree_chain = self._chat.with_structured_output(
                _ParseTreeEnvelope, method=self._method
            )
        return self._tree_chain

    def _get_summaries_chain(self) -> Any:
        if self._summaries_chain is None:
            self._summaries_chain = self._chat.with_structured_output(
                _SummariesEnvelope, method=self._method
            )
        return self._summaries_chain

    # ---- 阶段一：树（全局、重试韧性） ----

    def _invoke_tree(
        self, paragraphs: list[ParagraphView]
    ) -> tuple[_ParseTreeEnvelope | None, str | None, BaseException | None]:
        """单次调用树链；返回 (结果 | None, 退化原因 | None, 异常 | None)。

        只在拿到**非退化**的 ``_ParseTreeEnvelope`` 时返回非 None 结果。
        退化定义：抛异常、或非 ``_ParseTreeEnvelope``、或 proposals 为空、
        或无任何 proposal 的 ``argument_type == MAIN_CLAIM``、
        或无任何 proposal 的 ``argument_type == EVIDENCE``。
        """

        try:
            result = self._get_tree_chain().invoke(_build_tree_prompt(paragraphs))
        except BaseException as exc:  # noqa: BLE001 — 重新抛出由调用方裁决
            return None, f"invoke 抛异常: {type(exc).__name__}: {exc}", exc
        if not isinstance(result, _ParseTreeEnvelope):
            return (
                None,
                f"非 _ParseTreeEnvelope 返回: {type(result).__name__}",
                None,
            )
        if len(result.proposals) == 0:
            return result, "proposals 为空（零提议退化）", None
        if not any(
            p.argument_type == ArgumentType.MAIN_CLAIM for p in result.proposals
        ):
            return result, "无 main_claim 提议（退化）", None
        if not any(
            p.argument_type == ArgumentType.EVIDENCE for p in result.proposals
        ):
            return result, "无 evidence 提议（退化）", None
        return result, None, None

    def _parse_tree(
        self, paragraphs: list[ParagraphView]
    ) -> list[ParsedNodeProposal]:
        last_result: _ParseTreeEnvelope | None = None
        last_exc: BaseException | None = None
        for attempt in range(1, self._max_attempts + 1):
            result, reason, exc = self._invoke_tree(paragraphs)
            if exc is not None:
                last_exc = exc
                logger.warning(
                    "parse[tree] 尝试 %d/%d 失败（异常）: %s",
                    attempt,
                    self._max_attempts,
                    reason,
                )
                continue
            if result is None:
                # isinstance 失败（reason 已含类型信息），无 envelope 可保留。
                logger.warning(
                    "parse[tree] 尝试 %d/%d 退化: %s",
                    attempt,
                    self._max_attempts,
                    reason,
                )
                continue
            # 到此 result 是 _ParseTreeEnvelope（可能退化：缺 main_claim/evidence / 空）。
            last_result = result
            if reason is None:
                if attempt > 1:
                    logger.info(
                        "parse[tree] 在第 %d/%d 次尝试后成功",
                        attempt,
                        self._max_attempts,
                    )
                return result.proposals
            logger.warning(
                "parse[tree] 尝试 %d/%d 退化: %s", attempt, self._max_attempts, reason
            )
        if last_result is not None:
            # 全部尝试退化但至少拿到过 _ParseTreeEnvelope：返回最后一次诚实输出。
            return last_result.proposals
        if last_exc is not None:
            # 从未拿到 envelope 但至少抛过一次异常：重新抛出，交由 _guarded 兜底。
            raise last_exc
        # 从未拿到 envelope 也从未抛异常（纯 isinstance 失败）：空提议（诚实、不抛）。
        return []

    # ---- 阶段二：摘要（分块、逐块重试韧性） ----

    def _invoke_summaries(
        self, batch: list[ParagraphView]
    ) -> tuple[_SummariesEnvelope | None, str | None, BaseException | None]:
        """单次调用摘要链；返回 (结果 | None, 不完备原因 | None, 异常 | None)。

        不完备定义：抛异常、或非 ``_SummariesEnvelope``、或 batch 中任一
        ``paragraph_id`` 缺失于 ``result.summaries``、或任一返回摘要为空。
        """

        batch_ids = {p.paragraph_id for p in batch}
        try:
            result = self._get_summaries_chain().invoke(_build_summaries_prompt(batch))
        except BaseException as exc:  # noqa: BLE001 — 重新抛出由调用方裁决
            return None, f"invoke 抛异常: {type(exc).__name__}: {exc}", exc
        if not isinstance(result, _SummariesEnvelope):
            return (
                None,
                f"非 _SummariesEnvelope 返回: {type(result).__name__}",
                None,
            )
        got_ids = {s.paragraph_id for s in result.summaries}
        missing = batch_ids - got_ids
        if missing:
            return result, f"缺失摘要段落: {sorted(missing)[:5]}", None
        empty = [
            s.paragraph_id for s in result.summaries if not s.summary.strip()
        ]
        if empty:
            return result, f"空摘要段落: {empty[:5]}", None
        return result, None, None

    def _parse_summaries(
        self, paragraphs: list[ParagraphView]
    ) -> list[ParagraphSummary]:
        merged: list[ParagraphSummary] = []
        for chunk_idx, start in enumerate(
            range(0, len(paragraphs), self._summary_chunk_size)
        ):
            batch = paragraphs[start : start + self._summary_chunk_size]
            batch_ids = {p.paragraph_id for p in batch}
            best: list[ParagraphSummary] = []
            best_cov = -1
            for attempt in range(1, self._max_attempts + 1):
                result, reason, exc = self._invoke_summaries(batch)
                if exc is not None:
                    logger.warning(
                        "parse[summaries] 块 %d 尝试 %d/%d 失败（异常）: %s",
                        chunk_idx,
                        attempt,
                        self._max_attempts,
                        reason,
                    )
                    continue
                if result is None:
                    # isinstance 失败（reason 已含类型信息），无 summaries 可保留。
                    logger.warning(
                        "parse[summaries] 块 %d 尝试 %d/%d 不完备: %s",
                        chunk_idx,
                        attempt,
                        self._max_attempts,
                        reason,
                    )
                    continue
                if reason is None:
                    if attempt > 1:
                        logger.info(
                            "parse[summaries] 块 %d 在第 %d/%d 次尝试后成功",
                            chunk_idx,
                            attempt,
                            self._max_attempts,
                        )
                    best = result.summaries
                    break
                # 不完备：保留覆盖最多 batch 段落的尝试作为 best-effort。
                cov = sum(
                    1
                    for s in result.summaries
                    if s.paragraph_id in batch_ids and s.summary.strip()
                )
                if cov > best_cov:
                    best_cov = cov
                    best = result.summaries
                logger.warning(
                    "parse[summaries] 块 %d 尝试 %d/%d 不完备: %s",
                    chunk_idx,
                    attempt,
                    self._max_attempts,
                    reason,
                )
            # 兜底：LLM 漏填 / 返空摘要素落（如纯标题段「# 标题」LLM 拒摘要）→ 用该段
            # 自身文本（去换行、截断 80 字）补非空摘要。摘要素自段落原文、非 LLM 虚构，
            # 使下游 paragraph_summaries 对每个喂入段全覆盖（契约 7 确定性、不弱化）。
            best_by_id: dict[str, str] = {s.paragraph_id: s.summary for s in best}
            for v in batch:
                if (best_by_id.get(v.paragraph_id) or "").strip():
                    continue
                snippet = v.text.strip().replace("\n", " ")[:80] or v.paragraph_id
                best_by_id[v.paragraph_id] = snippet
            merged.extend(
                ParagraphSummary(paragraph_id=v.paragraph_id, summary=best_by_id[v.paragraph_id])
                for v in batch
            )
        return merged

    def parse(self, paragraphs: list[ParagraphView]) -> ParseResult:
        proposals = self._parse_tree(paragraphs)
        summaries = self._parse_summaries(paragraphs)
        return ParseResult(proposals=proposals, paragraph_summaries=summaries)


def _format_hypotheses(hypotheses: dict[str, list[Hypothesis]]) -> str:
    if not hypotheses:
        return "（暂无假设）"
    lines = []
    for arg_id, hyps in hypotheses.items():
        for h in hyps:
            lines.append(
                f"- [假设 {h.hypothesis_id}] 归属节点 {arg_id} | "
                f"关系 {h.relation.value}\n  {h.text}"
            )
    return "\n".join(lines)


def _format_citations(citations: dict[str, list[Source]]) -> str:
    if not citations:
        return "（暂无检索素材）"
    lines = []
    for key, sources in citations.items():
        for o in sources:
            locator = f" | locator={o.locator}" if o.locator else ""
            lines.append(
                f"- [素材 key={key} | citation_id={o.source_id} | "
                f"{o.kind.value} | {o.origin}{locator}] "
                f"{o.title or ''}\n  {o.snippet}"
            )
    return "\n".join(lines)


def _build_judgment_prompt(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    citations: dict[str, list[Source]],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
) -> str:
    """构造裁决 prompt（PRD §7 输入压缩铁律）。

    T-02：按段聚合节点——遍历 ``paragraph_list``，每段 ``original_content`` 出现一次、
    段内节点只列 ``argument_id`` / ``argument_type``（不再逐节点 ``Argument.content``）。
    只喂段原文 + 假说 ``text`` + citation 片段 + 运行背景（session_context /
    query_time_range）；**不回灌** status/argument_weight/parent_id/children_ids/issue_tags/
    merge_decision——这些由 :func:`agents.judgment.judge_and_adjudicate` 在调用前后管理。
    """

    by_id = {a.argument_id: a for a in argument_tree}
    para_lines: list[str] = []
    for record in paragraph_list:
        node_line = ", ".join(
            f"[节点 {aid} | type={by_id[aid].argument_type.value}]"
            for aid in record.argument_tree_ids
            if aid in by_id
        ) or "（无）"
        original_block = record.original_content or "（无）"
        para_lines.append(
            f"- [段落 {record.paragraph_id}]\n  原文：{original_block}\n  节点：{node_line}"
        )
    args_block = "\n".join(para_lines) or "（无）"
    return (
        "你是论证裁决器。据检索素材对覆盖范围内（main_claim / sub_claim / evidence）的节点"
        "判 per-argument 终态（credible / doubtful / error），并对各假设判终态"
        "（supported / doubtful / refuted）。未覆盖节点（qualification / 影子）不判。"
        "无据可判者可省略（不列入 verdicts 即视为未裁决）。\n\n"
        "约束优先级：事实与数据硬约束 > 证据及保护约束 > 已核验裁决 > user_prompt > "
        "默认编辑偏好。user_prompt 只影响相关性，不构成证据。\n\n"
        f"段落：\n{args_block}\n\n"
        f"假设：\n{_format_hypotheses(hypotheses)}\n\n"
        f"检索素材：\n{_format_citations(citations)}\n\n"
        f"运行背景：current_time={session_context.current_time.isoformat()}"
        f"、user_prompt={session_context.user_prompt or '（无）'}"
        f"、时间窗={query_time_range.start}~{query_time_range.end}"
    )


class QwenJudgmentLlmClient:
    """裁决 LLM seam 的真实 adapter（``JudgmentLlmClient`` Protocol 的第二 adapter）。

    五合一：吃 citations 判 per-argument / per-hypothesis 终态。``JudgmentResult``
    本即扁平信封（``argument_verdicts`` + ``hypothesis_verdicts`` 两 list、无判别联合），
    故直接用 contract schema 经 ``with_structured_output`` 绑定、无需额外信封映射（与
    :class:`QwenParseLlmClient` 同形）。输入压缩铁律见 :func:`_build_judgment_prompt`。
    """

    def __init__(
        self, chat_model: BaseChatModel, *, method: str = "function_calling"
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._chain: Any = None

    def _get_chain(self) -> Any:
        if self._chain is None:
            self._chain = self._chat.with_structured_output(
                JudgmentResult, method=self._method
            )
        return self._chain

    def judge(
        self,
        argument_tree: list[Argument],
        hypotheses: dict[str, list[Hypothesis]],
        citations: dict[str, list[Source]],
        paragraph_list: list[ParagraphRecord],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> JudgmentResult:
        result = self._get_chain().invoke(
            _build_judgment_prompt(
                argument_tree,
                hypotheses,
                citations,
                paragraph_list,
                session_context,
                query_time_range,
            )
        )
        # qwen-max with function_calling 有时返 dict / AIMessage 而非 JudgmentResult 实例
        # (与 parse_tree 同病:大模型在 structured output 上不可靠)。
        # 防御性 coerce:dict → model_validate;其他 → 空裁决(全 KEEP → 未触达 → 逐字节忠实)。
        if isinstance(result, JudgmentResult):
            return result
        if isinstance(result, dict):
            try:
                return JudgmentResult.model_validate(result)
            except Exception:
                pass
        return JudgmentResult()


# --------------------------------------------------------------------------- #
# 重写提议 seam
# --------------------------------------------------------------------------- #


def _is_direct_rewrite_plan_for_prompt(plan: ParagraphRewritePlan | None) -> bool:
    if plan is None:
        return False
    actions = {value.value for value in SearchRewriteType}
    return any(unit.selected_action in actions for unit in plan.action_units) or any(
        action in actions for action in plan.selected_actions.values()
    )


def _build_direct_rewrite_prompt(
    paragraph_id: str,
    original_content: str,
    citations: list[Source],
    rewrite_plan: ParagraphRewritePlan,
) -> str:
    """Compact full-paragraph writer used only when exact-target execution cannot run."""

    units = [
        {
            "item_id": unit.item_id,
            "target_text": unit.target_text,
            "selected_action": unit.selected_action,
            "rewrite_instruction": unit.rewrite_instruction,
            "replacement_fact": unit.replacement_fact,
            "allowed_assertions": unit.allowed_assertions,
            "forbidden_assertions": unit.forbidden_assertions,
            "source_ids": unit.supporting_citation_ids[:3],
        }
        for unit in rewrite_plan.action_units
    ]
    source_rows = []
    for source in citations[:3]:
        summary = re.sub(r"\s+", " ", source.snippet).strip()[:700]
        source_rows.append(
            f"- source_id={source.source_id}; title={source.title or ''}; "
            f"url={source.locator or ''}; summary={summary}"
        )
    sources = "\n".join(source_rows) or "（无合格外部来源）"
    instructions = " ".join(
        unit.rewrite_instruction or unit.selected_action for unit in rewrite_plan.action_units
    )
    explicit_expand = bool(re.search(r"(?:扩写|扩展|补充|增补|增加)", instructions))
    explicit_compress = bool(re.search(r"(?:压缩|精简|删去|删除|合并重复)", instructions))
    max_ratio = 1.80 if explicit_expand else 1.50
    min_ratio = 0.60 if explicit_compress else 0.70
    return (
        "你是 AI Search Direct 的 Action Rewrite 执行器。Unified Judgment 已完成，"
        "不得重新判断、重新搜索或选择其他动作。请返回完整修订段落。\n"
        "硬约束：\n"
        "1. 仅执行 action_units；未命中的句子尽量逐字保留。\n"
        "2. 标题、Markdown结构、列表项目、课程名、技术名、政策名、数字、单位和配置值必须保留，"
        "除非 FACT_CORRECTION/FACT_UPDATE 明确授权替换。\n"
        f"3. 新段落正文长度必须在原文的 {min_ratio:.0%}～{max_ratio:.0%}；"
        "不得把搜索摘要改写成长篇教材、案例或宣传内容。\n"
        "4. 每个事实补充最多落实一项与目标句直接相关的信息；禁止跨专业、跨层次、跨地区外推。"
        "外部院校、地区或项目的案例只能写成可参考的外部实践；其程序须以本校现行制度为准，"
        "其比例、门槛、学分、学时或成效不得变成本地既有事实或强制指标。国家材料只能表述为"
        "国家层面要求，不得推断为本地政策或已落实事实。\n"
        "5. 正文禁止输出 [[source_id]]、webbody、bocha-ai、URL、source_id、candidate_id。"
        "来源由系统结构化挂载。\n"
        "6. 没有安全且可见的动作时返回空 rewritten_text，不得用同义词替换冒充修订。\n"
        f"paragraph_id={paragraph_id}\n"
        f"action_units={json.dumps(units, ensure_ascii=False)}\n"
        f"admitted_sources=\n{sources}\n\n"
        f"段落原文：\n{original_content}\n"
    )


def _build_rewrite_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    arguments: list[Argument],
    citations: list[Source],
    session_context: SessionContext,
    query_time_range: TimeRange,
    prev_paragraph_text: str | None = None,
    decision_reasons: dict[str, str] | None = None,
    rewrite_plan: ParagraphRewritePlan | None = None,
) -> str:
    """构造重写提议 prompt（PRD §7 输入压缩铁律 + S4 输入 state 适配）。

    T-02：段原文改取 ``paragraph_list.original_content``（每段一份），prompt 按段聚合——
    段原文出现一次、节点只列 ``argument_id`` / ``argument_type``（不再逐节点拷 ``content``）。
    只喂段落摘要 + 段原文 + 段内 argument ``argument_type`` + 段内假说 ``text`` /
    ``relation`` + citation 片段 + 运行背景（session_context / query_time_range）；**不回灌**
    ``status`` / ``argument_weight`` / ``parent_id`` / ``children_ids`` / ``issue_tags`` /
    ``merge_decision``——这些不进 prompt（rewrite_loop 与 argument 状态解耦）。

    S4 输入 state 适配（Writer 风格写作映射 → HypoArgus 已产模型）：
    - **标记核心**：citation 块呈现 ``Source.source_id`` 作标记 id、指示产出文本内嵌
      ``[[source_id]]``（仅池内 id、禁杜撰/篡改）。``source_id`` 绑定 ``Source.source_id``
      （确定性、稳定），标记经主图纯字符串透传流进 ``final_document``，可见 ``[n]`` 与
      ``reference_list`` 装配是下游职责（不在本 adapter）。
    - **snippet 摘录**：citation 用 ``Source.snippet`` 作摘录/提示；HypoArgus ``Source`` 无
      ``formatted_text`` / ``link`` / ``summary`` / ``verbatim_excerpt``，本 prompt 直接从
      ``Source`` 字段构造、不要求主图新增 bibliographic 字段。
    - **链式承接（tier 链式）**：``prev_paragraph_text`` 非空时织入承接块（上一段在终稿里的
      真实文本），保证逐段连贯与层次口径延续；为 ``None``（首触达段前无可承接段）时省略。
    - **tier 忠实**：tier 不经 seam 显式传入——其源为 ``original_content``（原文段落已具象
      本科/高职的章型与编号范式），prompt 指示忠实于原文既有层次结构（重写保真、非从零强制）。
    """

    if _is_direct_rewrite_plan_for_prompt(rewrite_plan):
        assert rewrite_plan is not None
        return _build_direct_rewrite_prompt(
            paragraph_id,
            original_content,
            citations,
            rewrite_plan,
        )

    args_block = "\n".join(
        f"- [节点 {a.argument_id} | type={a.argument_type.value}]"
        for a in arguments
    ) or "（无）"
    # Do not expose every generated hypothesis to the writer.  The structured
    # rewrite plan is the sole authority: supported/conflict rows may be shown
    # with their exact evidence boundary; inconclusive rows are reduced to a
    # cautious direction; refuted rows remain only in forbidden assertions.
    hypothesis_lines: list[str] = []
    if rewrite_plan is not None:
        for row in rewrite_plan.reverse_decisions:
            item_id = str(row.get("item_id") or "")
            target = str(row.get("target_text") or "").strip()
            action = str(row.get("selected_action") or "").strip()
            rewrite_instruction = str(
                row.get("rewrite_instruction") or ""
            ).strip()
            replacement_fact = str(row.get("replacement_fact") or "").strip()
            requirement = str(row.get("evidence_requirement") or "").strip()
            verdict = str(row.get("effective_verdict") or "NO_EVIDENCE").upper()
            reason = str(row.get("reason") or "").strip()
            if verdict == "SUPPORTED" and action:
                evidence_role = str(row.get("evidence_role") or "").upper()
                judgment_mode = str(row.get("judgment_mode") or "").upper()
                if evidence_role == "RATIONALE_SUPPORT" or judgment_mode == "RECOMMENDATION_RATIONALE":
                    line = (
                        f"- [执行动作 {item_id} | SUPPORTED_RATIONALE] {action}"
                        "\n  约束：只能写成建议评估/可考虑，不得写成已经增加、已经实施或已经完成。"
                    )
                else:
                    line = f"- [执行动作 {item_id} | SUPPORTED] {action}"
                if target:
                    line += f"\n  已核验假说：{target}"
            elif verdict == "CONFLICT" and action:
                line = f"- [执行动作 {item_id} | CONFLICT] {action}"
                if target:
                    line += f"\n  存在分歧的假说：{target}"
            elif verdict == "INCONCLUSIVE" and action:
                allowed_citations = [
                    str(value)
                    for value in row.get("allowed_citation_ids", [])
                    if str(value)
                ]
                line = f"- [执行动作 {item_id} | INCONCLUSIVE] {action}"
                if target:
                    line += f"\n  待限定原文主张：{target}"
                if allowed_citations:
                    line += (
                        "\n  已准入局部证据："
                        + "、".join(allowed_citations)
                        + "\n  约束：整体假说仍未完全证实；但可把引用正文直接支持的"
                        "局部事实写入对应句并紧邻标注 Citation，或依据反驳证据删除/"
                        "纠正原文中的错误局部命题。不得把局部证据外推为当前学校已实施、"
                        "已达成或必须执行整个建议。"
                    )
                else:
                    line += (
                        "\n  约束：不得采用未证实假说，只能处理上述原文主张的"
                        "确定性或口径，不得新增外部事实。"
                    )
            else:
                continue
            if rewrite_instruction:
                line += f"\n  执行指令：{rewrite_instruction}"
            if replacement_fact:
                line += f"\n  必须落实的新事实：{replacement_fact}"
            if requirement:
                line += f"\n  证据要求：{requirement}"
            if reason:
                line += f"\n  裁决理由：{reason}"
            hypothesis_lines.append(line)
    hyp_block = "\n".join(hypothesis_lines) or "（无可写入假设；被反驳或未准入内容仅见禁止边界）"
    cit_block = (
        "\n".join(
            f"- [标记 id={o.source_id} | {o.kind.value} | {o.origin}] "
            f"{o.title or ''}\n  {o.snippet}"
            for o in citations
        )
        or "（无）"
    )
    summary_block = (
        f"段落摘要：\n{paragraph_summary}" if paragraph_summary else "段落摘要：（无）"
    )
    original_block = (
        f"段落原文：\n{original_content}" if original_content else "段落原文：（无）"
    )
    prev_block = ""
    if prev_paragraph_text:
        prev_block = (
            f"\n上一段终稿文本（承上启下衔接，本章开头不得加独立前言段，"
            f"以公文短语织入正文首句）：{prev_paragraph_text}\n"
        )
    plan_block = (
        json.dumps(
            rewrite_plan.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        )
        if rewrite_plan is not None
        else "（兼容调用：未提供结构化改写计划）"
    )
    retry_block = ""
    if rewrite_plan is not None and rewrite_plan.retry_candidate:
        retry_block = (
            "\n上一轮候选文本（仅用于定点修复，不得照搬其中的错误）：\n"
            f"{rewrite_plan.retry_candidate}\n"
            "上一轮质量违规："
            + "、".join(rewrite_plan.retry_violations or ["UNKNOWN_QUALITY_FAILURE"])
            + "\n修复原则：缺失事实从段落原文逐字恢复；Citation错配时删除错误新增断言及标记；"
            "不得换成另一条未经证实的政策或事实。\n"
        )
    return (
        "你是论证公文修订器。证据裁决已经完成；裁决决定改写力度和边界，不决定是否允许修改。"
        "请严格执行下方结构化改写计划，产出非空的完整修订段落。\n"
        "写作约束：\n"
        "- 替换单位是完整 paragraph_id：只修改诊断涉及的句子，未涉及部分尽量逐字保留；"
        "必须原样保留标题、图片 Markdown、表格行数与结构、列表编号、脚注和原始换行，禁止删除章节标题；\n"
        "- FORWARD_ORIGINAL_CLAIM 是原文主张：SUPPORTED 可保留并增强；REFUTED 必须纠错、"
        "删除或弱化；CONFLICT 改为条件化/分情况/并列观点；INCONCLUSIVE 只能降低确定性、"
        "删除无证据强归因或做编辑优化。\n"
        "- REVERSE_REVISION_HYPOTHESIS 是修订建议：SUPPORTED 可采用；REFUTED 不得采用，"
        "只作为负向约束；CONFLICT 仅部分或条件化采用；INCONCLUSIVE 不等于无证据："
        "若该 item 的 allowed_citation_ids 非空，可写入这些引用直接支持的局部事实或"
        "理由并逐句标注，但不得宣称整个假说已证实；若为空，则只能做原文封闭式审慎编辑。\n"
        "- 同一段落的兼容动作必须合并为一版文本。allowed_assertions 是可写边界，"
        "forbidden_assertions 与 rejected_hypothesis_ids 是硬禁止项。claim_evidence_map 按item_id"
        "绑定主张与允许Citation，任何新增断言只能使用其对应item允许的source_id，禁止在段落来源池中交叉取用。\n"
        "- RATIONALE_SUPPORT / RECOMMENDATION_RATIONALE 只能支持修订建议的理由，不能证明当前课程已经设置、增加或实施该内容；此类内容只能写成‘建议评估/可考虑’，且不得改写为既成事实。"
        "- paragraph_role 是段落业务角色：METADATA只能格式校正，禁止追加课程、政策或论证内容；"
        "TABLE必须保持行列、数值和项目集合，并保持每个Markdown表格物理行仍为单行，"
        "单元格内原有 `<br>` 数量不得改变，禁止把 `<br>` 替换为普通换行；"
        "COURSE_DESCRIPTION不得跨课程引入内容，必须保留共建企业、典型任务、教学内容等"
        "字段及其先后顺序，并逐字保留原文中的技术名词、产品名、缩写和证书名；"
        "GRADUATION_REQUIREMENT必须逐项保留条件、数字与证书名称。\n"
        "- protected_assertions 是由原文表格、上下文或文内计算验证的事实；必须完整保留其"
        "主体、关系、数字、单位和范围，不得删除、弱化或改写成模糊说法。\n"
        "- EDITORIAL_REWRITE 只做长句拆分、重复压缩、结构调整、术语统一、逻辑衔接、"
        "表达清晰化和绝对化措辞弱化；不得新增任何原文没有的事实、课程内容、技术实体、"
        "教师或基地条件、实施建议、因果关系、培养效果、行业价值判断。即使使用“可考虑、"
        "可能、有助于、尚待论证”等审慎措辞，也仍属于新增断言，禁止写入；assertions_added"
        " 必须为空。\n"
        "- EDITORIAL_REWRITE 的合格输出必须形成可审计的结构改进：NARRATIVE 将三个以上并列要求拆成完整句或项目；COURSE_DESCRIPTION 保留原字段和顺序，将典型任务、教学内容、能力要求分成至少两个清晰层次；TABLE 表体逐字节不动，仅将表后多个指标拆成独立说明。仅增加‘包括/课程要求/本表用于’，仅替换分号与句号，或只增加一处换行，均视为无效输出。\n"
        "- 保持正式教务公文文体，禁止新增‘我们/我们的/他们/学生们/毕业后，他们/致力于/旨在培养出’等口语化或宣传化表达；不得拆开中文专名，不得删除‘坚定理想信念、社会使命感、自觉遵守、较复杂、直接参与、完整、唯一’等要求、程度或范围限定词，也不得把‘产教孪生、厂中校模式’等具体机制替换为更宽泛概念。"
        "- 不得仅在原文前添加“具体而言/同时/此外/总体而言”，不得仅追加“沿用原有口径/"
        "进一步梳理”等泛化说明来冒充重写。除证据纠错外，至少完成一项可核验的实质编辑："
        "拆分过长句、合并重复表达、重组并列层次、修正指代或统一术语。若没有可执行机会，"
        "返回空文本，由质量门禁决定是否跳过。\n"
        "- 证据型改写的每条新增外部主张必须分别映射真实 Citation；Citation 必须与主张的"
        "主体、对象、关系、范围一致，不得从单一企业外推其他企业或学校要求，也不得用普通"
        "技术文章证明“官方推荐”或“最新行业标准”。技术介绍、厂商产品说明、培训机构课程宣传和就业岗位列表只能作为背景，不能单独支持‘本专业应增加某课程/技术’；修订建议的Citation必须明确涉及课程、教学、人才培养、专业标准、岗位能力或已识别的能力缺口。政策中的“应达到”只能证明规范要求，"
        "不能证明本专业“已经达到”；其他学校“达到100%”也不能证明当前学校达到100%。"
        "原文内部统计事实应原样保留且通常不附外部Citation。无Citation时，重写后的每个"
        "内容句都必须能够在段落原文中找到直接对应的信息，不得添加总结性效果句。\n"
        "- 忠实于段落原文 ``段落原文`` 既有的层次与章型结构（本科/高职的章型术语、编号范式、"
        "表格与密集长段口径），重写保真而非从零强制 tier 结构；\n"
        "- 支撑论点 / 数据 / 结论的句子须内嵌 `[[source_id]]` 中性双括号标记（内为下方"
        "「检索素材」给出的 ``标记 id``），把标记放在支撑对应论点的句子处；多论据可并列叠加"
        "（如 `[[id1]][[id2]]`），同一素材复用同 id；仅可使用下方已给定的池内 ``标记 id``，"
        "禁止新增 / 篡改 / 杜撰引用；不自行生成可见 ``[n]`` 序号。\n\n"
        f"[段落 {paragraph_id}]\n{summary_block}\n\n{original_block}\n\n"
        f"结构化改写计划：\n{plan_block}\n{retry_block}\n"
        f"节点：\n{args_block}\n\n假设：\n{hyp_block}\n\n"
        f"检索素材：\n{cit_block}{prev_block}\n\n"
        f"运行背景：current_time={session_context.current_time.isoformat()}"
        f"、user_prompt={session_context.user_prompt or '（无）'}"
        f"、时间窗={query_time_range.start}~{query_time_range.end}"
    )


REWRITE_SYSTEM_INSTRUCTIONS = """\
你是教务公文重写子智能体，对既有「人才培养方案」类公文的单个段落做风格忠实重写（非从零展开）。
你必须严格遵循下方「风格指南」：公文范式、对应层次（本科/高职）的子风格、术语与 _Avoid_、boilerplate、few-shot 范例章。
机械规则（中文数字编号、禁讲客体、意识形态逐字与归位、引用查臆造等）由 linter 兜底；下方只列风格指南散文未覆盖、模型须主动遵守的写作约束。

1. 重写保真：替换单位是完整 paragraph_id，只修改诊断涉及的句子，未涉及部分尽量逐字保留；原样保留标题、图片 Markdown、表格行数与结构、列表编号、脚注和原始换行，禁止删除章节标题。忠实于「段落原文」既有的层次与章型结构（本科/高职的章型术语、编号范式、表格与密集长段口径），重写而非从零强制 tier 结构——原文是表则保表、是密集长段则保密集长段、是子节序号则保子节序号，不得把长段拆成无序 bullet、亦不得把表压成散文。
   Markdown表格中的每个物理行必须保持为单行，原有 `<br>` 分隔符数量不得改变；课程条目必须保留共建企业、典型任务、教学内容等字段及其顺序，并逐字保留技术名词、产品名、缩写和证书名。
2. 衔接与开篇：经 ``prev_paragraph_text`` 与上一段衔接；段开头不加独立前言段、不加「如下表所示」式导引句——以公文短语织入正文首句，禁讲客体（无「我们」「接下来」等）。
3. 章型细结构（风格指南散文未细化、且 linter 不强制、模型易漂移者，重写时须忠实保留原文已有的细结构）：
   - 本科「培养目标与培养规格」合章的 `### （二）培养规格` = `#### 1.思政要求` `#### 2.素质要求` `#### 3.知识要求` `#### 4.能力要求` 四子节（思政独立成项）；`#### 1.思政要求` = **密集长段**（boilerplate 政治理论串整段论述，逐字串织入正文长句，不以 `1)2)3)` 编号条目拆散、亦不以无序 bullet 替）；`#### 4.能力要求` = `|职业能力|职业能力解构|` 式表（思政素质/通用基础/专业核心能力合并入表综合解构，多值单元格 `<br>` 编号密集列表）；素质/知识子节以密集长段或 `1)xxx<br>2)xxx` 编号条目展开。**本科培养规格不用无序 bullet 列表**（bullet 是高职合章口径）。
   - 高职「培养目标与培养规格」合章的 `### （二）培养规格` = `#### 1.素质` `#### 2.知识` `#### 3.能力` 三子节（思政并入素质、不设独立思政子项），各以无序密集 bullet 列表（`- xxx；`）展开，不以表格压缩、不以 `1)2)` 有序编号列表精简、不以叙述段替。
   - 独立「培养规格」章（无培养目标子节，不分本/高职）按黄金章型用单一指标表呈现，不适用上述列表/分节约束、须含表。
   - 课程设置章：课程设置列表用 `1.`/`（1）` 中文数字分点结构（公共课程/专业课程 → 通识必修/通识选修等），不以简略表替；学时学分总表用 markdown 表；专业核心课程教学内容与要求用 `#### N 课程名` 条目式（每条含共建企业/典型工作任务/教学内容等结构化散文，不以表替）；通识必修思政课须列课程全名逐字串（「习近平新时代中国特色社会主义思想概论」「思想道德与法治」「马克思主义基本原理」等），不以「思政类」「思政课程」等概括。
4. 各段禁 AI 空泛总结词（「旨在构建」「确保符合」「致力于」「助力」等），公文用密集列举与事实陈述。
   同时禁止只添加「具体而言」「同时」「此外」「总体而言」或泛化注释来形成表面差异；
   无Citation的编辑改写不得新增原文没有的教师/基地条件、技术实体、课程建议、因果效果、行业价值判断；使用“可考虑、可能、有助于、尚待论证”等审慎措辞也不能豁免。
   改写必须完成句法拆分、冗余压缩、并列结构重组、术语统一、事实纠错或证据增强中的至少一项。
5. 引用标注（仅当传入了检索素材池时）：支撑论点/数据/观点/结论的句子须附 `[[source_id]]` 内联标记（中性双括号、内为池中稳定 ``source_id``），把标记放在支撑对应论点的句子处；多论据可并列叠加 `[[id1]][[id2]]`，同一素材复用同 id；仅可使用池内 ``source_id``，禁止新增/篡改/编造引用；不自行生成可见 `[n]` 序号（由下游装配）。

输出字段（按提供的结构化 schema 给定，按字段填，不要再输出 JSON 文本）：
- revised_text / rewritten_text：两者填写相同的非空完整替换段落。
- change_summary：简述纠错、增强、平衡、审慎或编辑动作。
- rewrite_mode：使用结构化计划中的 primary_mode。
- used_citation_ids：仅列实际写入正文的 source_id；无证据的编辑改写必须为空。
- rejected_suggestions：列出未采纳的反向假说。
- confidence：对本次改写边界执行正确性的置信度。
- assertions_added：列出相对原文新增的断言；没有则为空。
- assertion_citation_map：每条新增事实断言必须映射到真实 source_id；编辑性改写不得新增事实。
"""

REWRITE_COMPACT_RETRY_INSTRUCTIONS = """\
你是人才培养方案段落修订器。上一轮为空、无实质变化或未通过质量校验，请只返回一版完整、
非空且有实质文字变化的 revised_text/rewritten_text。
硬约束：
1. 原样保留标题、表格、列表、图片及 protected_assertions 中的主体、关系、数字和单位；
2. EDITORIAL_REWRITE 不得新增事实、数字、机构、政策、标准或 Citation，assertions_added 为空；
3. 证据型新增外部主张必须逐条使用真实 [[source_id]]，且主体、对象、关系、范围与引文一致；
4. 不确定内容降级为审慎表述；不得伪造证据；
5. assertions_added 与 assertion_citation_map 必须如实填写。
6. 禁止以添加“具体而言/同时/此外”或通用说明作为唯一变化；至少完成一项实质句法或语义编辑。
7. 对 PROTECTED_ASSERTION_DROPPED / ORIGINAL_NUMERIC_FACT_DROPPED，必须从原文恢复全部数字、单位与对应指标；
8. 对 CITATION_CLAIM_MISMATCH，删除不受支持的新增断言和错误Citation。政策要求、其他学校案例不得证明当前专业已实现的结果；
9. 对表格或列表，只改表外说明或单元格内措辞，禁止减少行、列、编号与事实项。
10. 对 EDITORIAL_NOVEL_ASSERTION / NOVEL_ASSERTION_WITHOUT_CITATION，必须删除所有原文中
    不存在的新教师、新基地、新技术、新课程内容、新建议、新因果关系、新培养效果和行业价值判断；
    “可考虑/可能/有助于/尚待论证”不能作为保留新增内容的理由。
11. 对 REWRITE_CHANGED_TABLE_CELL_BREAKS / REWRITE_BROKEN_TABLE_ROW，恢复原表每个物理行与
    `<br>` 分隔，不得在表格单元格内插入普通换行。
12. 对 ORIGINAL_TECHNICAL_TERM_DROPPED / REWRITE_CHANGED_COURSE_FIELD_STRUCTURE，逐字恢复
    原文技术名词、缩写、共建企业、典型任务和教学内容字段，不得合并或调换字段。
13. 对 FORMAL_STYLE_VIOLATION / BROKEN_CJK_TOKEN_SPACING / ORIGINAL_DOMAIN_TERM_DROPPED /
    SEMANTIC_INTENSITY_CHANGED，恢复正式公文语气、中文专名、具体机制及程度范围限定词。
14. RATIONALE_SUPPORT 只能写成建议，禁止写成课程‘已增加/已设置/已实施’。
15. 对 EVIDENCE_REWRITE_WITHOUT_EVIDENCE_DELTA，不得只给原文已有句子挂 Citation；
    必须从准入引文中提取一条与目标命题直接相关的新局部事实、必要性理由或适用边界，
    写入对应句并紧邻标注 [[source_id]]。若素材不能提供这种证据增量，则返回空文本。
"""


REWRITE_ACTION_ONLY_RETRY_INSTRUCTIONS = """\
你是裁决动作执行器。前一候选未形成合格重写，本轮只执行结构化改写计划中的一条主 Hypothesis 动作。
必须定位 reverse_decisions 中 target_text 对应的原文句子并产生可见、实质且最小化的文本变化：
- SUPPORTED：保留事实边界，并把真实准入 Citation 紧贴到受支持的对应句；证据给出时间、范围或口径时按证据限定。
- REFUTED：仅按反驳证据纠正 target_text 对应主张，不改动无关句。
- CONFLICT：把 target_text 改为分条件、分口径或存在差异的平衡表述，并保留正反 Citation。
- INCONCLUSIVE：不得采用未证实新事实；必须把 target_text 中的实际成效、强归因、绝对化或无口径结论改为计划性、规范性、限定性或待核验表述。
禁止原样返回段落，禁止只加连接词或通用说明。未触及内容逐字保留；标题、表格、列表、数字、技术名词及 Markdown 结构必须完整保留。
输出仍须满足结构化 schema。
"""

_AUDIT_TAG = "【引用自审】"

_REWRITE_AUDIT_INSTRUCTIONS = """\
你是引用质检自审员，只做一件事：判断下面重写段是否存在「源自某条检索素材原文（改写或照搬）
却未挂对应 [[source_id]] 标记」之处。这是改写型「派生未标」自审——照抄型已由结构 lint 就地拦住，
不必再报照抄。

判定准则：
- 仅当重写段某处确系源自某条素材的原文（改写或照搬）且该处无对应 [[source_id]] 标记时方报违规。
- 不报「池内某条素材未被使用」——不使用某条引用不违规。
- 无违规时返回空数组，不要臆造违规。
"""


def _thinking_extra_body(enable_thinking: bool, thinking_budget: int | None) -> dict[str, Any] | None:
    """qwen3 thinking 经 OpenAI-compatible ``extra_body`` 注入（DashScope 透传）。

    qwen-max 非 thinking 模型，此旋钮为质量逃生舱（ADR-0006 唯一刻意分歧）。关（默认）时返回
    ``None``，链路与主智能体 factory 完全一致——draft 链 thinking 恒关，不付 thinking 延迟税。
    """

    if not enable_thinking:
        return None
    body: dict[str, Any] = {"enable_thinking": True}
    if thinking_budget is not None:
        body["thinking_budget"] = thinking_budget
    return body


def _infer_tier(original_content: str) -> str:
    """从段原文启发式继承 tier（本科/高职）——不经 seam 显式传入、不动主图。

    rewrite_loop 不从主图引 tier 字段（PRD：tier 经 ``original_content`` 继承 + 链式传播）。
    原文含高职/专科/基本修业年限标记 → 高职；否则默认本科（本科为人才培养方案常见口径）。
    tier 仅喂 linter 的 tier 门控规则（political_theory / affective）；推断不准只致漏报
    （不致假阳），意识形态逐字由 prompt + audit + rubric 兜底。
    """

    if (
        "高职" in original_content
        or "专科" in original_content
        or "基本修业年限" in original_content
    ):
        return "高职"
    return "本科"


def _build_rewrite_draft_prompt(
    inp: RewriteLoopInput,
    style_guide_prose: str,
    *,
    revise_violations: list[Violation] | None = None,
) -> str:
    """draft / revise 共用 prompt 串（system 指令 + 风格指南散文 + 段上下文 + 违规附录）。

    单串 invoke（非 ``[SystemMessage, HumanMessage]``）：``with_structured_output().invoke(str)``
    把串作 HumanMessage，经 ``config={"callbacks":...}`` 透传 langfuse。``revise_violations`` 置位
    时切修正口径（含违规清单），不回灌上一稿正文——违规 message 已含规则名与片段，足供定位规避。
    """

    base = _build_rewrite_prompt(
        inp.paragraph_id,
        inp.paragraph_summary,
        inp.original_content,
        inp.arguments,
        inp.citations,
        inp.session_context,
        inp.query_time_range,
        inp.prev_paragraph_text,
        inp.decision_reasons,
        inp.rewrite_plan,
    )
    suffix = ""
    if revise_violations:
        vlist = "\n".join(f"- [{v.rule}] {v.message}" for v in revise_violations)
        suffix = (
            "\n\n上一轮产出检出以下违规，请在重写该段时全部规避：\n"
            f"{vlist}\n"
        )
    if inp.rewrite_plan is not None and inp.rewrite_plan.prompt_variant == "COMPACT_RETRY":
        return f"{REWRITE_COMPACT_RETRY_INSTRUCTIONS}\n\n{base}{suffix}"
    if inp.rewrite_plan is not None and inp.rewrite_plan.prompt_variant == "ACTION_ONLY_RETRY":
        return f"{REWRITE_ACTION_ONLY_RETRY_INSTRUCTIONS}\n\n{base}{suffix}"
    return (
        f"{REWRITE_SYSTEM_INSTRUCTIONS}\n\n### 风格指南\n{style_guide_prose}\n\n{base}{suffix}"
    )


def _build_direct_judgment_action_prompt(
    paragraph_id: str,
    original_content: str,
    citations: list[Source],
    rewrite_plan: ParagraphRewritePlan,
) -> str:
    unit = rewrite_plan.action_units[0]
    target = unit.target_text.strip()
    target_index = original_content.find(target) if target else -1
    if target_index >= 0:
        radius = 1200
        local_context = original_content[
            max(0, target_index - radius): min(
                len(original_content), target_index + len(target) + radius
            )
        ]
    else:
        local_context = original_content[:2600]
    compact_source_rows = []
    for source in citations[:3]:
        summary = re.sub(r"\s+", " ", source.snippet).strip()[:650]
        compact_source_rows.append(
            f"- source_id={source.source_id}; title={source.title or ''}; "
            f"url={source.locator or ''}; summary={summary}"
        )
    source_rows = "\n".join(compact_source_rows) or "（无合格来源）"
    allowed_ids = unit.supporting_citation_ids[:3]
    repair_block = ""
    if rewrite_plan.retry_candidate or rewrite_plan.retry_violations:
        repair_block = (
            "\n这是首次 Unified Rewrite 的唯一一次定向修复。"
            f"\nprevious_replacement={rewrite_plan.retry_candidate[:1800]}"
            f"\nquality_violations={json.dumps(rewrite_plan.retry_violations, ensure_ascii=False)}"
            "\n只修复这些明确问题，不得扩大修改范围。"
        )
    return (
        "你是 AI Search Direct 的精确 Action Rewrite 执行器。Unified Judgment 已经完成。"
        "只替换 target_before，不得重写整段，不得选择新动作。\n"
        "硬约束：\n"
        "1. target_before 必须逐字等于给定 target_text；replacement_text 只返回该目标句的新文本。\n"
        "2. 未被目标覆盖的原文由程序保留；不要在 replacement_text 中复制前后文。\n"
        "3. FACT_CORRECTION/FACT_UPDATE 只落实 replacement_fact；EVIDENCE_AUGMENT 最多补充一项"
        "由 admitted sources 直接支持、且与当前专业/层次/主体一致的信息。\n"
        "4. PARTIAL_SUPPORT_REWRITE 只修改支持或冲突的局部；CAUTIOUS_REWRITE 只降低绝对化、"
        "既成成效或强因果；EDITORIAL_REWRITE 不得新增事实。\n"
        "5. 保留目标句中的课程名、技术名、政策名、数字、单位和规范强度，除非动作明确授权纠正。\n"
        "6. 正文禁止输出 [[source_id]]、URL、webbody、bocha-ai、source_id、candidate_id。"
        "used_citation_ids 只填实际采用的 admitted source_id，最多3个；无新增外部事实时为空。\n"
        "7. epistemic_operation 对 Direct 动作统一返回 SEMANTIC_LOCKED_REWRITE。"
        "无法安全执行则 executed=false。\n"
        f"paragraph_id={paragraph_id}\n"
        f"hypothesis_id={unit.hypothesis_id}\n"
        f"selected_action={unit.selected_action}\n"
        f"rewrite_instruction={unit.rewrite_instruction}\n"
        f"replacement_fact={unit.replacement_fact}\n"
        f"target_text={target}\n"
        f"allowed_source_ids={json.dumps(allowed_ids, ensure_ascii=False)}\n"
        f"allowed_assertions={json.dumps(unit.allowed_assertions, ensure_ascii=False)}\n"
        f"forbidden_assertions={json.dumps(unit.forbidden_assertions, ensure_ascii=False)}\n"
        f"{repair_block}\n"
        f"admitted_sources=\n{source_rows}\n\n"
        f"目标附近上下文（只用于理解和定位）：\n{local_context}"
    )


def _build_judgment_action_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    citations: list[Source],
    rewrite_plan: ParagraphRewritePlan,
) -> str:
    """Compact final executor for one already searched and judged Hypothesis.

    This is not a coverage fallback.  It is invoked only after the normal
    writer failed and receives the same external Search/Judgment plan.  The
    outer semantic quality gate remains authoritative.
    """

    if (
        rewrite_plan.action_units
        and rewrite_plan.action_units[0].selected_action
        in {value.value for value in SearchRewriteType}
    ):
        return _build_direct_judgment_action_prompt(
            paragraph_id,
            original_content,
            citations,
            rewrite_plan,
        )

    unit = rewrite_plan.action_units[0] if rewrite_plan.action_units else None
    target = unit.target_text.strip() if unit is not None else ""
    verdict = (
        unit.effective_verdict.value.upper() if unit is not None else "NO_EVIDENCE"
    )
    action = unit.selected_action.strip() if unit is not None else ""
    hypothesis_id = unit.hypothesis_id if unit is not None else ""
    claim_type = unit.claim_type.value if unit is not None else "DESCRIPTIVE_CONTENT"
    rewrite_policy = unit.rewrite_policy.value if unit is not None else "NO_OP"
    execution_kind = (
        unit.rewrite_execution_kind.value if unit is not None else "PRESERVE_EXACT"
    )
    policy_instructions = {
        "CAUTIOUS_OUTCOME_REWRITE": (
            "仅处理未经证实的既成成效：可改为建设目标、实施方向或待评价结果；"
            "不得把规范要求、方案配置或文内事实改成“可能/计划/待核验”。"
        ),
        "CAUTIOUS_COMPLIANCE_REWRITE": (
            "仅处理与外部政策、标准或岗位要求的匹配结论：限定匹配范围或改成"
            "需要按对应标准逐项验证；不得新增标准名称，不得弱化方案内部要求。"
        ),
        "WEAKEN_CAUSALITY": (
            "仅处理强因果关系：弱化“确保、必然导致、直接提升”等因果强度，"
            "完整保留原主体、原因、结果和已有数字。"
        ),
        "CLARIFY_QUANTIFIED_SCOPE": (
            "仅处理外部量化结果：全部保留原数字和单位，明确其统计口径、计划值"
            "或方案列示值；不得编造实际完成情况，不得机械追加“待核验”。"
        ),
        "INTERNAL_CALCULATION_CORRECTION": (
            "仅按文内可复算结果纠正算术错误；不得修改其他配置和外部事实。"
        ),
        "INTERNAL_CONSISTENCY_CORRECTION": (
            "仅纠正文内可定位的前后矛盾；不得引入外部事实。"
        ),
        "PRESERVE_NORMATIVE_STRENGTH": (
            "允许重组句式、拆分长句和消除重复，但必须保留“应、须、必须、不得、"
            "方可”等规范强度和原有义务主体；不得增加可能、预期、努力或待核验。"
        ),
        "PRESERVE_CONFIGURATION": (
            "允许规范句式和结构，但必须逐字保留学制、学位类型、学分、学时、"
            "周数、课程属性和毕业门槛，不得引入通常、一般或待核验。"
        ),
        "PRESERVE_METADATA": (
            "只允许把元数据改成等价、清晰的规范表达；字段和值必须完整保留，"
            "不得增加解释、事实或不确定性。"
        ),
        "PRESERVE_FORM_FIELD": (
            "允许整理字段表达和并列结构，但字段、上传/审批动作及强制性必须完整保留。"
        ),
        "PRESERVE_AND_CLARIFY": (
            "允许拆分长句、压缩重复、统一术语和改善逻辑衔接；所有原有实体、"
            "技术名词、数字、关系和结论强度必须保持，不得新增事实。"
        ),
    }.get(rewrite_policy, "当前策略不允许语义执行，应返回executed=false。")
    reason = next(
        (
            str(row.get("reason") or "").strip()
            for row in rewrite_plan.reverse_decisions
            if str(row.get("item_id") or "") == hypothesis_id
        ),
        "",
    )
    citations_block = (
        "\n".join(
            f"- [{source.source_id}] {source.title or ''}\n  {source.snippet}"
            for source in citations
        )
        or "（无准入Citation）"
    )
    retry_block = ""
    if rewrite_plan.retry_violations or rewrite_plan.retry_candidate:
        violation_guidance: list[str] = []
        for violation in rewrite_plan.retry_violations:
            code = str(violation).split(":", 1)[0]
            guidance = {
                "GRAMMAR_PUNCTUATION_ERROR": (
                    "恢复成对标点和完整句末标点，删除重复逗号、句号或不配对括号。"
                ),
                "REWRITE_CHANGED_COURSE_FIELD_STRUCTURE": (
                    "保持课程字段名称、顺序和项目集合不变，只在字段值内部重组表达。"
                ),
                "REWRITE_CHANGED_TABLE_STRUCTURE": (
                    "逐行恢复原Markdown表格，不得增删行列，只改目标单元格内措辞。"
                ),
                "REWRITE_CHANGED_TABLE_COLUMNS": (
                    "每一表格行的竖线数量必须与原文完全一致。"
                ),
                "NORMATIVE_STRENGTH_WEAKENED": (
                    "原文的应、须、必须、不得、方可等规范词必须原样保留。"
                ),
                "EXTERNAL_ASSERTION_WITHOUT_CITATION": (
                    "删除上一候选新增的外部事实、效果、政策或行业判断，只保留原文已有信息。"
                ),
                "NOVEL_ASSERTION_WITHOUT_CITATION": (
                    "删除原文不存在的新主张，不要换成另一条新主张。"
                ),
                "CONFIGURATION_VALUE_CHANGED": (
                    "恢复全部学制、学位、学分、学时、周数、课程属性和毕业门槛。"
                ),
                "METADATA_CHANGED": "恢复原字段和值，只允许等义格式规范。",
                "FORM_FIELD_CHANGED": "恢复原表单字段、动作和强制性。",
                "EDITORIAL_MINOR_ONLY": (
                    "不要只增删个别虚词；若无法完成结构、重复或逻辑层面的改进，返回executed=false。"
                ),
                "INSUBSTANTIVE_REWRITE": (
                    "若无法完成可见的结构、重复或逻辑改进，返回executed=false。"
                ),
                "LOW_VALUE_SEMANTIC_LOCKED_REWRITE": (
                    "禁止只替换几个近义词。长段应压缩重复论述并重组至少两个句子或层次；"
                    "短句应完成明确的句法重组，否则返回executed=false。"
                ),
                "REWRITE_DUPLICATED_CONTENT": (
                    "删除新增的重复句、重复注释或重复列表项，每项信息只保留一次。"
                ),
                "COMPLIANCE_CLAIM_STRENGTHENED": (
                    "不得把“对接”强化成“逐项匹配/完全符合”；改为限定范围或需要逐项核验。"
                ),
                "COMPLIANCE_SCOPE_LIMITATION_NOT_VISIBLE": (
                    "必须明确写出适用条件、适用范围、需结合实际核验或仅供对照，"
                    "不能只换一个合规动词。"
                ),
                "OUTCOME_REWRITE_ACTION_NOT_VISIBLE": (
                    "只有原文明确声称成效已经发生时，才能改为目标、计划或待评价结果；"
                    "不得用近义词替换冒充成效降级。"
                ),
                "OUTCOME_POLICY_APPLIED_TO_NORMATIVE_REQUIREMENT": (
                    "该目标属于必须、至少、方可等规范要求，禁止改成目标、计划、争取或预期。"
                ),
            }.get(code)
            if guidance and guidance not in violation_guidance:
                violation_guidance.append(guidance)
        retry_block = (
            "\n这是唯一一次局部重试。上一轮局部候选："
            f"{rewrite_plan.retry_candidate or '（空）'}\n"
            "上一轮违规："
            f"{json.dumps(rewrite_plan.retry_violations, ensure_ascii=False)}\n"
            "逐项修复规则："
            + ("；".join(violation_guidance) if violation_guidance else "按违规代码恢复原文约束")
            + "\n"
            "必须逐项修复；仍只返回目标句 replacement_text，不得改写整段。\n"
        )
    return (
        "你是Judgment动作的最终执行器。检索与裁决已经完成，不得重新提出假说，也不得自行选择其他修改。"
        "只执行下方一条selected_action，并且只返回目标句的replacement_text，不得重写整段。\n"
        "硬约束：\n"
        "1. 必须对‘原文定位主张’产生可见且最小的实质变化；未涉及文字尽量逐字保留。\n"
        "2. 标题、Markdown表格行列、列表编号、数字、单位、技术名词、机构名和原有字段顺序必须保留；"
        "只有反驳证据明确授权的内容可纠正。\n"
        "3. INCONCLUSIVE不是统一降低确定性。必须严格依据claim_type与rewrite_policy执行："
        "规范要求、方案配置、元数据、表单字段和文内已核验事实不得改成“可能、通常、计划、"
        "待核验”；SUPPORTED/REFUTED/CONFLICT只能使用下方准入Citation支持的边界。\n"
        "4. 当前资料即使存在也只是RELATED（相关背景），不构成直接支持；正文不得输出"
        "[[source_id]]，assertions_added和used_citation_ids必须为空。\n"
        "5. 禁止原样返回；禁止只增删“显著、明显、进一步、有效”等程度词；"
        "禁止在原句后机械追加“待核验/以最终为准”而不改变核心主张。\n"
        "6. target_before必须逐字等于原文定位主张；executed=true时replacement_text必须"
        "是非空且有实质变化的局部替换文本；无法安全执行则executed=false并填写skip_reason。\n\n"
        "7. 质量要求：禁止只做“依据→根据、实行→实施、唯一→独特”等近义词替换。"
        "当target_before超过300字且策略为PRESERVE_*时，必须在不改变事实的前提下完成"
        "实质冗余压缩和句群重组：通常压缩5%～20%，至少重组两个句子或两个并列层次；"
        "不得把自然、准确的原词替换成抽象生硬词。表格不得增删行列，也不得重复注释。"
        "短目标必须完成明确的句法、范围、因果或规范表达改进，而不是只改几个字。\n"
        "8. epistemic_operation必须且只能选择下列一个枚举："
        "WEAKEN_ABSOLUTE_CLAIM、FACT_TO_GOAL、FACT_TO_PLAN、FACT_TO_CONDITION、"
        "ADD_SCOPE_LIMITATION、ADD_VERIFICATION_BOUNDARY、WEAKEN_CAUSALITY、"
        "CLARIFY_STATISTICAL_SCOPE、SEMANTIC_LOCKED_REWRITE、"
        "NO_SAFE_OPERATION，且 replacement_text 中必须能看见该操作。\n"
        "操作必须与rewrite_policy白名单一致，不能因为出现“应、必须、全部、确保”等单个词"
        "就跳过ClaimType判断。没有允许的安全操作时返回executed=false。\n"
        f"当前策略说明：{policy_instructions}\n"
        f"{retry_block}\n"
        f"paragraph_id={paragraph_id}\n"
        f"hypothesis_id={hypothesis_id}\n"
        f"段落摘要：{paragraph_summary or '（无）'}\n"
        f"原文定位主张：{target or '（未提供，必须依据selected_action在原文中定位）'}\n"
        f"证据结论：{verdict}\n"
        f"claim_type：{claim_type}\n"
        f"rewrite_policy：{rewrite_policy}\n"
        f"rewrite_execution_kind：{execution_kind}\n"
        f"selected_action：{action}\n"
        f"裁决理由：{reason or '（无）'}\n"
        f"allowed_assertions：{json.dumps(rewrite_plan.allowed_assertions, ensure_ascii=False)}\n"
        f"forbidden_assertions：{json.dumps(rewrite_plan.forbidden_assertions, ensure_ascii=False)}\n"
        f"protected_assertions：{json.dumps(rewrite_plan.protected_assertions, ensure_ascii=False)}\n"
        f"primary_mode：{rewrite_plan.primary_mode.value}\n\n"
        f"段落原文（只用于定位，禁止整段输出）：\n{original_content}\n\n"
        f"RELATED资料（仅供理解，不得作为正文支持依据）：\n{citations_block}"
    )


def _build_rewrite_audit_prompt(rewritten_text: str, citations: list[Source]) -> str:
    """构造自审 prompt：给重写段 + 检索素材池，要可机器判读的违规列表。"""

    cit_block = (
        "\n".join(
            f"- [标记 id={o.source_id} | {o.kind.value} | {o.origin}] "
            f"{o.title or ''}\n  {o.snippet}"
            for o in citations
        )
        or "（无）"
    )
    return (
        f"{_REWRITE_AUDIT_INSTRUCTIONS}\n\n"
        f"{_AUDIT_TAG}判断下面重写段是否存在改写自某条素材原文却未挂对应 [[source_id]] 标记之处。\n"
        f"检索素材池（仅可使用池内 ``source_id``）：\n{cit_block}\n\n"
        f"重写段：\n{rewritten_text}\n\n"
        "判断并返回 violations（无违规时为空数组，不要臆造）。"
    )


def _build_safe_editorial_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    arguments: list[Argument],
    diagnosis: str,
    decision_reason: str,
    session_context: SessionContext,
    query_time_range: TimeRange,
    prev_paragraph_text: str | None,
    rewrite_plan: ParagraphRewritePlan | None = None,
) -> str:
    program = (
        session_context.program_context.model_dump(mode="json")
        if session_context.program_context is not None
        else {}
    )
    argument_block = "\n".join(
        f"- {row.argument_id}（{row.argument_type.value}）" for row in arguments
    ) or "（无）"

    protected_block = "（无）"
    retry_block = ""
    authorized_block = "（无）"
    if rewrite_plan is not None:
        protected_rows: list[str] = []
        for row in rewrite_plan.protected_assertions:
            text = str(row.get("text") or row.get("assertion") or "").strip()
            required = row.get("required_tokens") or []
            required_text = "、".join(str(token) for token in required if str(token).strip())
            if text:
                suffix = f"；必须保留：{required_text}" if required_text else ""
                protected_rows.append(f"- {text}{suffix}")
        if protected_rows:
            protected_block = "\n".join(protected_rows)

        authorized = [str(item).strip() for item in rewrite_plan.authorized_corrections if str(item).strip()]
        if authorized:
            authorized_block = "\n".join(f"- {item}" for item in authorized)

        retry_candidate = str(rewrite_plan.retry_candidate or "").strip()
        retry_violations = [
            str(item).strip() for item in rewrite_plan.retry_violations if str(item).strip()
        ]
        if retry_candidate or retry_violations:
            violations = "\n".join(f"- {item}" for item in retry_violations) or "（无）"
            retry_block = f"""
上一轮候选（只能修复，不得在其基础上继续扩写）：
{retry_candidate or '（无）'}
上一轮质量违规：
{violations}
重试要求：逐项修复上述违规；凡提示事实、数字、列表项或受保护断言被删除，必须从原文原样恢复；凡提示 Citation/Claim 不匹配，必须删除相应新增主张和引用，不得改写成另一条未经支持的政策或事实。
"""

    return f"""你是人才培养方案的保守修订编辑。当前没有形成可准入的外部证据，但产品需要一段真实、完整、可直接替换的审慎修订建议。

硬性边界：
1. 不得新增原文不存在的事实、数字、年份、比例、机构、企业案例、政策结论或来源；
2. 不得伪造 Citation，不得输出 [[source_id]] 或任何引用标记；
3. 不得把不确定结论改成确定结论，不得声称已获证据支持；
4. 只允许降低确定性、删除绝对化表达、改善结构与可读性；不得新增“建议补充来源后核验”等原文不存在的提示性事实或说明；
5. 保留原文核心方向、文体、段落结构与原文已有数字/年份/机构；
6. rewritten_text 必须是非空的完整替换段落，不要解释过程。
7. 只修改 Diagnosis 涉及的句子；未涉及部分尽量逐字保留，原样保留标题、图片 Markdown、表格行数与结构、列表编号、脚注和原始换行，禁止删除章节标题。
8. 不得仅添加“具体而言”“同时”“此外”“总体而言”，不得仅追加通用注释。必须依据 Diagnosis 完成长句拆分、重复压缩、并列层次重组、术语统一或绝对化措辞校准中的至少一项；确无可改之处可返回空文本。
9. 下列“受保护断言”中的数字、单位、指标、机构、文件名和列表项必须在 revised_text 中完整保留；除“允许纠正的原文主张”外，不得删除或弱化。
10. 表格、列表和编号段落必须保持原有行数、列数、编号和项目集合；可以改写单元格或项目措辞，但不得合并、漏项、重排或新增项目。
11. 本次为无 Citation 的安全编辑，任何外部政策、标准、机构观点、行业趋势、他校案例或新增效果结论都不得出现。

受保护断言：
{protected_block}
允许纠正的原文主张：
{authorized_block}
{retry_block}
[段落 {paragraph_id}]
段落摘要：{paragraph_summary or '（无）'}
段落原文：
{original_content}

当前 Argument：
{argument_block}

Diagnosis：{diagnosis}
EvidenceDecision.reason：{decision_reason or '当前未形成确定证据结论。'}
准入 Citation：无
ProgramContext：{program}
查询时间窗：{query_time_range.start}~{query_time_range.end}
上一段文本：{prev_paragraph_text or '（无）'}
"""


def _build_user_instruction_prompt(
    paragraph_id: str,
    original_content: str,
    comment: str,
    quotes: list[str],
    *,
    compact_retry: bool = False,
) -> str:
    quote_block = "\n".join(f"- {value}" for value in quotes) or "（整段）"
    retry = (
        "\n上一轮为空、与原文等同或未形成实质变化。本轮必须返回一版非空、"
        "可直接替换原段落且有实质变化的文本。\n"
        if compact_retry
        else ""
    )
    return f"""你是人才培养方案的用户指令重写器。本次请求来自用户主动划词或批注意见，
不经过 Search、Evidence Judge 或 Rewrite Gate；用户指令是本次唯一改写目标。

必须遵守：
1. 严格执行“用户意见”，输出完整段落，不只输出被划选的短语；
2. 划选文本仅用于定位和理解重点，不限制整段必要的句法调整；
3. 必须产生实质性改写：输出不得与完整段落原文相同，也不得与任一划选文本相同；
   禁止只改空格标点、只添加连接词，或直接复制划选文本作为结果；
4. 原样保护原文已有的数字、单位、专名、政策名称、课程名称、规范强度和事实关系；
5. 不得新增原文没有的外部事实、数字、政策、机构结论、行业结论或 Citation；
6. 若用户要求扩写，只能展开原文已有含义，不得补造事实；
7. 若用户意见同时包含“是否正确、对不对、核实”等事实核验请求：
   本接口不回答正误，不修改相关数字、代码、专名或事实值，不添加核验结论；
   但仍必须执行同一意见中其余口吻、结构、精简或表达类改写，不能原样返回；
8. 保持标题、Markdown 表格、列表编号、图片、脚注和换行结构；
9. rewritten_text/revised_text 填写同一份完整替换文本；used_citation_ids、
   assertions_added、assertion_citation_map 均为空。
{retry}
[段落 ID]
{paragraph_id}

[用户意见]
{comment}

[划选提示]
{quote_block}

[段落原文]
{original_content}
"""


class QwenRewriteLlmClient:
    """逐段重写提议 LLM seam 的真实 adapter（``RewriteLlmClient`` Protocol 的第二 adapter）。

    Writer 派生 full loop：``propose_rewrite`` 内部跑 ``draft → lint → audit → revise一次``
    （编排委托 :func:`agents.rewrite_loop.loop.run_rewrite_full_loop`，本类实现其内部子 seam
    :class:`RewriteDraftClient` 的 ``draft`` / ``audit``），emit **带 ``[[source_id]]`` 标记**
    的重写段落 str（``chapter_summary`` / ``reference_list`` / ``lint_report`` / ``revised``
    在 seam 边界丢弃）。构造器单必填参 ``chat_model``（runtime 注入点
    ``QwenRewriteLlmClient(chat)`` 不变），``style_guide`` 从包内路径加载（不经构造器传）、
    thinking 默认关（恒关）、callbacks / metadata 经每次 ``invoke`` 的 RunnableConfig 透传
    （不经 ``chat.bind(callbacks=...)``，避免 Langfuse GENERATION 被跳过）。

    draft 每个 Prompt 变体只调用一次，空输出由段落级编排切精简 Prompt；audit 使用
    ``max_attempts`` 做退化重试，``violations: []`` 合法且不阻断，耗尽返空
    ``AuditEnvelope()``。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        method: str = "function_calling",
        enable_thinking: bool = False,
        thinking_budget: int | None = None,
        max_attempts: int = 3,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "",
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._enable_thinking = enable_thinking
        self._thinking_budget = thinking_budget
        self._max_attempts = max_attempts
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip()
        self._draft_chain: Any = None
        self._audit_chain: Any = None
        self._action_chain: Any = None

    def with_observability(
        self,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "",
    ) -> QwenRewriteLlmClient:
        """Return a request-scoped clone with callbacks and trace metadata.

        The server keeps one process-wide rewrite adapter.  Mutating its callback
        list per request would mix concurrent users, so direct API flows create a
        lightweight clone that reuses the same chat model and immutable settings.
        """

        return QwenRewriteLlmClient(
            self._chat,
            method=self._method,
            enable_thinking=self._enable_thinking,
            thinking_budget=self._thinking_budget,
            max_attempts=self._max_attempts,
            callbacks=callbacks,
            metadata=metadata,
            run_name=run_name,
        )

    def _invoke_config(self, operation: str) -> dict[str, Any]:
        config: dict[str, Any] = {}
        # Do not overwrite the active LangGraph child CallbackManager with an
        # empty or process-global handler list.  Omitting this key allows
        # LangChain to inherit the current node parent, including in copied
        # worker-thread contexts.
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        base_name = self._run_name or "rewrite"
        config["run_name"] = f"{base_name}-{operation}"
        return config

    def _get_draft_chain(self) -> Any:
        if self._draft_chain is None:
            bound: Any = self._chat
            thinking = _thinking_extra_body(self._enable_thinking, self._thinking_budget)
            if thinking is not None:
                bound = bound.bind(extra_body=thinking)
            self._draft_chain = bound.with_structured_output(
                RewriteDraftEnvelope, method=self._method
            )
        return self._draft_chain

    def _get_audit_chain(self) -> Any:
        if self._audit_chain is None:
            # audit thinking 恒关——判分型调用，不付 thinking 延迟税。
            self._audit_chain = self._chat.with_structured_output(
                AuditEnvelope, method=self._method
            )
        return self._audit_chain

    def _get_action_chain(self) -> Any:
        if self._action_chain is None:
            bound: Any = self._chat
            thinking = _thinking_extra_body(self._enable_thinking, self._thinking_budget)
            if thinking is not None:
                bound = bound.bind(extra_body=thinking)
            self._action_chain = bound.with_structured_output(
                JudgmentActionExecutionEnvelope, method=self._method
            )
        return self._action_chain

    def _invoke_draft_prompt_with_rate_limit(
        self,
        prompt: str,
    ) -> RewriteDraftEnvelope:
        """Invoke one draft with shared TPM backoff and bounded fallback."""

        chain = self._get_draft_chain()
        last_exc: BaseException | None = None
        for provider_attempt in (1, 2):
            _wait_for_rewrite_rate_limit_window()
            try:
                structured = chain.invoke(
                    prompt,
                    config=self._invoke_config("draft"),
                )
                if isinstance(structured, RewriteDraftEnvelope):
                    if structured.rewritten_text.strip():
                        return structured
                    break
                logger.warning(
                    "rewrite[draft] structured returned %s",
                    type(structured).__name__,
                )
                break
            except BaseException as exc:  # noqa: BLE001
                last_exc = exc
                if _is_rate_limit_error(exc) and provider_attempt == 1:
                    _mark_rewrite_rate_limit()
                    logger.warning(
                        "rewrite[draft] provider rate limited; applying one "
                        "shared backoff retry without JSON fallback"
                    )
                    continue
                break

        if last_exc is not None and _is_rate_limit_error(last_exc):
            raise last_exc
        try:
            fallback = _invoke_json_fallback(
                self._chat,
                prompt,
                RewriteDraftEnvelope,
                config=self._invoke_config("draft-fallback"),
            )
            assert isinstance(fallback, RewriteDraftEnvelope)
            return fallback
        except BaseException as exc:  # noqa: BLE001
            if last_exc is not None:
                raise last_exc from exc
            raise

    def draft(
        self,
        inp: RewriteLoopInput,
        style_guide_prose: str,
        *,
        revise_violations: list[Violation] | None = None,
    ) -> RewriteDraftEnvelope:
        """初稿或 revise：``revise_violations`` 置位切修正 prompt。

        每个 prompt 变体只调用一次；退化或异常交给段落级编排切换精简 Prompt，
        避免在 adapter 内重复相同完整 Prompt。draft 链 thinking 恒关。
        """

        chain = self._get_draft_chain()
        prompt = _build_rewrite_draft_prompt(
            inp, style_guide_prose, revise_violations=revise_violations
        )
        return self._invoke_draft_prompt_with_rate_limit(prompt)

        last_result: RewriteDraftEnvelope | None = None
        last_exc: BaseException | None = None
        # Paragraph-level orchestration owns the one compact retry. Repeating
        # the same full prompt here would multiply latency and defeat that
        # contract, so one draft invocation is made per prompt variant.
        attempt_limit = 1
        for attempt in range(1, attempt_limit + 1):
            result: RewriteDraftEnvelope | None = None
            try:
                structured = chain.invoke(
                    prompt, config=self._invoke_config("draft")
                )
                if isinstance(structured, RewriteDraftEnvelope):
                    result = structured
                else:
                    logger.warning(
                        "rewrite[draft] 尝试 %d/%d 退化: 非 RewriteDraftEnvelope: %s",
                        attempt, attempt_limit, type(structured).__name__,
                    )
            except BaseException as exc:  # noqa: BLE001 — fallback 后由外层裁决
                last_exc = exc
                logger.warning(
                    "rewrite[draft] structured 尝试 %d/%d 失败: %s: %s",
                    attempt, attempt_limit, type(exc).__name__, exc,
                )

            if result is None or not result.rewritten_text.strip():
                try:
                    fallback = _invoke_json_fallback(
                        self._chat,
                        prompt,
                        RewriteDraftEnvelope,
                        config=self._invoke_config("draft-fallback"),
                    )
                    assert isinstance(fallback, RewriteDraftEnvelope)
                    result = fallback
                    logger.info(
                        "rewrite[draft] JSON fallback succeeded on attempt %d/%d",
                        attempt,
                        attempt_limit,
                    )
                except BaseException as exc:  # noqa: BLE001
                    last_exc = exc
                    logger.warning(
                        "rewrite[draft] JSON fallback %d/%d failed: %s: %s",
                        attempt, attempt_limit, type(exc).__name__, exc,
                    )

            if result is None:
                continue
            last_result = result
            if result.rewritten_text.strip():
                return result
            logger.warning(
                "rewrite[draft] 尝试 %d/%d 退化: 空 rewritten_text",
                attempt, attempt_limit,
            )
        if last_result is not None:
            return last_result
        if last_exc is not None:
            raise last_exc
        return RewriteDraftEnvelope(rewritten_text="")

    def audit(self, rewritten_text: str, inp: RewriteLoopInput) -> AuditEnvelope:
        """改写型「派生未标」自审；``violations: []`` 合法非退化（不重试、不阻断）。

        每次都抛 / 非 ``AuditEnvelope`` 视为退化 → 重试；耗尽后返回空 ``AuditEnvelope()``——
        自审永不阻断主链（真实 provider 故障降级为「未发现违规」交下游语义 QA）。audit thinking 恒关。
        """

        chain = self._get_audit_chain()
        prompt = _build_rewrite_audit_prompt(rewritten_text, inp.citations)
        last_exc: BaseException | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                result = chain.invoke(
                    prompt, config=self._invoke_config("audit")
                )
            except BaseException as exc:  # noqa: BLE001 — 自审不抛、降级为空
                last_exc = exc
                logger.warning(
                    "rewrite[audit] 尝试 %d/%d 失败（异常）: %s: %s",
                    attempt, self._max_attempts, type(exc).__name__, exc,
                )
                continue
            if isinstance(result, AuditEnvelope):
                if attempt > 1:
                    logger.info("rewrite[audit] 在第 %d/%d 次尝试后成功", attempt, self._max_attempts)
                return result
            logger.warning(
                "rewrite[audit] 尝试 %d/%d 退化: 非 AuditEnvelope: %s",
                attempt, self._max_attempts, type(result).__name__,
            )
        logger.warning(
            "rewrite[audit] 全部 %d 次尝试退化%s；降级为空裁决（不阻断生成）",
            self._max_attempts,
            f"（last exc: {type(last_exc).__name__}）" if last_exc else "",
        )
        return AuditEnvelope()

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
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None:
        # 链式承接入参 prev_paragraph_text（子智能体契约、主图不可见）+ tier 经 original_content
        # 继承。propose_rewrite 装配 RewriteLoopInput 后委托 full loop（draft→lint→audit→revise一次），
        # emit str | None（带 [[source_id]] 标记）。外层 per-段降级（agent.py try/except）兜底 full loop 抛错。
        inp = RewriteLoopInput(
            paragraph_id=paragraph_id,
            original_content=original_content,
            paragraph_summary=paragraph_summary,
            arguments=arguments,
            citations=citations,
            prev_paragraph_text=prev_paragraph_text,
            tier=_infer_tier(original_content),
            domain=None,
            session_context=session_context,
            query_time_range=query_time_range,
            decision_reasons=dict(decision_reasons or {}),
            rewrite_plan=rewrite_plan,
        )
        return run_rewrite_full_loop(
            inp,
            self,
            STYLE_GUIDE_PATH,
            enable_llm_repair=False,
        )

    def execute_judgment_action(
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
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> JudgmentActionExecutionEnvelope | None:
        """Execute one searched/judged action through a compact final prompt.

        The caller still performs the full semantic/structure/Citation quality
        review.  This method never runs for an unsearched or internal candidate.
        """

        if rewrite_plan is None or len(rewrite_plan.action_units) != 1:
            return None
        prompt = _build_judgment_action_prompt(
            paragraph_id,
            paragraph_summary,
            original_content,
            citations,
            rewrite_plan,
        )
        chain = self._get_action_chain()
        result: JudgmentActionExecutionEnvelope | None = None
        operation = (
            "unified-rewrite-repair"
            if rewrite_plan.prompt_variant == "UNIFIED_REWRITE_REPAIR"
            else "judgment-action"
        )
        try:
            value = chain.invoke(
                prompt, config=self._invoke_config(operation)
            )
            if isinstance(value, JudgmentActionExecutionEnvelope):
                result = value
        except BaseException as exc:  # noqa: BLE001
            logger.warning(
                "rewrite[judgment_action] structured failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            if _is_rate_limit_error(exc):
                _mark_rewrite_rate_limit()
                return None
        if result is None:
            try:
                fallback = _invoke_json_fallback(
                    self._chat,
                    prompt,
                    JudgmentActionExecutionEnvelope,
                    config=self._invoke_config(f"{operation}-fallback"),
                )
                assert isinstance(fallback, JudgmentActionExecutionEnvelope)
                result = fallback
            except BaseException as exc:  # noqa: BLE001
                logger.warning(
                    "rewrite[judgment_action] JSON fallback failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                return None
        return result

    def propose_user_instruction(
        self,
        paragraph_id: str,
        original_content: str,
        comment: str,
        quotes: list[str],
    ) -> str | None:
        """Rewrite a user-selected paragraph without entering evidence judgment."""

        chain = self._get_draft_chain()
        for attempt in (1, 2):
            prompt = _build_user_instruction_prompt(
                paragraph_id,
                original_content,
                comment,
                quotes,
                compact_retry=attempt == 2,
            )
            try:
                result = chain.invoke(
                    prompt,
                    config=self._invoke_config(
                        "user-instruction"
                        if attempt == 1
                        else "user-instruction-retry"
                    ),
                )
            except BaseException as exc:  # noqa: BLE001
                logger.warning(
                    "rewrite[user_instruction] attempt %d failed: %s: %s",
                    attempt,
                    type(exc).__name__,
                    exc,
                )
                continue
            if isinstance(result, RewriteDraftEnvelope):
                # Gate both schema aliases independently.  Do not let an
                # unchanged ``rewritten_text`` hide a valid ``revised_text``.
                for raw_value in (result.rewritten_text, result.revised_text):
                    value = str(raw_value or "").strip()
                    if not value:
                        continue
                    normalized_value = normalize_for_comparison(value)
                    same_as_original = (
                        normalized_value == normalize_for_comparison(original_content)
                    )
                    same_as_quote = any(
                        quote.strip()
                        and normalized_value == normalize_for_comparison(quote)
                        for quote in quotes
                    )
                    if normalized_value and not same_as_original and not same_as_quote:
                        return value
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
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None:
        """Call the Rewrite LLM with the citation-free SAFE_EDITORIAL contract."""

        prompt = _build_safe_editorial_prompt(
            paragraph_id,
            paragraph_summary,
            original_content,
            arguments,
            diagnosis,
            decision_reason,
            session_context,
            query_time_range,
            prev_paragraph_text,
            rewrite_plan,
        )
        chain = self._get_draft_chain()
        last_exc: BaseException | None = None
        # Paragraph-level orchestration owns the compact, violation-aware retry.
        # A single provider call per prompt variant avoids multiplying latency.
        attempt_limit = 1
        for attempt in range(1, attempt_limit + 1):
            try:
                result = chain.invoke(
                    prompt, config=self._invoke_config("safe-editorial")
                )
            except BaseException as exc:  # noqa: BLE001 - outer loop records failure
                last_exc = exc
                logger.warning(
                    "rewrite[safe_editorial] 尝试 %d/%d 失败: %s: %s",
                    attempt,
                    attempt_limit,
                    type(exc).__name__,
                    exc,
                )
                continue
            if isinstance(result, RewriteDraftEnvelope) and result.rewritten_text.strip():
                return result.rewritten_text.strip()
        if last_exc is not None:
            raise last_exc
        return None


def _bounded_paragraph_context(
    paragraph_text: str,
    target_text: str,
    *,
    max_chars: int = 9000,
) -> str:
    """Return a target-centred paragraph view for Judgment prompts."""

    text = paragraph_text or ""
    if len(text) <= max_chars:
        return text
    target = (target_text or "").strip()
    index = text.find(target) if target else -1
    if index < 0:
        heading = "\n".join(
            line for line in text.splitlines()[:4] if line.lstrip().startswith("#")
        )
        remaining = max(0, max_chars - len(heading) - 32)
        return f"{heading}\n[段落已裁剪]\n{text[:remaining]}".strip()
    radius = max(1200, (max_chars - len(target)) // 2)
    start = max(0, index - radius)
    end = min(len(text), index + len(target) + radius)
    heading = "\n".join(
        line for line in text[:index].splitlines() if line.lstrip().startswith("#")
    ).splitlines()[-2:]
    return "\n".join(
        [*heading, "[目标附近上下文]", text[start:end]]
    ).strip()[:max_chars]


def _build_search_rewrite_prompt(
    bundle: AISearchEvidenceBundle,
    paragraph: ParagraphRecord,
    session_context: SessionContext,
    query_time_range: TimeRange,
) -> str:
    """Build one compact Judgment+Rewrite prompt.

    Search and source admission have already finished.  This prompt therefore
    contains only the exact claim, a bounded local paragraph window and at most
    three admitted source excerpts.  The bundle answer never enters the prompt
    (issue #42: it is an unverifiable evidence+speculation mix).  The same
    model call must return both the KEEP/REWRITE decision and the final local
    replacement text, eliminating the normal second rewrite-model call.
    """

    source_rows: list[str] = []
    for source in bundle.sources[:3]:
        summary = re.sub(r"\s+", " ", source.summary or source.snippet or "").strip()[:520]
        source_rows.append(
            " | ".join(
                [
                    f"source_id={source.source_id}",
                    f"title={source.title}",
                    f"url={source.url or ''}",
                    f"site={source.site_name}",
                    f"summary={summary}",
                ]
            )
        )
    sources = "\n".join(f"- {row}" for row in source_rows) or "(none)"

    paragraph_context = _bounded_paragraph_context(
        paragraph.original_content,
        bundle.target_text,
        max_chars=5200,
    )
    structured_context = list(bundle.metadata.get("structured_context") or [])[:1]
    structured_block = (
        json.dumps(structured_context, ensure_ascii=False)[:1200]
        if structured_context
        else "(none)"
    )
    is_document_internal = (
        str(bundle.metadata.get("verification_route") or "")
        == "DOCUMENT_INTERNAL"
    )
    route_rule = (
        "文内任务：只能 KEEP、CAUTIOUS_REWRITE 或 EDITORIAL_REWRITE；"
        "不得新增外部事实或改变方案配置。"
        if is_document_internal
        else
        "外部任务：事实型动作只能使用 admitted_sources 中直接相关的来源；"
        "没有合格来源时改为谨慎表达或 KEEP。"
    )
    program_context = session_context.program_context
    business_context = "; ".join(
        f"{key}={value}"
        for key, value in (
            ("major", program_context.major_name if program_context else None),
            ("region", program_context.employment_region if program_context else None),
            (
                "enrollment_year",
                program_context.enrollment_year if program_context else None,
            ),
        )
        if value is not None and value != ""
    )

    return (
        "你是人才培养方案的 Unified Judgment + First Rewrite 模型。"
        "检索已经结束，不得再次搜索。一次调用完成是否修改、修改类型和最终局部改写。\n"
        f"路由规则：{route_rule}\n"
        "动作：FACT_CORRECTION、FACT_UPDATE、EVIDENCE_AUGMENT、"
        "PARTIAL_SUPPORT_REWRITE、CAUTIOUS_REWRITE、EDITORIAL_REWRITE、KEEP。\n"
        "输出要求：\n"
        "1. KEEP：target_text、replacement_text、source_ids 均为空。\n"
        "2. REWRITE：target_text 必须逐字复制 paragraph_text 中最小完整句；"
        "replacement_text 必须是可直接替换该句的最终文本，不得输出整段。\n"
        "3. replacement_text 必须保留目标句中的课程名、技术名、数字、单位、"
        "制度强度和主体；除非 FACT_CORRECTION/FACT_UPDATE 有来源直接授权。\n"
        "4. EVIDENCE_AUGMENT 最多补充一项必要信息；CAUTIOUS_REWRITE 只处理"
        "绝对化、强因果或把目标写成既成结果；EDITORIAL_REWRITE 不新增事实。\n"
        "5. source_ids 最多3个且只能来自 admitted_sources；正文不得出现URL或内部source标识。\n"
        "6. reason 用一句话说明问题与修改目标；replacement_fact 仅事实纠错/更新时填写。\n"
        "只返回以下必要字段：item_id、paragraph_id、search_rewrite_type、reason、"
        "target_text、replacement_text、replacement_fact、source_ids。\n\n"
        f"item_id={bundle.item_id}\n"
        f"paragraph_id={paragraph.paragraph_id}\n"
        f"business_context={business_context}\n"
        f"query_time_range={query_time_range.start}~{query_time_range.end}\n"
        f"query={bundle.query}\n"
        f"search_target_text={bundle.target_text}\n"
        f"paragraph_text=\n{paragraph_context}\n\n"
        f"admitted_sources=\n{sources}\n"
        f"structured_context={structured_block}\n"
    )


class _SearchRewriteDecisionStructured(BaseModel):
    """Permissive provider wire schema for Unified Judgment.

    The provider-facing contract must never be the place where Qwen's harmless
    shape drift aborts the business flow.  OpenAI-compatible gateways may emit
    ``null``, scalars instead of arrays, enum aliases, nested objects, or extra
    keys.  Every field is therefore accepted as ``Any`` here and normalized by
    :func:`_normalize_search_rewrite_structured` into the strict domain model.
    """

    model_config = ConfigDict(extra="allow")

    item_id: Any = None
    paragraph_id: Any = None
    rewrite_required: Any = True
    eligible: Any = True
    search_rewrite_type: Any = None
    public_rewrite_type: Any = None
    reason: Any = None
    basis: Any = None
    target_text: Any = None
    rewrite_instruction: Any = None
    replacement_fact: Any = None
    replacement_text: Any = None
    source_ids: Any = None
    source_urls: Any = None
    answer: Any = None
    evidence_type: Any = None
    source_confidence: Any = None
    metadata: Any = None
    source_ids_by_paragraph: Any = None


def _structured_payload_from_raw(value: Any) -> dict[str, Any] | None:
    """Recover tool arguments from ``include_raw=True`` structured output.

    LangChain may set ``parsed=None`` and attach a Pydantic ``parsing_error``
    even though the provider returned perfectly usable JSON tool arguments.
    Recover those arguments locally instead of issuing a second LLM request.
    """

    if value is None:
        return None
    if isinstance(value, BaseModel):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else None
    if isinstance(value, dict):
        # LangChain normalized tool-call shape.
        args = value.get("args")
        if isinstance(args, dict):
            return args
        if isinstance(args, str):
            try:
                parsed = _json_object_from_text(args)
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                pass
        # OpenAI raw tool-call shape.
        function = value.get("function")
        if isinstance(function, dict):
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                return arguments
            if isinstance(arguments, str):
                try:
                    parsed = _json_object_from_text(arguments)
                    return parsed if isinstance(parsed, dict) else None
                except Exception:
                    pass
        # Direct JSON object from a gateway.
        if any(
            key in value
            for key in (
                "search_rewrite_type",
                "rewrite_type",
                "action",
                "rewrite_required",
                "target_text",
            )
        ):
            return value

    tool_calls = getattr(value, "tool_calls", None)
    if isinstance(tool_calls, list):
        for call in tool_calls:
            payload = _structured_payload_from_raw(call)
            if payload is not None:
                return payload

    additional_kwargs = getattr(value, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        calls = additional_kwargs.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                payload = _structured_payload_from_raw(call)
                if payload is not None:
                    return payload
        function_call = additional_kwargs.get("function_call")
        payload = _structured_payload_from_raw(function_call)
        if payload is not None:
            return payload

    text = _message_text(value)
    if text.strip():
        try:
            parsed = _json_object_from_text(text)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _wire_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("value", "text", "type", "name", "action"):
            candidate = value.get(key)
            if candidate is not None:
                return str(candidate).strip()
    return str(value).strip()


def _coerce_wire_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "是", "需要", "required"}:
        return True
    if normalized in {"false", "0", "no", "n", "否", "不需要", "keep"}:
        return False
    return default


def _coerce_wire_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        candidates: list[Any] = re.split(r"[,，;；\n]+", value)
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]
    result: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if isinstance(item, dict):
            item = next(
                (
                    item.get(key)
                    for key in ("source_id", "id", "url", "value", "text")
                    if item.get(key) is not None
                ),
                None,
            )
        text = _wire_text(item)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _normalize_search_rewrite_type(value: Any) -> SearchRewriteType:
    raw = re.sub(r"[^A-Z0-9]+", "_", str(value or "").strip().upper()).strip("_")
    aliases = {
        "": SearchRewriteType.KEEP,
        "NO_REWRITE": SearchRewriteType.KEEP,
        "PRESERVE": SearchRewriteType.KEEP,
        "PRESERVE_EXACT": SearchRewriteType.KEEP,
        "FACTUAL_CORRECTION": SearchRewriteType.FACT_CORRECTION,
        "CORRECTION": SearchRewriteType.FACT_CORRECTION,
        "FACTUAL_UPDATE": SearchRewriteType.FACT_UPDATE,
        "UPDATE": SearchRewriteType.FACT_UPDATE,
        "EVIDENCE_ENHANCEMENT": SearchRewriteType.EVIDENCE_AUGMENT,
        "EVIDENCE_AUGMENTATION": SearchRewriteType.EVIDENCE_AUGMENT,
        "AUGMENT": SearchRewriteType.EVIDENCE_AUGMENT,
        "PARTIAL_SUPPORT": SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
        "PARTIAL_REWRITE": SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
        "CAUTIOUS": SearchRewriteType.CAUTIOUS_REWRITE,
        "JUDGMENT_DRIVEN": SearchRewriteType.CAUTIOUS_REWRITE,
        "EDITORIAL": SearchRewriteType.EDITORIAL_REWRITE,
        "DOCUMENT_INTERNAL": SearchRewriteType.EDITORIAL_REWRITE,
    }
    if raw in aliases:
        return aliases[raw]
    try:
        return SearchRewriteType(raw)
    except ValueError:
        return SearchRewriteType.KEEP


def _normalize_search_rewrite_structured(
    value: _SearchRewriteDecisionStructured | dict[str, Any],
    *,
    bundle: AISearchEvidenceBundle,
    paragraph: ParagraphRecord,
) -> SearchRewriteDecision:
    row = value.model_dump() if isinstance(value, BaseModel) else dict(value)
    action = _normalize_search_rewrite_type(
        row.get("search_rewrite_type")
        or row.get("rewrite_type")
        or row.get("action")
    )

    admitted_by_id = {source.source_id: source for source in bundle.sources}
    admitted_urls = {str(source.url or "").strip() for source in bundle.sources if source.url}
    source_ids = [
        source_id
        for source_id in _coerce_wire_strings(row.get("source_ids"))
        if source_id in admitted_by_id
    ][:3]
    source_urls = [
        url
        for url in _coerce_wire_strings(row.get("source_urls"))
        if url in admitted_urls
    ][:3]
    # The model often returns only ids or only urls.  Complete the paired fields
    # from the admitted bundle instead of treating that as a validation failure.
    if source_ids and not source_urls:
        source_urls = [
            str(admitted_by_id[source_id].url or "").strip()
            for source_id in source_ids
            if admitted_by_id[source_id].url
        ][:3]
    if source_urls and not source_ids:
        url_to_id = {
            str(source.url or "").strip(): source.source_id
            for source in bundle.sources
            if source.url
        }
        source_ids = [url_to_id[url] for url in source_urls if url in url_to_id][:3]

    source_ids_by_paragraph: dict[str, list[str]] = {}
    raw_by_paragraph = row.get("source_ids_by_paragraph")
    if isinstance(raw_by_paragraph, dict):
        for paragraph_id, ids in raw_by_paragraph.items():
            valid_ids = [
                source_id
                for source_id in _coerce_wire_strings(ids)
                if source_id in admitted_by_id
            ][:3]
            if valid_ids:
                source_ids_by_paragraph[str(paragraph_id)] = valid_ids

    evidence_type = None
    raw_evidence_type = _wire_text(row.get("evidence_type")).upper()
    if raw_evidence_type:
        try:
            evidence_type = AISearchEvidenceType(raw_evidence_type)
        except ValueError:
            evidence_type = bundle.evidence_type
    else:
        evidence_type = bundle.evidence_type

    raw_confidence = _wire_text(row.get("source_confidence")).upper()
    try:
        source_confidence = AISearchSourceConfidence(raw_confidence)
    except ValueError:
        source_confidence = bundle.source_confidence

    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    rewrite_required = _coerce_wire_bool(
        row.get("rewrite_required"),
        default=action is not SearchRewriteType.KEEP,
    )
    eligible = _coerce_wire_bool(
        row.get("eligible"),
        default=action is not SearchRewriteType.KEEP,
    )
    replacement_text = _wire_text(
        row.get("replacement_text")
        or row.get("rewritten_text")
        or row.get("replacement")
    )
    if action is SearchRewriteType.KEEP:
        rewrite_required = False
        eligible = False
        source_ids = []
        source_urls = []
        replacement_text = ""

    rewrite_instruction = _wire_text(row.get("rewrite_instruction"))
    if not rewrite_instruction and action is not SearchRewriteType.KEEP:
        rewrite_instruction = _wire_text(row.get("reason")) or action.value

    public_rewrite_type = _wire_text(row.get("public_rewrite_type"))
    if not public_rewrite_type:
        public_rewrite_type = (
            "EVIDENCE_BACKED"
            if action
            in {
                SearchRewriteType.FACT_CORRECTION,
                SearchRewriteType.FACT_UPDATE,
                SearchRewriteType.EVIDENCE_AUGMENT,
                SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
            }
            else "JUDGMENT_DRIVEN"
            if action is SearchRewriteType.CAUTIOUS_REWRITE
            else "DOCUMENT_INTERNAL"
            if action is SearchRewriteType.EDITORIAL_REWRITE
            else "SAFE_EDITORIAL"
        )

    return SearchRewriteDecision(
        item_id=_wire_text(row.get("item_id")) or bundle.item_id,
        paragraph_id=(
            _wire_text(row.get("paragraph_id"))
            or bundle.paragraph_id
            or paragraph.paragraph_id
        ),
        rewrite_required=rewrite_required,
        eligible=eligible,
        search_rewrite_type=action,
        public_rewrite_type=public_rewrite_type,
        reason=_wire_text(row.get("reason")),
        basis=_wire_text(row.get("basis")),
        target_text=_wire_text(row.get("target_text")),
        rewrite_instruction=rewrite_instruction,
        replacement_fact=_wire_text(row.get("replacement_fact")),
        replacement_text=replacement_text,
        source_ids=source_ids,
        source_urls=source_urls,
        answer=(
            _wire_text(row.get("answer"))
            if row.get("answer") is not None
            else bundle.answer
        ),
        evidence_type=evidence_type,
        source_confidence=source_confidence,
        metadata={
            **dict(bundle.metadata),
            **metadata,
            "unified_rewrite_generated": bool(replacement_text),
            "direct_decision_source": "UNIFIED_JUDGMENT_WITH_FIRST_REWRITE",
        },
        source_ids_by_paragraph=source_ids_by_paragraph,
    )


class QwenSearchRewriteJudgmentLlmClient:
    """AI Search direct rewrite judgment adapter."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        method: str = "function_calling",
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "search_rewrite",
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "search_rewrite"
        self._chain: Any | None = None

    def _invoke_config(self, operation: str) -> dict[str, Any]:
        config: dict[str, Any] = {
            "run_name": f"{self._run_name}.{operation}",
        }
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def _get_chain(self):
        if self._chain is None:
            try:
                self._chain = self._chat.with_structured_output(
                    _SearchRewriteDecisionStructured,
                    method=self._method,
                    include_raw=True,
                )
            except TypeError:
                # Compatibility with older LangChain providers.
                try:
                    self._chain = self._chat.with_structured_output(
                        _SearchRewriteDecisionStructured,
                        method=self._method,
                    )
                except Exception:
                    self._chain = None
            except Exception:
                self._chain = None
        return self._chain

    def judge(
        self,
        bundle: AISearchEvidenceBundle,
        paragraph: ParagraphRecord,
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> SearchRewriteDecision:
        prompt = _build_search_rewrite_prompt(
            bundle,
            paragraph,
            session_context,
            query_time_range,
        )
        chain = self._get_chain()
        if chain is not None:
            try:
                result = chain.invoke(
                    prompt,
                    config=self._invoke_config("unified_judgment"),
                )
                if isinstance(result, dict) and (
                    "parsed" in result or "raw" in result or "parsing_error" in result
                ):
                    parsed = result.get("parsed")
                    if isinstance(parsed, SearchRewriteDecision):
                        return parsed
                    if isinstance(parsed, (_SearchRewriteDecisionStructured, dict)):
                        return _normalize_search_rewrite_structured(
                            parsed,
                            bundle=bundle,
                            paragraph=paragraph,
                        )
                    recovered = _structured_payload_from_raw(result.get("raw"))
                    if recovered is not None:
                        return _normalize_search_rewrite_structured(
                            recovered,
                            bundle=bundle,
                            paragraph=paragraph,
                        )
                    parsing_error = result.get("parsing_error")
                    if parsing_error is not None:
                        raise parsing_error
                if isinstance(result, (_SearchRewriteDecisionStructured, dict)):
                    return _normalize_search_rewrite_structured(
                        result,
                        bundle=bundle,
                        paragraph=paragraph,
                    )
                if isinstance(result, SearchRewriteDecision):
                    return result
                recovered = _structured_payload_from_raw(result)
                if recovered is not None:
                    return _normalize_search_rewrite_structured(
                        recovered,
                        bundle=bundle,
                        paragraph=paragraph,
                    )
            except Exception as exc:
                compact = re.sub(r"\s+", " ", str(exc)).strip()[:800]
                logger.warning(
                    "search rewrite unified judgment structured output failed: %s: %s",
                    type(exc).__name__,
                    compact,
                )
        fallback = _invoke_json_fallback(
            self._chat,
            prompt,
            _SearchRewriteDecisionStructured,
            config=self._invoke_config("unified_judgment_fallback"),
        )
        assert isinstance(fallback, _SearchRewriteDecisionStructured)
        return _normalize_search_rewrite_structured(
            fallback,
            bundle=bundle,
            paragraph=paragraph,
        )


class _ParagraphJudgmentStructured(BaseModel):
    """Wire schema for the non-generative full-document Judgment seam."""

    model_config = ConfigDict(extra="allow")

    rewrite_required: Any = False
    rewrite_type: Any = None
    diagnosis_title: Any = None
    diagnosis_content: Any = None
    revision_reason_plan: Any = None
    revision_basis: Any = None
    reason: Any = None
    basis: Any = None
    rewrite_instruction: Any = None
    protected_constraints: Any = None
    source_ids: Any = None
    source_urls: Any = None
    structured_result_ids: Any = None


def _structured_context_for_judgment(
    structured_snapshots: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Keep the provisional business ID visible in Judgment's compact context."""

    context: list[dict[str, object]] = []
    for row in structured_snapshots:
        task_ids = list(row.get("task_ids") or row.get("target_task_ids") or [])
        context.append(
            {
                "structured_result_id": row.get("structured_result_id"),
                "task_id": task_ids[0] if task_ids else None,
                "task_ids": task_ids,
                "paragraph_id": row.get("paragraph_id"),
                "scenario_key": row.get("scenario_key"),
                "tool_name": row.get("tool_name"),
                "status": row.get("status"),
                "summary": row.get("result_summary") or row.get("query_summary"),
                "query_summary": row.get("query_summary"),
                "row_count": row.get("row_count"),
                "column_count": row.get("column_count")
                or row.get("structured_column_count"),
            }
        )
    return context


class QwenParagraphJudgmentLlmClient:
    """Paragraph-level decision adapter; it deliberately cannot emit prose."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "paragraph_judgment",
    ) -> None:
        self._chat = chat_model
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "paragraph_judgment"

    def _config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"run_name": self._run_name}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def judge_paragraph(
        self,
        paragraph: ParagraphRecord,
        internal_claims: list[Hypothesis],
        external_tasks: list[Hypothesis],
        ai_search_bundles: list[AISearchEvidenceBundle],
        structured_snapshots: list[dict[str, object]],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> ParagraphJudgmentDecision:
        available_ids = list(
            dict.fromkeys(
                source_id for bundle in ai_search_bundles for source_id in bundle.source_ids
            )
        )
        available_urls = list(
            dict.fromkeys(
                source_url for bundle in ai_search_bundles for source_url in bundle.source_urls
            )
        )
        available_structured_ids = [
            str(row.get("structured_result_id"))
            for row in structured_snapshots
            if row.get("structured_result_id")
        ]
        payload = {
            "paragraph_id": paragraph.paragraph_id,
            "paragraph_role": paragraph.role.value,
            "paragraph_summary": paragraph.summary,
            "paragraph": paragraph.original_content,
            "internal_claims": [
                {"id": item.hypothesis_id, "claim": item.text} for item in internal_claims
            ],
            "external_search_tasks": [
                {"id": item.hypothesis_id, "claim": item.text, "query": item.verification_query}
                for item in external_tasks
            ],
            "ai_search": [
                {
                    # issue #42：bundle answer 是「来源实证 + LLM 推测」混合体，
                    # 不下传任何 prompt；裁决材料仅为来源 title/url/summary 节选。
                    "sources": [
                        {
                            "source_id": source.source_id,
                            "url": source.url,
                            "title": source.title,
                            "summary": source.summary or source.snippet,
                        }
                        for source in bundle.sources[:5]
                    ],
                }
                for bundle in ai_search_bundles
            ],
            "structured_snapshots": _structured_context_for_judgment(
                structured_snapshots
            ),
            "session_context": session_context.model_dump(mode="json"),
            "query_time_range": query_time_range.model_dump(mode="json"),
        }
        prompt = (
            "你是段落 Judgment 节点。你绝不允许撰写或返回任何替换文本、目标文本或最终段落。"
            "只返回 JSON 字段 rewrite_required、rewrite_type、diagnosis_title、"
            "diagnosis_content、revision_reason_plan、revision_basis、reason、basis、"
            "rewrite_instruction、protected_constraints、source_ids、source_urls、"
            "structured_result_ids。在撰写任何说明文字之前，先依据全部所提供的工作事项"
            "决定 KEEP/REWRITE 与 rewrite_type。只要一个或多个具体的内部事项或适用的"
            "证据事项要求做出安全修改，即使段落整体较强或较完整，仍应判 REWRITE。"
            "合并本段所有兼容的工作事项要求，不要只保留最后一个事项。"
            "structured_result_ids 只能从其取值实质支撑该裁决的、已提供的成功 "
            "Structured 结果中选取；绝不能仅因某个 Structured 结果存在就选它。"
            "即使没有选取任何 WEB 来源，被选中的 Structured 结果也是有效的事实证据。"
            "对于带有可用引文的 external_search_task，给出一个完整的循证改写裁决："
            "只选取有用的来源 id，设 rewrite_required=true，并使用 EVIDENCE_ENHANCEMENT，"
            "除非所选证据明确反驳原文的事实陈述，此时使用 FACT_CORRECTION。"
            "支持段落的证据不是 KEEP 的理由：在 basis 中说明所选证据确立了什么，"
            "在 rewrite_instruction 中说明如何保留、补充、限定或修正段落。"
            "除非所选证据直接证明更严格的本地取值与规范要求无效，否则予以保留。"
            "仅当没有可用引文留存、证据无关、或无法支撑安全改写时，才对某个外部事项判 KEEP。"
            "对来源支撑的外部事项不要使用 EDITORIAL_REWRITE；措辞或结构上的改进写进 "
            "rewrite_instruction。只有在裁决固定之后，才用流畅的简体中文撰写所有面向"
            "产品的字段。判 KEEP 时，diagnosis_title 必须为 8-20 个汉字，并结合段落的"
            "实际主题与其已展现的强项。不要使用通用套话标题，如 内容结构完整、"
            "主题与层级定位清晰、要素与流程衔接完整，也不要只在标题后追加通用后缀。"
            "diagnosis_content 通常应为 120-220 个汉字，必须从完整段落中识别两到四个"
            "完整的实质要素，说明它们之间的关系，阐明为何不存在可执行的缺陷，并以恰好"
            "一句保留结论收尾。不要只概括标题、首句与末句。绝不使用按字符截断的碎片、"
            "在残句后追加 等 之类的填充、暴露 Markdown/内部标识符、或从偶然关键词中"
            "取标题。KEEP 说明不得出现 需要调整、需要补充、需进一步明确、建议修改、"
            "仍需完善 或任何等价的未决行动表述。判 REWRITE 时，diagnosis_content 通常"
            "应为 140-280 个汉字，说明当前内容、确切问题、所选行动、支撑依据与保护边界。"
            "诊断与修订依据须保持段落特异性并限定在证据范围内；这些说明字段不得改变"
            "已经固定的裁决或 rewrite type。revision_reason_plan 必须描述预期的文本"
            "操作，而不是内部工作流状态。revision_basis 必须是面向用户的证据摘要："
            "内部修改要指出原句/结构的具体问题并声明未使用外部事实；外部修改要点名"
            "所选来源、概括其支持的具体主张、将其与本段关联，并给出简明的适用边界。"
            "不要输出原始片段、附件1、相关完整表述、DOCUMENT_INTERNAL、candidate、"
            "fallback、Validator、fact_closed、内部 id、原始 JSON 或重复的限制文字。"
            "对每个所选来源，在 basis 与 rewrite_instruction 中识别其实际的机构、"
            "专业、人群、地区与政策适用范围。外部机构的成果、比率、比例、数值、规则"
            "或要求只能作为外部参考、比较案例、基准或下限呈现；绝不将其转移为当前"
            "专业的事实、成就或义务。地区政策只有在其适用范围与当前地区一致时才具有"
            "直接约束力；适用的国家层面来源或明确针对当前专业的来源可以直接使用。"
            "指令保持简洁，只使用能实质改善段落的证据。"
            "rewrite_type 只能是 FACT_CORRECTION、EVIDENCE_ENHANCEMENT、"
            "EDITORIAL_REWRITE 或 KEEP。谨慎措辞是一种指令策略，绝不是 rewrite_type。"
            "来源 id/url 只能从已提供的来源中选取。按以下优先级执行：硬事实与 API "
            "约束、证据/保护约束、已接受的裁决、user_prompt，最后是默认编辑指引。"
            "user_prompt 只指导相关性，绝不是证据，也不能授权无支撑的添加或削弱"
            "本地要求。\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        parsed = _invoke_json_fallback(
            self._chat,
            prompt,
            _ParagraphJudgmentStructured,
            config=self._config(),
        )
        assert isinstance(parsed, _ParagraphJudgmentStructured)
        row = parsed.model_dump()
        raw_type = str(row.get("rewrite_type") or "KEEP").strip().upper()
        aliases = {
            "FACT_UPDATE": "FACT_CORRECTION",
            "EVIDENCE_AUGMENT": "EVIDENCE_ENHANCEMENT",
            "PARTIAL_SUPPORT_REWRITE": "EVIDENCE_ENHANCEMENT",
            "CAUTIOUS_REWRITE": "EDITORIAL_REWRITE",
        }
        raw_type = aliases.get(raw_type, raw_type)
        rewrite_type = (
            ParagraphJudgmentRewriteType(raw_type)
            if raw_type in {item.value for item in ParagraphJudgmentRewriteType}
            else None
        )
        if raw_type == "KEEP":
            rewrite_type = None

        def values(value: Any) -> list[str]:
            items = value if isinstance(value, (list, tuple, set)) else [value]
            return list(
                dict.fromkeys(str(item).strip() for item in items if item and str(item).strip())
            )

        selected_ids = [item for item in values(row.get("source_ids")) if item in available_ids][:5]
        selected_urls = [item for item in values(row.get("source_urls")) if item in available_urls][:5]
        selected_structured_ids = [
            item
            for item in values(row.get("structured_result_ids"))
            if item in set(available_structured_ids)
        ]
        reason = str(row.get("reason") or "").strip()
        basis = str(row.get("basis") or "").strip()
        revision_reason_plan = str(row.get("revision_reason_plan") or "").strip()
        revision_basis = str(row.get("revision_basis") or "").strip()
        try:
            confidence = min(1.0, max(0.0, float(row.get("confidence") or 0.8)))
        except (TypeError, ValueError):
            confidence = 0.8
        if selected_ids and not selected_urls:
            source_url_by_id = {
                source.source_id: source.url
                for bundle in ai_search_bundles
                for source in bundle.sources
                if source.url
            }
            selected_urls = [source_url_by_id[item] for item in selected_ids if item in source_url_by_id]
        has_sources = bool(available_ids)
        has_answer = any((bundle.answer or "").strip() for bundle in ai_search_bundles)
        return ParagraphJudgmentDecision(
            paragraph_id=paragraph.paragraph_id,
            rewrite_type=rewrite_type,
            diagnosis_title=str(row.get("diagnosis_title") or "").strip(),
            diagnosis_content=str(row.get("diagnosis_content") or "").strip(),
            revision_reason_plan=revision_reason_plan,
            revision_basis=revision_basis,
            reason=reason,
            basis=basis,
            rewrite_instruction=str(row.get("rewrite_instruction") or "").strip(),
            confidence=confidence,
            protected_constraints=values(row.get("protected_constraints")),
            source_ids=selected_ids,
            source_urls=selected_urls,
            structured_result_ids=selected_structured_ids,
            evidence_type=(
                AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
                if has_sources
                else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
                if has_answer
                else None
            ),
            source_confidence=(
                AISearchSourceConfidence.MULTI_SOURCE
                if has_sources
                else AISearchSourceConfidence.ANSWER_ONLY
                if has_answer
                else AISearchSourceConfidence.UNKNOWN
            ),
            metadata={"judgment_provider": "openai_compatible"},
        )


class QwenParagraphRewriteLlmClient:
    """plan→write split adapter for the simplified full-document Rewrite node.

    Issue #16 splits the rewrite stage into two LLM calls:

    * ``plan_rewrite`` — the **plan** call. Structured output
      (``RewriteMapEnvelope``) via ``with_structured_output``; the thinking knob
      (``enable_thinking`` / ``thinking_budget``) may be enabled on this call
      because it carries the reasoning load.
    * ``write_rewrite`` — the **write** call. Plain ``chat.invoke`` (no
      structured output, thinking always off — ADR-0006 cost escape hatch).
      Mechanically substitutes the approved map into the original paragraph.

    ``rewrite_paragraph`` is kept as a binary-compatible single-pass wrapper
    (plan→write, no retries) so legacy call sites that have not migrated to the
    explicit plan/write seam keep working; the production orchestrator
    (``rewrite_one``) calls ``plan_rewrite`` / ``write_rewrite`` directly so it
    owns the plan-gate / write-gate retry loop.
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        enable_thinking: bool = False,
        thinking_budget: int | None = None,
        method: str = "function_calling",
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "paragraph_rewrite",
    ) -> None:
        self._chat = chat_model
        self._enable_thinking = enable_thinking
        self._thinking_budget = thinking_budget
        self._method = method
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "paragraph_rewrite"
        self._plan_chain: Any = None
        self._write_chain: Any = None

    def _invoke_config(self, operation: str) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        config["run_name"] = f"{self._run_name}-{operation}"
        return config

    def _get_plan_chain(self) -> Any:
        # Plan carries the reasoning load; thinking may be enabled.
        if self._plan_chain is None:
            bound: Any = self._chat
            thinking = _thinking_extra_body(self._enable_thinking, self._thinking_budget)
            if thinking is not None:
                bound = bound.bind(extra_body=thinking)
            self._plan_chain = bound.with_structured_output(
                RewriteMapEnvelope, method=self._method
            )
        return self._plan_chain

    def _get_write_chain(self) -> BaseChatModel:
        # Write is mechanical execution; thinking is always off (ADR-0006).
        return self._chat

    def plan_rewrite(
        self,
        *,
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        sources: list[Source],
        session_context: SessionContext,
        retry_feedback: str | None = None,
    ) -> RewriteMapEnvelope | None:
        """Plan call: emit a structured ``RewriteMap`` for the paragraph.

        Returns ``None`` only on a transport-level failure the caller treats as
        an honest no-op (degrade to KEEP). An honest-empty map is an envelope
        with ``map.honest_empty=True`` (or empty ``entries``), NOT ``None``.

        ``retry_feedback``（issue #37）：上一次输出的代码级校验失败原因，
        并入 prompt 尾部供 LLM 针对性修正。
        """

        # Deferred import avoids an import cycle between the rewrite package
        # (whose ``__init__`` eagerly imports ``rewrite_paragraphs``) and this
        # adapter module.
        from agents.rewrite.plan_prompt import build_plan_prompt

        prompt = build_plan_prompt(
            paragraph=paragraph,
            decision=decision,
            sources=sources,
            session_context=session_context,
        )
        if retry_feedback:
            prompt += (
                "\n\n上一次输出的 rewrite_map 未通过代码校验。请根据下列原因"
                "逐条修正，重新输出完整的 JSON：\n" + retry_feedback
            )
        config = self._invoke_config("plan")
        try:
            result = self._get_plan_chain().invoke(prompt, config=config)
        except TypeError:
            result = self._get_plan_chain().invoke(prompt)
        if isinstance(result, RewriteMapEnvelope):
            return result
        try:
            return _invoke_json_fallback(
                self._chat, prompt, RewriteMapEnvelope, config=config
            )
        except Exception:  # noqa: BLE001
            return None

    def write_rewrite(
        self,
        *,
        rewrite_map: RewriteMap,
        paragraph: ParagraphRecord,
        sources: list[Source],
    ) -> ParagraphRewriteText:
        """Write call: mechanically execute the approved map into prose."""

        from agents.rewrite.write_prompt import build_write_prompt

        prompt = build_write_prompt(
            paragraph=paragraph,
            approved_map=rewrite_map,
            sources=sources,
        )
        config = self._invoke_config("write")
        try:
            result = self._get_write_chain().invoke(prompt, config=config)
        except TypeError:
            result = self._get_write_chain().invoke(prompt)
        raw = _message_text(result).strip()
        try:
            parsed = _json_object_from_text(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            proposed_text = str(
                parsed.get("proposed_text")
                or parsed.get("rewritten_text")
                or parsed.get("revised_text")
                or ""
            ).strip()
            if proposed_text:
                return ParagraphRewriteText(
                    proposed_text,
                    str(parsed.get("applied_change_summary") or ""),
                )
        # Backward-compatible transport fallback for gateways/test doubles that
        # still return plain paragraph text. Result Projection observes this via
        # the generic revision-reason fallback counter.
        return ParagraphRewriteText(raw)

    def rewrite_paragraph(
        self,
        *,
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        sources: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> ParagraphRewriteText:
        """Binary-compat single-pass wrapper: plan→write (no gate retries).

        The production orchestrator calls ``plan_rewrite`` / ``write_rewrite``
        directly so it owns the plan-gate / write-gate retry loop. This wrapper
        keeps older call sites working.
        """

        envelope = self.plan_rewrite(
            paragraph=paragraph,
            decision=decision,
            sources=sources,
            session_context=session_context,
        )
        if envelope is None or envelope.map.honest_empty or not envelope.map.entries:
            return ParagraphRewriteText("")
        return self.write_rewrite(
            rewrite_map=envelope.map,
            paragraph=paragraph,
            sources=sources,
        )



# --------------------------------------------------------------------------- #
# planner 链路真实 adapter（document_summarize / paragraph_planner / credibility_judge）
# --------------------------------------------------------------------------- #


class _DocumentSummaryEnvelope(BaseModel):
    """document_summarize 结构化输出信封（e2e fake 可经 schema 注册 canned 覆盖）。"""

    model_config = ConfigDict(extra="ignore")

    summary: str = ""


class QwenDocumentSummarizeLlmClient:
    """文档摘要 adapter：整篇文档纯文本 → 指定字数区间的中文摘要。

    主路 ``with_structured_output``（与 parse / judgment / rewrite 各 seam 同形），
    网关不支持 function_calling 时回退纯文本 invoke。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "document_summarize",
    ) -> None:
        self._chat = chat_model
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "document_summarize"
        self._chain: Any = None

    def _get_chain(self) -> Any:
        if self._chain is None:
            try:
                self._chain = self._chat.with_structured_output(
                    _DocumentSummaryEnvelope,
                    method="function_calling",
                )
            except Exception:
                self._chain = None
        return self._chain

    def _config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"run_name": self._run_name}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def __call__(
        self,
        document_text: str,
        min_length: int = DOCUMENT_SUMMARY_LENGTH_MIN,
        max_length: int = DOCUMENT_SUMMARY_LENGTH_MAX,
    ) -> str:
        prompt = (
            "你是一名中文文档摘要撰写器。请通读下面的完整文档，输出一段"
            f"{min_length} 到 {max_length} 字的简体中文摘要。\n"
            "要求：概括文档的主题、核心论点与关键结论；只输出摘要正文，不要标题、"
            "不要列表、不要解释、不要使用 Markdown；不得编造文档中不存在的事实。\n\n"
            f"文档全文：\n{document_text}"
        )
        summary = ""
        chain = self._get_chain()
        if chain is not None:
            try:
                raw = chain.invoke(prompt, config=self._config())
                if isinstance(raw, _DocumentSummaryEnvelope):
                    summary = raw.summary.strip()
                elif isinstance(raw, dict):
                    summary = str(raw.get("summary") or "").strip()
            except Exception as exc:
                logger.warning(
                    "document_summarize: 结构化输出失败，回退纯文本: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        if not summary:
            try:
                raw = self._chat.invoke(prompt, config=self._config())  # type: ignore[arg-type]
            except TypeError:
                raw = self._chat.invoke(prompt)
            summary = _message_text(raw).strip()
        if not summary:
            raise ValueError("文档摘要为空")
        if not min_length <= len(summary) <= max_length:
            logger.warning(
                "document_summarize: 摘要长度 %d 字，超出 [%d, %d] 区间",
                len(summary),
                min_length,
                max_length,
            )
        return summary


class _PlannerEditPointRow(BaseModel):
    """paragraph_planner 单个改写点的宽松 wire schema（adapter 内再逐条归一化）。

    issue #34：线格式保持单 schema（Qwen function calling 对 oneOf/anyOf 判别联合
    的支持不可靠，采用 issue 既定的降级方案）。既定降级的字面形态是「单 schema +
    model_validator 交叉校验」，实现时把交叉校验放在归一化层
    （:func:`_normalize_edit_point_row`）而非 pydantic model_validator——
    model_validator 只能整批拒绝（一次 structured output 全灭），归一化层可以
    逐行丢弃违例行并保留合法行，语义更强；交叉校验的契约内容不变。
    领域层 EditPoint 是判别联合，非法状态下游不可表示。
    """

    model_config = ConfigDict(extra="ignore")

    edit_class: str = "KEEP"
    original_anchor: str | None = None
    scope_description: str = ""
    rewrite_instruction: str | None = None
    retrieval_query: str | None = None
    advantages: str | None = None
    disadvantages: str | None = None
    rewrite_direction: str | None = None
    retrieval_direction: str | None = None


class _PlannerArithmeticClaimRow(BaseModel):
    """paragraph_planner 上报的疑似算术声明的宽松 wire schema（issue #34 根因三）。

    LLM 只负责发现：分项数值、声称的合计/占比、出处原文片段。
    裁决（解析数字、重算）由确定性代码完成，不在本层。
    """

    model_config = ConfigDict(extra="ignore")

    items: list[str] = Field(default_factory=list)
    claimed_total: str | None = None
    claimed_share: str | None = None
    share_basis: str | None = None
    source_excerpt: str = ""


class _ParagraphPlanEnvelope(BaseModel):
    model_config = ConfigDict(extra="ignore")

    edit_points: list[_PlannerEditPointRow] = Field(default_factory=list)
    suspected_arithmetic_claims: list[_PlannerArithmeticClaimRow] = Field(
        default_factory=list
    )


_PLANNER_EDIT_CLASSES = frozenset({"KEEP", "EDITORIAL", "RETRIEVAL_AUGMENTED"})

# 判别联合各类别的载荷/推理字段集——单一出处是 planner_model 的 TypedDict 注解，
# 契约演进（增删字段）时本层与离线检查（scripts/trace_report.py）自动跟随。
_POINT_COMMON_FIELDS = frozenset({"paragraph_id", "edit_class", "scope_description"})
_EDITORIAL_PAYLOAD_FIELDS = tuple(
    name for name in EditorialPoint.__annotations__ if name not in _POINT_COMMON_FIELDS
)
_RETRIEVAL_PAYLOAD_FIELDS = tuple(
    name for name in RetrievalPoint.__annotations__ if name not in _POINT_COMMON_FIELDS
)
# KEEP 契约外字段（issue #34）= 两个载荷类别的字段并集：KEEP 点不得携带。
_KEEP_FORBIDDEN_FIELDS = tuple(
    dict.fromkeys(_EDITORIAL_PAYLOAD_FIELDS + _RETRIEVAL_PAYLOAD_FIELDS)
)


def _nonempty(value: str | None) -> str | None:
    """去空白后的非空字符串；空白/None 归一为 None。"""

    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _required_payload(
    row: _PlannerEditPointRow, fields: tuple[str, ...]
) -> tuple[dict[str, str], list[str]]:
    """按字段集提取去空白后的必填值；(已填映射, 缺失字段名列表)。"""

    values: dict[str, str] = {}
    missing: list[str] = []
    for name in fields:
        value = _nonempty(getattr(row, name))
        if value is None:
            missing.append(name)
        else:
            values[name] = value
    return values, missing


def _normalize_edit_point_row(
    row: _PlannerEditPointRow,
    edit_class: str,
    paragraph_id: str,
) -> EditPoint | None:
    """把宽松 wire 行归一化为判别联合成员；违反类别契约的行返回 None（丢弃）。

    - KEEP：剥离全部契约外字段（LLM 违规填写时记录 warning），只保留三字段；
    - EDITORIAL / RETRIEVAL_AUGMENTED：类别必填字段（见 planner_model 判别联合）
      缺一即丢弃。
    """

    scope = row.scope_description.strip()
    if edit_class == "KEEP":
        violated = [
            name
            for name in _KEEP_FORBIDDEN_FIELDS
            if _nonempty(getattr(row, name)) is not None
        ]
        if violated:
            logger.warning(
                "paragraph_planner/%s: KEEP 改写点携带契约外字段 %s，已按契约剥离",
                paragraph_id,
                violated,
            )
        return KeepPoint(
            paragraph_id=paragraph_id,
            edit_class="KEEP",
            scope_description=scope or "保持原文",
        )
    if edit_class == "EDITORIAL":
        payload, missing = _required_payload(row, _EDITORIAL_PAYLOAD_FIELDS)
        if missing:
            logger.warning(
                "paragraph_planner/%s: EDITORIAL 改写点缺必填字段 %s，丢弃该改写点",
                paragraph_id,
                missing,
            )
            return None
        return EditorialPoint(
            paragraph_id=paragraph_id,
            edit_class="EDITORIAL",
            original_anchor=payload["original_anchor"],
            scope_description=scope,
            rewrite_instruction=payload["rewrite_instruction"],
            advantages=payload["advantages"],
            disadvantages=payload["disadvantages"],
            rewrite_direction=payload["rewrite_direction"],
        )
    payload, missing = _required_payload(row, _RETRIEVAL_PAYLOAD_FIELDS)
    if missing:
        logger.warning(
            "paragraph_planner/%s: RETRIEVAL_AUGMENTED 改写点缺必填字段 %s，丢弃该改写点",
            paragraph_id,
            missing,
        )
        return None
    return RetrievalPoint(
        paragraph_id=paragraph_id,
        edit_class="RETRIEVAL_AUGMENTED",
        original_anchor=payload["original_anchor"],
        scope_description=scope,
        retrieval_query=payload["retrieval_query"],
        advantages=payload["advantages"],
        disadvantages=payload["disadvantages"],
        retrieval_direction=payload["retrieval_direction"],
    )


def _normalize_arithmetic_claim_rows(
    rows: list[_PlannerArithmeticClaimRow],
    paragraph_id: str,
) -> list[ArithmeticClaim]:
    """归一化疑似算术声明：出处片段与至少一项声称（合计或占比）为必要条件。

    占比声称必须有分母（share_basis）；items 至少一条。不满足的行无法被确定性
    代码裁决，丢弃并记录 warning。
    """

    claims: list[ArithmeticClaim] = []
    for row in rows:
        items = [item.strip() for item in row.items if item and item.strip()]
        claimed_total = _nonempty(row.claimed_total)
        claimed_share = _nonempty(row.claimed_share)
        share_basis = _nonempty(row.share_basis)
        source_excerpt = row.source_excerpt.strip()
        if not source_excerpt or not items:
            logger.warning(
                "paragraph_planner/%s: 疑似算术声明缺出处片段或分项数值，丢弃",
                paragraph_id,
            )
            continue
        if claimed_total is None and claimed_share is None:
            logger.warning(
                "paragraph_planner/%s: 疑似算术声明无合计/占比声称，丢弃",
                paragraph_id,
            )
            continue
        if claimed_share is not None and share_basis is None:
            logger.warning(
                "paragraph_planner/%s: 占比声称缺分母片段，丢弃该占比声称",
                paragraph_id,
            )
            claimed_share = None
            if claimed_total is None:
                continue
        claims.append(
            ArithmeticClaim(
                paragraph_id=paragraph_id,
                items=items,
                claimed_total=claimed_total,
                claimed_share=claimed_share,
                share_basis=share_basis,
                source_excerpt=source_excerpt,
            )
        )
    return claims


class QwenParagraphPlannerLlmClient:
    """段落改写规划 adapter：单段落 + 上下文 → 改写点判别联合 + 疑似算术声明。

    主路 ``with_structured_output``（与 parse / judgment / rewrite 各 seam 同形），
    网关不支持 function_calling 或返回无法归一的对象时回退 ``_invoke_json_fallback``。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "paragraph_planner",
    ) -> None:
        self._chat = chat_model
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "paragraph_planner"
        self._chain: Any = None

    def _get_chain(self) -> Any:
        if self._chain is None:
            try:
                self._chain = self._chat.with_structured_output(
                    _ParagraphPlanEnvelope,
                    method="function_calling",
                )
            except Exception:
                self._chain = None
        return self._chain

    def _config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"run_name": self._run_name}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        arguments_summary: str,
        document_summary: str,
        prefetch_data: str,
        valid_prefetch_ids: frozenset[str],
        max_edit_points: int = 5,
    ) -> ParagraphPlanResult:
        whitelist = "、".join(sorted(valid_prefetch_ids)) or "（无可用预取 ID）"
        payload = {
            "paragraph_id": paragraph_id,
            "paragraph_text": paragraph_text,
            "arguments_summary": arguments_summary,
            "document_summary": document_summary,
            "prefetch_data": prefetch_data,
        }
        prompt = (
            "你是文档改写规划器。给定一个段落及其上下文，判断该段落需要哪些改写，"
            f"输出 1 到 {max_edit_points} 个改写点。\n"
            "每个改写点必须归类为三类之一：\n"
            "- EDITORIAL：纯文字编辑（语病、结构、表述），不依赖外部资料；\n"
            "- RETRIEVAL_AUGMENTED：需要检索外部资料佐证或修正（事实过时、数据存疑、缺少证据）。\n"
            "- KEEP：仅在段落质量优秀，与文档整体一致，所有论点都有引用事实佐证时，保持原文不变；\n"
            "规则：\n"
            f"1. 至少输出 1 个改写点，最多 {max_edit_points} 个；\n"
            "2. EDITORIAL 与 RETRIEVAL_AUGMENTED 必须给出 original_anchor（逐字摘自段落"
            "原文的精确子串），标明本改写点作用的原文片段；KEEP 不得填写 "
            "original_anchor、rewrite_instruction、retrieval_query 及任何推理字段；\n"
            "3. scope_description 用简体中文简述改写范围。\n"
            "4. EDITORIAL 必须给出 rewrite_instruction（具体、可执行的改写指令，简体中文），"
            "并填写 advantages、disadvantages、rewrite_direction 三项推理过程"
            "（简体中文），供人工审阅。\n"
            "5. RETRIEVAL_AUGMENTED 必须给出 retrieval_query（明确的检索问题，简体中文），"
            "并填写 advantages、disadvantages、retrieval_direction 三项推理过程"
            "（简体中文），供人工审阅；如需引用预取数据，只能从下列合法预取 ID 中选择，"
            f"不得编造其他 ID：{whitelist}\n"
            "6. 若段落中出现分项数值与合计或占比的声称，且你怀疑其不一致，在 "
            "suspected_arithmetic_claims 中逐条报告：items 填各分项数值的原文片段，"
            "claimed_total 填声称合计的原文片段（无合计声称为 null），claimed_share "
            "填声称占比的原文片段（无占比声称为 null），share_basis 填占比分母的原文"
            "片段（无占比声称为 null），source_excerpt 填该声明出处的原文片段；"
            "没有疑似算术声明时输出空列表。你只负责发现，是否成立由程序核验。\n"
            "7. 预取数据、论证结构与文档摘要都是判断依据；\n"
            "只输出满足 schema 的 JSON，不要输出解释。\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        parsed: _ParagraphPlanEnvelope | None = None
        chain = self._get_chain()
        if chain is not None:
            try:
                raw = chain.invoke(prompt, config=self._config())
                if isinstance(raw, _ParagraphPlanEnvelope):
                    parsed = raw
                elif isinstance(raw, dict):
                    parsed = _ParagraphPlanEnvelope.model_validate(raw)
            except Exception as exc:
                logger.warning(
                    "paragraph_planner/%s: 结构化输出失败，回退 JSON 文本: %s: %s",
                    paragraph_id,
                    type(exc).__name__,
                    exc,
                )
        if parsed is None:
            fallback = _invoke_json_fallback(
                self._chat,
                prompt,
                _ParagraphPlanEnvelope,
                config=self._config(),
            )
            assert isinstance(fallback, _ParagraphPlanEnvelope)
            parsed = fallback
        # 先过滤非法 edit_class 再截断：非法行不占用 max_edit_points 额度。
        # 判别联合交叉校验（issue #34）：KEEP 强制剥离契约外字段；
        # EDITORIAL / RETRIEVAL_AUGMENTED 缺必填字段的行整条丢弃——
        # 通过归一化的行在类型层就是合法判别联合成员。
        edit_points: list[EditPoint] = []
        dropped = 0
        for row in parsed.edit_points:
            edit_class = row.edit_class.strip().upper()
            if edit_class not in _PLANNER_EDIT_CLASSES:
                logger.warning(
                    "paragraph_planner/%s: 非法 edit_class %r，跳过该改写点",
                    paragraph_id,
                    row.edit_class,
                )
                continue
            if len(edit_points) >= max_edit_points:
                dropped += 1
                continue
            point = _normalize_edit_point_row(row, edit_class, paragraph_id)
            if point is not None:
                edit_points.append(point)
        if dropped:
            logger.warning(
                "paragraph_planner/%s: 截断 %d 个超出 max_edit_points=%d 的改写点",
                paragraph_id,
                dropped,
                max_edit_points,
            )
        claims = _normalize_arithmetic_claim_rows(
            parsed.suspected_arithmetic_claims, paragraph_id
        )
        return ParagraphPlanResult(
            edit_points=edit_points,
            suspected_arithmetic_claims=claims,
        )


class _EditPointJudgmentRow(BaseModel):
    """credibility_judge 单个改写点判断的宽松 schema。"""

    model_config = ConfigDict(extra="ignore")

    edit_point_index: int = 0
    citation_quality: str | None = None
    rewrite_signal: str = "KEEP"
    rewrite_reason: str = ""
    refined_rewrite_instruction: str | None = None


class _CredibilityJudgmentEnvelope(BaseModel):
    model_config = ConfigDict(extra="ignore")

    paragraph_credibility: str = "doubtful"
    edit_point_judgments: list[_EditPointJudgmentRow] = Field(default_factory=list)


_CITATION_QUALITIES = frozenset({"sufficient", "insufficient", "irrelevant"})
_PARAGRAPH_CREDIBILITIES = frozenset({"credible", "doubtful", "error"})


class QwenCredibilityJudgeLlmClient:
    """可信度判断 adapter：单段落 + 全部改写点 + 检索结果 → 段落级质量闸门判断。

    主路 ``with_structured_output``（与 parse / judgment / rewrite 各 seam 同形），
    网关不支持 function_calling 或返回无法归一的对象时回退 ``_invoke_json_fallback``。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "credibility_judge",
    ) -> None:
        self._chat = chat_model
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "credibility_judge"
        self._chain: Any = None

    def _get_chain(self) -> Any:
        if self._chain is None:
            try:
                self._chain = self._chat.with_structured_output(
                    _CredibilityJudgmentEnvelope,
                    method="function_calling",
                )
            except Exception:
                self._chain = None
        return self._chain

    def _config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"run_name": self._run_name}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        edit_points: list[dict[str, str | None]],
        citations_text: str,
        valid_citation_ids: frozenset[str],
        document_summary: str,
        arithmetic_errors: str = NO_ARITHMETIC_ERROR_TEXT,
    ) -> ParagraphCredibilityJudgment:
        whitelist = "、".join(sorted(valid_citation_ids)) or "（无可用 citation ID）"
        payload = {
            "paragraph_id": paragraph_id,
            "paragraph_text": paragraph_text,
            "edit_points": [
                {"edit_point_index": index, **point}
                for index, point in enumerate(edit_points)
            ],
            "citations_text": citations_text,
            "document_summary": document_summary,
            "arithmetic_errors": arithmetic_errors,
        }
        prompt = (
            "你是改写质量闸门。给定一个段落、它的待裁决改写点（带下标，均为"
            "RETRIEVAL_AUGMENTED 类型，需检索外部资料佐证）以及检索结果，"
            "逐个改写点做质量判断。\n"
            "判断规则：\n"
            "1. 评估检索结果质量 citation_quality"
            "（sufficient 足以支撑 / insufficient 不足 / irrelevant 无关），"
            "依据是来源的正文节选是否确实支撑该改写点，而非来源标题或查询措辞；"
            "检索结果不足或无关时 rewrite_signal 判 KEEP 并在 rewrite_reason 说明。\n"
            "2. sufficient 以存在可引用来源为前提：检索结果没有任何带正文节选的"
            "可引用来源时，citation_quality 不得判 sufficient。\n"
            "3. rewrite_signal 只有 KEEP / REWRITE 两种；判 REWRITE 时必须给出 "
            "rewrite_reason（简体中文）。\n"
            "4. refined_rewrite_instruction 仅对 REWRITE 填写：基于"
            "检索结果精炼后的改写指令（简体中文）；引用检索来源时只能使用下列合法 "
            f"citation ID，不得编造：{whitelist}；其他情况为 null。\n"
            "5. paragraph_credibility 综合评级：credible（整体可信）/ doubtful（存疑）/ "
            "error（有明确错误）。\n"
            "6. 输入中的算术核验结果是程序确定性重算的结论，若其指出不一致，"
            "应视为确凿错误并据此判断。\n"
            f"7. edit_point_judgments 必须覆盖每个输入改写点的下标（0 到 {len(edit_points) - 1}），"
            "每个恰好一条。\n"
            "只输出满足 schema 的 JSON，不要输出解释。\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        parsed: _CredibilityJudgmentEnvelope | None = None
        chain = self._get_chain()
        if chain is not None:
            try:
                raw = chain.invoke(prompt, config=self._config())
                if isinstance(raw, _CredibilityJudgmentEnvelope):
                    parsed = raw
                elif isinstance(raw, dict):
                    parsed = _CredibilityJudgmentEnvelope.model_validate(raw)
            except Exception as exc:
                logger.warning(
                    "credibility_judge/%s: 结构化输出失败，回退 JSON 文本: %s: %s",
                    paragraph_id,
                    type(exc).__name__,
                    exc,
                )
        if parsed is None:
            fallback = _invoke_json_fallback(
                self._chat,
                prompt,
                _CredibilityJudgmentEnvelope,
                config=self._config(),
            )
            assert isinstance(fallback, _CredibilityJudgmentEnvelope)
            parsed = fallback

        credibility = parsed.paragraph_credibility.strip().lower()
        if credibility not in _PARAGRAPH_CREDIBILITIES:
            logger.warning(
                "credibility_judge/%s: 非法 paragraph_credibility %r，降级为 doubtful",
                paragraph_id,
                parsed.paragraph_credibility,
            )
            credibility = "doubtful"

        rows_by_index: dict[int, _EditPointJudgmentRow] = {}
        for row in parsed.edit_point_judgments:
            if 0 <= row.edit_point_index < len(edit_points):
                rows_by_index.setdefault(row.edit_point_index, row)
            else:
                logger.warning(
                    "credibility_judge/%s: 越界 edit_point_index %d，忽略",
                    paragraph_id,
                    row.edit_point_index,
                )

        judgments: list[EditPointJudgment] = []
        for index in range(len(edit_points)):
            matched = rows_by_index.get(index)
            if matched is None:
                logger.warning(
                    "credibility_judge/%s: edit_point[%d] 缺少判断，防御性 KEEP",
                    paragraph_id,
                    index,
                )
                judgments.append(
                    EditPointJudgment(
                        edit_point_index=index,
                        citation_quality=None,
                        rewrite_signal="KEEP",
                        rewrite_reason="质量判断缺失，防御性保持原文",
                        refined_rewrite_instruction=None,
                    )
                )
                continue
            signal = matched.rewrite_signal.strip().upper()
            if signal not in {"KEEP", "REWRITE"}:
                logger.warning(
                    "credibility_judge/%s: edit_point[%d] 非法 rewrite_signal %r，降级 KEEP",
                    paragraph_id,
                    index,
                    matched.rewrite_signal,
                )
                signal = "KEEP"
            quality = (matched.citation_quality or "").strip().lower() or None
            if quality is not None and quality not in _CITATION_QUALITIES:
                logger.warning(
                    "credibility_judge/%s: edit_point[%d] 非法 citation_quality %r，置 null",
                    paragraph_id,
                    index,
                    matched.citation_quality,
                )
                quality = None
            refined = matched.refined_rewrite_instruction or None
            if signal == "KEEP":
                refined = None
            judgments.append(
                EditPointJudgment(
                    edit_point_index=index,
                    citation_quality=quality,  # type: ignore[typeddict-item]
                    rewrite_signal=signal,  # type: ignore[typeddict-item]
                    rewrite_reason=matched.rewrite_reason.strip() or "（无理由）",
                    refined_rewrite_instruction=refined,
                )
            )

        return ParagraphCredibilityJudgment(
            paragraph_id=paragraph_id,
            paragraph_credibility=credibility,  # type: ignore[typeddict-item]
            edit_point_judgments=judgments,
        )


# --------------------------------------------------------------------------- #
# prefetch 链路真实 adapter（scenario_selector）
# --------------------------------------------------------------------------- #


_SCENARIO_KEY_PATTERN = re.compile(r"scenario_\d+")


class _ScenarioSelectionEnvelope(BaseModel):
    """scenario 智能选择结构化输出信封（宽松 schema，adapter 内再做白名单校验）。"""

    model_config = ConfigDict(extra="ignore")

    selected_keys: list[str] = Field(default_factory=list)


class QwenScenarioSelectorLlmClient:
    """scenario 智能选择 adapter：文档摘要 + 上下文摘要 + scenario 目录 → 若干 scenario_key。

    主路 ``with_structured_output``（与 document_summarize 等 seam 同形），
    网关不支持 function_calling 或结构化链路抛错时回退纯文本 invoke，再用正则
    从文本中提取 ``scenario_\\d+`` token；两条路共用同一套校验（去重保序、
    幻觉 key 白名单过滤、max_count 截断）。

    fail-soft：LLM 侧任何异常均不向上抛——记 warning 后返回空列表（上游有降级）；
    不足 min_count 时不臆造 key 补齐，过滤后为空亦原样返回空列表。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "scenario_selector",
    ) -> None:
        self._chat = chat_model
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "scenario_selector"
        self._chain: Any = None

    def _get_chain(self) -> Any:
        if self._chain is None:
            try:
                self._chain = self._chat.with_structured_output(
                    _ScenarioSelectionEnvelope,
                    method="function_calling",
                )
            except Exception:
                self._chain = None
        return self._chain

    def _config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"run_name": self._run_name}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def __call__(
        self,
        document_summary: str,
        program_context_summary: str,
        query_time_range_summary: str,
        scenario_catalog: str,
        min_count: int = PREFETCH_SCENARIO_COUNT_MIN,
        max_count: int = PREFETCH_SCENARIO_COUNT_MAX,
    ) -> list[str]:
        prompt = (
            "你是一名检索场景选择器。给定一篇文档的摘要、用户的项目背景与查询时间范围，"
            "以及一份候选检索场景目录，请从目录中选出 "
            f"{min_count} 到 {max_count} 个与文档内容最相关的检索场景。\n"
            "要求：只允许返回目录中出现过的 scenario_key，不得编造目录之外的 key；"
            "优先选择与文档核心论点、关键数据需求直接相关的场景；"
            "只输出选中的 scenario_key 列表，不要解释。\n\n"
            f"文档摘要：\n{document_summary}\n\n"
            f"项目背景：\n{program_context_summary}\n\n"
            f"查询时间范围：\n{query_time_range_summary}\n\n"
            f"候选检索场景目录：\n{scenario_catalog}"
        )
        raw_keys: list[str] = []
        structured_done = False
        chain = self._get_chain()
        if chain is not None:
            try:
                raw = chain.invoke(prompt, config=self._config())
                if isinstance(raw, _ScenarioSelectionEnvelope):
                    raw_keys = list(raw.selected_keys)
                elif isinstance(raw, dict):
                    value = raw.get("selected_keys")
                    if isinstance(value, list):
                        raw_keys = [str(key) for key in value]
                structured_done = True
            except Exception as exc:
                logger.warning(
                    "scenario_selector: 结构化输出失败，回退纯文本: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        if not structured_done:
            try:
                try:
                    raw = self._chat.invoke(prompt, config=self._config())  # type: ignore[arg-type]
                except TypeError:
                    raw = self._chat.invoke(prompt)
            except Exception as exc:
                logger.warning(
                    "scenario_selector: 纯文本回退调用失败: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                return []
            raw_keys = _SCENARIO_KEY_PATTERN.findall(_message_text(raw))
        return self._validate(raw_keys, min_count=min_count, max_count=max_count)

    @staticmethod
    def _validate(
        raw_keys: list[str],
        *,
        min_count: int,
        max_count: int,
    ) -> list[str]:
        """去重保序 → 幻觉 key 白名单过滤 → max_count 截断（不足 min_count 不补齐）。"""

        del min_count  # 下限仅约束 prompt；不足时不臆造 key 补齐
        seen: set[str] = set()
        keys: list[str] = []
        for raw_key in raw_keys:
            key = raw_key.strip()
            if not key or key in seen:
                continue
            seen.add(key)
            if key not in SCENARIO_REGISTRY:
                logger.warning("scenario_selector: 过滤目录外 scenario_key: %s", key)
                continue
            keys.append(key)
        if len(keys) > max_count:
            logger.warning(
                "scenario_selector: 选中 %d 个 scenario 超出 max_count=%d，截断",
                len(keys),
                max_count,
            )
            keys = keys[:max_count]
        return keys

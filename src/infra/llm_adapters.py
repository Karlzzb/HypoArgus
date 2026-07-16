"""真实 LLM adapter：四个 LLM seam 的第二 adapter（DashScope / qwen-max 等 OpenAI-compatible）。

contract 层（``LlmClient`` / ``HypothesisLlmClient`` / ``JudgmentLlmClient`` / ``RewriteLlmClient`` Protocol）
provider-free；本模块把注入的 :class:`langchain_core.language_models.BaseChatModel` 经
``with_structured_output`` 绑到各 seam 的结构化输出契约（DEVELOPMENT.md §11）。

设计要点：

- **provider 无关**：构造器收任意 ``BaseChatModel``（DashScope / OpenAI / 自建网关 / 测试 fake）。
- **懒构建**：结构化链在首次 invoke 时才绑定，不在构造期触碰 provider 特性——故测试用 fake
  不会在构造期炸；真实 provider 在首次调用时绑定。
- 四个 seam 的 contract schema 均为扁平 BaseModel（``ParseResult`` / ``_ProposalsEnvelope``
  / ``JudgmentResult`` / ``RewriteDraftEnvelope``、无判别联合 ``oneOf``）。hypothesis / judgment /
  rewrite 三 seam 直接用 contract schema 经 ``with_structured_output`` 绑定；**parse 拆两阶段**
  ——绑内部信封 ``_ParseTreeEnvelope``（proposals-only）+ ``_SummariesEnvelope``（按 8 段分块的
  ``ParagraphSummary``），再折成 ``ParseResult``（P-01：单绑定下大论文摘要被系统性少填）。
- 任何结构化失败（LLM 抛、schema 非法、provider 不支持 method）由各 stage 的 ``_guarded``
  兜底（单向向前、就地降级，见 DEVELOPMENT.md §5）。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from agents.hypothesis import HypothesisProposal
from agents.judgment import JudgmentResult
from agents.parser import (
    WEIGHT_RUBRIC,
    ParagraphSummary,
    ParagraphView,
    ParsedNodeProposal,
    ParseResult,
)
from agents.rewrite_loop.loop import (
    AuditEnvelope,
    RewriteDraftEnvelope,
    RewriteLoopInput,
    run_rewrite_full_loop,
)
from agents.rewrite_loop.style_linter import STYLE_GUIDE_PATH, Violation
from domain import Argument, ArgumentType, Hypothesis, ParagraphRecord, SessionContext, TimeRange
from infra.retrieval import Source

logger = logging.getLogger(__name__)

__all__ = [
    "QwenParseLlmClient",
    "QwenHypothesisLlmClient",
    "QwenJudgmentLlmClient",
    "QwenRewriteLlmClient",
]


# --------------------------------------------------------------------------- #
# prompt 构造（纯函数）
# --------------------------------------------------------------------------- #


def _format_paragraphs(paragraphs: list[ParagraphView]) -> str:
    return "\n\n".join(f"[{p.paragraph_id}] {p.text}" for p in paragraphs)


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


def _build_propose_prompt(
    argument: Argument, paragraph_summary: str, original_content: str
) -> str:
    """构造假设生成 prompt（PRD §7 输入压缩铁律）。

    T-02：节点所在段原文取自 ``paragraph_list.original_content``（每段一份），不再读
    ``Argument.content``。confidence 0-1 仅排序、不裁决。
    """
    summary_block = (
        f"段落摘要：\n{paragraph_summary}" if paragraph_summary else "段落摘要：（无）"
    )
    original_block = (
        f"节点所在段原文：\n{original_content}" if original_content else "节点所在段原文：（无）"
    )
    return (
        "你是论证修订假设生成器。对给定节点投机生成 0..N 条**可证伪**的修订假设，"
        "每条恰好一种 relation（oppose=对立替换 / advance=递进改写 / expand=扩展追加）。"
        "confidence 0-1 仅用于排序、不参与裁决。无假设则返回空列表。\n\n"
        f"节点 [type={argument.argument_type.value}]：\n{original_block}\n\n"
        f"{summary_block}"
    )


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
            lines.append(
                f"- [素材 key={key} | {o.kind.value} | {o.origin}] "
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
        f"段落：\n{args_block}\n\n"
        f"假设：\n{_format_hypotheses(hypotheses)}\n\n"
        f"检索素材：\n{_format_citations(citations)}\n\n"
        f"运行背景：current_time={session_context.current_time.isoformat()}"
        f"、user_prompt={session_context.user_prompt or '（无）'}"
        f"、时间窗={query_time_range.start}~{query_time_range.end}"
    )


# --------------------------------------------------------------------------- #
# 信封 schema（扁平单 schema，provider 兼容）
# --------------------------------------------------------------------------- #


class _ProposalsEnvelope(BaseModel):
    """假设提案信封：包裹 list 以适配 function-calling 的对象 schema。"""

    proposals: list[HypothesisProposal] = []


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


class QwenHypothesisLlmClient:
    """开药 LLM seam 的真实 adapter（``HypothesisLlmClient`` Protocol 的第二 adapter）。

    重构后仅 ``propose``（不取证）；取证（吃 citations 判终态）属
    judgment adapter，不在此处。
    """

    def __init__(
        self, chat_model: BaseChatModel, *, method: str = "function_calling"
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._propose_chain: Any = None

    def _get_propose_chain(self) -> Any:
        if self._propose_chain is None:
            self._propose_chain = self._chat.with_structured_output(
                _ProposalsEnvelope, method=self._method
            )
        return self._propose_chain

    def propose(
        self, argument: Argument, paragraph_summary: str, original_content: str
    ) -> list[HypothesisProposal]:
        envelope = self._get_propose_chain().invoke(
            _build_propose_prompt(argument, paragraph_summary, original_content)
        )
        assert isinstance(envelope, _ProposalsEnvelope)
        return envelope.proposals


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
        assert isinstance(result, JudgmentResult)
        return result


# --------------------------------------------------------------------------- #
# 重写提议 seam
# --------------------------------------------------------------------------- #


def _build_rewrite_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    arguments: list[Argument],
    citations: list[Source],
    session_context: SessionContext,
    query_time_range: TimeRange,
    prev_paragraph_text: str | None = None,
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

    args_block = "\n".join(
        f"- [节点 {a.argument_id} | type={a.argument_type.value}]"
        for a in arguments
    ) or "（无）"
    hyps = [h for a in arguments for h in a.candidate_hypotheses]
    hyp_block = (
        "\n".join(
            f"- [假设 {h.hypothesis_id} | relation={h.relation.value}] {h.text}"
            for h in hyps
        )
        or "（无）"
    )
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
    return (
        "你是论证公文修订器。对给定段落（已识别其论证节点、相关假设与检索素材）产出一版"
        "重写后的完整段落文本，使其论证更稳健 / 更准确。若该段无需修订，返回空串。\n"
        "写作约束：\n"
        "- 忠实于段落原文 ``段落原文`` 既有的层次与章型结构（本科/高职的章型术语、编号范式、"
        "表格与密集长段口径），重写保真而非从零强制 tier 结构；\n"
        "- 支撑论点 / 数据 / 结论的句子须内嵌 `[[source_id]]` 中性双括号标记（内为下方"
        "「检索素材」给出的 ``标记 id``），把标记放在支撑对应论点的句子处；多论据可并列叠加"
        "（如 `[[id1]][[id2]]`），同一素材复用同 id；仅可使用下方已给定的池内 ``标记 id``，"
        "禁止新增 / 篡改 / 杜撰引用；不自行生成可见 ``[n]`` 序号。\n\n"
        f"[段落 {paragraph_id}]\n{summary_block}\n\n{original_block}\n\n"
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

1. 重写保真：忠实于「段落原文」既有的层次与章型结构（本科/高职的章型术语、编号范式、表格与密集长段口径），重写而非从零强制 tier 结构——原文是表则保表、是密集长段则保密集长段、是子节序号则保子节序号，不得把长段拆成无序 bullet、亦不得把表压成散文。
2. 衔接与开篇：经 ``prev_paragraph_text`` 与上一段衔接；段开头不加独立前言段、不加「如下表所示」式导引句——以公文短语织入正文首句，禁讲客体（无「我们」「接下来」等）。
3. 章型细结构（风格指南散文未细化、且 linter 不强制、模型易漂移者，重写时须忠实保留原文已有的细结构）：
   - 本科「培养目标与培养规格」合章的 `### （二）培养规格` = `#### 1.思政要求` `#### 2.素质要求` `#### 3.知识要求` `#### 4.能力要求` 四子节（思政独立成项）；`#### 1.思政要求` = **密集长段**（boilerplate 政治理论串整段论述，逐字串织入正文长句，不以 `1)2)3)` 编号条目拆散、亦不以无序 bullet 替）；`#### 4.能力要求` = `|职业能力|职业能力解构|` 式表（思政素质/通用基础/专业核心能力合并入表综合解构，多值单元格 `<br>` 编号密集列表）；素质/知识子节以密集长段或 `1)xxx<br>2)xxx` 编号条目展开。**本科培养规格不用无序 bullet 列表**（bullet 是高职合章口径）。
   - 高职「培养目标与培养规格」合章的 `### （二）培养规格` = `#### 1.素质` `#### 2.知识` `#### 3.能力` 三子节（思政并入素质、不设独立思政子项），各以无序密集 bullet 列表（`- xxx；`）展开，不以表格压缩、不以 `1)2)` 有序编号列表精简、不以叙述段替。
   - 独立「培养规格」章（无培养目标子节，不分本/高职）按黄金章型用单一指标表呈现，不适用上述列表/分节约束、须含表。
   - 课程设置章：课程设置列表用 `1.`/`（1）` 中文数字分点结构（公共课程/专业课程 → 通识必修/通识选修等），不以简略表替；学时学分总表用 markdown 表；专业核心课程教学内容与要求用 `#### N 课程名` 条目式（每条含共建企业/典型工作任务/教学内容等结构化散文，不以表替）；通识必修思政课须列课程全名逐字串（「习近平新时代中国特色社会主义思想概论」「思想道德与法治」「马克思主义基本原理」等），不以「思政类」「思政课程」等概括。
4. 各段禁 AI 空泛总结词（「旨在构建」「确保符合」「致力于」「助力」等），公文用密集列举与事实陈述。
5. 引用标注（仅当传入了检索素材池时）：支撑论点/数据/观点/结论的句子须附 `[[source_id]]` 内联标记（中性双括号、内为池中稳定 ``source_id``），把标记放在支撑对应论点的句子处；多论据可并列叠加 `[[id1]][[id2]]`，同一素材复用同 id；仅可使用池内 ``source_id``，禁止新增/篡改/编造引用；不自行生成可见 `[n]` 序号（由下游装配）。

输出字段（按提供的结构化 schema 给定，按字段填，不要再输出 JSON 文本）：
- rewritten_text：重写后的完整段落文本（含 `[[source_id]]` 标记、忠实原文章型结构）；若该段无需修订，返回空串。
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
    )
    suffix = ""
    if revise_violations:
        vlist = "\n".join(f"- [{v.rule}] {v.message}" for v in revise_violations)
        suffix = (
            "\n\n上一轮产出检出以下违规，请在重写该段时全部规避：\n"
            f"{vlist}\n"
        )
    return (
        f"{REWRITE_SYSTEM_INSTRUCTIONS}\n\n### 风格指南\n{style_guide_prose}\n\n{base}{suffix}"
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


class QwenRewriteLlmClient:
    """逐段重写提议 LLM seam 的真实 adapter（``RewriteLlmClient`` Protocol 的第二 adapter）。

    Writer 派生 full loop：``propose_rewrite`` 内部跑 ``draft → lint → audit → revise一次``
    （编排委托 :func:`agents.rewrite_loop.loop.run_rewrite_full_loop`，本类实现其内部子 seam
    :class:`RewriteDraftClient` 的 ``draft`` / ``audit``），emit **带 ``[[source_id]]`` 标记**
    的重写段落 str（``chapter_summary`` / ``reference_list`` / ``lint_report`` / ``revised``
    在 seam 边界丢弃）。构造器单必填参 ``chat_model``（runtime 注入点
    ``QwenRewriteLlmClient(chat)`` 不变），``style_guide`` 从包内路径加载（不经构造器传）、
    thinking 默认关（恒关）、callbacks 经 ``config={"callbacks":...}`` 透传到每次 ``invoke``
    （不经 ``chat.bind(callbacks=...)``，避免 langfuse GENERATION 被跳过）。

    退化重试（Writer ``QwenWriterLlmClient`` 之形）：draft 非 ``RewriteDraftEnvelope`` / 空串 →
    重试、拿到过诚实则返末次诚实、全抛则重抛末异常（交外层 per-段降级兜底）；audit
    ``violations: []`` 合法非退化（不重试、不阻断），耗尽返空 ``AuditEnvelope()``——自审永不阻断。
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
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._enable_thinking = enable_thinking
        self._thinking_budget = thinking_budget
        self._max_attempts = max_attempts
        self._callbacks = list(callbacks) if callbacks else []
        self._draft_chain: Any = None
        self._audit_chain: Any = None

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

    def draft(
        self,
        inp: RewriteLoopInput,
        style_guide_prose: str,
        *,
        revise_violations: list[Violation] | None = None,
    ) -> RewriteDraftEnvelope:
        """初稿或 revise：``revise_violations`` 置位切修正 prompt。

        退化（非 ``RewriteDraftEnvelope`` 或空 ``rewritten_text``）→ 重试；拿到过诚实 envelope 则
        返回最后一次诚实结果；从未拿到 envelope（每次都抛）则重新抛出最后一个异常（交外层
        per-段降级兜底）。draft 链 thinking 恒关。
        """

        chain = self._get_draft_chain()
        prompt = _build_rewrite_draft_prompt(
            inp, style_guide_prose, revise_violations=revise_violations
        )
        last_result: RewriteDraftEnvelope | None = None
        last_exc: BaseException | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                result = chain.invoke(prompt, config={"callbacks": self._callbacks})
            except BaseException as exc:  # noqa: BLE001 — 重新抛出由外层裁决
                last_exc = exc
                logger.warning(
                    "rewrite[draft] 尝试 %d/%d 失败（异常）: %s: %s",
                    attempt, self._max_attempts, type(exc).__name__, exc,
                )
                continue
            if not isinstance(result, RewriteDraftEnvelope):
                logger.warning(
                    "rewrite[draft] 尝试 %d/%d 退化: 非 RewriteDraftEnvelope: %s",
                    attempt, self._max_attempts, type(result).__name__,
                )
                continue
            last_result = result
            if result.rewritten_text.strip():
                if attempt > 1:
                    logger.info("rewrite[draft] 在第 %d/%d 次尝试后成功", attempt, self._max_attempts)
                return result
            logger.warning(
                "rewrite[draft] 尝试 %d/%d 退化: 空 rewritten_text",
                attempt, self._max_attempts,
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
                result = chain.invoke(prompt, config={"callbacks": self._callbacks})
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
        )
        return run_rewrite_full_loop(inp, self, STYLE_GUIDE_PATH)


# --------------------------------------------------------------------------- #
# 重写提议 seam —— legacy 保留（可回切）
# --------------------------------------------------------------------------- #
#
# 旧真实 adapter（迁移前的薄逐段形）以 ``LegacyQwenRewriteLlmClient`` 之名保留于 infra
# adapter 层。与新 ``QwenRewriteLlmClient``（Writer 派生 full loop：风格指南 + lint/audit/revise
# 闸门 + ``[[source_id]]`` 标记纪律 + 链式承接）有别：legacy 为单次结构化调用、扁平信封、
# 无风格闸门、无标记纪律、不织入承接。
#
# 回切 = 三处 runtime 注入点（``run_real.py`` 的 import + 两处 ``rewrite_llm=...``）把
# ``QwenRewriteLlmClient`` 换成 ``LegacyQwenRewriteLlmClient``，无其他改动。因当前链式
# ``propose_rewrites``（``agents.rewrite_loop.agent``）调 seam 时位置传 ``prev_paragraph_text``，
# legacy adapter 的 ``propose_rewrite`` 须**接受**该参以令换名即 drop-in（不 ``TypeError``）；
# 但 legacy 薄形**忽略**之（不织入 prompt），忠实迁移前逐段无状态独立调用语义。


class _LegacyRewriteEnvelope(BaseModel):
    """legacy 重写提议信封：单段提议重写文本（空串 = 选择不提议，hitl2 见无提议 → 逐字节拷回）。

    与新 ``RewriteDraftEnvelope`` 区分：legacy 扁平单字段、无标记 / 无 chapter_summary 等
    full-loop 旁带产出（emit 边界只回 ``str | None``）。
    """

    rewritten_text: str = ""


def _build_legacy_rewrite_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    arguments: list[Argument],
    citations: list[Source],
    session_context: SessionContext,
    query_time_range: TimeRange,
) -> str:
    """构造 legacy 重写提议 prompt（迁移前薄逐段形，PRD §7 输入压缩铁律）。

    与新 ``_build_rewrite_prompt`` 区分：不织入 ``prev_paragraph_text`` 承接块、不含
    ``[[source_id]]`` 标记指令、citation 块不显 ``source_id`` —— 忠实迁移前无风格 / 无标记的
    薄逐段 prompt。回切即退回此形。
    """

    args_block = "\n".join(
        f"- [节点 {a.argument_id} | type={a.argument_type.value}]"
        for a in arguments
    ) or "（无）"
    hyps = [h for a in arguments for h in a.candidate_hypotheses]
    hyp_block = (
        "\n".join(
            f"- [假设 {h.hypothesis_id} | relation={h.relation.value}] {h.text}"
            for h in hyps
        )
        or "（无）"
    )
    cit_block = (
        "\n".join(
            f"- [{o.kind.value} | {o.origin}] {o.title or ''}\n  {o.snippet}"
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
    return (
        "你是论证文档修订器。对给定段落（已识别其论证节点与相关假设 / 检索素材）"
        "产出一版重写后的完整段落文本，使其论证更稳健 / 更准确。若该段无需修订，"
        "返回空串。\n\n"
        f"[段落 {paragraph_id}]\n{summary_block}\n\n{original_block}\n\n"
        f"节点：\n{args_block}\n\n假设：\n{hyp_block}\n\n"
        f"检索素材：\n{cit_block}\n\n"
        f"运行背景：current_time={session_context.current_time.isoformat()}"
        f"、user_prompt={session_context.user_prompt or '（无）'}"
        f"、时间窗={query_time_range.start}~{query_time_range.end}"
    )


class LegacyQwenRewriteLlmClient:
    """逐段重写提议 LLM seam 的 legacy adapter（迁移前薄逐段形，保留可回切）。

    迁移前的薄逐段形：单次 ``with_structured_output`` 绑扁平信封 :class:`_LegacyRewriteEnvelope`
    、invoke 一次产重写文本、无风格闸门 / 无标记纪律 / 不织入承接。回切此 adapter 即退回
    迁移前语义（产出无风格、无 ``[[source_id]]`` 标记的薄重写文本，仍写 ``proposed_rewrites``
    通道、经 hitl2 逐字节拼装）。

    构造器与新 ``QwenRewriteLlmClient`` 同形（单必填参 ``chat_model``、``method`` 默认
    ``function_calling``），故三处 runtime 注入点 ``rewrite_llm=...`` 换名即回切、无其他改动。
    ``propose_rewrite`` 接受 ``prev_paragraph_text`` 入参以令当前链式 ``propose_rewrites``
    的 8 参位置调用 drop-in（不 ``TypeError``），但薄形忽略之（不进 prompt）—— 接受是为兼容
    现编排签名，忽略是为忠实迁移前逐段无状态独立调用语义。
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
                _LegacyRewriteEnvelope, method=self._method
            )
        return self._chain

    def propose_rewrite(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None = None,
    ) -> str | None:
        # prev_paragraph_text：迁移后链式编排（propose_rewrites）传入的承接参；legacy 薄形
        # 忽略之（不织入 prompt），仅接受以令回切仅需换名（drop-in），不 ``TypeError``。
        del prev_paragraph_text
        envelope = self._get_chain().invoke(
            _build_legacy_rewrite_prompt(
                paragraph_id,
                paragraph_summary,
                original_content,
                arguments,
                citations,
                session_context,
                query_time_range,
            )
        )
        assert isinstance(envelope, _LegacyRewriteEnvelope)
        return envelope.rewritten_text or None

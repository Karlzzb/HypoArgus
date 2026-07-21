"""逐段重写提议 Agent：rewrite_loop 节点（PRD §12、ADR-0017）。

消费 judgment 在最终 Merge / Impact / Consistency 之后生成的
``rewrite_eligibilities`` 单一事实源；只把 ``eligible=true`` 的假说按段聚合后调用
:meth:`RewriteLlmClient.propose_rewrite` 产提议重写文本；未触达段不进 ``proposed_rewrites``
（→ hitl2 逐字节拷回原文，字节级忠实）。LLM 返回 ``None`` / 空串 = 选择不提议（省略、
非失败）；LLM 抛错 = per-段失败（该段省略 + 记 ``[rewrite_loop]`` 日志、不杀全树）。

T-02：直接遍历 ``paragraph_list``（段落聚合根）、按 ``argument_tree_ids`` 正向解析段内节点
取该段 ``original_content``——不再反向 join ``Argument.paragraph_id``、不再读
``Argument.content``。``rewrite_loop`` **不碰 ``argument_tree``**（新流程按段/文本工作，与
argument 的 ``status`` / ``merge_decision`` 解耦；``argument_tree`` 在 judgment 之后仍是
judgment 唯一写者）。失败信号落在 ``errors`` channel + 段回退原文，不写 ``argument_tree``。

输入压缩铁律（PRD §7）：seam 只喂 ``paragraph_summary`` + 段 ``original_content`` +
argument ``argument_type`` + 假说 ``text`` / ``relation`` + citation 片段 + 背景；**不回灌**
``status`` / ``argument_weight`` / ``parent_id`` / ``children_ids`` / ``issue_tags`` /
``merge_decision``——真实 prompt 构造属 :mod:`infra.llm_adapters` 的 ``QwenRewriteLlmClient``；
本模块 :func:`propose_rewrites` 与 provider 无关、可独立单测。
"""

from __future__ import annotations

import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context

from agents.rewrite_loop.contract import RewriteLlmClient, RewriteLoopOutcome
from domain import (
    Argument,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    HypothesisStatus,
    MergeAction,
    ParagraphRecord,
    RewriteBlockReason,
    RewriteEligibility,
    SessionContext,
    TimeRange,
)
from infra.retrieval import Source

__all__ = ["propose_rewrites"]


def _hypotheses_for(argument: Argument) -> list[Hypothesis]:
    """节点取假说候选（``candidate_hypotheses``——judgment 已落终态）。"""

    return argument.candidate_hypotheses


def _citations_for_paragraph(
    arguments: list[Argument], citations: dict[str, list[Source]]
) -> list[Source]:
    """聚合命中该段的 citations（key 为段内 argument_id 或 hypothesis_id）。"""

    arg_ids = {a.argument_id for a in arguments}
    hyp_ids = {
        h.hypothesis_id for a in arguments for h in _hypotheses_for(a)
    }
    out: list[Source] = []
    for key, sources in citations.items():
        if key in arg_ids or key in hyp_ids:
            out.extend(sources)
    return out


def propose_rewrites(
    argument_tree: list[Argument],
    citations: dict[str, list[Source]],
    evidence_decisions: dict[str, EvidenceDecision],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient,
    *,
    rewrite_eligibilities: list[RewriteEligibility],
) -> RewriteLoopOutcome:
    """逐段提议重写：合格段产 LLM 提议、阻断段省略、抛错段省略 + 记日志。

    T-02：遍历 ``paragraph_list``（规范段序，与终稿拼装同序）、按 ``argument_tree_ids``
    正向解析段内节点（不再反向 join ``Argument.paragraph_id``）。每段：未触达 → 跳过
    （不调 LLM）；触达 → 调 ``llm.propose_rewrite``（喂该段 ``original_content`` + ``summary`` +
    链式承接 ``prev_paragraph_text``）：
    返回非空串 → 入 ``proposed_rewrites``；返回 ``None`` / 空串 → 省略（非失败）；抛错 → 省略 +
    追加 ``[rewrite_loop] {pid}: ExcType: msg`` 到 ``errors``（per-段捕获、不杀全树）。

    链式承接（``prev_paragraph_text``）：维护 running「上一段在终稿里的真实文本」——触达段
    以其重写产出推进（省略 / 抛错段回退 ``original_content``），未触达段以其 ``original_content``
    推进，首段前为 ``None``。故链式参考始终拿到承接段在终稿里的真实形态，消解「重写段与逐字节
    原文段打架」的连贯风险。该参数为子智能体契约、主图不可见（manifest ``real`` 闭包
    ``partial(propose_rewrites, llm=...)`` 不感知）。

    不修改 ``argument_tree``；资格不在本节点重新推导，只用于组装已批准的 LLM 输入。
    """

    # 节点按 argument_id 索引一次，供 argument_tree_ids 正向解析（O(N) 而非逐段扫全树）。
    arguments_by_id: dict[str, Argument] = {
        a.argument_id: a for a in argument_tree
    }

    eligible_rows = [row for row in rewrite_eligibilities if row.eligible]
    blocked_reason_counts: Counter[str] = Counter(
        row.blocked_reason.value
        for row in rewrite_eligibilities
        if row.blocked_reason is not None
    )
    candidate_paragraph_ids = {
        row.paragraph_id for row in rewrite_eligibilities if row.paragraph_id
    }
    paragraphs_without_candidates = sum(
        record.paragraph_id not in candidate_paragraph_ids for record in paragraph_list
    )
    if paragraphs_without_candidates:
        blocked_reason_counts[RewriteBlockReason.NO_CANDIDATE_HYPOTHESIS.value] += (
            paragraphs_without_candidates
        )

    hypothesis_ids = {row.hypothesis_id for row in rewrite_eligibilities}
    hypothesis_decisions = [
        decision
        for item_id, decision in evidence_decisions.items()
        if item_id in hypothesis_ids
    ]
    decision_counts = Counter(
        decision.effective_verdict for decision in hypothesis_decisions
    )
    status_counts = Counter(row.hypothesis_status for row in rewrite_eligibilities)
    action_counts = Counter(
        argument.merge_decision.action
        for argument in argument_tree
        if argument.merge_decision is not None
    )
    supporting_ids = {
        citation_id
        for decision in hypothesis_decisions
        for citation_id in decision.supporting_citation_ids
    }
    admitted_supporting = {
        (row.hypothesis_id, citation_id)
        for row in rewrite_eligibilities
        for citation_id in set(row.supporting_citation_ids).intersection(
            row.admitted_citation_ids
        )
    }
    activated_ids = {
        hypothesis_id
        for argument in argument_tree
        if argument.merge_decision is not None
        for hypothesis_id in argument.merge_decision.activated_hypothesis_ids
    }
    diagnostics_base: dict[str, object] = {
        "paragraph_count": len(paragraph_list),
        "argument_count": len(argument_tree),
        "hypothesis_count": len(rewrite_eligibilities),
        "reverse_item_count": len(rewrite_eligibilities),
        "task_decision_count": len(evidence_decisions),
        "hypothesis_decision_count": len(hypothesis_decisions),
        "supported_decision_count": decision_counts[EvidenceVerdict.SUPPORTED],
        "refuted_decision_count": decision_counts[EvidenceVerdict.REFUTED],
        "conflict_decision_count": decision_counts[EvidenceVerdict.CONFLICT],
        "inconclusive_decision_count": decision_counts[EvidenceVerdict.INCONCLUSIVE],
        "supporting_citation_id_count": len(supporting_ids),
        "mapped_source_count": sum(len(sources) for sources in citations.values()),
        "admitted_citation_count": len(admitted_supporting),
        "supported_hypothesis_count": status_counts[HypothesisStatus.SUPPORTED],
        "supported_hypothesis_count_after_apply": status_counts[
            HypothesisStatus.SUPPORTED
        ],
        "pending_hypothesis_count": status_counts[HypothesisStatus.PENDING],
        "pending_hypothesis_count_after_apply": status_counts[
            HypothesisStatus.PENDING
        ],
        "refuted_hypothesis_count": status_counts[HypothesisStatus.REFUTED],
        "refuted_hypothesis_count_after_apply": status_counts[
            HypothesisStatus.REFUTED
        ],
        "doubtful_hypothesis_count": status_counts[HypothesisStatus.DOUBTFUL],
        "doubtful_hypothesis_count_after_apply": status_counts[
            HypothesisStatus.DOUBTFUL
        ],
        "rewritable_merge_action_count": sum(
            action_counts[action]
            for action in (
                MergeAction.REPLACE,
                MergeAction.REWRITE,
                MergeAction.SUPPLEMENT,
            )
        ),
        "replace_merge_action_count": action_counts[MergeAction.REPLACE],
        "rewrite_merge_action_count": action_counts[MergeAction.REWRITE],
        "supplement_merge_action_count": action_counts[MergeAction.SUPPLEMENT],
        "keep_merge_action_count": action_counts[MergeAction.KEEP],
        "conflict_merge_action_count": action_counts[MergeAction.CONFLICT],
        "activated_hypothesis_count": len(activated_ids),
    }
    eligibility_by_paragraph: dict[str, list[RewriteEligibility]] = {}
    for row in eligible_rows:
        eligibility_by_paragraph.setdefault(row.paragraph_id, []).append(row)
    work: list[
        tuple[
            int,
            ParagraphRecord,
            list[Argument],
            list[Source],
            str | None,
            dict[str, str],
        ]
    ] = []
    for index, record in enumerate(paragraph_list):
        paragraph_eligibilities = eligibility_by_paragraph.get(record.paragraph_id, [])
        if not paragraph_eligibilities:
            continue
        arguments = [
            arguments_by_id[aid]
            for aid in record.argument_tree_ids
            if aid in arguments_by_id
        ]
        approved_hypothesis_ids = {
            row.hypothesis_id for row in paragraph_eligibilities
        }
        approved_citation_ids: list[str] = []
        approved_decision_reasons: dict[str, str] = {}
        approved_source_by_id: dict[str, Source] = {}
        for row in paragraph_eligibilities:
            admitted = {
                source.source_id: source for source in citations.get(row.hypothesis_id, [])
            }
            for citation_id in row.supporting_citation_ids:
                if citation_id in admitted and citation_id not in approved_source_by_id:
                    approved_source_by_id[citation_id] = admitted[citation_id]
                    approved_citation_ids.append(citation_id)
            decision = evidence_decisions.get(row.hypothesis_id)
            if decision is not None and decision.reason:
                approved_decision_reasons[row.hypothesis_id] = decision.reason

        approved_arguments = []
        for argument in arguments:
            approved_hypotheses = [
                hypothesis.model_copy()
                for hypothesis in argument.candidate_hypotheses
                if hypothesis.hypothesis_id in approved_hypothesis_ids
                and hypothesis.status is HypothesisStatus.SUPPORTED
            ]
            if approved_hypotheses:
                approved_arguments.append(
                    argument.model_copy(
                        update={"candidate_hypotheses": approved_hypotheses}
                    )
                )
        approved_sources = [
            approved_source_by_id[citation_id] for citation_id in approved_citation_ids
        ]
        if not approved_arguments or not approved_sources:
            raise AssertionError(
                "eligible rewrite paragraph lost approved hypotheses or supporting sources: "
                f"paragraph_id={record.paragraph_id}"
            )
        previous_original = (
            paragraph_list[index - 1].original_content if index > 0 else None
        )
        work.append(
            (
                index,
                record,
                approved_arguments,
                approved_sources,
                previous_original,
                approved_decision_reasons,
            )
        )

    def rewrite_one(
        record: ParagraphRecord,
        arguments: list[Argument],
        paragraph_citations: list[Source],
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str],
    ) -> str | None:
        return llm.propose_rewrite(
            record.paragraph_id,
            record.summary,
            record.original_content,
            arguments,
            paragraph_citations,
            session_context,
            query_time_range,
            prev_paragraph_text,
            decision_reasons,
        )

    proposed_rewrites: dict[str, str] = {}
    errors: list[str] = []
    eligible_paragraph_count = len(eligibility_by_paragraph)
    skipped_paragraph_count = max(0, len(paragraph_list) - eligible_paragraph_count)
    if skipped_paragraph_count > 0 and not blocked_reason_counts:
        raise AssertionError("skipped paragraphs require explicit blocked_reason_counts")
    if eligible_paragraph_count > 0 and not work:
        raise AssertionError("eligible paragraphs must produce Rewrite LLM work")
    if not work:
        return RewriteLoopOutcome.model_validate(
            {
                "proposed_rewrites": {},
                "errors": [],
                **diagnostics_base,
                "eligible_hypothesis_count": len(eligible_rows),
                "eligible_paragraph_count": eligible_paragraph_count,
                "skipped_paragraph_count": skipped_paragraph_count,
                "blocked_reason_counts": dict(blocked_reason_counts),
            }
        )
    configured = int(os.environ.get("HYPOARGUS_REWRITE_CONCURRENCY", "4"))
    max_workers = max(1, min(configured, len(work)))
    completed: dict[int, tuple[str, str | None]] = {}
    with ThreadPoolExecutor(
        max_workers=max_workers, thread_name_prefix="hypoargus-rewrite"
    ) as executor:
        futures = {
            executor.submit(
                copy_context().run,
                rewrite_one,
                record,
                arguments,
                sources,
                previous,
                reasons,
            ): (
                index,
                record.paragraph_id,
            )
            for index, record, arguments, sources, previous, reasons in work
        }
        for future in as_completed(futures):
            index, paragraph_id = futures[future]
            try:
                completed[index] = (paragraph_id, future.result())
            except Exception as exc:  # noqa: BLE001 - per-段隔离
                errors.append(
                    f"[rewrite_loop] {paragraph_id}: {type(exc).__name__}: {exc}"
                )
                blocked_reason_counts[RewriteBlockReason.REWRITE_LLM_ERROR.value] += 1

    for index in sorted(completed):
        paragraph_id, text = completed[index]
        if text and text.strip():
            proposed_rewrites[paragraph_id] = text.strip()

    empty_generation_paragraph_ids = [
        paragraph_id
        for _, (paragraph_id, text) in sorted(completed.items())
        if not text or not text.strip()
    ]
    errors.extend(
        f"[rewrite_loop] {paragraph_id}: REWRITE_LLM_EMPTY_OUTPUT"
        for paragraph_id in empty_generation_paragraph_ids
    )
    if empty_generation_paragraph_ids:
        blocked_reason_counts[RewriteBlockReason.REWRITE_LLM_EMPTY_OUTPUT.value] += len(
            empty_generation_paragraph_ids
        )

    return RewriteLoopOutcome.model_validate(
        {
            "proposed_rewrites": proposed_rewrites,
            "errors": errors,
            **diagnostics_base,
            "eligible_hypothesis_count": len(eligible_rows),
            "eligible_paragraph_count": eligible_paragraph_count,
            "llm_call_count": len(work),
            "rewrite_llm_call_count": len(work),
            "generated_rewrite_count": len(proposed_rewrites),
            "skipped_paragraph_count": skipped_paragraph_count,
            "blocked_reason_counts": dict(blocked_reason_counts),
            "empty_generation_paragraph_ids": empty_generation_paragraph_ids,
            "empty_generation_count": len(empty_generation_paragraph_ids),
        }
    )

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
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from time import perf_counter

from agents.rewrite_loop.contract import (
    RewriteLlmClient,
    RewriteLoopOutcome,
    RewriteMetadata,
)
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


_SAFE_NUMBER_RE = re.compile(r"(?<![\w])\d+(?:\.\d+)?(?:%|％|万|亿|元|台|人|家|个|倍|年)?")
_SAFE_ORGANIZATION_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9·]{2,32}(?:大学|学院|研究院|公司|集团|企业|委员会|协会|联合会)"
)


def _markdown_structure_violation(original: str, proposed: str) -> str | None:
    """Protect structural Markdown that a paragraph-level REPLACE must retain."""

    original_lines = original.splitlines()
    proposed_lines = proposed.splitlines()
    headings = [line for line in original_lines if re.match(r"^\s*#{1,6}\s+", line)]
    if any(line not in proposed_lines for line in headings):
        return "REWRITE_DROPPED_HEADING"
    images = re.findall(r"!\[[^\]]*\]\([^\)]+\)", original)
    if any(image not in proposed for image in images):
        return "REWRITE_DROPPED_IMAGE"
    footnotes = re.findall(r"^\s*\[\^[^\]]+\]:", original, flags=re.MULTILINE)
    if any(marker not in proposed for marker in footnotes):
        return "REWRITE_DROPPED_FOOTNOTE"
    original_table_rows = sum(line.lstrip().startswith("|") for line in original_lines)
    proposed_table_rows = sum(line.lstrip().startswith("|") for line in proposed_lines)
    if original_table_rows and proposed_table_rows != original_table_rows:
        return "REWRITE_CHANGED_TABLE_STRUCTURE"
    original_list_markers = [
        match.group(1)
        for line in original_lines
        if (match := re.match(r"^\s*((?:[-*+]\s)|(?:\d+[.)]\s))", line))
    ]
    proposed_list_markers = [
        match.group(1)
        for line in proposed_lines
        if (match := re.match(r"^\s*((?:[-*+]\s)|(?:\d+[.)]\s))", line))
    ]
    if original_list_markers != proposed_list_markers:
        return "REWRITE_CHANGED_LIST_STRUCTURE"
    return None


def _safe_editorial_violation(original: str, proposed: str) -> str | None:
    """Reject a conservative suggestion that introduces auditable new facts."""

    if not proposed.strip():
        return "SAFE_REWRITE_EMPTY_OUTPUT"
    if proposed.strip() == original.strip():
        return "SAFE_REWRITE_UNCHANGED_OUTPUT"
    structure_violation = _markdown_structure_violation(original, proposed)
    if structure_violation is not None:
        return structure_violation
    if re.search(r"\[\[[^\]]+\]\]", proposed):
        return "SAFE_REWRITE_FORGED_CITATION"
    original_numbers = set(_SAFE_NUMBER_RE.findall(original))
    new_numbers = set(_SAFE_NUMBER_RE.findall(proposed)) - original_numbers
    if new_numbers:
        return "SAFE_REWRITE_NEW_NUMBER"
    original_orgs = set(_SAFE_ORGANIZATION_RE.findall(original))
    new_orgs = set(_SAFE_ORGANIZATION_RE.findall(proposed)) - original_orgs
    if new_orgs:
        return "SAFE_REWRITE_NEW_ORGANIZATION"
    return None


def _safe_diagnosis(verdict: EvidenceVerdict) -> str:
    if verdict is EvidenceVerdict.REFUTED:
        return "事实核验异常，需删除或弱化无法成立的断言。"
    if verdict is EvidenceVerdict.CONFLICT:
        return "外部证据存在冲突，需降低结论确定性并提示进一步核验。"
    return "当前没有形成准入外部证据，需降低未经证实表述的确定性并提示补充来源。"


def _safe_editorial_fallback(original: str, verdict: EvidenceVerdict) -> str:
    """Return a fact-free, structure-preserving proposal after both LLM attempts fail."""

    if verdict is EvidenceVerdict.REFUTED:
        note = "本段相关事实断言未通过核验，建议删除或改为待核实表述，并补充权威来源后再使用。"
    elif verdict is EvidenceVerdict.CONFLICT:
        note = "现有外部证据存在冲突，本段结论不宜作为确定性事实，建议补充权威来源进一步核验。"
    else:
        note = "本段相关结论尚缺少可核验的外部证据，建议降低表述确定性，并补充权威来源后再使用。"
    separator = "" if original.endswith("\n\n") else "\n" if original.endswith("\n") else "\n\n"
    return f"{original}{separator}> 核验说明：{note}"


def _propose_safe_editorials(
    *,
    argument_tree: list[Argument],
    evidence_decisions: dict[str, EvidenceDecision],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient,
    excluded_paragraph_ids: set[str] | None = None,
) -> tuple[
    dict[str, str],
    dict[str, RewriteMetadata],
    list[str],
    int,
    int,
    list[str],
    list[str],
    list[str],
    dict[str, str],
]:
    """Generate a SAFE_EDITORIAL for every actionable paragraph not yet rewritten."""

    arguments_by_id = {row.argument_id: row for row in argument_tree}
    paragraph_order = {row.paragraph_id: index for index, row in enumerate(paragraph_list)}
    ranked: list[tuple[int, int, ParagraphRecord, list[Argument], EvidenceDecision, str]] = []
    verdict_rank = {
        EvidenceVerdict.REFUTED: 0,
        EvidenceVerdict.CONFLICT: 1,
        EvidenceVerdict.INCONCLUSIVE: 2,
    }
    for paragraph in paragraph_list:
        if paragraph.paragraph_id in (excluded_paragraph_ids or set()):
            continue
        arguments = [
            arguments_by_id[value]
            for value in paragraph.argument_tree_ids
            if value in arguments_by_id
        ]
        candidates: list[tuple[Argument, EvidenceDecision]] = []
        for argument in arguments:
            decision = evidence_decisions.get(argument.argument_id)
            if (
                decision is not None
                and decision.effective_verdict is not EvidenceVerdict.SUPPORTED
            ):
                candidates.append((argument, decision))
        if not candidates:
            continue
        argument, decision = min(
            candidates,
            key=lambda row: (
                verdict_rank.get(row[1].effective_verdict, 3),
                -int(row[0].argument_weight),
                row[0].argument_id,
            ),
        )
        ranked.append(
            (
                verdict_rank.get(decision.effective_verdict, 3),
                paragraph_order[paragraph.paragraph_id],
                paragraph,
                arguments,
                decision,
                argument.argument_id,
            )
        )
    ranked.sort(key=lambda row: (row[0], row[1]))
    selected = ranked
    proposed: dict[str, str] = {}
    metadata: dict[str, RewriteMetadata] = {}
    errors: list[str] = []
    call_count = 0
    retry_ids: list[str] = []
    failed_ids: list[str] = []
    fallback_ids: list[str] = []
    failure_reasons: dict[str, str] = {}
    for _, index, paragraph, arguments, decision, argument_id in selected:
        candidate = ""
        last_reason = "SAFE_REWRITE_EMPTY_OUTPUT"
        for attempt in range(2):
            call_count += 1
            try:
                text = llm.propose_safe_editorial(
                    paragraph.paragraph_id,
                    paragraph.summary,
                    paragraph.original_content,
                    arguments,
                    _safe_diagnosis(decision.effective_verdict),
                    decision.reason,
                    session_context,
                    query_time_range,
                    paragraph_list[index - 1].original_content if index > 0 else None,
                )
                candidate = (text or "").strip()
                violation = _safe_editorial_violation(
                    paragraph.original_content, candidate
                )
                if violation is None:
                    break
                last_reason = violation
            except Exception as exc:  # noqa: BLE001 - per-paragraph fail isolation
                last_reason = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                retry_ids.append(paragraph.paragraph_id)
        else:
            candidate = ""
        if not candidate or _safe_editorial_violation(paragraph.original_content, candidate):
            failed_ids.append(paragraph.paragraph_id)
            failure_reasons[paragraph.paragraph_id] = last_reason
            errors.append(
                f"[safe_editorial] {paragraph.paragraph_id}: {last_reason}"
            )
            candidate = _safe_editorial_fallback(
                paragraph.original_content, decision.effective_verdict
            )
            fallback_violation = _safe_editorial_violation(
                paragraph.original_content, candidate
            )
            if fallback_violation is not None:
                raise AssertionError(
                    "deterministic safe editorial fallback violated its contract: "
                    f"{fallback_violation}"
                )
            fallback_ids.append(paragraph.paragraph_id)
        proposed[paragraph.paragraph_id] = candidate
        metadata[paragraph.paragraph_id] = RewriteMetadata(
            paragraph_id=paragraph.paragraph_id,
            rewrite_type="SAFE_EDITORIAL",
            argument_ids=[argument_id],
            source_ids=[],
            decision_reason=decision.reason,
        )
    return (
        proposed,
        metadata,
        errors,
        call_count,
        len(selected),
        retry_ids,
        failed_ids,
        fallback_ids,
        failure_reasons,
    )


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
        if len(arguments) != len(record.argument_tree_ids):
            raise ValueError(
                f"paragraph {record.paragraph_id} references an unknown argument"
            )
        for argument in arguments:
            if not argument.paragraph_id or argument.paragraph_id != record.paragraph_id:
                raise ValueError(
                    f"argument {argument.argument_id} paragraph_id="
                    f"{argument.paragraph_id!r} does not match rewrite paragraph "
                    f"{record.paragraph_id!r}"
                )
        approved_hypothesis_ids = {
            row.hypothesis_id for row in paragraph_eligibilities
        }
        approved_citation_ids: list[str] = []
        approved_decision_reasons: dict[str, str] = {}
        approved_source_by_id: dict[str, Source] = {}
        for row in paragraph_eligibilities:
            admitted = {
                source.source_id: source
                for source in citations.get(row.hypothesis_id, [])
                if source.admission_status == "ACCEPTED"
            }
            for citation_id in row.supporting_citation_ids:
                if citation_id in admitted and citation_id not in approved_source_by_id:
                    approved_source_by_id[citation_id] = admitted[citation_id]
                    approved_citation_ids.append(citation_id)
            decision = evidence_decisions.get(row.hypothesis_id)
            if decision is not None and decision.paragraph_id != record.paragraph_id:
                raise ValueError(
                    f"decision {row.hypothesis_id} paragraph_id={decision.paragraph_id!r} "
                    f"does not match rewrite paragraph {record.paragraph_id!r}"
                )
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
            for hypothesis in approved_hypotheses:
                if (
                    hypothesis.argument_id != argument.argument_id
                    or hypothesis.paragraph_id != record.paragraph_id
                ):
                    raise ValueError(
                        f"hypothesis {hypothesis.hypothesis_id} lost its original "
                        "argument/paragraph ownership"
                    )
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

    def rewrite_one_with_retry(
        record: ParagraphRecord,
        arguments: list[Argument],
        paragraph_citations: list[Source],
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str],
    ) -> tuple[str | None, int, bool, str | None]:
        last_reason = "REWRITE_LLM_EMPTY_OUTPUT"
        for attempt in range(2):
            try:
                text = rewrite_one(
                    record,
                    arguments,
                    paragraph_citations,
                    prev_paragraph_text,
                    decision_reasons,
                )
                if text and text.strip():
                    candidate = text.strip()
                    violation = _markdown_structure_violation(
                        record.original_content, candidate
                    )
                    if violation is None:
                        return candidate, attempt + 1, attempt > 0, None
                    last_reason = violation
                    continue
                last_reason = "REWRITE_LLM_EMPTY_OUTPUT"
            except Exception as exc:  # noqa: BLE001 - per-paragraph retry isolation
                last_reason = f"{type(exc).__name__}: {exc}"
        return None, 2, True, last_reason

    proposed_rewrites: dict[str, str] = {}
    errors: list[str] = []
    eligible_paragraph_count = len(eligibility_by_paragraph)
    skipped_paragraph_count = max(0, len(paragraph_list) - eligible_paragraph_count)
    if skipped_paragraph_count > 0 and not blocked_reason_counts:
        raise AssertionError("skipped paragraphs require explicit blocked_reason_counts")
    if eligible_paragraph_count > 0 and not work:
        raise AssertionError("eligible paragraphs must produce Rewrite LLM work")
    if not work:
        safe_started = perf_counter()
        (
            safe_proposed,
            safe_metadata,
            safe_errors,
            safe_calls,
            safe_candidates,
            retry_ids,
            failed_ids,
            fallback_ids,
            failure_reasons,
        ) = _propose_safe_editorials(
            argument_tree=argument_tree,
            evidence_decisions=evidence_decisions,
            paragraph_list=paragraph_list,
            session_context=session_context,
            query_time_range=query_time_range,
            llm=llm,
        )
        safe_elapsed_ms = int((perf_counter() - safe_started) * 1000)
        return RewriteLoopOutcome.model_validate(
            {
                "proposed_rewrites": safe_proposed,
                "rewrite_metadata": safe_metadata,
                "errors": safe_errors,
                **diagnostics_base,
                "eligible_hypothesis_count": len(eligible_rows),
                "eligible_paragraph_count": eligible_paragraph_count,
                "skipped_paragraph_count": skipped_paragraph_count,
                "blocked_reason_counts": dict(blocked_reason_counts),
                "safe_candidate_paragraph_count": safe_candidates,
                "safe_rewrite_llm_call_count": safe_calls,
                "safe_editorial_rewrite_count": len(safe_proposed),
                "safe_generated_rewrite_count": len(safe_proposed),
                "generated_rewrite_count": len(safe_proposed),
                "llm_call_count": safe_calls,
                "retry_attempted_paragraph_ids": retry_ids,
                "failed_paragraph_ids": failed_ids,
                "fallback_generated_paragraph_ids": fallback_ids,
                "failure_reasons": failure_reasons,
                "safe_editorial_rewrite_ms": safe_elapsed_ms,
            }
        )
    configured = int(os.environ.get("HYPOARGUS_REWRITE_CONCURRENCY", "4"))
    max_workers = max(1, min(configured, len(work)))
    completed: dict[int, tuple[str, str | None, int, bool, str | None]] = {}
    evidence_started = perf_counter()
    with ThreadPoolExecutor(
        max_workers=max_workers, thread_name_prefix="hypoargus-rewrite"
    ) as executor:
        futures = {
            executor.submit(
                copy_context().run,
                rewrite_one_with_retry,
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
                text, calls, retried, failure = future.result()
                completed[index] = (paragraph_id, text, calls, retried, failure)
            except Exception as exc:  # noqa: BLE001 - per-段隔离
                errors.append(
                    f"[rewrite_loop] {paragraph_id}: {type(exc).__name__}: {exc}"
                )
                blocked_reason_counts[RewriteBlockReason.REWRITE_LLM_ERROR.value] += 1
    evidence_elapsed_ms = int((perf_counter() - evidence_started) * 1000)

    for index in sorted(completed):
        paragraph_id, text, _, _, _ = completed[index]
        if text and text.strip():
            proposed_rewrites[paragraph_id] = text.strip()

    rewrite_metadata: dict[str, RewriteMetadata] = {}
    for paragraph_id in proposed_rewrites:
        rows = eligibility_by_paragraph.get(paragraph_id, [])
        rewrite_metadata[paragraph_id] = RewriteMetadata(
            paragraph_id=paragraph_id,
            rewrite_type="EVIDENCE_BACKED",
            hypothesis_ids=list(dict.fromkeys(row.hypothesis_id for row in rows)),
            source_ids=list(
                dict.fromkeys(
                    citation_id
                    for row in rows
                    for citation_id in row.supporting_citation_ids
                    if citation_id in row.admitted_citation_ids
                )
            ),
            argument_ids=list(dict.fromkeys(row.argument_id for row in rows)),
            decision_reason="；".join(
                dict.fromkeys(
                    evidence_decisions[row.hypothesis_id].reason
                    for row in rows
                    if row.hypothesis_id in evidence_decisions
                    and evidence_decisions[row.hypothesis_id].reason
                )
            ),
        )

    empty_generation_paragraph_ids = [
        paragraph_id
        for _, (paragraph_id, text, _, _, _) in sorted(completed.items())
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

    evidence_calls = sum(row[2] for row in completed.values())
    retry_ids = [row[0] for row in completed.values() if row[3]]
    failed_ids = [row[0] for row in completed.values() if row[4] is not None]
    failure_reasons = {
        row[0]: row[4] for row in completed.values() if row[4] is not None
    }
    errors.extend(
        f"[rewrite_loop] {paragraph_id}: {failure_reasons[paragraph_id]}"
        for paragraph_id in failed_ids
    )
    safe_started = perf_counter()
    (
        safe_proposed,
        safe_metadata,
        safe_errors,
        safe_calls,
        safe_candidates,
        safe_retry_ids,
        safe_failed_ids,
        safe_fallback_ids,
        safe_failure_reasons,
    ) = _propose_safe_editorials(
        argument_tree=argument_tree,
        evidence_decisions=evidence_decisions,
        paragraph_list=paragraph_list,
        session_context=session_context,
        query_time_range=query_time_range,
        llm=llm,
        excluded_paragraph_ids=set(proposed_rewrites),
    )
    safe_elapsed_ms = int((perf_counter() - safe_started) * 1000)
    proposed_rewrites.update(safe_proposed)
    rewrite_metadata.update(safe_metadata)
    errors.extend(safe_errors)
    safe_count = len(safe_proposed)
    retry_ids.extend(safe_retry_ids)
    failed_ids = [value for value in failed_ids if value not in safe_proposed]
    failure_reasons = {
        key: value for key, value in failure_reasons.items() if key not in safe_proposed
    }
    failed_ids.extend(value for value in safe_failed_ids if value not in failed_ids)
    failure_reasons.update(safe_failure_reasons)

    return RewriteLoopOutcome.model_validate(
        {
            "proposed_rewrites": proposed_rewrites,
            "rewrite_metadata": rewrite_metadata,
            "errors": errors,
            **diagnostics_base,
            "eligible_hypothesis_count": len(eligible_rows),
            "eligible_paragraph_count": eligible_paragraph_count,
            "llm_call_count": evidence_calls + safe_calls,
            "rewrite_llm_call_count": evidence_calls,
            "safe_rewrite_llm_call_count": safe_calls,
            "generated_rewrite_count": len(proposed_rewrites),
            "evidence_backed_rewrite_count": len(proposed_rewrites) - safe_count,
            "safe_editorial_rewrite_count": safe_count,
            "safe_generated_rewrite_count": safe_count,
            "safe_candidate_paragraph_count": safe_candidates,
            "skipped_paragraph_count": skipped_paragraph_count,
            "blocked_reason_counts": dict(blocked_reason_counts),
            "empty_generation_paragraph_ids": empty_generation_paragraph_ids,
            "empty_generation_count": len(empty_generation_paragraph_ids),
            "retry_attempted_paragraph_ids": list(dict.fromkeys(retry_ids)),
            "failed_paragraph_ids": failed_ids,
            "fallback_generated_paragraph_ids": safe_fallback_ids,
            "failure_reasons": failure_reasons,
            "evidence_backed_rewrite_ms": evidence_elapsed_ms,
            "safe_editorial_rewrite_ms": safe_elapsed_ms,
        }
    )

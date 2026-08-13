"""credibility_judge Agent 实现（issue #26 / #35）。

并发逐段处理，对每个段落的改写点按 ``edit_class`` 分流（issue #35 决策 3）：

- KEEP：不进 LLM，planner 的 KEEP 信号直接透传（judge 只裁决检索增强点）。
- EDITORIAL：不进 LLM，纯文字编辑不依赖外部资料，REWRITE 信号直接透传。
- RETRIEVAL_AUGMENTED：由 LLM 裁决检索结果质量；段落级无可引用来源时
  不调 LLM，直接强制 insufficient → KEEP（``sufficient`` 以存在可引用来源为
  前提，ANSWER_ONLY 等零源情形只可能判 insufficient）。

citation id 单一命名空间（issue #35 决策 2）：合法 citation ID = 本段渲染进
prompt 的 bundle ``source_id`` 集合，白名单由渲染集合就地推导（结构性恒等，
prompt 展示集 ≡ 白名单集），不再有独立的 ``valid_citation_ids`` 通道。

裁决材料（issue #42）：bundle ``answer`` 不下传任何 prompt（观测用途，仅落盘
trace）；judge 只见每个来源的 title + URL + summary/snippet 正文节选（有界截断），
``sufficient`` 的依据从「answer 看起来有料」变为「来源节选确实支撑该改写点」。
无正文节选的来源不渲染、不入白名单，段落级零源 = 无可渲染 snippet/summary。
"""

from __future__ import annotations

import concurrent.futures
import logging
import re
from contextvars import copy_context
from typing import TYPE_CHECKING, Literal

from agents.verification import render_arithmetic_error
from planner_model import EditPointJudgment, ParagraphCredibilityJudgment

if TYPE_CHECKING:
    from agents.credibility_judge.contract import CredibilityJudgeLlmClient
    from agents.verification import ArithmeticError
    from domain import AISearchEvidenceBundle, ParagraphRecord

logger = logging.getLogger(__name__)

# 来源正文节选（summary/snippet）注入 prompt 的最大字符数（issue #42，有界截断）
_SOURCE_EXCERPT_MAX_CHARS = 520


def judge_credibility(
    paragraph_records: list[ParagraphRecord],
    paragraph_edit_points: dict[str, list[dict[str, str | None]]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    document_summary: str,
    llm_client: CredibilityJudgeLlmClient,
    arithmetic_errors: dict[str, ArithmeticError] | None = None,
    max_workers: int = 8,
) -> dict[str, ParagraphCredibilityJudgment]:
    """对所有段落并发生成可信度判断。

    Args:
        paragraph_records: 段落记录列表
        paragraph_edit_points: paragraph_id -> EditPoint 列表的映射
        ai_search_bundles: item_id -> AISearchEvidenceBundle 的映射（检索结果）
        document_summary: 文档摘要（150-250 字）
        llm_client: LLM 客约
        arithmetic_errors: paragraph_id -> 算术核验结果（确定性裁决，issue #34）
        max_workers: 最大并发数

    Returns:
        paragraph_id -> ParagraphCredibilityJudgment 的映射

    Raises:
        ValueError: paragraph_edit_points 为空或 document_summary 为空
    """
    if not paragraph_edit_points:
        raise ValueError("paragraph_edit_points 不能为空")

    if not document_summary or not document_summary.strip():
        raise ValueError("document_summary 不能为空")

    # 构建 paragraph_id -> ParagraphRecord 的索引
    paragraph_by_id = {record.paragraph_id: record for record in paragraph_records}
    arithmetic_errors = arithmetic_errors or {}

    # 并发处理每个段落
    credibility_judgments: dict[str, ParagraphCredibilityJudgment] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # copy_context().run：把调用线程的 contextvars（含 LangChain 注入的
        # Langfuse callback）带进 worker 线程，否则线程内 LLM 调用不落 trace。
        futures = {
            executor.submit(
                copy_context().run,
                _judge_single_paragraph,
                paragraph_id,
                paragraph_by_id.get(paragraph_id),
                edit_points,
                ai_search_bundles,
                document_summary,
                llm_client,
                arithmetic_errors.get(paragraph_id),
            ): paragraph_id
            for paragraph_id, edit_points in paragraph_edit_points.items()
            if edit_points  # 跳过空 edit_points 列表
        }

        for future in concurrent.futures.as_completed(futures):
            paragraph_id = futures[future]
            try:
                judgment = future.result()
                credibility_judgments[paragraph_id] = judgment
            except Exception as exc:
                logger.error(
                    f"credibility_judge failed for {paragraph_id}: {exc}",
                    exc_info=True,
                )
                # 失败时返回防御性 KEEP 判断（所有 edit_point 标记为 KEEP）
                edit_points = paragraph_edit_points[paragraph_id]
                credibility_judgments[paragraph_id] = ParagraphCredibilityJudgment(
                    paragraph_id=paragraph_id,
                    paragraph_credibility="doubtful",
                    edit_point_judgments=[
                        {
                            "edit_point_index": i,
                            "citation_quality": None,
                            "rewrite_signal": "KEEP",
                            "rewrite_reason": "质量判断失败，防御性保持原文",
                            "refined_rewrite_instruction": None,
                        }
                        for i in range(len(edit_points))
                    ],
                )

    return credibility_judgments


def _render_citations(
    paragraph_id: str,
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
) -> tuple[str, frozenset[str]]:
    """渲染该段落的检索结果为结构化字符串（供 LLM prompt 注入）。

    返回 ``(citations_text, citable_ids)``：``citable_ids`` 即本段渲染进 prompt 的
    全部来源 ``source_id`` 集合——judge 的可引用白名单与 prompt 展示集结构性恒等
    （issue #35 决策 2：citation id 单一命名空间 = bundle ``source_id``）。

    issue #42：bundle ``answer`` 是「来源实证 + LLM 推测」的混合体，不下传任何
    prompt；judge 的裁决材料为每个来源的 title + URL + summary/snippet 正文节选
    （有界截断）。无正文节选的来源不可引用（judge 无从核对），既不渲染也不入
    白名单——段落级「零可引用来源」因此等价于「无可渲染 snippet/summary」。

    格式：
    检索结果：
    - [item_id_1] 查询：xxx
      来源：[source_id_1] 标题 - URL
            节选：正文节选
            [source_id_2] 标题 - URL
            节选：正文节选

    - [item_id_2] 查询：xxx
      来源：无
    """
    # 筛选属于该段落的 bundle
    relevant_bundles = [
        (item_id, bundle)
        for item_id, bundle in ai_search_bundles.items()
        if bundle.paragraph_id == paragraph_id
    ]

    if not relevant_bundles:
        return "（无检索结果）", frozenset()

    citable_ids: set[str] = set()
    lines: list[str] = ["检索结果："]
    for item_id, bundle in relevant_bundles:
        lines.append(f"- [{item_id}] 查询：{bundle.query or '（无）'}")

        source_lines: list[str] = []
        for source in bundle.sources or []:
            source_id = getattr(source, "source_id", "")
            if not source_id:
                continue
            # 裁决依据是来源正文节选（issue #42）：无 summary/snippet 的来源不可引用
            excerpt = re.sub(
                r"\s+", " ", (getattr(source, "summary", "") or getattr(source, "snippet", "") or "")
            ).strip()
            if not excerpt:
                continue
            title = getattr(source, "title", "") or "（无标题）"
            url = getattr(source, "url", "") or "（无 URL）"
            citable_ids.add(source_id)
            source_lines.append(f"        [{source_id}] {title} - {url}")
            source_lines.append(f"          节选：{excerpt[:_SOURCE_EXCERPT_MAX_CHARS]}")

        if source_lines:
            lines.append("  来源：")
            lines.extend(source_lines)
        else:
            lines.append("  来源：无")
        lines.append("")

    return "\n".join(lines), frozenset(citable_ids)


def _keep_passthrough(index: int, edit_point: dict[str, str | None]) -> EditPointJudgment:
    """KEEP 改写点：不进 LLM，planner 信号直接透传（issue #35 决策 3）。"""

    scope = edit_point.get("scope_description") or "整段"
    return {
        "edit_point_index": index,
        "citation_quality": None,
        "rewrite_signal": "KEEP",
        "rewrite_reason": f"planner 判定无需改写（{scope}），直接透传",
        "refined_rewrite_instruction": None,
    }


def _editorial_passthrough(index: int) -> EditPointJudgment:
    """EDITORIAL 改写点：纯文字编辑不依赖外部资料，REWRITE 信号直接透传（issue #35 决策 3）。"""

    return {
        "edit_point_index": index,
        "citation_quality": None,
        "rewrite_signal": "REWRITE",
        "rewrite_reason": "EDITORIAL 改写点为纯文字编辑，不依赖外部资料，按 planner 信号直接改写",
        "refined_rewrite_instruction": None,
    }


def _sourceless_keep(index: int) -> EditPointJudgment:
    """RETRIEVAL_AUGMENTED 改写点在段落零可引用来源时的强制判定（不调 LLM）。

    ``sufficient`` 以存在可引用来源为前提（issue #35 决策 3）：ANSWER_ONLY /
    无检索结果等零源情形只可能判 insufficient → KEEP。
    """

    return {
        "edit_point_index": index,
        "citation_quality": "insufficient",
        "rewrite_signal": "KEEP",
        "rewrite_reason": "检索结果无可引用来源，证据不足",
        "refined_rewrite_instruction": None,
    }


def _judge_single_paragraph(
    paragraph_id: str,
    record: ParagraphRecord | None,
    edit_points: list[dict[str, str | None]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    document_summary: str,
    llm_client: CredibilityJudgeLlmClient,
    arithmetic_error: ArithmeticError | None = None,
) -> ParagraphCredibilityJudgment:
    """为单个段落生成可信度判断（按 edit_class 分流，见模块 docstring）。"""

    if record is None:
        logger.warning(f"credibility_judge: 段落 {paragraph_id} 的 ParagraphRecord 不存在")
        # 返回防御性 KEEP
        return ParagraphCredibilityJudgment(
            paragraph_id=paragraph_id,
            paragraph_credibility="doubtful",
            edit_point_judgments=[
                {
                    "edit_point_index": i,
                    "citation_quality": None,
                    "rewrite_signal": "KEEP",
                    "rewrite_reason": "段落记录缺失，防御性保持原文",
                    "refined_rewrite_instruction": None,
                }
                for i in range(len(edit_points))
            ],
        )

    paragraph_text = record.original_content

    # 按 edit_class 分流：KEEP / EDITORIAL 直接透传，只有 RETRIEVAL_AUGMENTED 进 LLM
    passthrough_judgments: dict[int, EditPointJudgment] = {}
    retrieval_points: list[tuple[int, dict[str, str | None]]] = []
    for index, edit_point in enumerate(edit_points):
        edit_class = (edit_point.get("edit_class") or "").strip().upper()
        if edit_class == "KEEP":
            passthrough_judgments[index] = _keep_passthrough(index, edit_point)
        elif edit_class == "EDITORIAL":
            passthrough_judgments[index] = _editorial_passthrough(index)
        else:
            # 未知 / RETRIEVAL_AUGMENTED 一律走 LLM 裁决（未知类别保守当检索增强处理）
            retrieval_points.append((index, edit_point))

    llm_judgments: dict[int, EditPointJudgment] = {}
    paragraph_credibility: Literal["credible", "doubtful", "error"] = "credible"
    if retrieval_points:
        # 渲染检索结果；可引用白名单 = 渲染集合（结构性恒等）
        citations_text, citable_ids = _render_citations(paragraph_id, ai_search_bundles)
        if not citable_ids:
            # 段落级零可引用来源：sufficient 无从谈起，强制 insufficient → KEEP，不调 LLM
            llm_judgments = {
                index: _sourceless_keep(index) for index, _ in retrieval_points
            }
        else:
            # LLM 只见 RETRIEVAL_AUGMENTED 子集，下标为子集内相对下标；
            # 返回后 remap 回原始下标。
            raw_judgment = llm_client(
                paragraph_id=paragraph_id,
                paragraph_text=paragraph_text,
                edit_points=[point for _, point in retrieval_points],
                citations_text=citations_text,
                valid_citation_ids=citable_ids,
                document_summary=document_summary,
                arithmetic_errors=render_arithmetic_error(arithmetic_error),
            )
            paragraph_credibility = raw_judgment["paragraph_credibility"]
            for relative_row in raw_judgment["edit_point_judgments"]:
                relative_index = relative_row["edit_point_index"]
                if 0 <= relative_index < len(retrieval_points):
                    original_index = retrieval_points[relative_index][0]
                    remapped = relative_row.copy()
                    remapped["edit_point_index"] = original_index
                    llm_judgments[original_index] = remapped

    merged: list[EditPointJudgment] = []
    for index in range(len(edit_points)):
        judgment = passthrough_judgments.get(index) or llm_judgments.get(index)
        if judgment is None:
            # LLM 漏报该下标（与零源强制 KEEP 不同：此时段落有源，是 LLM 输出缺行）。
            # 防御性 KEEP，理由如实写明，并留 warning 供事后取证（issue #35 评审发现）。
            logger.warning(
                f"credibility_judge: 段落 {paragraph_id} 的 edit_point[{index}] "
                "未获 LLM 判定，防御性保持原文"
            )
            judgment = EditPointJudgment(
                edit_point_index=index,
                citation_quality=None,
                rewrite_signal="KEEP",
                rewrite_reason="LLM 未返回该改写点的判断，防御性保持原文",
                refined_rewrite_instruction=None,
            )
        merged.append(judgment)
    return ParagraphCredibilityJudgment(
        paragraph_id=paragraph_id,
        paragraph_credibility=paragraph_credibility,
        edit_point_judgments=merged,
    )

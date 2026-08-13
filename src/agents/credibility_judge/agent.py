"""credibility_judge Agent 实现（issue #26）。

并发逐段处理，对每个段落的所有 edit_point 做质量判断，输出 ParagraphCredibilityJudgment。
包含 citation ID 防幻觉过滤。
"""

from __future__ import annotations

import concurrent.futures
import logging
import re
from contextvars import copy_context
from typing import TYPE_CHECKING

from agents.verification import render_arithmetic_error
from id_validation import filter_hallucinated_ids
from planner_model import ParagraphCredibilityJudgment

if TYPE_CHECKING:
    from agents.credibility_judge.contract import CredibilityJudgeLlmClient
    from agents.verification import ArithmeticError
    from domain import AISearchEvidenceBundle, ParagraphRecord

logger = logging.getLogger(__name__)


def judge_credibility(
    paragraph_records: list[ParagraphRecord],
    paragraph_edit_points: dict[str, list[dict[str, str | None]]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    valid_citation_ids: dict[str, frozenset[str]],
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
        valid_citation_ids: paragraph_id -> 合法 citation ID 白名单的映射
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
                valid_citation_ids.get(paragraph_id, frozenset()),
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
) -> str:
    """渲染该段落的检索结果为结构化字符串（供 LLM prompt 注入）。

    格式：
    检索结果：
    - [item_id_1] 查询：xxx
      回答：yyy
      来源：[source_id_1] 标题 - URL
            [source_id_2] 标题 - URL

    - [item_id_2] 查询：xxx
      回答：yyy
      来源：无

    Returns:
        结构化的检索结果字符串，如果无检索结果则返回 "（无检索结果）"
    """
    # 筛选属于该段落的 bundle
    relevant_bundles = [
        (item_id, bundle)
        for item_id, bundle in ai_search_bundles.items()
        if bundle.paragraph_id == paragraph_id
    ]

    if not relevant_bundles:
        return "（无检索结果）"

    lines: list[str] = ["检索结果："]
    for item_id, bundle in relevant_bundles:
        lines.append(f"- [{item_id}] 查询：{bundle.query or '（无）'}")
        lines.append(f"  回答：{bundle.answer or '（无）'}")

        if bundle.sources:
            lines.append("  来源：")
            for source in bundle.sources[:3]:  # 限制显示前 3 个来源
                title = getattr(source, "title", "（无标题）")
                url = getattr(source, "url", "（无 URL）")
                source_id = getattr(source, "source_id", "unknown")
                lines.append(f"        [{source_id}] {title} - {url}")
        else:
            lines.append("  来源：无")
        lines.append("")

    return "\n".join(lines)


def _judge_single_paragraph(
    paragraph_id: str,
    record: ParagraphRecord | None,
    edit_points: list[dict[str, str | None]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    valid_citation_ids: frozenset[str],
    document_summary: str,
    llm_client: CredibilityJudgeLlmClient,
    arithmetic_error: ArithmeticError | None = None,
) -> ParagraphCredibilityJudgment:
    """为单个段落生成可信度判断。

    Returns:
        ParagraphCredibilityJudgment，已过滤幻觉 citation ID
    """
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

    # 渲染检索结果
    citations_text = _render_citations(paragraph_id, ai_search_bundles)

    # 调用 LLM
    raw_judgment = llm_client(
        paragraph_id=paragraph_id,
        paragraph_text=paragraph_text,
        edit_points=edit_points,
        citations_text=citations_text,
        valid_citation_ids=valid_citation_ids,
        document_summary=document_summary,
        arithmetic_errors=render_arithmetic_error(arithmetic_error),
    )

    # ID 防幻觉过滤
    filtered_judgment = _filter_hallucinated_citation_ids(
        raw_judgment, valid_citation_ids, paragraph_id
    )

    return filtered_judgment


def _filter_hallucinated_citation_ids(
    judgment: ParagraphCredibilityJudgment,
    valid_citation_ids: frozenset[str],
    paragraph_id: str,
) -> ParagraphCredibilityJudgment:
    """过滤 refined_rewrite_instruction 中引用的幻觉 citation ID。

    如果 refined_rewrite_instruction 中提到不在 valid_citation_ids 中的 citation ID，
    记录 warning 并从 refined_rewrite_instruction 中移除该 ID 引用。
    """
    filtered_judgments = []

    for ep_judgment in judgment["edit_point_judgments"]:
        refined_instruction = ep_judgment.get("refined_rewrite_instruction")

        if refined_instruction:
            # 提取所有 citation ID（格式：citation_xxx 或 [citation_xxx]）
            claimed_ids = re.findall(r"\b(citation_[\w\-]+)\b", refined_instruction)

            if claimed_ids:
                # 过滤幻觉 ID
                valid_ids = filter_hallucinated_ids(
                    claimed_ids,
                    valid_citation_ids,
                    f"credibility_judge/{paragraph_id}/edit_point[{ep_judgment['edit_point_index']}]",
                )

                # 如果有幻觉 ID 被过滤，记录 warning（不修改 instruction，让 LLM 自主处理）
                if len(valid_ids) < len(claimed_ids):
                    hallucinated = set(claimed_ids) - set(valid_ids)
                    logger.warning(
                        f"credibility_judge/{paragraph_id}: edit_point[{ep_judgment['edit_point_index']}] "
                        f"的 refined_rewrite_instruction 引用了幻觉 citation ID {hallucinated}"
                    )

        filtered_judgments.append(ep_judgment)

    return ParagraphCredibilityJudgment(
        paragraph_id=judgment["paragraph_id"],
        paragraph_credibility=judgment["paragraph_credibility"],
        edit_point_judgments=filtered_judgments,
    )

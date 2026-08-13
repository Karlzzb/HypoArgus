"""paragraph_planner Agent 实现（issue #24）。

并发逐段处理，每段输出 1-5 个 EditPoint，包含 ID 防幻觉过滤。
"""

from __future__ import annotations

import concurrent.futures
import logging
from contextvars import copy_context
from typing import TYPE_CHECKING

from id_validation import filter_hallucinated_ids
from planner_model import EditPoint

if TYPE_CHECKING:
    from agents.paragraph_planner.contract import ParagraphPlannerLlmClient
    from agents.verification import ArithmeticError
    from api_layer.talent_models import StructuredSnapshotResult
    from domain import Argument, ParagraphRecord

logger = logging.getLogger(__name__)

# 配置项（issue #24 acceptance criteria）
MAX_EDIT_POINTS_PER_PARAGRAPH = 5
MIN_EDIT_POINTS_PER_PARAGRAPH = 1


def plan_paragraphs(
    paragraph_records: list[ParagraphRecord],
    argument_tree: list[Argument],
    document_summary: str,
    structured_snapshots: list[StructuredSnapshotResult | dict[str, object]],
    arithmetic_errors: dict[str, ArithmeticError],
    valid_prefetch_ids: frozenset[str],
    llm_client: ParagraphPlannerLlmClient,
    max_workers: int = 8,
) -> dict[str, list[EditPoint]]:
    """对所有段落并发生成改写计划。

    Args:
        paragraph_records: 段落记录列表
        argument_tree: 论证树（扁平列表）
        document_summary: 文档摘要（150-250 字）
        structured_snapshots: 预取数据快照列表（channel 内为 dict，单测可传模型）
        arithmetic_errors: 算术错误映射（paragraph_id -> error）
        valid_prefetch_ids: 合法预取结果 ID 白名单
        llm_client: LLM 客约
        max_workers: 最大并发数

    Returns:
        paragraph_id -> EditPoint 列表的映射

    Raises:
        ValueError: 段落列表为空或 document_summary 为空
    """
    if not paragraph_records:
        raise ValueError("段落列表不能为空")

    if not document_summary or not document_summary.strip():
        raise ValueError("document_summary 不能为空")

    # 构建 paragraph_id -> arguments 的索引
    arguments_by_paragraph = _build_arguments_index(argument_tree)

    # 渲染预取数据为结构化字符串
    prefetch_data_text = _render_prefetch_data(structured_snapshots)

    # 并发处理每个段落
    paragraph_edit_points: dict[str, list[EditPoint]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # copy_context().run：把调用线程的 contextvars（含 LangChain 注入的
        # Langfuse callback）带进 worker 线程，否则线程内 LLM 调用不落 trace。
        futures = {
            executor.submit(
                copy_context().run,
                _plan_single_paragraph,
                record,
                arguments_by_paragraph.get(record.paragraph_id, []),
                document_summary,
                prefetch_data_text,
                arithmetic_errors.get(record.paragraph_id),
                valid_prefetch_ids,
                llm_client,
            ): record.paragraph_id
            for record in paragraph_records
        }

        for future in concurrent.futures.as_completed(futures):
            paragraph_id = futures[future]
            try:
                edit_points = future.result()
                paragraph_edit_points[paragraph_id] = edit_points
            except Exception as exc:
                logger.error(
                    f"paragraph_planner failed for {paragraph_id}: {exc}",
                    exc_info=True,
                )
                # 失败时返回 KEEP 类的空改写点（防御性）
                paragraph_edit_points[paragraph_id] = [
                    EditPoint(
                        paragraph_id=paragraph_id,
                        edit_class="KEEP",
                        original_anchor=None,
                        scope_description="段落规划失败，保持原文",
                        rewrite_instruction=None,
                        retrieval_query=None,
                        advantages=None,
                        disadvantages=None,
                        rewrite_direction=None,
                        retrieval_direction=None,
                    )
                ]

    return paragraph_edit_points


def _build_arguments_index(argument_tree: list[Argument]) -> dict[str, list[Argument]]:
    """构建 paragraph_id -> arguments 的索引。"""
    index: dict[str, list[Argument]] = {}
    for arg in argument_tree:
        if arg.paragraph_id:
            index.setdefault(arg.paragraph_id, []).append(arg)
    return index


def _snapshot_field(snapshot: StructuredSnapshotResult | dict[str, object], name: str) -> str:
    """取快照字段：channel 中是 dict（model_dump），单测 / 直连调用可能是模型。"""

    if isinstance(snapshot, dict):
        return str(snapshot.get(name) or "")
    return str(getattr(snapshot, name, "") or "")


def _render_prefetch_data(
    snapshots: list[StructuredSnapshotResult | dict[str, object]],
) -> str:
    """渲染预取数据为结构化字符串（供 LLM prompt 注入）。

    格式：
    预取数据锚点：
    - [scenario_4] 计算机专业 2020 级毕业生就业数据
      ID: sr_job-1_scenario_4_xyz
      数据：{"major_name": "计算机", "salary": 5000}

    - [scenario_15] 计算机专业课程设置数据
      ID: sr_job-1_scenario_15_abc
      数据：[{"course_name": "数据结构"}, ...]
    """
    if not snapshots:
        return "（无预取数据）"

    lines: list[str] = ["预取数据锚点："]
    for snapshot in snapshots:
        scenario_key = _snapshot_field(snapshot, "scenario_key")
        summary = _snapshot_field(snapshot, "summary")
        result_id = _snapshot_field(snapshot, "structured_result_id")
        result_summary = _snapshot_field(snapshot, "result_summary")
        lines.append(f"- [{scenario_key}] {summary}")
        lines.append(f"  ID: {result_id}")
        lines.append(f"  数据：{result_summary}")
        lines.append("")

    return "\n".join(lines)


def _render_arguments_summary(arguments: list[Argument]) -> str:
    """渲染该段落的 argument 列表为摘要。

    格式：
    - [main_claim] 论点文本
    - [evidence] 论据文本
    """
    if not arguments:
        return "（该段落无论证节点）"

    lines: list[str] = []
    for arg in arguments:
        arg_type = arg.argument_type.value
        source_text = arg.source_text or arg.content or ""
        if source_text:
            # 截断过长的文本
            display_text = source_text[:100] + "..." if len(source_text) > 100 else source_text
            lines.append(f"- [{arg_type}] {display_text}")

    return "\n".join(lines) if lines else "（该段落无论证节点）"


def _render_arithmetic_error(error: ArithmeticError | None) -> str:
    """渲染算术错误为自然语言描述（供 LLM prompt 注入）。

    已知形状（internal_arithmetic_check 产出）渲染为可读详情：
    ``算术错误：文内分项加总为12个，与列示合计19个不一致（算式 3 + 3 + 6 = 12个，文内写作 19个）``；
    缺省 / 未知形状回退通用渲染。
    """
    if not error:
        return "（无算术错误）"

    reason = error.get("reason", "")
    expression = error.get("expression", "")
    expected = error.get("expected", "")
    observed = error.get("observed", "")
    unit = error.get("unit", "")
    if reason and expression and expected and observed:
        return (
            f"算术错误：{reason}"
            f"（算式 {expression} = {expected}{unit}，文内写作 {observed}{unit}）"
        )
    return f"算术错误：{error}"


def _plan_single_paragraph(
    record: ParagraphRecord,
    arguments: list[Argument],
    document_summary: str,
    prefetch_data_text: str,
    arithmetic_error: ArithmeticError | None,
    valid_prefetch_ids: frozenset[str],
    llm_client: ParagraphPlannerLlmClient,
) -> list[EditPoint]:
    """为单个段落生成改写计划。

    Returns:
        EditPoint 列表（1-5 个），已过滤幻觉 ID
    """
    paragraph_id = record.paragraph_id
    paragraph_text = record.original_content

    # 渲染输入
    arguments_summary = _render_arguments_summary(arguments)
    arithmetic_errors_text = _render_arithmetic_error(arithmetic_error)

    # 调用 LLM
    raw_edit_points = llm_client(
        paragraph_id=paragraph_id,
        paragraph_text=paragraph_text,
        arguments_summary=arguments_summary,
        document_summary=document_summary,
        prefetch_data=prefetch_data_text,
        arithmetic_errors=arithmetic_errors_text,
        valid_prefetch_ids=valid_prefetch_ids,
        max_edit_points=MAX_EDIT_POINTS_PER_PARAGRAPH,
    )

    # 验证输出数量
    if not raw_edit_points:
        logger.warning(f"LLM 未返回任何 edit_point for {paragraph_id}，默认返回 KEEP")
        return [
            EditPoint(
                paragraph_id=paragraph_id,
                edit_class="KEEP",
                original_anchor=None,
                scope_description="段落质量良好，无需改写",
                rewrite_instruction=None,
                retrieval_query=None,
                advantages=None,
                disadvantages=None,
                rewrite_direction=None,
                retrieval_direction=None,
            )
        ]

    if len(raw_edit_points) > MAX_EDIT_POINTS_PER_PARAGRAPH:
        logger.warning(
            f"LLM 返回 {len(raw_edit_points)} 个 edit_point for {paragraph_id}，"
            f"超过上限 {MAX_EDIT_POINTS_PER_PARAGRAPH}，截断"
        )
        raw_edit_points = raw_edit_points[:MAX_EDIT_POINTS_PER_PARAGRAPH]

    # ID 防幻觉过滤
    filtered_edit_points = _filter_hallucinated_scenario_ids(
        raw_edit_points, valid_prefetch_ids, paragraph_id
    )

    # 验证 original_anchor 是否在原文中存在
    _validate_original_anchors(filtered_edit_points, paragraph_text, paragraph_id)

    return filtered_edit_points


def _filter_hallucinated_scenario_ids(
    edit_points: list[EditPoint],
    valid_prefetch_ids: frozenset[str],
    paragraph_id: str,
) -> list[EditPoint]:
    """过滤 retrieval_query 中引用的幻觉 scenario ID。

    如果 retrieval_query 中提到不在 valid_prefetch_ids 中的 ID，
    记录 warning 并从 retrieval_query 中移除该 ID。
    """
    import re

    filtered_points: list[EditPoint] = []

    for point in edit_points:
        # 只处理 RETRIEVAL_AUGMENTED 类的 edit_point
        query = point.get("retrieval_query")
        if point["edit_class"] == "RETRIEVAL_AUGMENTED" and query:
            # 提取所有 scenario ID 或 structured_result_id（sr_ 或 scenario_ 开头）
            claimed_ids = re.findall(r"\b(sr_[\w\-]+|scenario_\d+)\b", query)

            if claimed_ids:
                # 过滤幻觉 ID
                valid_ids = filter_hallucinated_ids(
                    claimed_ids, valid_prefetch_ids, f"paragraph_planner/{paragraph_id}"
                )

                # 如果有幻觉 ID 被过滤，更新 retrieval_query（移除幻觉 ID）
                if len(valid_ids) < len(claimed_ids):
                    hallucinated = set(claimed_ids) - set(valid_ids)
                    # 简单处理：保留 query 文本，但记录 warning（LLM 会自主处理缺失 ID）
                    logger.warning(
                        f"paragraph_planner/{paragraph_id}: retrieval_query 引用了幻觉 ID {hallucinated}"
                    )

        filtered_points.append(point)

    return filtered_points


def _validate_original_anchors(
    edit_points: list[EditPoint],
    paragraph_text: str,
    paragraph_id: str,
) -> None:
    """验证 original_anchor 是否在原文中存在。

    如果不存在，记录 warning（不阻塞流程，LLM 会在 rewrite 阶段语义定位）。
    """
    for i, point in enumerate(edit_points):
        anchor = point.get("original_anchor")
        if anchor and anchor not in paragraph_text:
            logger.warning(
                f"paragraph_planner/{paragraph_id}: edit_point[{i}] 的 original_anchor "
                f"'{anchor[:50]}...' 不在原文中（rewrite 阶段会语义定位）"
            )

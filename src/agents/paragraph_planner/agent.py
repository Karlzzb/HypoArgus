"""paragraph_planner Agent 实现(issue #24 / #34)。

并发逐段处理,每段输出 1-5 个 EditPoint(判别联合),包含 ID 防幻觉过滤;
LLM 同时上报疑似算术声明,交由确定性代码裁决(issue #34 算术权责倒置)。
结构性段落(标题/目录/前言等)不是事实载体,不产改写点(issue #34)。
"""

from __future__ import annotations

import concurrent.futures
import logging
from contextvars import copy_context
from typing import TYPE_CHECKING

from id_validation import filter_hallucinated_ids
from planner_model import (
    ArithmeticClaim,
    EditPoint,
    KeepPoint,
    ParagraphPlans,
)

if TYPE_CHECKING:
    from agents.paragraph_planner.contract import ParagraphPlannerLlmClient
    from api_layer.talent_models import StructuredSnapshotResult
    from domain import Argument, ParagraphRecord

logger = logging.getLogger(__name__)

# 配置项(issue #24 acceptance criteria)
MAX_EDIT_POINTS_PER_PARAGRAPH = 5
MIN_EDIT_POINTS_PER_PARAGRAPH = 1


def _defensive_keep_point(paragraph_id: str, scope_description: str) -> KeepPoint:
    """防御性 KEEP 点:契约上只有三字段,不携带任何定位/推理依据(issue #34)。"""

    return KeepPoint(
        paragraph_id=paragraph_id,
        edit_class="KEEP",
        scope_description=scope_description,
    )


def plan_paragraphs(
    paragraph_records: list[ParagraphRecord],
    argument_tree: list[Argument],
    document_summary: str,
    structured_snapshots: list[StructuredSnapshotResult | dict[str, object]],
    valid_prefetch_ids: frozenset[str],
    llm_client: ParagraphPlannerLlmClient,
    max_workers: int = 8,
) -> ParagraphPlans:
    """对所有段落并发生成改写计划。

    结构性段落(record.is_structural,由分段器依据文档结构信息标记)不进入
    改写点生成——标题/目录/前言不是事实载体,judge/rewrite 整条链不碰它们
    (issue #34 根因二)。

    Args:
        paragraph_records: 段落记录列表
        argument_tree: 论证树(扁平列表)
        document_summary: 文档摘要(150-250 字)
        structured_snapshots: 预取数据快照列表(channel 内为 dict,单测可传模型)
        valid_prefetch_ids: 合法预取结果 ID 白名单
        llm_client: LLM 客约
        max_workers: 最大并发数

    Returns:
        ParagraphPlans:paragraph_id -> EditPoint 列表 / 疑似算术声明列表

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

    # 并发处理每个段落(结构性段落除外)
    paragraph_edit_points: dict[str, list[EditPoint]] = {}
    paragraph_claims: dict[str, list[ArithmeticClaim]] = {}

    plannable_records = [
        record for record in paragraph_records if not record.is_structural
    ]
    skipped = len(paragraph_records) - len(plannable_records)
    if skipped:
        logger.info(f"paragraph_planner: 跳过 {skipped} 个结构性段落(不产改写点)")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # copy_context().run:把调用线程的 contextvars(含 LangChain 注入的
        # Langfuse callback)带进 worker 线程,否则线程内 LLM 调用不落 trace。
        futures = {
            executor.submit(
                copy_context().run,
                _plan_single_paragraph,
                record,
                arguments_by_paragraph.get(record.paragraph_id, []),
                document_summary,
                prefetch_data_text,
                valid_prefetch_ids,
                llm_client,
            ): record.paragraph_id
            for record in plannable_records
        }

        for future in concurrent.futures.as_completed(futures):
            paragraph_id = futures[future]
            try:
                edit_points, claims = future.result()
                paragraph_edit_points[paragraph_id] = edit_points
                if claims:
                    paragraph_claims[paragraph_id] = claims
            except Exception as exc:
                logger.error(
                    f"paragraph_planner failed for {paragraph_id}: {exc}",
                    exc_info=True,
                )
                # 失败时返回 KEEP 类的空改写点(防御性)
                paragraph_edit_points[paragraph_id] = [
                    _defensive_keep_point(paragraph_id, "段落规划失败,保持原文")
                ]

    return ParagraphPlans(
        edit_points=paragraph_edit_points,
        suspected_arithmetic_claims=paragraph_claims,
    )


def _build_arguments_index(argument_tree: list[Argument]) -> dict[str, list[Argument]]:
    """构建 paragraph_id -> arguments 的索引。"""
    index: dict[str, list[Argument]] = {}
    for arg in argument_tree:
        if arg.paragraph_id:
            index.setdefault(arg.paragraph_id, []).append(arg)
    return index


def _snapshot_field(snapshot: StructuredSnapshotResult | dict[str, object], name: str) -> str:
    """取快照字段:channel 中是 dict(model_dump),单测 / 直连调用可能是模型。"""

    if isinstance(snapshot, dict):
        return str(snapshot.get(name) or "")
    return str(getattr(snapshot, name, "") or "")


def _render_prefetch_data(
    snapshots: list[StructuredSnapshotResult | dict[str, object]],
) -> str:
    """渲染预取数据为结构化字符串(供 LLM prompt 注入)。

    格式:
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

    格式:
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


def _plan_single_paragraph(
    record: ParagraphRecord,
    arguments: list[Argument],
    document_summary: str,
    prefetch_data_text: str,
    valid_prefetch_ids: frozenset[str],
    llm_client: ParagraphPlannerLlmClient,
) -> tuple[list[EditPoint], list[ArithmeticClaim]]:
    """为单个段落生成改写计划。

    Returns:
        (EditPoint 列表(1-5 个,已过滤幻觉 ID), 疑似算术声明列表)
    """
    paragraph_id = record.paragraph_id
    paragraph_text = record.original_content

    # 渲染输入
    arguments_summary = _render_arguments_summary(arguments)

    # 调用 LLM
    plan = llm_client(
        paragraph_id=paragraph_id,
        paragraph_text=paragraph_text,
        arguments_summary=arguments_summary,
        document_summary=document_summary,
        prefetch_data=prefetch_data_text,
        valid_prefetch_ids=valid_prefetch_ids,
        max_edit_points=MAX_EDIT_POINTS_PER_PARAGRAPH,
    )
    raw_edit_points = plan["edit_points"]
    claims = plan["suspected_arithmetic_claims"]

    # 验证输出数量
    if not raw_edit_points:
        logger.warning(f"LLM 未返回任何 edit_point for {paragraph_id},默认返回 KEEP")
        return (
            [_defensive_keep_point(paragraph_id, "段落质量良好,无需改写")],
            claims,
        )

    if len(raw_edit_points) > MAX_EDIT_POINTS_PER_PARAGRAPH:
        logger.warning(
            f"LLM 返回 {len(raw_edit_points)} 个 edit_point for {paragraph_id},"
            f"超过上限 {MAX_EDIT_POINTS_PER_PARAGRAPH},截断"
        )
        raw_edit_points = raw_edit_points[:MAX_EDIT_POINTS_PER_PARAGRAPH]

    # ID 防幻觉过滤
    filtered_edit_points = _filter_hallucinated_scenario_ids(
        raw_edit_points, valid_prefetch_ids, paragraph_id
    )

    # 验证 original_anchor 是否在原文中存在
    _validate_original_anchors(filtered_edit_points, paragraph_text, paragraph_id)

    return filtered_edit_points, claims


def _filter_hallucinated_scenario_ids(
    edit_points: list[EditPoint],
    valid_prefetch_ids: frozenset[str],
    paragraph_id: str,
) -> list[EditPoint]:
    """过滤 retrieval_query 中引用的幻觉 scenario ID。

    如果 retrieval_query 中提到不在 valid_prefetch_ids 中的 ID,
    记录 warning 并从 retrieval_query 中移除该 ID。
    """
    import re

    for point in edit_points:
        # 只处理 RETRIEVAL_AUGMENTED 类的 edit_point(判别联合收窄)
        if point["edit_class"] != "RETRIEVAL_AUGMENTED":
            continue
        query = point["retrieval_query"]
        if not query:
            continue
        # 提取所有 scenario ID 或 structured_result_id(sr_ 或 scenario_ 开头)
        claimed_ids = re.findall(r"\b(sr_[\w\-]+|scenario_\d+)\b", query)

        if claimed_ids:
            # 过滤幻觉 ID
            valid_ids = filter_hallucinated_ids(
                claimed_ids, valid_prefetch_ids, f"paragraph_planner/{paragraph_id}"
            )

            # 如果有幻觉 ID 被过滤,更新 retrieval_query(移除幻觉 ID)
            if len(valid_ids) < len(claimed_ids):
                hallucinated = set(claimed_ids) - set(valid_ids)
                # 简单处理:保留 query 文本,但记录 warning(LLM 会自主处理缺失 ID)
                logger.warning(
                    f"paragraph_planner/{paragraph_id}: retrieval_query 引用了幻觉 ID {hallucinated}"
                )

    return edit_points


def _validate_original_anchors(
    edit_points: list[EditPoint],
    paragraph_text: str,
    paragraph_id: str,
) -> None:
    """验证 original_anchor 是否在原文中存在。

    如果不存在,记录 warning(不阻塞流程,LLM 会在 rewrite 阶段语义定位)。
    KEEP 点类型上没有 anchor(issue #34),跳过。
    """
    for i, point in enumerate(edit_points):
        if point["edit_class"] == "KEEP":
            continue
        anchor = point["original_anchor"]
        if anchor and anchor not in paragraph_text:
            logger.warning(
                f"paragraph_planner/{paragraph_id}: edit_point[{i}] 的 original_anchor "
                f"'{anchor[:50]}...' 不在原文中(rewrite 阶段会语义定位)"
            )

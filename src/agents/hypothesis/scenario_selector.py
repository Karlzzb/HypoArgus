"""LLM 驱动的 scenario 智能选择器（issue #23）。

从 18 个 scenario 中根据 document_summary + ProgramContext + query_time_range
智能选择 3-5 个最相关的 scenario 进行预取。

取代原有的规则选择逻辑（build_prefetch_plans 的硬编码 3 scenario），
通过 LLM 理解文档语义和上下文，动态选择最有价值的数据锚点。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from search_agent.evidence_retrieval.structured.scenario_registry import SCENARIO_REGISTRY

if TYPE_CHECKING:
    from agents.hypothesis.scenario_selector_contract import ScenarioSelectorLlmClient
    from domain import ProgramContext, TimeRange

__all__ = [
    "select_scenarios_with_llm",
    "render_scenario_catalog",
    "render_program_context_summary",
    "render_query_time_range_summary",
]


def render_scenario_catalog() -> str:
    """将 18 个 scenario 渲染为结构化目录（供 LLM prompt 注入）。

    格式：
    - scenario_key: scenario_name
      描述：description
      关键词：keywords
      必需参数：required params
    """
    lines: list[str] = []
    for key, spec in SCENARIO_REGISTRY.items():
        lines.append(f"- {key}: {spec['scenario_name']}")
        lines.append(f"  描述：{spec['description']}")
        keywords = "、".join(spec["keywords"])
        lines.append(f"  关键词：{keywords}")

        # 提取必需参数
        required_params = [
            name for name, rule in spec["params"].items() if rule.get("required")
        ]
        if required_params:
            params_desc = "、".join(required_params)
            lines.append(f"  必需参数：{params_desc}")
        else:
            lines.append("  必需参数：无")
        lines.append("")

    return "\n".join(lines)


def render_program_context_summary(program_context: ProgramContext | None) -> str:
    """将 ProgramContext 渲染为自然语言描述。

    Args:
        program_context: 程序上下文（major_name / employment_region / enrollment_year）

    Returns:
        自然语言描述，如 "专业：计算机；就业地区：湖北；入学年份：2020级"
    """
    if program_context is None:
        return "（未提供程序上下文）"

    parts: list[str] = []
    if program_context.major_name:
        parts.append(f"专业：{program_context.major_name}")
    if program_context.employment_region:
        parts.append(f"就业地区：{program_context.employment_region}")
    if program_context.enrollment_year is not None:
        parts.append(f"入学年份：{program_context.enrollment_year}级")

    if not parts:
        return "（程序上下文为空）"

    return "；".join(parts)


def render_query_time_range_summary(query_time_range: TimeRange | None) -> str:
    """将 TimeRange 渲染为自然语言描述。

    Args:
        query_time_range: 查询时间范围（start / end / rationale）

    Returns:
        自然语言描述，如 "时间范围：2025-01-01 至 2026-12-31（理由：文档涉及 2025-2026 学年数据）"
    """
    if query_time_range is None:
        return "（未提供时间范围）"

    start_str = query_time_range.start.isoformat() if query_time_range.start else "未知"
    end_str = query_time_range.end.isoformat() if query_time_range.end else "未知"

    summary = f"时间范围：{start_str} 至 {end_str}"
    if query_time_range.rationale:
        summary += f"（理由：{query_time_range.rationale}）"

    return summary


def select_scenarios_with_llm(
    document_summary: str,
    program_context: ProgramContext | None,
    query_time_range: TimeRange | None,
    llm_client: ScenarioSelectorLlmClient,
    min_count: int = 3,
    max_count: int = 5,
) -> list[str]:
    """使用 LLM 从 18 个 scenario 中智能选择 3-5 个最相关的。

    Args:
        document_summary: 文档摘要（150-250 字）
        program_context: 程序上下文（major_name / employment_region / enrollment_year）
        query_time_range: 查询时间范围（start / end / rationale）
        llm_client: LLM 客约
        min_count: 最少选择数量（默认 3）
        max_count: 最多选择数量（默认 5）

    Returns:
        选中的 scenario_key 列表（如 ["scenario_4", "scenario_15", "scenario_8"]）

    Raises:
        ValueError: document_summary 为空或 LLM 返回空列表
    """
    if not document_summary or not document_summary.strip():
        raise ValueError("document_summary 不能为空")

    scenario_catalog = render_scenario_catalog()
    program_context_summary = render_program_context_summary(program_context)
    query_time_range_summary = render_query_time_range_summary(query_time_range)

    selected_keys = llm_client(
        document_summary=document_summary,
        program_context_summary=program_context_summary,
        query_time_range_summary=query_time_range_summary,
        scenario_catalog=scenario_catalog,
        min_count=min_count,
        max_count=max_count,
    )

    if not selected_keys:
        raise ValueError("LLM 未返回任何 scenario（预期 3-5 个）")

    # 验证返回的 scenario_key 都是合法的
    valid_keys = set(SCENARIO_REGISTRY.keys())
    invalid_keys = [k for k in selected_keys if k not in valid_keys]
    if invalid_keys:
        raise ValueError(f"LLM 返回了无效的 scenario_key: {invalid_keys}")

    return selected_keys

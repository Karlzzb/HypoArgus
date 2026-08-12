"""Scenario 智能选择 LLM 客约（issue #23）。

定义 structured_prefetch 节点的 LLM scenario 选择契约。
"""

from __future__ import annotations

from typing import Protocol


class ScenarioSelectorLlmClient(Protocol):
    """Scenario 智能选择 LLM 客约。

    根据 document_summary、session_context、ProgramContext 从 18 个 scenario 中智能选择 3-5 个最相关的。

    Args:
        document_summary: 文档摘要（150-250 字）
        program_context_summary: ProgramContext 的自然语言描述
        query_time_range_summary: query_time_range 的自然语言描述
        scenario_catalog: 18 个 scenario 的结构化目录（scenario_key + name + description + keywords）
        min_count: 最少选择数量
        max_count: 最多选择数量

    Returns:
        选中的 scenario_key 列表（3-5 个）
    """

    def __call__(
        self,
        document_summary: str,
        program_context_summary: str,
        query_time_range_summary: str,
        scenario_catalog: str,
        min_count: int = 3,
        max_count: int = 5,
    ) -> list[str]: ...

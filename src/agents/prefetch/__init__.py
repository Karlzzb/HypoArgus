"""结构化预取包（原 agents.hypothesis.structured_prefetch，拆包后迁移）。

提供 ProgramContext 驱动的确定性预取选择器、LLM 智能 scenario 选择器，
以及相关的 Protocol / Fake 桩。
"""

from agents.prefetch.scenario_selector import (
    render_program_context_summary,
    render_query_time_range_summary,
    render_scenario_catalog,
    select_scenarios_with_llm,
)
from agents.prefetch.scenario_selector_contract import ScenarioSelectorLlmClient
from agents.prefetch.structured_prefetch import (
    FakeStructuredPrefetchClient,
    PrefetchOutcome,
    PrefetchPlan,
    StructuredPrefetchClient,
    StructuredPrefetchSelector,
    build_prefetch_plans,
    build_prefetch_plans_with_llm,
    build_prefetch_snapshot,
    prefetch_grounding_ids,
    render_anchor_segment,
)

__all__ = [
    "PrefetchPlan",
    "PrefetchOutcome",
    "StructuredPrefetchClient",
    "StructuredPrefetchSelector",
    "FakeStructuredPrefetchClient",
    "build_prefetch_plans",
    "build_prefetch_plans_with_llm",
    "build_prefetch_snapshot",
    "prefetch_grounding_ids",
    "render_anchor_segment",
    "ScenarioSelectorLlmClient",
    "render_scenario_catalog",
    "render_program_context_summary",
    "render_query_time_range_summary",
    "select_scenarios_with_llm",
]

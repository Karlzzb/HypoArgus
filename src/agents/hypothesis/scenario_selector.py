"""Re-export shim for scenario_selector (migrated to agents.prefetch).

This module preserves backward compatibility for existing tests that import
from agents.hypothesis.scenario_selector. All implementation has been moved
to agents.prefetch as part of Issue #28.
"""

from __future__ import annotations

# Re-export all symbols from the new location
from agents.prefetch.scenario_selector import (
    render_program_context_summary,
    render_query_time_range_summary,
    render_scenario_catalog,
    select_scenarios_with_llm,
)

__all__ = [
    "select_scenarios_with_llm",
    "render_scenario_catalog",
    "render_program_context_summary",
    "render_query_time_range_summary",
]

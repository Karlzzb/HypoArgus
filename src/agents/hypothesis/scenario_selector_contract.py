"""Re-export shim for scenario_selector_contract (migrated to agents.prefetch).

This module preserves backward compatibility for existing tests that import
from agents.hypothesis.scenario_selector_contract. All implementation has been moved
to agents.prefetch as part of Issue #28.
"""

from __future__ import annotations

# Re-export all symbols from the new location
from agents.prefetch.scenario_selector_contract import ScenarioSelectorLlmClient

__all__ = [
    "ScenarioSelectorLlmClient",
]

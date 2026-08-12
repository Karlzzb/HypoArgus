"""Re-export shim for structured_prefetch (migrated to agents.prefetch).

This module preserves backward compatibility for existing tests that import
from agents.hypothesis.structured_prefetch. All implementation has been moved
to agents.prefetch as part of Issue #28.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# Re-export all symbols from the new location
from agents.prefetch import (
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

if TYPE_CHECKING:
    pass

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
]


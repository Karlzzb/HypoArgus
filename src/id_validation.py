"""ID 防幻觉工具函数（issue #22）。

防止 LLM 在输出中引用不存在的 prefetch scenario ID 或 citation ID。
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def filter_hallucinated_ids(
    claimed_ids: list[str],
    valid_ids: frozenset[str] | set[str] | list[str],
    context: str = "",
) -> list[str]:
    """过滤掉 LLM 输出中不存在的幻觉 ID。

    Args:
        claimed_ids: LLM 声称引用的 ID 列表
        valid_ids: 合法 ID 白名单（frozenset/set/list）
        context: 日志上下文描述（如 "paragraph_planner" 或 "credibility_judge"）

    Returns:
        过滤后的合法 ID 列表

    Examples:
        >>> valid = frozenset(["scenario_job_001", "scenario_edu_002"])
        >>> claimed = ["scenario_job_001", "scenario_fake_999", "scenario_edu_002"]
        >>> filter_hallucinated_ids(claimed, valid, "test")
        ['scenario_job_001', 'scenario_edu_002']
    """
    valid_set = frozenset(valid_ids) if not isinstance(valid_ids, frozenset) else valid_ids
    filtered = [id for id in claimed_ids if id in valid_set]

    hallucinated = [id for id in claimed_ids if id not in valid_set]
    if hallucinated:
        logger.warning(
            f"ID 防幻觉过滤: {context} 输出了 {len(hallucinated)} 个不存在的 ID: {hallucinated[:5]}"
            + (f"... (共 {len(hallucinated)} 个)" if len(hallucinated) > 5 else "")
        )

    return filtered

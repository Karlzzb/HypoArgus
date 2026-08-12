"""credibility_judge 节点（issue #26）。

质量闸门与反思校验：段落级判断但输出每个 edit_point 的 EditPointJudgment。
对 EDITORIAL 做反思校验（纠正 planner 误判），对 RETRIEVAL_AUGMENTED 验证检索结果质量。
"""

from __future__ import annotations

from agents.credibility_judge.agent import judge_credibility

__all__ = ["judge_credibility"]

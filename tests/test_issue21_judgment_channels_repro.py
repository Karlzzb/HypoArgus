"""Issue #21 回归复现：judgment 节点未消费 ``paragraph_edit_points`` /
``credibility_judgments`` channel。

确认的 bug（代码走查 + 生产 trace）：``_paragraph_judgment_node``
（src/agents/assembly.py:1829-1836）只读 legacy channel（``paragraph_list`` /
``internal_claims`` / ``external_search_tasks`` / ``ai_search_bundles`` /
``structured_snapshots`` / ``session_context`` / ``query_time_range``），从不读
#21 channel ``paragraph_edit_points`` 与 ``credibility_judgments``。
post-#21 拓扑下 legacy channel 恒为空，``judge_one``
（src/agents/judgment/paragraph.py:1722-1723）因此走 no-input 分支，对每段都产
``_fallback_decision``（paragraph.py:1545-1608）模板 KEEP：
reason="DETERMINISTIC_PARAGRAPH_JUDGMENT"、rewrite_instruction="Preserve the
original paragraph."、confidence=0.78——credibility_judge 的 REWRITE 信号被整体吞掉。

设计意图（issue #21 / docs/STATE.md）：judgment 应基于
``credibility_judgments`` / ``paragraph_edit_points`` 做逐段裁决写入
``judgment_decisions``（credibility_judge 做逐 EditPoint KEEP/REWRITE，judgment 做
段落级 adjudication），而非读已拆除的 hypothesis channel。

Seam：经 :data:`MANIFEST` 中 ``judgment`` 条目的 ``build`` 闭包构造 NodeFn（与
Orchestrator 落图完全同一 wiring），直接以最小 PipelineState 调用，隔离节点的
channel 读取面。
"""

from __future__ import annotations

from typing import Any, cast

from agents.assembly import MANIFEST, Agents, create_stub_agents
from domain import (
    DEFAULT_SESSION_CONTEXT,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
)
from runtime.orchestrator import NodeFn, PipelineState

# --------------------------------------------------------------------------- #
# 最小状态：#21 channel 已填充（含一个 REWRITE 信号），legacy channel 恒空
# --------------------------------------------------------------------------- #

_P1 = "p0001"  # credibility_judge 判 REWRITE 的段
_P2 = "p0002"  # credibility_judge 判 KEEP 的段

_PARAGRAPH_LIST = [
    ParagraphRecord(
        paragraph_id=_P1,
        summary="",
        original_content="本专业近三年就业率稳定在 99% 以上。",
        argument_tree_ids=[],
    ),
    ParagraphRecord(
        paragraph_id=_P2,
        summary="",
        original_content="本专业培养具备扎实理论基础的复合型人才。",
        argument_tree_ids=[],
    ),
]

_PARAGRAPH_EDIT_POINTS: dict[str, list[dict[str, Any]]] = {
    _P1: [
        {
            "paragraph_id": _P1,
            "edit_class": "RETRIEVAL_AUGMENTED",
            "original_anchor": "就业率稳定在 99% 以上",
            "scope_description": "就业率数据需核验并据证据修正",
            "rewrite_instruction": None,
            "retrieval_query": "本专业 就业率 统计",
        }
    ],
    _P2: [
        {
            "paragraph_id": _P2,
            "edit_class": "KEEP",
            "original_anchor": None,
            "scope_description": "无需改写",
            "rewrite_instruction": None,
            "retrieval_query": None,
        }
    ],
}

_CREDIBILITY_JUDGMENTS: dict[str, dict[str, Any]] = {
    _P1: {
        "paragraph_id": _P1,
        "paragraph_credibility": "error",
        "edit_point_judgments": [
            {
                "edit_point_index": 0,
                "citation_quality": "insufficient",
                "rewrite_signal": "REWRITE",
                "rewrite_reason": "检索证据不支持 99% 就业率表述，需修正",
                "refined_rewrite_instruction": "据检索证据修正就业率表述",
            }
        ],
    },
    _P2: {
        "paragraph_id": _P2,
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {
                "edit_point_index": 0,
                "citation_quality": None,
                "rewrite_signal": "KEEP",
                "rewrite_reason": "质量良好，保持原文",
                "refined_rewrite_instruction": None,
            }
        ],
    },
}


def _state() -> PipelineState:
    """post-#21 拓扑下 judgment 节点真实看到的 state 形状。"""

    return {
        "session_context": DEFAULT_SESSION_CONTEXT,
        "paragraph_list": list(_PARAGRAPH_LIST),
        # #21 channel：planner + credibility_judge 已写入
        "paragraph_edit_points": dict(_PARAGRAPH_EDIT_POINTS),
        "credibility_judgments": dict(_CREDIBILITY_JUDGMENTS),
        # legacy channel：post-#21 拓扑恒空
        "internal_claims": {},
        "external_search_tasks": {},
        "ai_search_bundles": {},
        "structured_snapshots": [],
        "retrieval_diagnostics": {},
        "timings_ms": {},
    }


def _judgment_node(agents: Agents) -> NodeFn:
    """与 Orchestrator 落图同一 seam：MANIFEST 条目 build 闭包。"""

    entry = next(e for e in MANIFEST if e.name == "judgment")
    return entry.build(agents)


# --------------------------------------------------------------------------- #
# 捕获型 judge：忠实按 #21 channel 逐段裁决（修复后 judgment 应做的事）
# --------------------------------------------------------------------------- #


class ChannelAdjudicatingJudge:
    """记录收到的 #21 channel，并据 credibility_judgments 逐段裁决。

    收到 REWRITE 信号 → EDITORIAL_REWRITE 裁决（reason 非模板）；
    channel 缺失时复刻当前生产可观察行为（模板 KEEP 兜底），使本测试在
    当前代码上以「channel 未送达」的原因走红。
    """

    def __init__(self) -> None:
        self.captured: dict[str, Any] = {}

    def __call__(
        self,
        *,
        paragraph_list: list[ParagraphRecord],
        internal_claims: dict[str, Any],
        external_search_tasks: dict[str, Any],
        ai_search_bundles: dict[str, Any],
        structured_snapshots: list[dict[str, Any]],
        session_context: Any,
        query_time_range: Any,
        paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
        credibility_judgments: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, ParagraphJudgmentDecision]:
        self.captured = {
            "paragraph_edit_points": paragraph_edit_points,
            "credibility_judgments": credibility_judgments,
        }
        decisions: dict[str, ParagraphJudgmentDecision] = {}
        for paragraph in paragraph_list:
            pid = paragraph.paragraph_id
            judgment = (credibility_judgments or {}).get(pid) or {}
            rewrite_signaled = any(
                ep.get("rewrite_signal") == "REWRITE"
                for ep in judgment.get("edit_point_judgments", [])
            )
            if rewrite_signaled:
                decisions[pid] = ParagraphJudgmentDecision(
                    paragraph_id=pid,
                    rewrite_type=ParagraphJudgmentRewriteType.EDITORIAL_REWRITE,
                    reason="CREDIBILITY_JUDGMENT_ADJUDICATED",
                    basis="credibility_judge REWRITE signal",
                    rewrite_instruction="据 credibility_judge 的 REWRITE 信号改写本段。",
                    confidence=0.9,
                )
            else:
                decisions[pid] = ParagraphJudgmentDecision(
                    paragraph_id=pid,
                    rewrite_type=None,
                    reason="DETERMINISTIC_PARAGRAPH_JUDGMENT",
                    basis="aggregated retrieval and internal claims",
                    rewrite_instruction="Preserve the original paragraph.",
                    confidence=0.78,
                )
        return decisions


# --------------------------------------------------------------------------- #
# 回归测试
# --------------------------------------------------------------------------- #


def test_judgment_node_forwards_issue21_channels_to_judge() -> None:
    """judgment 节点必须把 ``paragraph_edit_points`` / ``credibility_judgments``
    传给 ``agents.paragraph_judgment``，并让其裁决进入 ``judgment_decisions``。

    当前代码走红原因：节点调用 judge 时根本不带这两个 kwarg → judge 收到的
    channel 为 None，REWRITE 信号段只能产模板 KEEP。
    """

    agents = create_stub_agents()
    judge = ChannelAdjudicatingJudge()
    agents.paragraph_judgment = judge
    node = _judgment_node(agents)

    patch = node(_state())

    # seam 断言：#21 channel 送达 judgment agent
    assert judge.captured["paragraph_edit_points"] == _PARAGRAPH_EDIT_POINTS
    assert judge.captured["credibility_judgments"] == _CREDIBILITY_JUDGMENTS

    # 行为断言：REWRITE 信号段的裁决体现 credibility_judgments，而非模板 KEEP
    decisions = cast(
        dict[str, ParagraphJudgmentDecision], patch["judgment_decisions"]
    )
    rewrite_decision = decisions[_P1]
    assert rewrite_decision.rewrite_type is not None
    assert rewrite_decision.reason != "DETERMINISTIC_PARAGRAPH_JUDGMENT"
    # KEEP 信号段保持不改写
    assert decisions[_P2].rewrite_type is None


def test_judgment_node_stub_wiring_heeds_credibility_rewrite_signal() -> None:
    """默认 stub 装配下，credibility_judge 的 REWRITE 信号不得被吞成模板 KEEP。

    复刻生产 trace 症状：#21 channel 已填充、legacy channel 恒空时，当前节点对
    每段都产 ``_fallback_decision`` 模板（reason="DETERMINISTIC_PARAGRAPH_JUDGMENT"
    / rewrite_type=None），无视 REWRITE 信号。
    """

    node = _judgment_node(create_stub_agents())

    patch = node(_state())

    decisions = cast(
        dict[str, ParagraphJudgmentDecision], patch["judgment_decisions"]
    )
    assert set(decisions) == {_P1, _P2}
    rewrite_decision = decisions[_P1]
    # REWRITE 信号段：不得是「无输入 → 模板 KEEP」兜底
    assert rewrite_decision.rewrite_type is not None
    assert rewrite_decision.reason != "DETERMINISTIC_PARAGRAPH_JUDGMENT"
    # KEEP 信号段：修复前后都应保持不改写（守卫断言，当前即绿）
    assert decisions[_P2].rewrite_type is None

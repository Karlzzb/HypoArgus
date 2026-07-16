"""``planner.next_params`` 联合三信号 + delta 决策的离线单测（纯函数、不调 LLM）。

锁定决策表：把 violations/depth/overlap 联合看 + 用上一轮 score 的 delta 解 depth 歧义，
取代旧固定优先级 cascade。每条对应决策表一行。
"""

from __future__ import annotations

from agents.parser.deconstruct.planner import (
    _last_direction,
    next_params,
    param_key,
)


def _params(cs: int) -> dict:
    return {
        "separator": ["\n\n", "\n"],
        "separator_rule": ["after", "after"],
        "chunk_size": cs,
        "chunk_overlap": 0,
    }


def _score(v: int, d: float, o: float) -> dict:
    return {"violations": v, "depth_avg": d, "overlap_avg": o}


def _tried(cs: int) -> list:
    """构造一个含「上一轮 chunk_size=cs」的 tried（使 _last_direction 有依据）。"""
    return [param_key(_params(cs))]


# --------------------------------------------------------------------------- #
# _last_direction 推导
# ---------------------------------------------------------------------------


def test_last_direction_none_when_first_round():
    assert _last_direction(_params(1000), []) is None


def test_last_direction_enlarge_shrink_hold():
    assert _last_direction(_params(1400), _tried(1000)) == "enlarge"
    assert _last_direction(_params(700), _tried(1000)) == "shrink"
    assert _last_direction(_params(1000), _tried(1000)) == "hold"


# --------------------------------------------------------------------------- #
# Case 1: violations>0（跨父硬约束）
# ---------------------------------------------------------------------------


def test_violations_first_round_shrink():
    """首轮、v>0 → 默认缩（1000→700）。"""
    nxt = next_params(_params(1000), _score(1, 3.5, 0), None, [])
    assert nxt["chunk_size"] == 700


def test_violations_last_shrink_improved_continue():
    """上轮缩、v 降了（2→1）→ 继续缩（700→490）。"""
    nxt = next_params(_params(700), _score(1, 3.5, 0), _score(2, 3.5, 0), _tried(1000))
    assert nxt["chunk_size"] == 490


def test_violations_last_shrink_worsened_reverse():
    """上轮缩、v 升了（1→2，缩无效）→ 反向放大（700→980）。"""
    nxt = next_params(_params(700), _score(2, 3.5, 0), _score(1, 3.5, 0), _tried(1000))
    assert nxt["chunk_size"] == 980


def test_violations_last_enlarge_improved_continue():
    """上轮放大、v 降了 → 继续放大（1400→1960）。"""
    nxt = next_params(_params(1400), _score(1, 3.5, 0), _score(2, 3.5, 0), _tried(1000))
    assert nxt["chunk_size"] == 1960


def test_violations_last_enlarge_worsened_reverse():
    """上轮放大、v 升了（放大无效）→ 反向缩（1400→980）。"""
    nxt = next_params(_params(1400), _score(2, 3.5, 0), _score(1, 3.5, 0), _tried(1000))
    assert nxt["chunk_size"] == 980


def test_violations_flat_v_but_depth_recovered_continue():
    """v 平(1→1) 但 depth 回升(2.3→3.2)、overlap 降 → composite 变好 → 继续上轮放大(980→1372)。

    混合情况：单看 v 的 delta 会判「没改善→反向缩」（错）；composite 联合三信号
    （v 主、depth 次、overlap 第三）判「composite 变好→继续放大」（对）。
    """
    nxt = next_params(_params(980), _score(1, 3.2, 0.7), _score(1, 2.3, 1.8), _tried(700))
    assert nxt["chunk_size"] == 1372


# --------------------------------------------------------------------------- #
# Case 2: v==0 且 depth<floor（depth 低、无违规）
# ---------------------------------------------------------------------------


def test_depth_low_first_round_enlarge():
    """首轮、depth 低 → 默认放大（1000→1400，thin→给上下文）。"""
    nxt = next_params(_params(1000), _score(0, 3.5, 0), None, [])
    assert nxt["chunk_size"] == 1400


def test_depth_low_last_enlarge_improved_continue():
    """上轮放大、depth 升了但仍<floor（3.5→3.8）→ 继续放大（1400→1960）。"""
    nxt = next_params(_params(1400), _score(0, 3.8, 0), _score(0, 3.5, 0), _tried(1000))
    assert nxt["chunk_size"] == 1960


def test_depth_low_last_enlarge_worsened_reverse():
    """上轮放大、depth 反降（3.7→3.5，杂乱）→ 反向缩（1400→980）。【用户点】"""
    nxt = next_params(_params(1400), _score(0, 3.5, 0), _score(0, 3.7, 0), _tried(1000))
    assert nxt["chunk_size"] == 980


def test_depth_low_last_shrink_improved_continue():
    """上轮缩、depth 升了（3.0→3.5，缩对了）→ 继续缩（700→490）。"""
    nxt = next_params(_params(700), _score(0, 3.5, 0), _score(0, 3.0, 0), _tried(1000))
    assert nxt["chunk_size"] == 490


def test_depth_low_last_shrink_worsened_reverse():
    """上轮缩、depth 反降（3.5→3.0，缩过头太碎）→ 反向放大（700→980）。"""
    nxt = next_params(_params(700), _score(0, 3.0, 0), _score(0, 3.5, 0), _tried(1000))
    assert nxt["chunk_size"] == 980


# --------------------------------------------------------------------------- #
# Case 3 & 4: 全达标 / overlap 高
# ---------------------------------------------------------------------------


def test_all_good_hold():
    """v=0、d≥floor、o≤ceil → 保持（1000→1000）。"""
    nxt = next_params(_params(1000), _score(0, 4.5, 0.5), None, [])
    assert nxt["chunk_size"] == 1000


def test_overlap_high_shrink():
    """v=0、d≥floor、o>ceil → 缩（理论不可达，兜底校验规则）(1000→700)。"""
    nxt = next_params(_params(1000), _score(0, 4.5, 6.0), None, [])
    assert nxt["chunk_size"] == 700


# --------------------------------------------------------------------------- #
# cap + tried 去重
# ---------------------------------------------------------------------------


def test_cap_at_max():
    """放大封顶：1500→round(1500×1.4)=2100→min(2000)=2000。"""
    nxt = next_params(_params(1500), _score(0, 3.5, 0), None, [])
    assert nxt["chunk_size"] == 2000


def test_cap_at_min():
    """缩小封底：250→round(250×0.7)=175→max(200)=200。"""
    nxt = next_params(_params(250), _score(1, 4.5, 0), None, [])
    assert nxt["chunk_size"] == 200


def test_tried_dedup_holds_when_target_already_tried():
    """目标尺寸已试过 → 保持（避免重复震荡）。1000 想放大到 1400，但 1400 已在 tried → 保持 1000。"""
    tried = [param_key(_params(1400))]
    nxt = next_params(_params(1000), _score(0, 3.5, 0), None, tried)
    assert nxt["chunk_size"] == 1000

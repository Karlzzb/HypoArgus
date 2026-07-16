"""自适应切分参数规划器（ADR-0014 loop）——联合三信号 + 趋势（delta）决策。

本地切分（``_local_split``）实际只受 ``chunk_size`` 控制（``separator``/
``separator_rule``/``chunk_overlap`` 是 Bisheng 专用、本地路径不读，故为惰性杠杆）。
故本轮决策 = chunk_size 方向：放大 / 缩小 / 保持。

决策把 violations / depth / overlap 三信号**联合**看（不再固定优先级 cascade、命中
即止），并用上一轮 score 的 delta 解 depth 歧义（放大有害→反向缩，而非无脑放大）：

- ``violations>0``（跨父，硬结构约束）→ 默认缩；若上轮方向未降 v → 反向。
- ``elif depth<DEPTH_FLOOR``（无违规、depth 低）→ 默认放大（thin→给上下文）；
  若上轮放大反而降了 depth（杂乱）→ 反向缩；上轮方向升了 depth → 继续。
- ``elif overlap>OVERLAP_CEIL`` → 缩（本地唯一有效杠杆）。
- ``else`` → 保持。

``is_good_enough``（v==0 且 d≥floor）会早退，故 ``next_params`` 实际只在 ① v>0
② v==0 且 d<floor 两种情形被调；``o>ceil`` 分支理论不可达（早退在前），保留作完整性兜底。
震荡由 best-so-far（提交不回退）+ tried 去重 + cap/墙钟 三层兜底。
"""
from __future__ import annotations

from .. import config
from .scoring import composite_score

# 初始参数（第 1 轮用，沿用 final_v04 推荐默认）
INITIAL_PARAMS: dict = {
    "separator": ["\n\n", "\n"],
    "separator_rule": ["after", "after"],
    "chunk_size": 1000,
    "chunk_overlap": 0,
}


def param_key(p: dict) -> tuple:
    """参数集的确定性指纹，用于 tried 去重。"""
    return (tuple(p["separator"]), p["chunk_size"], p["chunk_overlap"])


def is_good_enough(score: dict) -> bool:
    """达标早退条件：硬约束清零 + depth 过线。"""
    return (
        score.get("violations", 0) == 0
        and score.get("depth_avg", 0.0) >= config.DEPTH_FLOOR
    )


def _last_direction(prev: dict, tried: list) -> str | None:
    """从 tried 历史推上一轮 chunk_size 变化方向：``enlarge``/``shrink``/``hold``/None。

    ``tried`` 存的是【之前各轮】的 ``param_key``（不含本轮 ``prev``）；``tried[-1]`` 即
    上一轮参数指纹，其 chunk_size（tuple 第 1 项）与 ``prev`` 的比较得方向。首轮
    ``tried`` 为空 → 返回 None。
    """

    if not tried:
        return None
    prev_prev_size = tried[-1][1]  # param_key = (separator_tuple, chunk_size, overlap)
    cur_size = prev["chunk_size"]
    if cur_size > prev_prev_size:
        return "enlarge"
    if cur_size < prev_prev_size:
        return "shrink"
    return "hold"


def _reverse(direction: str) -> str:
    return "shrink" if direction == "enlarge" else "enlarge"


def _apply_direction(prev: dict, direction: str, tried: list) -> dict:
    """按方向调 chunk_size（cap 到 [MIN,MAX]、tried 去重）；不可行 → 保持 prev。"""

    tried_set = set(tried)
    if direction == "enlarge":
        new_size = min(config.CHUNK_SIZE_MAX, round(prev["chunk_size"] * config.CHUNK_STEP_UP))
    elif direction == "shrink":
        new_size = max(config.CHUNK_SIZE_MIN, round(prev["chunk_size"] * config.CHUNK_STEP_DOWN))
    else:  # hold
        return prev
    if new_size == prev["chunk_size"]:
        return prev  # 到限
    cand = {**prev, "chunk_size": new_size}
    if param_key(cand) in tried_set:
        return prev  # 该尺寸已试过 → 保持（避免重复震荡；best-so-far 保最优）
    return cand


def next_params(prev: dict, score: dict, prev_score: dict | None, tried: list) -> dict:
    """联合 violations/depth/overlap + 上一轮 delta，决定下一轮 chunk_size 方向。

    :param prev: 本轮用的切分参数（含 chunk_size）。
    :param score: 本轮评分 ``{violations, depth_avg, overlap_avg}``。
    :param prev_score: 上一轮评分（首轮为 None）——用于算 delta 决定继续/反向。
    :param tried: 之前各轮的 ``param_key`` 列表——推 ``last_direction`` + 去重。

    决策表（v=violations, d=depth_avg, o=overlap_avg，delta vs 上一轮）：

      | 条件                | 首轮/无方向        | 上轮方向改善了        | 上轮方向变差了        |
      |---------------------|--------------------|------------------------|------------------------|
      | v>0（跨父）         | 缩                 | 继续上轮方向           | 反向                   |
      | v==0 且 d<floor     | 放大（thin→上下文）| 继续上轮方向           | 反向（杂乱→缩）        |
      | v==0,d≥floor,o>ceil | 缩（兜底，理论不可达）| —                    | —                      |
      | else（全达标）      | 保持               | —                      | —                      |
    """

    v = score.get("violations", 0)
    d = score.get("depth_avg", 0.0)
    o = score.get("overlap_avg", 0.0)
    last_dir = _last_direction(prev, tried)
    has_prev = prev_score is not None and bool(prev_score)

    if v > 0:
        # 跨父 = 硬结构约束。默认缩；用 composite delta（联合 v/d/o）决定继续/反向。
        if not has_prev or last_dir in (None, "hold"):
            direction = "shrink"
        else:
            improved = composite_score(score) > composite_score(prev_score)
            direction = last_dir if improved else _reverse(last_dir)
    elif d < config.DEPTH_FLOOR:
        # 无违规、depth 低。默认放大（thin→给上下文）；用 composite delta 解歧义。
        if not has_prev or last_dir in (None, "hold"):
            direction = "enlarge"
        else:
            improved = composite_score(score) > composite_score(prev_score)
            direction = last_dir if improved else _reverse(last_dir)
    elif o > config.OVERLAP_CEIL:
        # 无违规、depth 达标但 overlap 高 → 缩（本地唯一有效杠杆；理论不可达，兜底）
        direction = "shrink"
    else:
        # 全达标（is_good_enough 应已早退）；保持
        return prev

    return _apply_direction(prev, direction, tried)

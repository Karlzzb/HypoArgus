"""纯代码评分与 best-so-far reducer。

确定性定义（ADR-0014）：映射记一次（alignment）、下游读字段不重算。
- cross_parent_violations：纯代码计数，跨父节点违规数（loop 主判·早退依据）。
- composite_score：词典序复合分（violations↓ 主 → depth↑ → overlap↓）。
- keep_best：state reducer，取复合分更优者，保证「提交不回退」。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # 仅类型标注用，运行时不导入，避免与 state.py 循环导入
    from .state import ArgumentationTree


def cross_parent_violations(tree: ArgumentationTree, alignment: dict) -> int:
    """统计「跨父节点」违规 chunk 数。

    用 node.paragraph_id 直接分组（align 已回填到节点）。
    同一 chunk 内若有 ≥2 个不同 parent_id **都不在该 chunk 的节点里**，即违规。
    父+子同段（父节点也在该 chunk 内）不算违规——正确的子树聚集。
    """
    by_chunk: dict[str, list] = {}
    for node in tree.nodes:
        cid = node.paragraph_id  # 直接从节点读（align 回填）
        if cid is None:
            continue
        by_chunk.setdefault(cid, []).append(node)

    violations = 0
    for nodes in by_chunk.values():
        node_ids_in_chunk = {n.node_id for n in nodes}
        absent_parents = {
            n.parent_id
            for n in nodes
            if n.parent_id is not None and n.parent_id not in node_ids_in_chunk
        }
        if len(absent_parents) >= 2:
            violations += 1
    return violations


def composite_score(score: dict) -> tuple:
    """词典序复合分：越大越优。

    顺序：violations↓（主·越小越好）→ depth_avg↑（越大越好）→ overlap_avg↓（越小越好）。
    """
    v = score.get("violations", 0)
    d = score.get("depth_avg", 0.0)
    o = score.get("overlap_avg", 0.0)
    return (-v, d, -o)


def keep_best(left: dict | None, right: dict | None) -> dict:
    """state reducer：取复合分更优者。"""
    if not left:
        return right or {}
    if not right:
        return left
    return (
        right
        if composite_score(right.get("score", {}))
        > composite_score(left.get("score", {}))
        else left
    )

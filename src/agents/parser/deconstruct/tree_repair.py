"""Deterministic repair for LLM-produced argument-tree identifiers.

The structured-output schema can validate field types, but it cannot guarantee
that ``node_id`` values are globally unique or that ``parent_id`` references are
unambiguous.  A duplicate id corrupts alignment maps and later fails the domain
``validate_tree`` invariant.  This module repairs those defects *before* any
alignment/search work starts.

Repair policy:

* Canonical ids are assigned by stable list order: ``node_001``, ``node_002``, …
* Parent links are remapped from the original ids when possible.
* Ambiguous duplicate parent ids prefer the nearest preceding structurally
  compatible claim node.
* Missing/invalid parent links are conservatively inferred from the nearest
  preceding compatible claim.  If no safe parent exists, the node becomes a
  root instead of fabricating a cyclic or forward reference.
* ``children_ids`` are always rebuilt from the repaired ``parent_id`` values.

The operation is idempotent and never changes node content, anchors or weights.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .state import ArgumentationTree, NodeType

__all__ = ["TreeIdRepairReport", "canonicalize_argument_tree"]


@dataclass(frozen=True, slots=True)
class TreeIdRepairReport:
    """Summary of one deterministic tree-id repair pass."""

    changed: bool
    duplicate_ids: tuple[str, ...]
    renamed_count: int
    remapped_parent_count: int
    inferred_parent_count: int
    cleared_parent_count: int


def _canonical_id(index: int) -> str:
    return f"node_{index + 1:03d}"


def _normalized_depth(node) -> int:
    if node.node_type is NodeType.MAIN_CLAIM:
        return 1
    if node.node_type is NodeType.SUB_CLAIM:
        return 2
    if node.node_type is NodeType.EVIDENCE:
        return 3
    return max(1, min(3, int(node.depth)))


def _parent_type_score(parent, child) -> int | None:
    """Return structural compatibility score, or ``None`` if unsafe."""

    parent_type = parent.node_type
    child_type = child.node_type

    if child_type is NodeType.MAIN_CLAIM:
        return None
    if child_type is NodeType.SUB_CLAIM:
        return 120 if parent_type is NodeType.MAIN_CLAIM else None
    if child_type is NodeType.EVIDENCE:
        if parent_type is NodeType.SUB_CLAIM:
            return 120
        if parent_type is NodeType.MAIN_CLAIM:
            return 40
        return None
    if child_type is NodeType.QUALIFICATION:
        if parent_type is NodeType.SUB_CLAIM:
            return 110
        if parent_type is NodeType.MAIN_CLAIM:
            return 90
        return None
    if child_type in (NodeType.BACKGROUND, NodeType.EVALUATION):
        if parent_type is NodeType.SUB_CLAIM:
            return 80
        if parent_type is NodeType.MAIN_CLAIM:
            return 70
        return None
    return None


def _candidate_score(
    *,
    parent,
    child,
    parent_index: int,
    child_index: int,
    explicit_parent: bool,
    reverse_child_reference: bool,
) -> int | None:
    type_score = _parent_type_score(parent, child)
    if type_score is None or parent_index >= child_index:
        return None

    parent_depth = _normalized_depth(parent)
    child_depth = _normalized_depth(child)
    depth_score = 0
    if parent_depth == child_depth - 1:
        depth_score = 100
    elif parent_depth < child_depth:
        depth_score = 30
    else:
        return None

    provenance_score = 0
    if explicit_parent:
        provenance_score += 1000
    if reverse_child_reference:
        provenance_score += 700

    # Prefer the closest preceding compatible node when duplicate old ids make
    # the explicit reference ambiguous.
    distance_penalty = child_index - parent_index
    return provenance_score + type_score + depth_score - distance_penalty


def canonicalize_argument_tree(tree: ArgumentationTree) -> TreeIdRepairReport:
    """Repair ids and links in place and return an audit report.

    This function is deliberately deterministic.  Calling it twice produces no
    further changes, which makes it safe both immediately after LLM generation
    and again at the outer parser adapter boundary.
    """

    nodes = list(tree.nodes)
    if not nodes:
        return TreeIdRepairReport(False, (), 0, 0, 0, 0)

    old_ids = [str(node.node_id or "").strip() for node in nodes]
    old_parent_ids = [
        str(node.parent_id).strip() if node.parent_id is not None else None
        for node in nodes
    ]
    old_children_ids = [
        tuple(str(child_id).strip() for child_id in (node.children_ids or []))
        for node in nodes
    ]
    old_depths = [int(node.depth) for node in nodes]

    counts = Counter(old_ids)
    duplicate_ids = tuple(
        sorted(node_id for node_id, count in counts.items() if node_id and count > 1)
    )

    indices_by_old_id: dict[str, list[int]] = defaultdict(list)
    for index, old_id in enumerate(old_ids):
        if old_id:
            indices_by_old_id[old_id].append(index)

    new_ids = [_canonical_id(index) for index in range(len(nodes))]
    renamed_count = sum(old_id != new_id for old_id, new_id in zip(old_ids, new_ids, strict=False))

    # Type-specific depth is part of the canonical tree contract and gives the
    # parent resolver a reliable hierarchy signal.
    for node in nodes:
        node.depth = _normalized_depth(node)

    resolved_parent_indices: list[int | None] = [None] * len(nodes)
    remapped_parent_count = 0
    inferred_parent_count = 0
    cleared_parent_count = 0

    for child_index, child in enumerate(nodes):
        original_parent_id = old_parent_ids[child_index]
        if child.node_type is NodeType.MAIN_CLAIM:
            continue

        reverse_parent_indices = {
            parent_index
            for parent_index, child_refs in enumerate(old_children_ids)
            if old_ids[child_index] and old_ids[child_index] in child_refs
        }
        explicit_parent_indices = set(indices_by_old_id.get(original_parent_id or "", []))
        candidate_indices = {
            *explicit_parent_indices,
            *reverse_parent_indices,
            *range(child_index),
        }

        scored: list[tuple[int, int]] = []
        for parent_index in candidate_indices:
            if parent_index == child_index:
                continue
            score = _candidate_score(
                parent=nodes[parent_index],
                child=child,
                parent_index=parent_index,
                child_index=child_index,
                explicit_parent=parent_index in explicit_parent_indices,
                reverse_child_reference=parent_index in reverse_parent_indices,
            )
            if score is not None:
                scored.append((score, parent_index))

        if not scored:
            continue

        _, parent_index = max(scored, key=lambda item: (item[0], item[1]))
        resolved_parent_indices[child_index] = parent_index

    for index, node in enumerate(nodes):
        node.node_id = new_ids[index]
        parent_index = resolved_parent_indices[index]
        final_parent_id = new_ids[parent_index] if parent_index is not None else None
        original_parent_id = old_parent_ids[index]
        explicit_parent_indices = set(
            indices_by_old_id.get(original_parent_id or "", [])
        )
        if final_parent_id is None:
            if original_parent_id is not None:
                cleared_parent_count += 1
        elif parent_index in explicit_parent_indices:
            if final_parent_id != original_parent_id:
                remapped_parent_count += 1
        else:
            inferred_parent_count += 1
        node.parent_id = final_parent_id
        node.children_ids = []

    for child_index, parent_index in enumerate(resolved_parent_indices):
        if parent_index is not None:
            nodes[parent_index].children_ids.append(new_ids[child_index])

    changed = bool(
        old_ids != [node.node_id for node in nodes]
        or old_parent_ids != [node.parent_id for node in nodes]
        or old_children_ids != [tuple(node.children_ids) for node in nodes]
        or any(old != int(node.depth) for old, node in zip(old_depths, nodes, strict=False))
    )
    return TreeIdRepairReport(
        changed=changed,
        duplicate_ids=duplicate_ids,
        renamed_count=renamed_count,
        remapped_parent_count=remapped_parent_count,
        inferred_parent_count=inferred_parent_count,
        cleared_parent_count=cleared_parent_count,
    )

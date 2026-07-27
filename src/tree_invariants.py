"""论证树结构不变式校验（纯函数 seam，PRD §4、ADR-0001）。

解析器自检与 HITL-1 编辑后复检共用此 seam：所有「LLM 不可信、必须代码兜底」的
结构硬约束在此以可执行断言表达。本 seam 校验**树自身的结构性质**与**段落↔节点
一致性**（T-02 新增：``paragraph_list.argument_tree_ids`` 与 ``argument_tree`` 节点集
一致）；段级字节校验（``paragraph_id`` 是否存在、``content`` 是否逐字节来自只读表）
在解析器内完成，因为只有解析器持有只读表。

校验的不变式：

1. ``argument_id`` 唯一。
2. 每个非空 ``parent_id`` 指向树内存在的节点。
3. 父子链无环（一个节点不是自己的祖先）。
4. ``children_ids`` 与 ``parent_id`` 双向一致：A 的 children 含 B ⟺ B 的 parent 是 A。
5. （T-02）段落↔节点一致：``argument_tree`` 中每个 ``argument_id`` 恰出现于一个段落的
   ``argument_tree_ids``、且 ``argument_tree_ids`` 中每个 id 都存在于 ``argument_tree``。
"""

from __future__ import annotations

import re

from domain import AlignmentStatus, Argument, ClaimProvenance, ParagraphRecord

__all__ = [
    "TreeInvariantError",
    "validate_tree",
    "validate_paragraph_consistency",
    "rebuild_children",
]


class TreeInvariantError(Exception):
    """论证树违反结构不变式。"""


def rebuild_children(arguments: list[Argument]) -> None:
    """据 ``parent_id`` 重建 ``children_ids``（双向一致），覆盖任何既有值。

    解析器建树与 HITL-1 编辑后复检共用的结构维护 seam——与 :func:`validate_tree`
    同处本模块（两者皆是「LLM 不可信、人编辑亦可能错、必须代码兜底」的树结构兜底）。
    """

    for argument in arguments:
        argument.children_ids = []
    by_id = {n.argument_id: n for n in arguments}
    for argument in arguments:
        if argument.parent_id is not None and argument.parent_id in by_id:
            by_id[argument.parent_id].children_ids.append(argument.argument_id)


def validate_tree(argument_tree: list[Argument]) -> None:
    """校验论证树结构不变式；违反任一则抛 :class:`TreeInvariantError`。

    纯函数、可独立单测（PRD «Testing Decisions» seam）。解析器建树后自检、
    HITL-1 编辑后复检都走此函数——结构正确性由代码保证，不寄望于 LLM。
    """

    arguments = list(argument_tree)
    by_id: dict[str, Argument] = {}

    # 1. argument_id 唯一 + 索引。
    for argument in arguments:
        if argument.argument_id in by_id:
            raise TreeInvariantError(f"argument_id 重复：{argument.argument_id}")
        by_id[argument.argument_id] = argument

    # 2. parent_id 指向存在节点或 None。
    for argument in arguments:
        if argument.parent_id is not None and argument.parent_id not in by_id:
            raise TreeInvariantError(
                f"节点 {argument.argument_id} 的 parent_id "
                f"{argument.parent_id!r} 指向不存在的节点"
            )

    # 3. 父子链无环（一个节点不可是自己的祖先）。
    for argument in arguments:
        seen: set[str] = set()
        cur = argument.parent_id
        while cur is not None:
            if cur == argument.argument_id:
                raise TreeInvariantError(
                    f"父子链成环：节点 {argument.argument_id} 是自己的祖先"
                )
            if cur in seen:
                # 别处环已报或将被报；此处避免无限循环。
                raise TreeInvariantError(
                    f"父子链成环（经 {cur} 回到环上）"
                )
            seen.add(cur)
            cur = by_id[cur].parent_id

    # 4. children_ids 与 parent_id 双向一致。
    for argument in arguments:
        for child_id in argument.children_ids:
            child = by_id.get(child_id)
            if child is None:
                raise TreeInvariantError(
                    f"节点 {argument.argument_id} 的 children_ids 含不存在的子节点 "
                    f"{child_id}"
                )
            if child.parent_id != argument.argument_id:
                raise TreeInvariantError(
                    f"节点 {argument.argument_id} 声称 {child_id} 是子节点，"
                    f"但后者的 parent_id 是 {child.parent_id!r}"
                )
        # 反向：若 B 的 parent 是 A，则 A 的 children 必含 B。
    for argument in arguments:
        if argument.parent_id is not None:
            parent = by_id[argument.parent_id]
            if argument.argument_id not in parent.children_ids:
                raise TreeInvariantError(
                    f"节点 {argument.argument_id} 的 parent_id 是 "
                    f"{argument.parent_id!r}，但父节点 children_ids 不含它"
                )


def validate_paragraph_consistency(
    argument_tree: list[Argument], paragraph_list: list[ParagraphRecord]
) -> None:
    """校验段落↔节点一致性不变式（T-02）；违反任一则抛 :class:`TreeInvariantError`。

    - ``argument_tree`` 中每个 ``argument_id`` 恰出现于一个段落的 ``argument_tree_ids``
      （不重、不漏）。
    - ``argument_tree_ids`` 中每个 id 都存在于 ``argument_tree``（无悬空引用）。

    与 :func:`validate_tree` 同侧：解析器建树后自检、HITL-1 编辑后复检都走此函数——
    段落↔节点关系由代码保证，漂移即硬停（项目「正确性硬停、不兜底」惯例）。
    """

    tree_ids: set[str] = {a.argument_id for a in argument_tree}
    argument_by_id = {a.argument_id: a for a in argument_tree}
    seen: set[str] = set()
    for record in paragraph_list:
        for aid in record.argument_tree_ids:
            if aid in seen:
                raise TreeInvariantError(
                    f"argument_id {aid} 出现于多个段落的 argument_tree_ids（段落↔节点一对多漂移）"
                )
            seen.add(aid)
            if aid not in tree_ids:
                raise TreeInvariantError(
                    f"段落 {record.paragraph_id} 的 argument_tree_ids 含 argument_tree 不存在的节点 {aid}"
                )
    for record in paragraph_list:
        for aid in record.argument_tree_ids:
            argument = argument_by_id[aid]
            if not argument.paragraph_id:
                raise TreeInvariantError(f"argument {aid} is missing canonical paragraph_id")
            if argument.alignment_status is AlignmentStatus.UNMAPPED:
                raise TreeInvariantError(f"argument {aid} remains UNMAPPED in canonical tree")
            if argument.claim_provenance is ClaimProvenance.UNMAPPED:
                raise TreeInvariantError(f"argument {aid} has UNMAPPED claim provenance")
            if argument.alignment_confidence < 0.72:
                raise TreeInvariantError(
                    f"argument {aid} alignment confidence too low: "
                    f"{argument.alignment_confidence:.3f}"
                )
            if argument.paragraph_id != record.paragraph_id:
                raise TreeInvariantError(
                    f"argument {aid} paragraph_id={argument.paragraph_id!r} does not "
                    f"match owner paragraph {record.paragraph_id!r}"
                )
            normalized_anchor = re.sub(r"\s+", "", argument.source_anchor or "")
            normalized_original = re.sub(r"\s+", "", record.original_content or "")
            if not normalized_anchor:
                raise TreeInvariantError(f"argument {aid} is missing source_anchor")
            if normalized_anchor not in normalized_original:
                raise TreeInvariantError(
                    f"argument {aid} source_anchor is not present in paragraph "
                    f"{record.paragraph_id} original_content"
                )

    missing = tree_ids - seen
    if missing:
        raise TreeInvariantError(
            f"argument_tree 节点未归属任何段落的 argument_tree_ids：{missing}"
        )

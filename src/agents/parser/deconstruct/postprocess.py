"""纯代码后处理：强制 cross_parent=0（ADR-0014 后处理兜底）。

设计为 strictly-reducing：merge/split 只减跨父违规、绝不引入新违规。
- merge：相邻 chunk 若其节点共享同一（唯一）parent → 合并。
- split：跨父 chunk，用 node.text_anchor 在 chunk text 里定位，按父边界切开。

OCR 使 anchor 定位可能失败（chunk text ≠ 原文）。切不开时：保留原 chunk、
记录 warning，status 置 capped（指南 §6.4 不假成功）。
"""
from __future__ import annotations

import re

from .state import ArgumentationTree


def _normalize(s: str) -> str:
    """去全部空白，OCR 容错的子串匹配前提。"""
    return re.sub(r"\s+", "", s or "")


def _find_anchor_pos(chunk_text: str, anchor: str) -> int | None:
    """在 chunk text 里找 anchor 的位置（去空白后子串匹配）。"""
    if not anchor:
        return None
    nhay, nnee = _normalize(chunk_text), _normalize(anchor)
    if not nnee:
        return None
    pos = nhay.find(nnee)
    return pos if pos >= 0 else None


def _single_parent(nodes: list) -> set | None:
    """返回这些节点共享的单一 parent_id 集合；若跨父则元素数≥2。"""
    return {n.parent_id for n in nodes if n.parent_id is not None}


def _merge(chunks: list[dict], nodes_by_chunk: dict, alignment: dict) -> list[dict]:
    """相邻同父 chunk 合并。"""
    merged: list[dict] = []
    i = 0
    while i < len(chunks):
        cur = dict(chunks[i])
        cur_cid = cur["chunk_id"]
        cur_parents = _single_parent(nodes_by_chunk.get(cur_cid, []))
        if len(cur_parents) == 1:  # 单父才能往里合
            j = i + 1
            while j < len(chunks):
                nxt = chunks[j]
                nxt_parents = _single_parent(nodes_by_chunk.get(nxt["chunk_id"], []))
                if len(nxt_parents) == 1 and nxt_parents == cur_parents:
                    cur["text"] = cur["text"] + "\n" + nxt["text"]
                    for n in nodes_by_chunk.get(nxt["chunk_id"], []):
                        alignment[n.node_id] = cur_cid
                        nodes_by_chunk.setdefault(cur_cid, []).append(n)
                    j += 1
                else:
                    break
            i = j
        else:
            i += 1
        merged.append(cur)
    return merged


def _split(chunk: dict, nodes: list, alignment: dict, next_id: int, warnings: list[str]
           ) -> tuple[list[dict], int]:
    """跨父 chunk 按 anchor 位置切。切不开返回原 chunk + warning。"""
    located = [(n, _find_anchor_pos(chunk["text"], n.text_anchor)) for n in nodes]
    if any(pos is None for _, pos in located):
        warnings.append(
            f"chunk {chunk['chunk_id']} 跨父但 anchor 无法定位（OCR 偏移），保留原样未切分"
        )
        return [chunk], next_id

    located.sort(key=lambda x: x[1])
    out: list[dict] = []
    k = 0
    while k < len(located):
        parent = located[k][0].parent_id
        seg_nodes = []
        while k < len(located) and located[k][0].parent_id == parent:
            seg_nodes.append(located[k][0])
            k += 1
        new_cid = str(next_id)
        next_id += 1
        out.append({"chunk_id": new_cid, "text": "\n".join(n.text_anchor for n in seg_nodes)})
        for n in seg_nodes:
            alignment[n.node_id] = new_cid
    return out, next_id


def postprocess(best: dict, tree: ArgumentationTree) -> tuple[list[dict], dict, list[str]]:
    """返回 (final_segments, final_alignment, warnings)。strictly-reducing。"""
    chunks = [dict(c) for c in best.get("chunks", [])]
    alignment: dict = dict(best.get("alignment", {}))
    warnings: list[str] = []

    nodes_by_chunk: dict[str, list] = {}
    for node in tree.nodes:
        cid = node.paragraph_id  # 直接从节点读（align 已回填）
        if cid is not None:
            nodes_by_chunk.setdefault(cid, []).append(node)

    chunks = _merge(chunks, nodes_by_chunk, alignment)

    final: list[dict] = []
    next_id = max(
        (int(c["chunk_id"]) for c in chunks if str(c.get("chunk_id", "")).isdigit()),
        default=-1,
    ) + 1
    for chunk in chunks:
        cid = chunk["chunk_id"]
        nodes = nodes_by_chunk.get(cid, [])
        if len(_single_parent(nodes)) >= 2:
            segs, next_id = _split(chunk, nodes, alignment, next_id, warnings)
            final.extend(segs)
        else:
            final.append(chunk)
    return final, alignment, warnings

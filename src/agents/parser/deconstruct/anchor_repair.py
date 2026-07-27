"""纯代码 anchor 修复：把 LLM 写的 text_anchor 修成原文逐字切片。

LLM 写 text_anchor 时常压缩/改写（尤其表格数据合成句），非逐字 → 下游 locate 摔倒。
本模块在 parse_tree 之后、align 之前，对每个节点用代码从原文抽一段逐字片段当 anchor：

- 与 LLM anchor 做最长公共子串（LCS），LCS 够长就用它（LLM 指哪句就抽哪句、
  只把"差几字"修成纯逐字）；LCS 太短按 content 的数字 + 4-gram 信号在原文找密度最高窗口。
- 都抽不出：保留 LLM 原值 + warning（交下游模糊兜底）。

返回的 anchor 是原文的逐字切片，保证 ``validate_paragraph_consistency``
的"source_anchor 必在段原文里"校验通过。
"""
from __future__ import annotations

import difflib
import logging
import re

from .state import ArgumentationTree

logger = logging.getLogger(__name__)

_LCS_MIN = 6  # LCS（去空白后）够长才算命中
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_BOUND_CHARS = "。！？；\n"  # 句/行边界（不含 |，让表格数字扩到整行）


def _normalize(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _sentence_window(doc_text: str, pos: int, max_len: int = 60) -> str:
    """从 pos 向两侧扩到句/行边界，上限 max_len 字符。"""
    if pos < 0 or pos >= len(doc_text):
        return ""
    start = pos
    while start > 0 and doc_text[start - 1] not in _BOUND_CHARS and (pos - start) < max_len:
        start -= 1
    end = pos
    while end < len(doc_text) and doc_text[end] not in _BOUND_CHARS and (end - pos) < max_len:
        end += 1
    return doc_text[start:end].strip()


def _lcs_slice(doc_text: str, anchor: str) -> str:
    """anchor 与 doc_text 的最长公共子串（原文切片）。"""
    if not anchor or not doc_text:
        return ""
    sm = difflib.SequenceMatcher(None, doc_text, anchor, autojunk=False)
    m = sm.find_longest_match(0, len(doc_text), 0, len(anchor))
    return doc_text[m.a : m.a + m.size] if m.size > 0 else ""


def _signal_window(doc_text: str, *sources: str) -> str:
    """从 sources 提数字 + 4-gram，在原文找含信号最多的句窗口。

    旧实现只从数字出现位置展开窗口；没有数字的普通论点永远无法修复，
    随后会保留 LLM 改写 anchor。这里同时从高辨识度 4-gram 的原文命中位置
    生成候选，并要求多信号共同命中，避免一个常见短语把节点错绑到任意段落。
    """
    key = " ".join(s for s in sources if s)
    if not key:
        return ""
    nums = set(_NUMBER_RE.findall(key))
    grams: set[str] = set()
    for src in sources:
        if not src:
            continue
        for i in range(max(0, len(src) - 3)):
            g = src[i : i + 4]
            if not g.isspace():
                grams.add(g)
    if not nums and not grams:
        return ""
    best_win = ""
    best_score = 0.0
    best_hits = 0
    seen_pos: set[int] = set()
    candidate_signals = [*sorted(nums), *sorted(grams, key=len, reverse=True)]
    # Bound worst-case scanning for very long LLM content while retaining the most
    # discriminative signals. Numbers are always kept; grams are capped.
    candidate_signals = [*sorted(nums), *[g for g in candidate_signals if g not in nums][:80]]
    for signal in candidate_signals:
        start = 0
        while True:
            pos = doc_text.find(signal, start)
            if pos < 0:
                break
            start = pos + 1
            if pos in seen_pos:
                continue
            seen_pos.add(pos)
            win = _sentence_window(doc_text, pos)
            if not win:
                continue
            number_hits = sum(1 for value in nums if value in win)
            gram_hits = sum(1 for value in grams if value in win)
            score = number_hits * 10.0 + gram_hits
            total_hits = number_hits + gram_hits
            if score > best_score or (score == best_score and total_hits > best_hits):
                best_score = score
                best_hits = total_hits
                best_win = win
    # A lone generic four-character overlap is not enough to establish provenance.
    minimum_hits = 1 if nums else 2
    return best_win if best_score > 0 and best_hits >= minimum_hits else ""


def _repair_one(node, doc_text: str, doc_norm: str) -> tuple[str, str]:
    """返回 ``(逐字 anchor, 命中方式)``；无法证明时返回空串/``unmapped``。"""
    anchor = node.text_anchor or ""
    content = node.content or ""

    # LCS：LLM anchor 与原文的最长公共子串（LLM 指哪句抽哪句，只修成纯逐字）
    lcs = _lcs_slice(doc_text, anchor)
    if len(_normalize(lcs)) >= _LCS_MIN:
        return lcs, "lcs"

    # 信号抽取：content + anchor 的数字 + 4-gram 在原文找密度最高窗口
    win = _signal_window(doc_text, content, anchor)
    if win:
        return win, "signal"

    return "", "unmapped"  # 抽不出时禁止保留 LLM 改写 anchor


def repair_anchors(tree: ArgumentationTree, doc_text: str) -> ArgumentationTree:
    """把每个节点的 text_anchor 修成原文逐字切片（原地改）。返回 tree。"""
    if not doc_text:
        return tree
    doc_norm = _normalize(doc_text)
    fixed = 0
    unmapped = 0
    for node in tree.nodes:
        new_anchor, signal = _repair_one(node, doc_text, doc_norm)
        if signal == "unmapped":
            node.text_anchor = ""
            node.paragraph_id = None
            unmapped += 1
            logger.warning("repair_anchors: node %s 无可靠逐字 anchor，标记未映射", node.node_id)
            continue
        if new_anchor != (node.text_anchor or ""):
            node.text_anchor = new_anchor
            fixed += 1
    logger.info(
        "repair_anchors: 修复 %d/%d 个节点 anchor，未映射 %d 个",
        fixed, len(tree.nodes), unmapped,
    )
    return tree


def repair_anchors_node(state: dict) -> dict:
    """图节点：parse_tree 之后修 anchor。"""
    tree: ArgumentationTree = state["argument_tree"]
    doc_text = state.get("doc_text", "") or ""
    if not doc_text:
        doc_path = state.get("doc_path")
        if doc_path:
            from .nodes import read_doc_text

            doc_text = read_doc_text(doc_path)
    print("🔧 修 anchor（LCS/信号）…", flush=True)
    repaired = repair_anchors(tree, doc_text)
    return {"argument_tree": repaired, "doc_text": doc_text}

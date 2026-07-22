"""纯代码 anchor 修复：把 LLM 写的 text_anchor 修成原文逐字切片。

LLM 写 text_anchor 时常压缩/改写（尤其表格数据合成句），非逐字 → 下游 locate 摔倒。
本模块在 parse_tree 之后、align 之前，对每个节点用代码从原文抽一段逐字片段当 anchor：

- numeric_evidence：按 ``numeric_value`` 在原文定位（数字几乎唯一），抽含该数值的句/行窗口。
  数值型论据最不易 anchor 失败——数字在原文命中率高。
- 其他：与 LLM anchor 做最长公共子串（LCS），LCS 够长就用它（LLM 指哪句就抽哪句、
  只把"差几字"修成纯逐字）；LCS 太短按 content 的数字 + 4-gram 信号在原文找密度最高窗口。
- 都抽不出：保留 LLM 原值 + warning（交下游模糊兜底）。

返回的 anchor 是原文的逐字切片（或去空白后的数值串），保证 ``validate_paragraph_consistency``
的"source_anchor 必在段原文里"校验通过。
"""
from __future__ import annotations

import difflib
import logging
import re

from .state import ArgumentationTree, NodeType

logger = logging.getLogger(__name__)

_LCS_MIN = 6  # LCS（去空白后）够长才算命中
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_BOUND_CHARS = "。！？；\n"  # 句/行边界（不含 |，让表格数字扩到整行）


def _normalize(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _candidate_number_strings(value: float) -> list[str]:
    """把 numeric_value 展开成原文里可能出现的几种写法（去重、长写法优先）。"""
    raw: list[str] = [f"{value}", f"{value:g}", f"{value:.2f}", f"{value:.1f}"]
    if value == int(value):
        raw.append(f"{int(value)}")
    with_pct: list[str] = []
    for s in raw:
        with_pct.append(s)
        with_pct.append(f"{s}%")
    seen: set[str] = set()
    uniq: list[str] = []
    for s in with_pct:
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    uniq.sort(key=len, reverse=True)  # 长写法优先，避免 "38" 误命 "388"
    return uniq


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
    """从 sources 提数字 + 4-gram，在原文找含信号最多的句窗口。"""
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
    seen_pos: set[int] = set()
    for num in nums:
        start = 0
        while True:
            pos = doc_text.find(num, start)
            if pos < 0:
                break
            start = pos + 1
            if pos in seen_pos:
                continue
            seen_pos.add(pos)
            win = _sentence_window(doc_text, pos)
            if not win:
                continue
            score = 0.0
            for n2 in nums:
                if n2 in win:
                    score += 10.0
            for g in grams:
                if g in win:
                    score += 1.0
            if score > best_score:
                best_score = score
                best_win = win
    return best_win if best_score > 0 else ""


def _repair_one(node, doc_text: str, doc_norm: str) -> tuple[str, str | None]:
    """返回 (新 text_anchor, 命中信号；None=未修保留原值)。"""
    anchor = node.text_anchor or ""
    content = node.content or ""

    # numeric_evidence：按 numeric_value 在原文定位（数字几乎唯一，最准）
    nv = getattr(node, "numeric_value", None)
    if node.node_type == NodeType.NUMERIC_EVIDENCE and nv is not None:
        for cand in _candidate_number_strings(float(nv)):
            pos = doc_text.find(cand)
            if pos >= 0:
                win = _sentence_window(doc_text, pos)
                if win:
                    return win, f"numeric_value={nv}"
            # 原文表格可能有 <br>/空白打断，去空白找
            npos = doc_norm.find(_normalize(cand))
            if npos >= 0:
                return _normalize(cand), f"numeric_value={nv}(norm)"

    # LCS：LLM anchor 与原文的最长公共子串（LLM 指哪句抽哪句，只修成纯逐字）
    lcs = _lcs_slice(doc_text, anchor)
    if len(_normalize(lcs)) >= _LCS_MIN:
        return lcs, "lcs"

    # 信号抽取：content + anchor 的数字 + 4-gram 在原文找密度最高窗口
    win = _signal_window(doc_text, content, anchor)
    if win:
        return win, "signal"

    return anchor, None  # 抽不出，保留 LLM 原值


def repair_anchors(tree: ArgumentationTree, doc_text: str) -> ArgumentationTree:
    """把每个节点的 text_anchor 修成原文逐字切片（原地改）。返回 tree。"""
    if not doc_text:
        return tree
    doc_norm = _normalize(doc_text)
    fixed = 0
    for node in tree.nodes:
        new_anchor, signal = _repair_one(node, doc_text, doc_norm)
        if signal is None:
            continue
        if new_anchor and new_anchor != (node.text_anchor or ""):
            node.text_anchor = new_anchor
            fixed += 1
    logger.info("repair_anchors: 修复 %d/%d 个节点 anchor", fixed, len(tree.nodes))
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
    print("🔧 修 anchor（numeric_value/LCS/信号）…", flush=True)
    repaired = repair_anchors(tree, doc_text)
    return {"argument_tree": repaired, "doc_text": doc_text}

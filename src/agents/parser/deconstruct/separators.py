"""标题级 separator 提取（复刻 final_v04 option 6 的成功配置）。

对结构化中文文档，标题标记（一、/二、...）天然是论证边界，用它做 Bisheng separator
比 \\n\\n 结构对齐。规则严格复刻用户实测成功的配置：
  - 正则 (?:^|\\n)([一二三四五六七八九十]、) —— 单字一-十，group(1) 取标记
  - rule = after（before 会 status=None 崩；after 实测成功）
  - 只顶层一-十（不含十一、/第N章/子标记 —— 超集曾触发 Bisheng 崩）
"""
from __future__ import annotations

import re

# 用户实测成功的精确正则：单字 一-十 + 、，行首锚定，group(1)=标记
# 不含 十一、/第N章/（一）子标记 —— 这些曾让 Bisheng preview status=None 崩。
_TITLE_PATTERNS = [
    r"(?:^|\n)([一二三四五六七八九十]、)",  # 一、 二、 ... 十、
]


def extract_title_separators(doc_text: str) -> dict:
    """从原文提取标题标记，返回 Bisheng separator 配置 {separator, separator_rule}。

    复刻 final_v04 option 6：用 group(1) 取标记字面（不含 ^/\\n 前缀），after rule。
    无标题则返回空列表（调用方回退 \\n\\n 切分）。
    """
    if not doc_text:
        return {"separator": [], "separator_rule": []}
    found: list[str] = []
    seen: set[str] = set()
    for pat in _TITLE_PATTERNS:
        for m in re.finditer(pat, doc_text, re.MULTILINE):
            # 用 group(1)（捕获的标记），不带 ^/\n 前缀；无组则退化用 group(0)
            g = m.group(1) if m.groups() else m.group(0)
            if g and g not in seen:
                seen.add(g)
                found.append(g)
    if not found:
        return {"separator": [], "separator_rule": []}
    # 长的优先（final_v04 做法）
    found.sort(key=len, reverse=True)
    return {"separator": found, "separator_rule": ["after"] * len(found)}

"""标题归一化预处理：补回 MinerU 漏发的章节标题前缀。

MinerU 解析 PDF 时**偶发**把章节标题行（如 ``十、各类课程学时与学分分配表``）
输出成纯文本，丢失 ``## `` 前缀。后果是 :func:`partition.partition_sections` 把整章
并入相邻节段、章节顺序断裂（如金融方案 ``九`` 直接跳到 ``十二``、智能控制 ``八``
跳到 ``十``）。

本模块在 partition 之前对这些纯文本章节号行补回 ``## ``。**只做加法**：仅给命中的
行首插入 ``## `` 前缀（并清掉该行的前导空白），不改写/删除任何正文内容字节。故对
partition 的字节级无损不变式不构成破坏——不变式针对的是「归一化后的文本」，
而归一化本身是 PDF→md 边界上一次确定性的标题修复。

命中规则（保守、低误伤）：

- 行已是 ATX 标题（以 ``#`` 开头）→ 不动（幂等）。
- 行是**目录项**（含 3+ 连续点引导符 ``….``/``....``/``……``）→ 不动，避免把目录当正文标题提升。
- 行匹配章节号 ``^[汉字数字]+、``（``一、`` … ``十二、`` …）或 ``^第[汉字数字]+[章节部分篇]``
  → 行首补 ``## ``。

不命中的常见干扰：子项 ``（1）`` / ``1.`` / ``1．``（不以汉字数字+顿号开头）、
正文里偶发的 ``十、`` 一般不顶格（本规则要求 ``^`` 行首）。

入口 :func:`promote_chapter_headings` 为 ``str`` 进 ``str`` 出，挂在
:func:`infra.doc_parse._post_to_parse` 提取 markdown 之后、返回之前——
单一收口点覆盖全部 PDF→md 调用方（run_real / app 上传 / server file_parser）。
"""

from __future__ import annotations

import re

__all__ = ["promote_chapter_headings"]

# 汉字数字（含「两」「零」「百」「千」以覆盖「二十」「一百」等组合）
_CN_NUM = "一二三四五六七八九十百千零两"

# 章节号：一、 / 十一、 / 二十、 / 十二、 ……（汉字数字 + 顿号，行首）
_CHAPTER_RE = re.compile(rf"^[{_CN_NUM}]+、")

# 备选章节号：第一章 / 第二节 / 第三部分 / 第四篇
_ARTICLE_RE = re.compile(rf"^第[{_CN_NUM}]+[章节部分篇]")

# 目录点引导符：3+ 个 ASCII/中文点，或省略号（目录页「一、xxx .... 3」）
_TOC_DOT_LEADER = re.compile(r"[.·•。]{3,}|…{1,}")


def _is_toc_line(body: str) -> bool:
    """是否目录项（含点引导符）——目录的章节号行不应当作正文标题提升。"""
    return bool(_TOC_DOT_LEADER.search(body))


def _should_promote(body: str) -> bool:
    """该行（已 lstrip）是否需要补 ``## `` 前缀。"""
    if not body or body.startswith("#"):
        return False
    if _is_toc_line(body):
        return False
    return bool(_CHAPTER_RE.match(body) or _ARTICLE_RE.match(body))


def promote_chapter_headings(text: str) -> str:
    """给 MinerU 漏发的章节号纯文本行补回 ``## `` 前缀。

    :param text: MinerU 解析出的 markdown 文本。
    :return: 章节号纯文本行已补 ``## `` 的 markdown；其余行逐字保留。
    :raises TypeError: ``text`` 非 str。
    """
    if not isinstance(text, str):
        raise TypeError(f"promote_chapter_headings 要求 str 输入，收到 {type(text).__name__}")

    out: list[str] = []
    for line in text.splitlines(keepends=True):
        body = line.lstrip()  # 去前导空白，保留行尾换行
        if _should_promote(body):
            out.append("## " + body)
        else:
            out.append(line)
    return "".join(out)

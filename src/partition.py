"""确定性、无损、纯代码段落切分（ADR-0009）。

用纯规则按 Markdown 块级元素 + 空行边界把原文切成有序段落：一个标题/段落/列表项/
代码块各成一段。**零模型参与**——字节级还原是代码级确定的，与解析质量无关。

关键不变式（分区不变式）：所有段落按序拼接必须逐字节等于原始输入（含空行、缩进、
换行、末尾空格）。切分粒度对 Lossless 不做「语义合并」承诺：宁可多段，绝不丢字节。

代码块（fenced code block）内部含空行时不切分，避免把代码块撕碎。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Paragraph", "partition", "partition_sections", "assert_partition_invariant"]


# ATX 标题（CommonMark 块级元素）：1–6 个 ``#`` 后接空格或行尾。``## 标题`` / ``# `` 命中；
# 表格分隔行 ``| --- |`` / 正文中的 ``#``（如「C#」）不命中（``#`` 非行首、或后接非空白）。
_ATX_HEADING = re.compile(rb"^#{1,6}(\s|$)")


def _is_atx_heading(stripped: bytes) -> bool:
    """是否 ATX 标题行（CommonMark 块级元素）——标题起始新段（ADR-0009「标题各成一段」）。

    仅判行首 ``#{1,6}`` 后接空白或行尾；不误伤表格分隔行、行中 ``#``。
    """

    return _ATX_HEADING.match(stripped) is not None


def _heading_level(stripped: bytes) -> int | None:
    """若为 ATX 标题行，返回层级（1-6，即 ``#`` 数）；否则 None。

    层级 = 行首连续 ``#`` 数（``## `` → 2、``### `` → 3）——用作节段层级 id 的依据。
    """

    if _ATX_HEADING.match(stripped) is None:
        return None
    n = 0
    while n < len(stripped) and stripped[n : n + 1] == b"#":
        n += 1
    return n  # 1-6


@dataclass(frozen=True)
class Paragraph:
    """一个切分出的段落：``paragraph_id`` 与其原始 bytes。

    ``paragraph_id`` 为零填充序号（``p0001``、``p0002`` …），稳定反映分区顺序。
    """

    paragraph_id: str
    content: bytes


def _is_blank(line: bytes) -> bool:
    return line.strip() == b""


def _fence_char(stripped: bytes) -> bytes | None:
    """若是代码栅栏起始行，返回栅栏字符（``b'`'`` 或 ``b'~'``）；否则 None。"""

    if stripped.startswith(b"```"):
        return b"`"
    if stripped.startswith(b"~~~"):
        return b"~"
    return None


def _is_fence_close(stripped: bytes, marker: bytes) -> bool:
    return stripped.startswith(marker * 3)


def _chunk_has_content(buf: list[bytes]) -> bool:
    return any(not _is_blank(line) for line in buf)


def _chunk_ends_blank(buf: list[bytes]) -> bool:
    return bool(buf) and _is_blank(buf[-1])


def partition(text: bytes) -> list[Paragraph]:
    """把原始 bytes 无损切成有序段落。

    切分规则：
    - 块级元素以空行分隔；连续非空行（代码栅栏外）属同一段。
    - 段间空行作为**前一段的尾随字节**归属该段——这是 Lossless 的关键：每个字节
      （含空行、换行、末尾空格）都唯一归属某段，拼接即复原。
    - 文首空行归首段（作为其前导），文末空行归末段（作为其尾随）。
    - 代码栅栏（``` / ~~~）内的空行不触发切分，代码块保持原子。

    返回的段落按序拼接保证等于 ``text``（见 :func:`assert_partition_invariant`）。
    """

    if not isinstance(text, (bytes, bytearray)):
        raise TypeError(f"partition 要求 bytes 输入，收到 {type(text).__name__}")
    text = bytes(text)

    lines = text.splitlines(keepends=True)
    chunks: list[bytes] = []
    buf: list[bytes] = []
    in_fence = False
    fence_marker: bytes | None = None

    for line in lines:
        stripped = line.strip()

        if not in_fence:
            marker = _fence_char(stripped)
            if marker is not None:
                # 栅栏开启：并入手头这段（若前段已有内容且以空行结尾，先收口成块）。
                if _chunk_has_content(buf) and _chunk_ends_blank(buf):
                    chunks.append(b"".join(buf))
                    buf = []
                in_fence = True
                fence_marker = marker
                buf.append(line)
                continue
        else:
            buf.append(line)
            if fence_marker is not None and _is_fence_close(stripped, fence_marker):
                in_fence = False
                fence_marker = None
            continue

        if _is_blank(line):
            # 空行归入当前段（作为尾随）。
            buf.append(line)
            continue

        # 非空内容行：若当前段已有内容且（已以空行收尾 OR 本行为 ATX 标题起始）→
        # 先落盘旧段。空行收尾 = 空行分隔的新块；ATX 标题 = CommonMark 块级边界、
        # 无空行亦起始新段（ADR-0009「标题各成一段」），治单换行无空行分隔的文档
        # （否则整篇塌成一段、下游 LLM 单调用喂入巨块而超时）。
        if _chunk_has_content(buf) and (_chunk_ends_blank(buf) or _is_atx_heading(stripped)):
            chunks.append(b"".join(buf))
            buf = []
        buf.append(line)

    if buf:
        chunks.append(b"".join(buf))

    return [
        Paragraph(paragraph_id=f"p{idx:04d}", content=chunk)
        for idx, chunk in enumerate(chunks, start=1)
    ]


def partition_sections(text: bytes) -> list[Paragraph]:
    """按 markdown ATX 标题切成**有层级的节段**，``paragraph_id`` 用点号大纲式反映 h1/h2/h3。

    与 :func:`partition`（细字节级、扁平 ``p000X``）不同：本函数按标题边界切粗节段，
    ``paragraph_id`` 反映层级——**以 ``##``（h2）为大纲顶层**（贴合培养方案类文档：
    ``#`` 是文档标题/前言、``##`` 才是真正的大节、``###`` 是子节）：

    - 第一个 ``##`` 之前的全部内容（含若干 ``#`` 标题行/目录）= 前言，归 ``"0"``（合并、
      不碎成多段）。
    - 从第一个 ``##`` 起：``##`` → ``"1"``/``"2"``…（顶层）、``###`` → ``"1.1"``/``"1.2"``…
      （子节）、``####`` → ``"1.1.1"``…（outline_level = 标题层级 - 1）。
    - ``#`` 出现在 ``##`` 之后（罕见表格式）→ 当顶层 ``"N"``（fallback，不当前言）。
    - 字节级无损：节段按原文标题行边界切、连续覆盖全文，拼接 == 原文（见
      :func:`assert_partition_invariant`）。代码栅栏内的 ``#`` 不当标题。
    """

    if not isinstance(text, (bytes, bytearray)):
        raise TypeError(f"partition_sections 要求 bytes 输入，收到 {type(text).__name__}")
    text = bytes(text)

    lines = text.splitlines(keepends=True)

    # ---- Step A: 找第一个 h2（## ），带 fence 状态 ----
    first_h2: int | None = None
    in_fence = False
    fence_marker: bytes | None = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not in_fence:
            m = _fence_char(stripped)
            if m is not None:
                in_fence = True
                fence_marker = m
                continue
        else:
            if fence_marker is not None and _is_fence_close(stripped, fence_marker):
                in_fence = False
                fence_marker = None
            continue
        lvl = _heading_level(stripped)
        if lvl == 2:  # 第一个 h2 → 大纲起点
            first_h2 = i
            break
        # h1 / 内容 在第一个 h2 前 → 前言，继续扫

    paragraphs: list[Paragraph] = []

    # ---- Step B: 前言（第一个 h2 之前）→ "0" ----
    if first_h2 is None:
        # 无 h2 → 全文当前言 "0"（无大纲）
        chunk = b"".join(lines)
        # Whitespace-only documents are still documents: retain their bytes so
        # the pipeline's no-op path can reproduce the input exactly.
        if chunk:
            paragraphs.append(Paragraph(paragraph_id="0", content=chunk))
        return paragraphs
    front = b"".join(lines[:first_h2])
    if front.strip():
        paragraphs.append(Paragraph(paragraph_id="0", content=front))

    # ---- Step C: 从第一个 h2 起，按标题边界切节段（fence 状态承接 Step A）----
    section_starts: list[int] = [first_h2]
    heading_levels: list[int] = [2]  # 第一个 h2
    for i in range(first_h2 + 1, len(lines)):
        stripped = lines[i].strip()
        if not in_fence:
            m = _fence_char(stripped)
            if m is not None:
                in_fence = True
                fence_marker = m
                continue
        else:
            if fence_marker is not None and _is_fence_close(stripped, fence_marker):
                in_fence = False
                fence_marker = None
            continue
        lvl = _heading_level(stripped)
        if lvl is not None:
            section_starts.append(i)
            heading_levels.append(lvl)
    section_starts.append(len(lines))  # 末边界

    # ---- Step D: 赋层级 id（outline_level = max(1, 标题层级 - 1)）----
    counters: list[int] = []
    for si in range(len(section_starts) - 1):
        chunk = b"".join(lines[section_starts[si] : section_starts[si + 1]])
        h = heading_levels[si]
        lvl = max(1, h - 1)  # h2→1、h3→2、h4→3；h1(罕见表)→1（fallback 顶层）
        counters = counters[:lvl]  # 截到 lvl 层（清更深）
        while len(counters) < lvl:
            counters.append(0)  # 补缺失中间层（跳级）
        counters[lvl - 1] += 1
        pid = ".".join(str(c) for c in counters)
        paragraphs.append(Paragraph(paragraph_id=pid, content=chunk))
    return paragraphs


def assert_partition_invariant(text: bytes, paragraphs: list[Paragraph]) -> None:
    """分区不变式：所有段落按序拼接必须逐字节等于原始输入。

    任何字节（空行、缩进、换行、末尾空格）丢失都会在此被抓住。用于 :func:`partition`
    自检与测试缝合点断言（PRD «Testing Decisions»）。
    """

    rebuilt = b"".join(p.content for p in paragraphs)
    if rebuilt != text:
        raise AssertionError(
            "分区不变式被破坏：拼接结果与原始输入不一致。\n"
            f"原始长度={len(text)} 重建长度={len(rebuilt)}\n"
            f"原始={text!r}\n重建={rebuilt!r}"
        )

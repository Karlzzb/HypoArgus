"""段落结构性标记测试（issue #34 根因二·分段器侧）。

``partition_sections`` 切分时掌握文档结构，为每个节段产出 ``is_structural`` 标记：
一段为结构性，当且仅当其 chunk 内每个非空行都是 ATX 标题行、目录点引导符行或
纯导航链接行（全空白段亦视为结构性）。标记经 ``OriginalParagraphs.is_structural``
透传到 ``ParagraphRecord.is_structural``（parser 侧），供下游 planner 豁免过滤。

断言三类缝合点：

- ``partition_sections`` 各形态文档的标记正确性 + 分区不变式不被破坏；
- ``OriginalParagraphs.is_structural`` 的透传与未知 id ``KeyError``；
- ``agents.parser.agent._build_paragraph_list`` 的透传——直接以空 ``result``
  （无 argument_tree、无 chunk）驱动该纯函数即可覆盖，无需 LLM fake（parse()
  全链路经 agentkit ``build_graph`` 自建 LLM，无现成 fake 基建）。
"""

from __future__ import annotations

import pytest

from agents.parser.agent import _build_paragraph_list
from original_paragraphs import OriginalParagraphs
from partition import assert_partition_invariant, partition_sections

# --------------------------------------------------------------------------- #
# 样例文档
# --------------------------------------------------------------------------- #

# 前言 = 文档标题 + 目录点引导符行（纯结构）；「一、培养目标」为纯标题节段（标题行后
# 无正文、紧跟下一标题）；「二、毕业要求」含正文 prose。
DOC_WITH_TOC_FRONT = (
    "# 某专业人才培养方案\n"
    "\n"
    "一、培养目标 ...... 1\n"
    "二、毕业要求 ...... 3\n"
    "\n"
    "## 一、培养目标\n"
    "\n"
    "### （一）目标定位\n"
    "\n"
    "## 二、毕业要求\n"
    "\n"
    "本专业学生须修满规定学分方可毕业。\n"
).encode()

# 前言含正文 prose → 非结构性。
DOC_WITH_PROSE_FRONT = (
    "# 某专业人才培养方案\n"
    "\n"
    "本方案适用于 2025 级本科生。\n"
    "\n"
    "## 一、培养目标\n"
    "\n"
    "培养面向工程一线的应用型人才。\n"
).encode()

# 「## 目录」节段，条目均带点引导符 → 结构性。
DOC_WITH_TOC_SECTION = (
    "## 目录\n"
    "\n"
    "一、培养目标 ...... 1\n"
    "二、毕业要求 ...... 2\n"
    "\n"
    "## 一、培养目标\n"
    "\n"
    "培养面向工程一线的应用型人才。\n"
).encode()

# 全文无 h2（全文前言）且含正文 → 非结构性。
DOC_NO_H2 = (
    "# 某专业人才培养方案\n"
    "\n"
    "本方案适用于 2025 级本科生。\n"
).encode()


def _flags(text: bytes) -> dict[str, bool]:
    return {p.paragraph_id: p.is_structural for p in partition_sections(text)}


# --------------------------------------------------------------------------- #
# partition_sections：各形态标记正确性 + 分区不变式
# --------------------------------------------------------------------------- #


class TestStructuralFlags:
    """结构性判定：纯 markdown 语法特征（ATX 标题行 / 目录点引导符行 / 全空白）。"""

    def test_heading_only_section_is_structural(self):
        """纯标题节段（标题行后无正文、紧跟下一标题）→ structural。"""

        flags = _flags(DOC_WITH_TOC_FRONT)
        assert flags["1"] is True  # ## 一、培养目标（紧跟 ### 子节，无正文）
        assert flags["1.1"] is True  # ### （一）目标定位（紧跟 ## 二，无正文）

    def test_section_with_prose_is_not_structural(self):
        """标题 + 正文的节段 → 非 structural。"""

        flags = _flags(DOC_WITH_TOC_FRONT)
        assert flags["2"] is False  # ## 二、毕业要求 + 正文

    def test_front_matter_with_title_and_toc_is_structural(self):
        """前言段含文档标题 + 目录点引导符行 → structural。"""

        assert _flags(DOC_WITH_TOC_FRONT)["0"] is True

    def test_front_matter_with_prose_is_not_structural(self):
        """前言段含正文 prose → 非 structural。"""

        assert _flags(DOC_WITH_PROSE_FRONT)["0"] is False

    def test_toc_section_with_dot_leaders_is_structural(self):
        """``## 目录`` 节段且条目均带点引导符 → structural。"""

        flags = _flags(DOC_WITH_TOC_SECTION)
        assert flags["1"] is True  # ## 目录 + 点引导符条目
        assert flags["2"] is False  # ## 一、培养目标 + 正文

    def test_document_without_h2_and_with_prose_is_not_structural(self):
        """全文档无 h2（全文前言）且含正文 → 非 structural。"""

        flags = _flags(DOC_NO_H2)
        assert flags == {"0": False}

    def test_blank_only_document_is_structural(self):
        """全空白段（无非空行）视为结构性——空段不是事实载体。"""

        assert _flags(b"\n\n\n") == {"0": True}

    @pytest.mark.parametrize(
        "doc",
        [DOC_WITH_TOC_FRONT, DOC_WITH_PROSE_FRONT, DOC_WITH_TOC_SECTION, DOC_NO_H2],
    )
    def test_partition_invariant_holds(self, doc: bytes):
        """分区不变式（字节无损）不受标记影响——标记只是元数据。"""

        paragraphs = partition_sections(doc)
        assert_partition_invariant(doc, paragraphs)


# --------------------------------------------------------------------------- #
# OriginalParagraphs.is_structural：透传与未知 id KeyError
# --------------------------------------------------------------------------- #


class TestOriginalParagraphsStructural:
    def test_is_structural_passthrough(self):
        """``from_sections`` 固化标记，``is_structural`` 逐段透传。"""

        op = OriginalParagraphs.from_sections(DOC_WITH_TOC_FRONT)
        assert op.is_structural("0") is True
        assert op.is_structural("1") is True
        assert op.is_structural("2") is False

    def test_unknown_id_raises_keyerror(self):
        """未知 id 抛 ``KeyError``，与 ``get`` 一致。"""

        op = OriginalParagraphs.from_sections(DOC_WITH_TOC_FRONT)
        with pytest.raises(KeyError):
            op.is_structural("99")


# --------------------------------------------------------------------------- #
# _build_paragraph_list：ParagraphRecord.is_structural 透传
# --------------------------------------------------------------------------- #


class TestBuildParagraphListStructuralPassthrough:
    def test_paragraph_record_carries_is_structural(self):
        """空 ``result``（无 argument_tree / 无 chunk）直接驱动纯函数，无需 LLM fake。"""

        op = OriginalParagraphs.from_sections(DOC_WITH_TOC_FRONT)
        pids = list(op.paragraph_ids())
        paragraph_list, unmapped_ids = _build_paragraph_list(op, pids, {}, [])

        assert unmapped_ids == set()
        flags = {rec.paragraph_id: rec.is_structural for rec in paragraph_list}
        assert flags == {pid: op.is_structural(pid) for pid in pids}
        assert flags["0"] is True
        assert flags["1"] is True
        assert flags["2"] is False


# --------------------------------------------------------------------------- #
# 纯导航段（issue #34 规格列名第四类：标题/目录/空段/纯导航段）
# --------------------------------------------------------------------------- #

from heading_normalize import is_navigation_line  # noqa: E402


class TestIsNavigationLine:
    """纯导航行判定：整行仅由 markdown 链接与导航分隔符构成（结构信息，非启发式）。"""

    @pytest.mark.parametrize(
        "line",
        [
            "[上一章](a.md) | [下一章](b.md)",
            "[返回目录](toc.md)",
            "- [第一章](c1.md)",
            "- [第一章](c1.md)\n- [第二章](c2.md)".splitlines()[0],
            "[首页](index.md) → [下一页](p2.md)",
        ],
    )
    def test_navigation_lines_hit(self, line: str):
        assert is_navigation_line(line) is True

    @pytest.mark.parametrize(
        "line",
        [
            "详见[培养方案](plan.md)全文",  # 链接带实义文字
            "[上一章](a.md) 本章小结",  # 链接后随实义文字
            "普通正文，无链接",
            "[未闭合链接](",
            "",
        ],
    )
    def test_non_navigation_lines_miss(self, line: str):
        assert is_navigation_line(line) is False


# 前言为纯导航链接行 → 结构性；正文节段不受影响。
DOC_WITH_NAV_FRONT = (
    "# 某专业人才培养方案\n"
    "\n"
    "[第一章 培养目标](c1.md) | [第二章 毕业要求](c2.md)\n"
    "\n"
    "## 一、培养目标\n"
    "\n"
    "培养面向工程一线的应用型人才。\n"
).encode()


class TestNavigationParagraphStructural:
    def test_nav_only_front_matter_is_structural(self):
        """前言每个非空行为标题行或纯导航链接行 → 结构性。"""

        flags = {p.paragraph_id: p.is_structural for p in partition_sections(DOC_WITH_NAV_FRONT)}
        assert flags["0"] is True
        assert flags["1"] is False
        assert_partition_invariant(DOC_WITH_NAV_FRONT, partition_sections(DOC_WITH_NAV_FRONT))

    def test_nav_line_mixed_with_prose_is_not_structural(self):
        """导航行与正文 prose 混合 → 非结构性（逐行全命中才豁免）。"""

        doc = (
            "# 标题\n"
            "\n"
            "[返回目录](toc.md)\n"
            "本方案适用于 2025 级本科生。\n"
            "\n"
            "## 一、培养目标\n"
            "\n"
            "培养面向工程一线的应用型人才。\n"
        ).encode()
        flags = {p.paragraph_id: p.is_structural for p in partition_sections(doc)}
        assert flags["0"] is False

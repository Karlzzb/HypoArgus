"""rewrite_loop 段本地 linter 单测：移植自 Writer 的段本地机械规则子集（重写保真口径）。

provider-free、纯函数：只测 ``lint`` 的段本地子集行为（oral / numbering /
political_theory 归位 + partial / affective / fabricated_citation_id）与重写保真适配
（无 ``## `` 章标题时归位跳过、不假阳）。不触真实 provider。
"""

from __future__ import annotations

from agents.rewrite_loop.style_linter import STYLE_GUIDE_PATH, lint

GUIDE = STYLE_GUIDE_PATH


def _ns(source_id: str):
    """duck-typed citation：规则仅读 ``.id``，映射 ``Source.source_id``。"""

    from types import SimpleNamespace

    return SimpleNamespace(id=source_id)


# --------------------------------------------------------------------------- #
# 段本地、与章无关的机械规则
# --------------------------------------------------------------------------- #


def test_oral_blacklist_flags_pronouns():
    text = "我们要培养德智体美劳全面发展的人才。"
    rules = {v.rule for v in lint(text, "本科", GUIDE)}
    assert "oral_blacklist" in rules


def test_oral_blacklist_clean_when_third_person():
    text = "本专业培养德智体美劳全面发展的人才。"
    assert all(v.rule != "oral_blacklist" for v in lint(text, "本科", GUIDE))


def test_numbering_flags_arabic_dunhao_line_start():
    text = "1、培养目标\n本专业培养人才。"
    rules = {v.rule for v in lint(text, "本科", GUIDE)}
    assert "numbering" in rules


def test_numbering_clean_with_chinese_numeral():
    text = "一、培养目标\n本专业培养人才。"
    assert all(v.rule != "numbering" for v in lint(text, "本科", GUIDE))


def test_fabricated_citation_id_flags_out_of_pool_marker():
    text = "本专业面向数字经济 [[bad]] 培养人才。"
    rules = {v.rule for v in lint(text, "本科", GUIDE, citations=[_ns("s1")])}
    assert "fabricated_citation_id" in rules


def test_fabricated_citation_id_clean_for_in_pool_marker():
    text = "本专业面向数字经济 [[s1]] 培养人才。"
    assert all(
        v.rule != "fabricated_citation_id"
        for v in lint(text, "本科", GUIDE, citations=[_ns("s1")])
    )


# --------------------------------------------------------------------------- #
# 章检出时的意识形态归位（整章段：有 ``## `` 标题）
# --------------------------------------------------------------------------- #

_CLEAN_CHAPTER = """\
## 五、培养目标与培养规格

### （一）培养目标

本专业培养德智体美劳全面发展、践行社会主义核心价值观、具有工匠精神与报国情怀的人才。

### （二）培养规格
"""


def test_chapter_clean_when_ideology_present_and_in_place():
    """归位章含社会主义核心价值观 + 情感语 → 无归位违规。"""

    rules = {v.rule for v in lint(_CLEAN_CHAPTER, "本科", GUIDE)}
    assert "political_theory_missing" not in rules
    assert "political_theory_out_of_place" not in rules
    assert "affective_missing" not in rules


def test_chapter_missing_required_political_theory():
    """归位章（培养目标与培养规格）缺「社会主义核心价值观」→ missing。"""

    text = _CLEAN_CHAPTER.replace("践行社会主义核心价值观、", "")
    rules = {v.rule for v in lint(text, "本科", GUIDE)}
    assert "political_theory_missing" in rules


def test_chapter_missing_affective():
    """归位章缺价值导向/情感语 → affective_missing。"""

    text = _CLEAN_CHAPTER.replace("具有工匠精神与报国情怀的", "具有坚定信念的")
    rules = {v.rule for v in lint(text, "本科", GUIDE)}
    assert "affective_missing" in rules


def test_out_of_place_when_political_theory_in_non归属章():
    """非归位章出现「社会主义核心价值观」→ out_of_place。"""

    text = "## 八、毕业要求\n践行社会主义核心价值观，达到毕业要求。"
    rules = {v.rule for v in lint(text, "本科", GUIDE)}
    assert "political_theory_out_of_place" in rules


def test_partial_when_trigger_present_but_verbatim_absent():
    """引用「习近平」却未逐字出全串 → political_theory_partial（段本地、与章无关）。"""

    text = "本专业贯彻习近平思想，培养人才。"  # 未逐字「习近平新时代中国特色社会主义思想」
    rules = {v.rule for v in lint(text, "本科", GUIDE)}
    assert "political_theory_partial" in rules


def test_partial_clean_when_verbatim_present():
    text = "本专业贯彻习近平新时代中国特色社会主义思想，培养人才。"
    assert all(
        v.rule != "political_theory_partial" for v in lint(text, "本科", GUIDE)
    )


# --------------------------------------------------------------------------- #
# 重写保真适配：无 ``## `` 章标题（子节/纯散文段）→ 归位跳过、不假阳
# --------------------------------------------------------------------------- #


def test_subsection_without_chapter_heading_skips_ideology_no_false_positive():
    """子节段（无 ``## ``）含「社会主义核心价值观」→ 不报 out_of_place（重写保真）。"""

    text = "#### 1.思政要求\n践行社会主义核心价值观，培养人才。"
    rules = {v.rule for v in lint(text, "本科", GUIDE)}
    assert "political_theory_out_of_place" not in rules
    assert "political_theory_missing" not in rules

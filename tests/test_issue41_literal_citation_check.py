"""回归测试（issue #41）：trace_report 引用字面命中离线诊断。

对终稿（proposed_rewrites）中每个 ``[[id]]`` 标记所在句抽取的
数字/《书名》/机构项，按就近归属绑定到具体标记后，须在绑定来源文本
（title + summary/snippet，NFKC 归一化）中逐字查得到；查不到的项列入
待复核清单（段落 id / 标记 id / 未命中项 / 类别 / 绑定来源标题）。
覆盖命中与未命中两路，以及就近归属、NFKC 归一化、幻觉标记跳过。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = str(_REPO / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from trace_report import literal_citation_misses  # noqa: E402

_HIT_ID = "web-hit000000000000"
_MISS_ID = "web-miss00000000000"


def _source(sid: str, title: str, summary: str, snippet: str = "") -> dict[str, str]:
    return {
        "source_id": sid,
        "url": "https://example.com/" + sid,
        "title": title,
        "summary": summary,
        "snippet": snippet,
    }


def _trace(
    sources: list[dict[str, str]],
    rewrites: dict[str, str],
    extra_ids: list[str] | None = None,
) -> dict[str, Any]:
    ids = [s["source_id"] for s in sources] + list(extra_ids or [])
    return {
        "ai_search_bundles": {
            "0-ep0": {"source_ids": ids, "sources": sources},
        },
        "proposed_rewrites": rewrites,
    }


def test_number_hit_not_listed() -> None:
    """数字在绑定来源文本中逐字查得到 → 不列入（验收②同型）。"""
    trace = _trace(
        [_source(_HIT_ID, "沈阳市工业和信息化局", "全市人工智能核心产业企业数量达到148家，规上企业114家。")],
        {"0": "沈阳市人工智能核心产业企业数量达到148家，规上企业114家[[web-hit000000000000]]。"},
    )
    assert literal_citation_misses(trace) == []


def test_book_title_miss_listed() -> None:
    """书名错挂：书名不在绑定来源目录中 → 列入，五元组齐全（验收①③同型）。"""
    trace = _trace(
        [_source(_MISS_ID, "中国新技术新产品", "目录 SmCo5/Co 纳米复合多层膜的成核场")],
        {"0": "及时配置《集聚外部性对我国高新技术产业创新效率的影响》[[web-miss00000000000]]等图书。"},
    )
    misses = literal_citation_misses(trace)
    assert misses == [
        {
            "pid": "0",
            "marker": _MISS_ID,
            "item": "《集聚外部性对我国高新技术产业创新效率的影响》",
            "category": "书名",
            "source_title": "中国新技术新产品",
        }
    ]


def test_nearest_marker_attribution() -> None:
    """同句多标记：每个书名就近归属其后的标记，命中正确来源的不列入。"""
    good = _source(_HIT_ID, "技术与创新管理", "目录 科技型新创企业供应链融资多主体行为策略的演化与仿真")
    bad = _source(_MISS_ID, "中国新技术新产品", "目录 SmCo5/Co 纳米复合多层膜的成核场")
    trace = _trace(
        [good, bad],
        {
            "0": "如《科技型新创企业供应链融资多主体行为策略的演化与仿真》[[web-hit000000000000]]、"
            "《集聚外部性对我国高新技术产业创新效率的影响》[[web-miss00000000000]]等文献。"
        },
    )
    misses = literal_citation_misses(trace)
    assert [(m["marker"], m["category"]) for m in misses] == [(_MISS_ID, "书名")]


def test_org_miss_listed() -> None:
    trace = _trace(
        [_source(_MISS_ID, "某新闻报道", "本市招聘信息若干。")],
        {"0": "该制度由麻省理工学院[[web-miss00000000000]]提出。"},
    )
    misses = literal_citation_misses(trace)
    # 机构正则口径对齐 quality.py（贪婪前缀可能带入引领动词，属预期形态）。
    assert len(misses) == 1
    assert misses[0]["category"] == "机构"
    assert misses[0]["item"].endswith("麻省理工学院")
    assert misses[0]["marker"] == _MISS_ID


def test_nfkc_normalization_hit() -> None:
    """来源文本的全角数字/百分号经 NFKC 归一化后仍能逐字命中。"""
    trace = _trace(
        [_source(_HIT_ID, "统计公报", "同比增长３８．３％，共１４８家。")],
        {"0": "企业数量达到148家，同比增长38.3%[[web-hit000000000000]]。"},
    )
    assert literal_citation_misses(trace) == []


def test_hallucinated_marker_skipped() -> None:
    """幻觉标记（不在本段 bundle 白名单）由引用标记核验章节负责，本诊断跳过。"""
    trace = _trace(
        [_source(_HIT_ID, "某来源", "不含任何相关内容。")],
        {"0": "《不存在于任何来源的书名》[[web-ghost0000000000]]。"},
    )
    assert literal_citation_misses(trace) == []


def test_sentence_scope_excludes_unrelated_numbers() -> None:
    """检查范围限定为携带标记的断言所在句：无标记句中的数字不产生噪声。"""
    trace = _trace(
        [_source(_HIT_ID, "某来源", "本市产业情况若干。")],
        {"0": "本方案自2026级起施行，共64学时。该市企业达到148家[[web-hit000000000000]]。"},
    )
    misses = literal_citation_misses(trace)
    assert [(m["item"], m["category"]) for m in misses] == [("148", "数字")]

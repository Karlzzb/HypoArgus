"""回放回归测试（issue #42 验收③）：trace ba688976 事故段落的 judge 裁决材料。

诊断基线（``tests/fixtures/issue42_trace_ba688976_judge_evidence.json``，逐字提取自
``var/trace-ba688976e9ee4302a2a5bcf1efcfb3bc.json`` 的 ``ai_search_bundles`` 与
``paragraph_list``）：

- 段 16（督导步骤）：bundle answer 自述「文本中未提及……可参考以下步骤」，
  是 LLM 推测而非来源实证——#42 后该 answer 不得出现在 judge prompt；
- 段 6（武汉招聘撑本地岗位）：answer 自述「未直接体现、可结合推测」，同上；
- 段 0（148 家/114 家）：来源实证充分的正例，裁决材料必须保留来源正文节选。

回放断言（离线等价 e2e：真实 LLM 裁决依赖模型，离线固定裁决验证契约通道）：

1. judge prompt（citations_text）不含任何 bundle answer 文本；
2. 裁决材料为每个来源的 title + URL + summary/snippet 正文节选（有界截断），
   白名单 ≡ 渲染的 source_id 集合（issue #35 结构性恒等不变）；
3. judge 输出契约不变：16 → insufficient/KEEP、6 → irrelevant/KEEP、
   0 → sufficient/REWRITE 均按裁决透传到 ``credibility_judgments``。
"""

from __future__ import annotations

import json
from pathlib import Path

from agents.credibility_judge import judge_credibility
from domain import AISearchEvidenceBundle, ParagraphRecord
from planner_model import (
    EditPointJudgment,
    ParagraphCredibilityJudgment,
    RetrievalPoint,
)

_FIXTURE_PATH = (
    Path(__file__).parent / "fixtures" / "issue42_trace_ba688976_judge_evidence.json"
)

# 各段 bundle answer 的标志性开头（断言其不得泄漏进 prompt）
_ANSWER_MARKERS = {
    "16": "文本中未提及学校与企业合作建立实践教学环节督导制度",
    "6": None,  # 运行时从 fixture 取 answer 前 40 字
    "0": None,
}


class _RecordingJudgeLlm:
    """记录 citations_text 并按 paragraph_id 返回固定裁决的 LLM 桩。"""

    def __init__(self, judgments_map: dict[str, ParagraphCredibilityJudgment]):
        self.judgments_map = judgments_map
        self.citations_text_by_paragraph: dict[str, str] = {}
        self.whitelist_by_paragraph: dict[str, frozenset[str]] = {}

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        edit_points: list[dict[str, str | None]],
        citations_text: str,
        valid_citation_ids: frozenset[str],
        document_summary: str,
        arithmetic_errors: str = "（无算术错误）",
    ) -> ParagraphCredibilityJudgment:
        self.citations_text_by_paragraph[paragraph_id] = citations_text
        self.whitelist_by_paragraph[paragraph_id] = valid_citation_ids
        return self.judgments_map[paragraph_id]


def _load_fixture() -> dict:
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def _judgment(
    paragraph_id: str,
    citation_quality: str,
    rewrite_signal: str,
) -> ParagraphCredibilityJudgment:
    return ParagraphCredibilityJudgment(
        paragraph_id=paragraph_id,
        paragraph_credibility="credible" if rewrite_signal == "REWRITE" else "doubtful",
        edit_point_judgments=[
            EditPointJudgment(
                edit_point_index=0,
                citation_quality=citation_quality,
                rewrite_signal=rewrite_signal,
                rewrite_reason="回放固定裁决",
                refined_rewrite_instruction=None,
            )
        ],
    )


def test_trace_ba688976_judge_evidence_replay():
    """段 16/6/0：answer 不进 prompt、来源节选进 prompt、裁决契约通道不变。"""
    fixture = _load_fixture()

    paragraph_records: list[ParagraphRecord] = []
    paragraph_edit_points: dict[str, list[RetrievalPoint]] = {}
    ai_search_bundles: dict[str, AISearchEvidenceBundle] = {}
    judgments_map: dict[str, ParagraphCredibilityJudgment] = {
        # 验收③的期望终态：16 → KEEP、6 → KEEP、0 → REWRITE 保留
        "16": _judgment("16", "insufficient", "KEEP"),
        "6": _judgment("6", "irrelevant", "KEEP"),
        "0": _judgment("0", "sufficient", "REWRITE"),
    }

    for paragraph_id in ("16", "6", "0"):
        row = fixture["paragraphs"][paragraph_id]
        record = row["paragraph_record"]
        paragraph_records.append(
            ParagraphRecord(
                paragraph_id=paragraph_id,
                summary=record.get("summary", ""),
                original_content=record["original_content"],
                argument_tree_ids=[],
            )
        )
        paragraph_edit_points[paragraph_id] = [
            RetrievalPoint(
                paragraph_id=paragraph_id,
                edit_class="RETRIEVAL_AUGMENTED",
                original_anchor=record["original_content"][:30],
                scope_description="整段",
                retrieval_query="回放查询",
                advantages="数据更可靠",
                disadvantages="依赖检索质量",
                retrieval_direction="用检索结果更新数据",
            )
        ]
        for item_id, bundle in row["ai_search_bundles"].items():
            ai_search_bundles[item_id] = AISearchEvidenceBundle(**bundle)

    llm = _RecordingJudgeLlm(judgments_map)
    result = judge_credibility(
        paragraph_records=paragraph_records,
        paragraph_edit_points=paragraph_edit_points,
        ai_search_bundles=ai_search_bundles,
        document_summary="文档摘要",
        llm_client=llm,
        max_workers=1,
    )

    for paragraph_id in ("16", "6", "0"):
        citations_text = llm.citations_text_by_paragraph[paragraph_id]
        row = fixture["paragraphs"][paragraph_id]
        bundles = row["ai_search_bundles"]

        # ① answer 不得出现在 judge prompt（逐 bundle 校验，含段 16 的推测自述）
        for bundle in bundles.values():
            answer = (bundle.get("answer") or "").strip()
            assert answer, f"fixture 段 {paragraph_id} 的 bundle 应带 answer"
            assert answer[:40] not in citations_text
        marker = _ANSWER_MARKERS.get(paragraph_id)
        if marker:
            assert marker not in citations_text

        # ② 裁决材料为来源 title + URL + 正文节选；白名单 ≡ 渲染集
        expected_ids = {
            source["source_id"]
            for bundle in bundles.values()
            for source in bundle.get("sources") or []
            if (source.get("summary") or source.get("snippet") or "").strip()
        }
        assert expected_ids, f"fixture 段 {paragraph_id} 应有带节选的来源"
        assert llm.whitelist_by_paragraph[paragraph_id] == frozenset(expected_ids)
        assert "节选：" in citations_text
        first_source = next(iter(bundles.values()))["sources"][0]
        assert first_source["title"] in citations_text
        assert first_source["url"] in citations_text

        # ③ 输出契约不变：裁决按 paragraph_id 透传
        expected = judgments_map[paragraph_id]
        actual = result[paragraph_id]["edit_point_judgments"][0]
        assert actual["citation_quality"] == expected["edit_point_judgments"][0]["citation_quality"]
        assert actual["rewrite_signal"] == expected["edit_point_judgments"][0]["rewrite_signal"]

    # 期望终态：16/6 KEEP、0 REWRITE
    assert result["16"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"
    assert result["6"]["edit_point_judgments"][0]["rewrite_signal"] == "KEEP"
    assert result["0"]["edit_point_judgments"][0]["rewrite_signal"] == "REWRITE"

"""Issue #14 seam tests: 假说层替换式重构（删回填套娃 + 六角度生成器替换 echo 工厂）。

锁定 issue #14 acceptance criteria 的两条不变量：

1. **删兜底后空产出 → KEEP（不被秘密标点兜底）**：
   `ensure_zero_drop_rewrites` / `_deterministic_safe_fallback` 已删；
   `rewrite_paragraphs` 在 LLM 空产出时把该段降级为 KEEP（不出现在
   `proposed_rewrites`），不再用标点偷换兜底撑 100% 覆盖。

2. **假说不再产原句当假说**：
   echo 工厂（`rule_based_external_hypotheses` / `_rule_candidate`）已删；
   六角度生成器产出的假说带 `refute_condition` / `web_query` / `angle` /
   `grounding_result_ids`；结构卫生 parse 生效（缺 `text`/`refute_condition`、
   非法 `angle`、`evidence_retrievable≠true` 丢弃），无质量拒绝裁判。

provider-free、确定、不触真实网络：纯函数 + Fake/scripted 驱动断言结构不变量。
"""

from __future__ import annotations

import pytest

from agents.hypothesis import (
    FakeHypothesisLlmClient,
    HypothesisProposal,
    HypothesisRelation,
    propose_hypotheses,
)
from agents.hypothesis.external import (
    HYPOTHESIS_ANGLES,
    six_angle_proposal_is_valid,
    parse_six_angle_hypotheses,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentType,
    ClaimProvenance,
    Hypothesis,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
)
from agents.rewrite.agent import rewrite_paragraphs
from agents.rewrite_loop import FakeRewriteLlmClient


# --------------------------------------------------------------------------- #
# 六角度生成器结构卫生 parse（无质量拒绝裁判）
# --------------------------------------------------------------------------- #


def test_six_angle_parse_discards_missing_text():
    """缺 ``text`` 的项丢弃（结构卫生，非质量裁判）。"""

    payload = [
        {"text": "", "refute_condition": "证伪条件", "angle": "假设", "evidence_retrievable": True},
        {"refute_condition": "证伪条件", "angle": "假设", "evidence_retrievable": True},
        {"text": "   ", "refute_condition": "证伪条件", "angle": "假设", "evidence_retrievable": True},
    ]
    assert parse_six_angle_hypotheses(payload) == []


def test_six_angle_parse_discards_missing_refute_condition():
    """缺 ``refute_condition`` 的项丢弃——「没有失效条件的命题是观点而非假说」。"""

    payload = [
        {"text": "假说", "refute_condition": "", "angle": "假设", "evidence_retrievable": True},
        {"text": "假说", "angle": "假设", "evidence_retrievable": True},
    ]
    assert parse_six_angle_hypotheses(payload) == []


def test_six_angle_parse_discards_evidence_not_retrievable():
    """``evidence_retrievable != True`` 的项丢弃。"""

    payload = [
        {"text": "假说", "refute_condition": "证伪", "angle": "假设", "evidence_retrievable": False},
        {"text": "假说", "refute_condition": "证伪", "angle": "假设"},
        {"text": "假说", "refute_condition": "证伪", "angle": "假设", "evidence_retrievable": True},
    ]
    kept = parse_six_angle_hypotheses(payload)
    assert len(kept) == 1


def test_six_angle_parse_discards_illegal_angle():
    """非法 ``angle``（不在六角度枚举内）丢弃。"""

    payload = [
        {"text": "假说", "refute_condition": "证伪", "angle": "非六角度", "evidence_retrievable": True},
        {"text": "假说", "refute_condition": "证伪", "angle": "猜测", "evidence_retrievable": True},
    ]
    assert parse_six_angle_hypotheses(payload) == []


def test_six_angle_parse_keeps_valid_with_all_fields():
    """合法项保留全部字段（text / refute_condition / angle / grounding / web_query）。"""

    payload = [
        {
            "text": "假说 A",
            "refute_condition": "若 X 则假说被证伪",
            "angle": "失效模式",
            "evidence_retrievable": True,
            "grounding_result_ids": ["g1", "g2"],
            "web_query": "武汉市 2024 年新能源汽车产量",
        },
    ]
    kept = parse_six_angle_hypotheses(payload, valid_grounding_ids=frozenset({"g1", "g2"}))
    assert len(kept) == 1
    item = kept[0]
    assert item["text"] == "假说 A"
    assert item["refute_condition"] == "若 X 则假说被证伪"
    assert item["angle"] == "失效模式"
    assert item["grounding_result_ids"] == ["g1", "g2"]
    assert item["web_query"] == "武汉市 2024 年新能源汽车产量"


def test_six_angle_parse_filters_grounding_ids_not_in_valid_set():
    """``grounding_result_ids`` 只保留真实存在于 ``valid_grounding_ids`` 的 id（滤幻觉）。"""

    payload = [
        {
            "text": "假说",
            "refute_condition": "证伪",
            "angle": "假设",
            "evidence_retrievable": True,
            "grounding_result_ids": ["real", "hallucinated"],
            "web_query": "",
        },
    ]
    kept = parse_six_angle_hypotheses(payload, valid_grounding_ids=frozenset({"real"}))
    assert kept[0]["grounding_result_ids"] == ["real"]


def test_six_angle_parse_empty_grounding_set_filters_all_ids():
    """``valid_grounding_ids`` 为空集 → 所有引用被滤除（无前置数据，优雅降级）。"""

    payload = [
        {
            "text": "假说",
            "refute_condition": "证伪",
            "angle": "假设",
            "evidence_retrievable": True,
            "grounding_result_ids": ["g1", "g2"],
            "web_query": "",
        },
    ]
    kept = parse_six_angle_hypotheses(payload)  # default empty frozenset
    assert kept[0]["grounding_result_ids"] == []


def test_six_angle_parse_web_query_blank_falls_back_to_empty_not_discarded():
    """缺 ``web_query`` 不丢弃假说，回退空串（检索侧种子退回，零回归）。"""

    payload = [
        {"text": "假说", "refute_condition": "证伪", "angle": "假设", "evidence_retrievable": True},
        {
            "text": "假说 B",
            "refute_condition": "证伪",
            "angle": "假设",
            "evidence_retrievable": True,
            "web_query": "   ",
        },
    ]
    kept = parse_six_angle_hypotheses(payload)
    assert len(kept) == 2
    assert all(item["web_query"] == "" for item in kept)


def test_six_angle_constants_and_prompt_present():
    """六角度常量与结构校验器就位（替换 echo 工厂的产物）。"""

    assert HYPOTHESIS_ANGLES == ("假设", "失效模式", "边界条件", "竞争解释", "预言", "反事实")
    # 结构卫生校验器：合法项通过、缺字段/非法角度/不可检索丢弃。
    assert six_angle_proposal_is_valid(
        text="假说", refute_condition="证伪", angle="假设", evidence_retrievable=True
    )
    assert not six_angle_proposal_is_valid(
        text="假说", refute_condition="证伪", angle="猜测", evidence_retrievable=True
    )
    assert not six_angle_proposal_is_valid(
        text="假说", refute_condition="", angle="假设", evidence_retrievable=True
    )
    assert not six_angle_proposal_is_valid(
        text="假说", refute_condition="证伪", angle="假设", evidence_retrievable=False
    )


# --------------------------------------------------------------------------- #
# Hypothesis 契约增字段（refute_condition / web_query / angle / grounding_result_ids）
# --------------------------------------------------------------------------- #


def test_hypothesis_contract_has_six_angle_fields():
    """``Hypothesis`` 契约增 #14 四字段，默认值不破坏既有构造。"""

    h = Hypothesis(hypothesis_id="h1", text="假说", relation=HypothesisRelation.OPPOSE)
    assert h.refute_condition == ""
    assert h.web_query == ""
    assert h.angle == ""
    assert h.grounding_result_ids == []


def test_hypothesis_contract_accepts_six_angle_fields():
    h = Hypothesis(
        hypothesis_id="h1",
        text="假说",
        relation=HypothesisRelation.OPPOSE,
        refute_condition="若 X 则证伪",
        web_query="武汉市 2024 年新能源汽车产量",
        angle="失效模式",
        grounding_result_ids=["g1"],
    )
    assert h.refute_condition == "若 X 则证伪"
    assert h.angle == "失效模式"
    assert h.grounding_result_ids == ["g1"]


# --------------------------------------------------------------------------- #
# echo 工厂已删（不再产原句当假说）
# --------------------------------------------------------------------------- #


def test_echo_factory_removed_from_external_module():
    """``rule_based_external_hypotheses`` / ``rule_based_external_hypothesis`` /
    ``_rule_candidate`` 已从 external 模块删除（无残留）。"""

    import agents.hypothesis.external as external

    assert not hasattr(external, "rule_based_external_hypotheses")
    assert not hasattr(external, "rule_based_external_hypothesis")
    assert not hasattr(external, "_rule_candidate")


def test_hypothesis_layer_no_longer_backfills_original_as_hypothesis():
    """LLM 空产出 → 该段无假说（不再回填原句当假说）。

    issue #14 spec：「删回填后假说层不再回填原句当假说」。
    FakeHypothesisLlmClient 默认 propose → []；段落 LLM 路径产 0 假说。
    """

    argument_tree = [
        Argument(argument_id="e", argument_type=ArgumentType.EVIDENCE),
    ]
    argument_tree[0].paragraph_id = "p1"
    argument_tree[0].source_anchor = "论据原文"
    object.__setattr__(argument_tree[0], "_test_content", "论据原文")
    paragraph_list = [
        ParagraphRecord(
            paragraph_id="p1",
            summary="摘要",
            original_content="论据原文",
            argument_tree_ids=["e"],
        )
    ]
    llm = FakeHypothesisLlmClient()  # 默认 propose → []
    outcome = propose_hypotheses(argument_tree, paragraph_list, llm)
    # 段落 LLM 路径产 0 假说——不再回填原句当假说。
    hypotheses = outcome.hypotheses
    flat = [h for rows in hypotheses.values() for h in rows]
    assert flat == []
    # 无 RULE_BASED_EXTERNAL_CANDIDATE 产出（echo 工厂已删）。
    assert all(h.generation_method != "RULE_BASED_EXTERNAL_CANDIDATE" for h in flat)


def test_six_angle_structural_sanity_runs_on_production_path():
    """``_coerce_proposal`` 在生产路径执行六角度结构卫生（非仅测试）。

    issue #14 spec：「结构卫生 parse 生效，无质量拒绝裁判」。
    声明 ``angle``（六角度来源）但缺 ``refute_condition`` / 非法 ``angle`` /
    ``evidence_retrievable=False`` 的 proposal 必须被丢弃；legacy proposal（空
    ``angle``）不受影响。
    """

    original = "本专业培养德智体美劳全面发展的高级技术技能人才。"
    argument = Argument(argument_id="e", argument_type=ArgumentType.EVIDENCE)
    argument.paragraph_id = "p1"
    argument.source_anchor = original
    argument.alignment_confidence = 0.9
    argument.claim_provenance = ClaimProvenance.VERBATIM
    object.__setattr__(argument, "_test_content", original)
    paragraph_list = [
        ParagraphRecord(
            paragraph_id="p1",
            summary="摘要",
            original_content=original,
            argument_tree_ids=["e"],
        )
    ]
    # ``source_claim`` 须逐字命中原文一次（与 _coerce_proposal 既有结构约束一致）。
    base_kwargs = {
        "relation": HypothesisRelation.OPPOSE,
        "source_claim": original,
        "verification_query": original,
    }

    def _propose(_arg, _summary, _content) -> list[HypothesisProposal]:
        return [
            # 合法六角度：angle 合法 + refute_condition 非空 + 可检索 → 保留。
            HypothesisProposal(
                text="本专业培养目标应与产业实际岗位需求对应",
                refute_condition="若产业岗位需求与本专业目标不一致则证伪",
                angle="边界条件",
                evidence_retrievable=True,
                **base_kwargs,
            ),
            # 非法 angle（声明六角度但不枚举内）→ 丢弃。
            HypothesisProposal(
                text="非法角度项",
                refute_condition="证伪",
                angle="猜测",
                evidence_retrievable=True,
                **base_kwargs,
            ),
            # 声明 angle 但缺 refute_condition → 丢弃（观点非假说）。
            HypothesisProposal(
                text="缺证伪条件项",
                refute_condition="",
                angle="假设",
                evidence_retrievable=True,
                **base_kwargs,
            ),
            # evidence_retrievable=False → 丢弃。
            HypothesisProposal(
                text="不可检索项",
                refute_condition="证伪",
                angle="假设",
                evidence_retrievable=False,
                **base_kwargs,
            ),
        ]

    llm = FakeHypothesisLlmClient(propose_factory=_propose)
    outcome = propose_hypotheses(argument_tree=[argument], paragraph_list=paragraph_list, llm=llm)
    rows = outcome.hypotheses.get("e", [])
    assert len(rows) == 1
    kept = rows[0]
    assert kept.angle == "边界条件"
    assert kept.refute_condition == "若产业岗位需求与本专业目标不一致则证伪"
    assert kept.generation_method in {"LLM", "LLM_NORMALIZED"}


# --------------------------------------------------------------------------- #
# 删兜底后空产出 → KEEP（不被秘密标点兜底）
# --------------------------------------------------------------------------- #


def _decision(paragraph_id: str) -> ParagraphJudgmentDecision:
    return ParagraphJudgmentDecision(
        paragraph_id=paragraph_id,
        rewrite_required=True,
        rewrite_type=ParagraphJudgmentRewriteType.EDITORIAL_REWRITE,
        reason="需修订",
        basis="judgment",
    )


def _paragraph(paragraph_id: str, text: str) -> ParagraphRecord:
    return ParagraphRecord(
        paragraph_id=paragraph_id,
        summary="摘要",
        original_content=text,
        argument_tree_ids=[],
    )


def test_empty_llm_output_downgrades_to_keep_no_secret_fallback():
    """LLM 空产出（None）→ 段落不在 ``proposed_rewrites``（降级 KEEP），
    不再被 ``_deterministic_safe_fallback`` 标点偷换兜底。"""

    paragraph = _paragraph("p1", "本专业培养德智体美劳全面发展的高级技术技能人才。")
    decision = _decision("p1")
    # FakeRewriteLlmClient 默认 propose_rewrite → None（空产出）。
    llm = FakeRewriteLlmClient()
    outcome = rewrite_paragraphs(
        decisions={"p1": decision},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles={},
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=llm,
    )
    # 空产出降级为 KEEP：不在 proposed_rewrites（assembly 据此保留原文逐字）。
    assert "p1" not in outcome.proposed_rewrites
    # 诊断计数：降级为 KEEP 的段落数 ≥ 1（不再有 zero_drop fallback 计数）。
    assert int(outcome.diagnostics.get("rewrite_downgraded_to_keep_count", 0)) >= 1
    # 无 ASSEMBLY_ZERO_DROP_FALLBACK 元数据（秘密兜底已删）。
    assert "p1" not in outcome.rewrite_metadata


def test_deterministic_safe_fallback_and_zero_drop_removed():
    """``_deterministic_safe_fallback`` / ``ensure_zero_drop_rewrites`` 已删（无残留）。"""

    import agents.rewrite.agent as rewrite_agent

    assert not hasattr(rewrite_agent, "_deterministic_safe_fallback")
    assert not hasattr(rewrite_agent, "ensure_zero_drop_rewrites")

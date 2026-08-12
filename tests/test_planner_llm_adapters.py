"""planner 链路三条真实 LLM adapter 的单测（``infra.llm_adapters`` 末尾新增类）。

- ``QwenDocumentSummarizeLlmClient``：纯文本 prompt → 中文摘要，长度越界仅 warning。
- ``QwenParagraphPlannerLlmClient``：``_invoke_json_fallback`` → 宽松 envelope → 逐条归一化
  （非法 edit_class 跳过、``max_edit_points`` 截断、``paragraph_id`` 盖章）。
- ``QwenCredibilityJudgeLlmClient``：越界下标丢弃、缺失下标防御性 KEEP、非法枚举降级、
  KEEP 清空 ``refined_rewrite_instruction``。

断言**实际实现行为**——含两处「看着像 bug 但不改 src」的夹档（见各测试 docstring）。
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from infra.llm_adapters import (
    QwenCredibilityJudgeLlmClient,
    QwenDocumentSummarizeLlmClient,
    QwenParagraphPlannerLlmClient,
)


class _RecordingFakeChat(BaseChatModel):
    """记录 prompt、按队列循环返回 canned 文本的确定性 chat 模型。

    与 ``e2e/_fakes.StreamingFakeChat`` 同族（``_generate`` 吐 canned ``AIMessage``），
    另记每次调用的 prompt 文本供白名单/参数断言；多条 response 按调用次序循环取用。
    """

    responses: list[str]
    prompts: list[str] = Field(default_factory=list)

    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self.prompts.append(str(messages[0].content))
        text = self.responses[(len(self.prompts) - 1) % len(self.responses)]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def _chat(*responses: str) -> _RecordingFakeChat:
    return _RecordingFakeChat(responses=list(responses))


# --------------------------------------------------------------------------- #
# QwenDocumentSummarizeLlmClient
# --------------------------------------------------------------------------- #


def test_document_summarize_happy_path_strips_and_returns():
    """摘要首尾空白被 strip；prompt 内含字数区间与文档全文。"""
    summary_body = "本文讨论教学改革，核心论点是产教融合，结论是应重构课程体系。"
    chat = _chat(f"  {summary_body}  \n")
    client = QwenDocumentSummarizeLlmClient(chat)

    result = client("段落一。\n\n段落二。", min_length=10, max_length=100)

    assert result == summary_body
    assert "10 到 100 字" in chat.prompts[0]
    assert "段落一。\n\n段落二。" in chat.prompts[0]


def test_document_summarize_out_of_range_length_warns_but_returns(caplog):
    """摘要长度越出 [min, max] → 记 warning、仍原样返回（不截断、不重试）。"""
    chat = _chat("短摘要")
    client = QwenDocumentSummarizeLlmClient(chat)

    result = client("文档内容", min_length=5, max_length=10)

    assert result == "短摘要"
    assert "摘要长度 3 字，超出 [5, 10] 区间" in caplog.text


def test_document_summarize_empty_output_raises():
    """模型吐空白 → ``ValueError('文档摘要为空')``（硬失败、非掩盖）。"""
    client = QwenDocumentSummarizeLlmClient(_chat("   "))

    with pytest.raises(ValueError, match="文档摘要为空"):
        client("文档内容", min_length=5, max_length=10)


# --------------------------------------------------------------------------- #
# QwenParagraphPlannerLlmClient
# --------------------------------------------------------------------------- #


def _planner_call(client, chat, *, max_edit_points=5, valid_prefetch_ids=frozenset()):
    return client(
        paragraph_id="p0001",
        paragraph_text="原文段落。",
        arguments_summary="论证摘要",
        document_summary="文档摘要",
        prefetch_data="预取数据",
        arithmetic_errors="",
        valid_prefetch_ids=valid_prefetch_ids,
        max_edit_points=max_edit_points,
    )


def test_paragraph_planner_valid_json_maps_fields_and_stamps_paragraph_id():
    """合法 JSON → EditPoint 字段逐一映射；每点盖上入参 ``paragraph_id``。"""
    chat = _chat(json.dumps({
        "edit_points": [
            {
                "edit_class": "EDITORIAL",
                "original_anchor": "原文",
                "scope_description": "  语病修正  ",
                "rewrite_instruction": "删去冗余表述",
                "retrieval_query": None,
                "advantages": "更简洁",
                "disadvantages": None,
                "rewrite_direction": "压缩句式",
                "retrieval_direction": None,
            },
            {
                "edit_class": "RETRIEVAL_AUGMENTED",
                "original_anchor": None,
                "scope_description": "数据过时",
                "rewrite_instruction": None,
                "retrieval_query": "2025 年毕业生就业率是多少？",
                "advantages": None,
                "disadvantages": "依赖检索质量",
                "rewrite_direction": None,
                "retrieval_direction": "查最新统计年鉴",
            },
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    points = _planner_call(client, chat)

    assert len(points) == 2
    assert points[0] == {
        "paragraph_id": "p0001",
        "edit_class": "EDITORIAL",
        "original_anchor": "原文",
        "scope_description": "语病修正",  # strip 生效
        "rewrite_instruction": "删去冗余表述",
        "retrieval_query": None,
        "advantages": "更简洁",
        "disadvantages": None,
        "rewrite_direction": "压缩句式",
        "retrieval_direction": None,
    }
    assert points[1]["paragraph_id"] == "p0001"
    assert points[1]["edit_class"] == "RETRIEVAL_AUGMENTED"
    assert points[1]["retrieval_query"] == "2025 年毕业生就业率是多少？"


def test_paragraph_planner_edit_class_case_and_whitespace_normalized():
    """``edit_class`` 经 strip + upper 归一化（``" keep "`` → ``"KEEP"``）。"""
    chat = _chat(json.dumps({"edit_points": [{"edit_class": " keep "}]}))
    client = QwenParagraphPlannerLlmClient(chat)

    points = _planner_call(client, chat)

    assert len(points) == 1
    assert points[0]["edit_class"] == "KEEP"


def test_paragraph_planner_invalid_edit_class_skipped_with_warning(caplog):
    """非法 ``edit_class`` → 跳过该行 + warning；其余行正常产出。"""
    chat = _chat(json.dumps({
        "edit_points": [
            {"edit_class": "DELETE", "scope_description": "非法类别"},
            {"edit_class": "KEEP"},
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    points = _planner_call(client, chat)

    assert len(points) == 1
    assert points[0]["edit_class"] == "KEEP"
    assert "非法 edit_class 'DELETE'" in caplog.text
    assert "p0001" in caplog.text


def test_paragraph_planner_clamps_to_max_edit_points():
    """行数超过 ``max_edit_points`` → 截断并 warning。"""
    chat = _chat(json.dumps({
        "edit_points": [{"edit_class": "KEEP", "scope_description": f"第{i}点"} for i in range(4)]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    points = _planner_call(client, chat, max_edit_points=2)

    assert len(points) == 2
    assert [p["scope_description"] for p in points] == ["第0点", "第1点"]


def test_paragraph_planner_invalid_class_filter_happens_before_clamp(caplog):
    """先过滤非法类别、再按 ``max_edit_points`` 截断。

    rows=[非法, KEEP, EDITORIAL]、max=2 → 非法行不占用截断名额，
    两个合法行都保留。
    """
    chat = _chat(json.dumps({
        "edit_points": [
            {"edit_class": "DELETE"},
            {"edit_class": "KEEP", "scope_description": "保留"},
            {"edit_class": "EDITORIAL", "scope_description": "被切片丢掉"},
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    points = _planner_call(client, chat, max_edit_points=2)

    assert len(points) == 2
    assert [p["edit_class"] for p in points] == ["KEEP", "EDITORIAL"]


def test_paragraph_planner_whitelist_rendered_in_prompt_sorted():
    """``valid_prefetch_ids`` 排序后以「、」连接进 prompt；空集 → 占位文案。"""
    chat = _chat("{}")
    client = QwenParagraphPlannerLlmClient(chat)

    _planner_call(client, chat, valid_prefetch_ids=frozenset({"pf_002", "pf_001"}))
    assert "pf_001、pf_002" in chat.prompts[0]

    chat_empty = _chat("{}")
    _planner_call(QwenParagraphPlannerLlmClient(chat_empty), chat_empty)
    assert "（无可用预取 ID）" in chat_empty.prompts[0]


def test_paragraph_planner_empty_edit_points_returns_empty_list():
    """夹档实际行为：``{}``（缺 edit_points）→ 返回 ``[]``。

    prompt 要求「至少 1 个」，但 adapter 不做防御性填充（与 credibility_judge 的
    防御性 KEEP 不同），空结果直接透传给上层。
    """
    client = QwenParagraphPlannerLlmClient(_chat("{}"))

    assert _planner_call(client, _chat("{}")) == []


def test_paragraph_planner_malformed_json_raises():
    """完全非 JSON 输出 → ``_invoke_json_fallback`` 抛 ``ValueError`` 向上传播。"""
    client = QwenParagraphPlannerLlmClient(_chat("这不是 JSON 输出"))

    with pytest.raises(ValueError, match="no valid JSON object"):
        _planner_call(client, _chat("这不是 JSON 输出"))


def test_paragraph_planner_markdown_fenced_json_parsed():
    """```json 围栏包裹的 JSON → fallback 剥围栏后正常解析。"""
    fenced = '```json\n{"edit_points": [{"edit_class": "KEEP"}]}\n```'
    client = QwenParagraphPlannerLlmClient(_chat(fenced))

    points = _planner_call(client, _chat(fenced))

    assert len(points) == 1
    assert points[0]["edit_class"] == "KEEP"


# --------------------------------------------------------------------------- #
# QwenCredibilityJudgeLlmClient
# --------------------------------------------------------------------------- #

_EDIT_POINTS: list[dict[str, str | None]] = [
    {"edit_class": "KEEP", "scope_description": "保持"},
    {"edit_class": "RETRIEVAL_AUGMENTED", "retrieval_query": "查询"},
]


def _judge_call(client, edit_points=None, valid_citation_ids=frozenset()):
    return client(
        paragraph_id="p0001",
        paragraph_text="原文段落。",
        edit_points=_EDIT_POINTS if edit_points is None else edit_points,
        citations_text="检索结果文本",
        valid_citation_ids=valid_citation_ids,
        document_summary="文档摘要",
    )


def _judge_envelope(**overrides: Any) -> str:
    payload: dict[str, Any] = {
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {
                "edit_point_index": 0,
                "citation_quality": None,
                "rewrite_signal": "KEEP",
                "rewrite_reason": "无需改写",
                "refined_rewrite_instruction": None,
            },
            {
                "edit_point_index": 1,
                "citation_quality": "Sufficient ",
                "rewrite_signal": "REWRITE",
                "rewrite_reason": "检索结果足以支撑",
                "refined_rewrite_instruction": "按 citation_001 更新数据",
            },
        ],
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_credibility_judge_valid_json_maps_and_normalizes():
    """合法 JSON → 判断逐字段映射；``citation_quality`` 经 strip + lower 归一化。"""
    client = QwenCredibilityJudgeLlmClient(_chat(_judge_envelope()))

    result = _judge_call(client)

    assert result["paragraph_id"] == "p0001"
    assert result["paragraph_credibility"] == "credible"
    judgments = result["edit_point_judgments"]
    assert len(judgments) == 2
    assert judgments[0] == {
        "edit_point_index": 0,
        "citation_quality": None,
        "rewrite_signal": "KEEP",
        "rewrite_reason": "无需改写",
        "refined_rewrite_instruction": None,
    }
    assert judgments[1]["citation_quality"] == "sufficient"  # "Sufficient " 归一化
    assert judgments[1]["rewrite_signal"] == "REWRITE"
    assert judgments[1]["refined_rewrite_instruction"] == "按 citation_001 更新数据"


def test_credibility_judge_out_of_range_index_dropped_with_warning(caplog):
    """越界 ``edit_point_index``（含负数）→ 丢弃 + warning；未覆盖下标防御性 KEEP。"""
    envelope = json.dumps({
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {"edit_point_index": 0, "rewrite_signal": "KEEP", "rewrite_reason": "OK"},
            {"edit_point_index": 5, "rewrite_signal": "REWRITE", "rewrite_reason": "越界"},
            {"edit_point_index": -1, "rewrite_signal": "REWRITE", "rewrite_reason": "负下标"},
        ],
    })
    client = QwenCredibilityJudgeLlmClient(_chat(envelope))

    result = _judge_call(client)

    judgments = result["edit_point_judgments"]
    assert len(judgments) == 2
    assert judgments[0]["rewrite_reason"] == "OK"
    # 下标 1 无有效判断 → 防御性 KEEP
    assert judgments[1]["rewrite_signal"] == "KEEP"
    assert "越界 edit_point_index 5" in caplog.text
    assert "越界 edit_point_index -1" in caplog.text


def test_credibility_judge_missing_index_filled_with_defensive_keep(caplog):
    """缺失下标 → 防御性 KEEP：固定理由文案、quality/refined 均为 None + warning。"""
    envelope = json.dumps({
        "paragraph_credibility": "doubtful",
        "edit_point_judgments": [],  # 一个判断都没给
    })
    client = QwenCredibilityJudgeLlmClient(_chat(envelope))

    result = _judge_call(client)

    judgments = result["edit_point_judgments"]
    assert len(judgments) == 2
    for index, judgment in enumerate(judgments):
        assert judgment == {
            "edit_point_index": index,
            "citation_quality": None,
            "rewrite_signal": "KEEP",
            "rewrite_reason": "质量判断缺失，防御性保持原文",
            "refined_rewrite_instruction": None,
        }
    assert "缺少判断，防御性 KEEP" in caplog.text


def test_credibility_judge_invalid_paragraph_credibility_downgraded(caplog):
    """非法 ``paragraph_credibility`` → 降级 ``doubtful`` + warning；大小写空白可归一。"""
    client = QwenCredibilityJudgeLlmClient(
        _chat(_judge_envelope(paragraph_credibility="perfect"))
    )
    result = _judge_call(client)
    assert result["paragraph_credibility"] == "doubtful"
    assert "非法 paragraph_credibility 'perfect'" in caplog.text

    caplog.clear()
    client_ok = QwenCredibilityJudgeLlmClient(
        _chat(_judge_envelope(paragraph_credibility=" Error "))
    )
    assert _judge_call(client_ok)["paragraph_credibility"] == "error"
    assert "非法 paragraph_credibility" not in caplog.text


def test_credibility_judge_invalid_rewrite_signal_downgraded_to_keep(caplog):
    """非法 ``rewrite_signal`` → 降级 KEEP + warning；refined 随之清空。"""
    envelope = json.dumps({
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {
                "edit_point_index": 0,
                "rewrite_signal": "DELETE",
                "rewrite_reason": "类别非法",
                "refined_rewrite_instruction": "不应保留",
            },
            {"edit_point_index": 1, "rewrite_signal": "KEEP", "rewrite_reason": "OK"},
        ],
    })
    client = QwenCredibilityJudgeLlmClient(_chat(envelope))

    result = _judge_call(client)

    judgment = result["edit_point_judgments"][0]
    assert judgment["rewrite_signal"] == "KEEP"
    assert judgment["refined_rewrite_instruction"] is None
    assert "非法 rewrite_signal 'DELETE'" in caplog.text


def test_credibility_judge_invalid_citation_quality_nulled(caplog):
    """非法 ``citation_quality`` → 置 None + warning。"""
    envelope = json.dumps({
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {"edit_point_index": 0, "citation_quality": "excellent", "rewrite_signal": "KEEP"},
            {"edit_point_index": 1, "citation_quality": "irrelevant", "rewrite_signal": "KEEP"},
        ],
    })
    client = QwenCredibilityJudgeLlmClient(_chat(envelope))

    result = _judge_call(client)

    assert result["edit_point_judgments"][0]["citation_quality"] is None
    assert result["edit_point_judgments"][1]["citation_quality"] == "irrelevant"
    assert "非法 citation_quality 'excellent'" in caplog.text


def test_credibility_judge_keep_signal_clears_refined_instruction():
    """``rewrite_signal=KEEP`` 时 ``refined_rewrite_instruction`` 强制清空。"""
    envelope = json.dumps({
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {
                "edit_point_index": 0,
                "rewrite_signal": "KEEP",
                "rewrite_reason": "检索不足",
                "refined_rewrite_instruction": "这条应被清掉",
            },
            {"edit_point_index": 1, "rewrite_signal": "KEEP", "rewrite_reason": "OK"},
        ],
    })
    client = QwenCredibilityJudgeLlmClient(_chat(envelope))

    result = _judge_call(client)

    assert result["edit_point_judgments"][0]["refined_rewrite_instruction"] is None
    assert result["edit_point_judgments"][0]["rewrite_reason"] == "检索不足"


def test_credibility_judge_empty_reason_filled_with_placeholder():
    """空白 ``rewrite_reason`` → 占位文案「（无理由）」。"""
    envelope = json.dumps({
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {"edit_point_index": 0, "rewrite_signal": "KEEP", "rewrite_reason": "   "},
            {"edit_point_index": 1, "rewrite_signal": "KEEP", "rewrite_reason": "OK"},
        ],
    })
    client = QwenCredibilityJudgeLlmClient(_chat(envelope))

    result = _judge_call(client)

    assert result["edit_point_judgments"][0]["rewrite_reason"] == "（无理由）"


def test_credibility_judge_duplicate_index_first_row_wins():
    """夹档实际行为：同一下标重复出现 → ``setdefault`` 取**第一条**，后续静默丢弃（无 warning）。"""
    envelope = json.dumps({
        "paragraph_credibility": "credible",
        "edit_point_judgments": [
            {"edit_point_index": 0, "rewrite_signal": "KEEP", "rewrite_reason": "第一条"},
            {"edit_point_index": 0, "rewrite_signal": "REWRITE", "rewrite_reason": "被丢弃"},
            {"edit_point_index": 1, "rewrite_signal": "KEEP", "rewrite_reason": "OK"},
        ],
    })
    client = QwenCredibilityJudgeLlmClient(_chat(envelope))

    result = _judge_call(client)

    assert result["edit_point_judgments"][0]["rewrite_reason"] == "第一条"


def test_credibility_judge_whitelist_and_index_rendered_in_prompt():
    """``valid_citation_ids`` 排序后「、」连接进 prompt；空集 → 占位文案；payload 带下标。"""
    chat = _chat(_judge_envelope())
    client = QwenCredibilityJudgeLlmClient(chat)

    _judge_call(client, valid_citation_ids=frozenset({"cite_002", "cite_001"}))
    assert "cite_001、cite_002" in chat.prompts[0]
    assert '"edit_point_index": 0' in chat.prompts[0]
    assert '"edit_point_index": 1' in chat.prompts[0]

    chat_empty = _chat(_judge_envelope())
    _judge_call(QwenCredibilityJudgeLlmClient(chat_empty))
    assert "（无可用 citation ID）" in chat_empty.prompts[0]

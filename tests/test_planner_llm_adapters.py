"""planner 链路三条真实 LLM adapter 的单测（``infra.llm_adapters`` 末尾新增类）。

- ``QwenDocumentSummarizeLlmClient``：纯文本 prompt → 中文摘要，长度越界仅 warning。
- ``QwenParagraphPlannerLlmClient``：``_invoke_json_fallback`` → 宽松扁平信封 → 逐条归一化
  为判别联合成员 + 疑似算术声明（issue #34）：KEEP 剥离契约外字段、EDITORIAL /
  RETRIEVAL_AUGMENTED 缺必填字段丢弃、非法 edit_class 跳过、``max_edit_points`` 截断、
  ``paragraph_id`` 盖章、算术声明交叉校验（出处片段 / 分项数值 / 合计或占比 / 占比分母）。
- ``QwenCredibilityJudgeLlmClient``：越界下标丢弃、缺失下标防御性 KEEP、非法枚举降级、
  KEEP 清空 ``refined_rewrite_instruction``。

断言**实际实现行为**——含两处「看着像 bug 但不改 src」的夹档（见各测试 docstring）。
"""

from __future__ import annotations

import json
import re
import typing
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
from planner_model import EditorialPoint, EditPoint, KeepPoint, RetrievalPoint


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
        valid_prefetch_ids=valid_prefetch_ids,
        max_edit_points=max_edit_points,
    )


def _editorial_row(**overrides: Any) -> dict[str, Any]:
    """EDITORIAL 必填字段齐全的合法行（issue #34 判别联合契约）。"""

    row: dict[str, Any] = {
        "edit_class": "EDITORIAL",
        "original_anchor": "原文",
        "scope_description": "语病修正",
        "rewrite_instruction": "删去冗余表述",
        "advantages": "更简洁",
        "disadvantages": "可能损失细节",
        "rewrite_direction": "压缩句式",
    }
    row.update(overrides)
    return row


def _retrieval_row(**overrides: Any) -> dict[str, Any]:
    """RETRIEVAL_AUGMENTED 必填字段齐全的合法行（issue #34 判别联合契约）。"""

    row: dict[str, Any] = {
        "edit_class": "RETRIEVAL_AUGMENTED",
        "original_anchor": "就业率 95%",
        "scope_description": "数据过时",
        "retrieval_query": "2025 年毕业生就业率是多少？",
        "advantages": "数据更新",
        "disadvantages": "依赖检索质量",
        "retrieval_direction": "查最新统计年鉴",
    }
    row.update(overrides)
    return row


def test_paragraph_planner_valid_json_maps_fields_and_stamps_paragraph_id():
    """合法 JSON → 判别联合成员字段逐一映射；每点盖上入参 ``paragraph_id``。"""
    chat = _chat(json.dumps({
        "edit_points": [
            _editorial_row(scope_description="  语病修正  ", retrieval_query="（应忽略）"),
            _retrieval_row(rewrite_instruction="（应忽略）"),
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    points = result["edit_points"]
    assert result["suspected_arithmetic_claims"] == []
    assert len(points) == 2
    assert points[0] == {
        "paragraph_id": "p0001",
        "edit_class": "EDITORIAL",
        "original_anchor": "原文",
        "scope_description": "语病修正",  # strip 生效
        "rewrite_instruction": "删去冗余表述",
        "advantages": "更简洁",
        "disadvantages": "可能损失细节",
        "rewrite_direction": "压缩句式",
    }
    assert points[1] == {
        "paragraph_id": "p0001",
        "edit_class": "RETRIEVAL_AUGMENTED",
        "original_anchor": "就业率 95%",
        "scope_description": "数据过时",
        "retrieval_query": "2025 年毕业生就业率是多少？",
        "advantages": "数据更新",
        "disadvantages": "依赖检索质量",
        "retrieval_direction": "查最新统计年鉴",
    }


def test_paragraph_planner_edit_class_case_and_whitespace_normalized():
    """``edit_class`` 经 strip + upper 归一化（``" keep "`` → ``"KEEP"``）。"""
    chat = _chat(json.dumps({"edit_points": [{"edit_class": " keep "}]}))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    assert len(result["edit_points"]) == 1
    assert result["edit_points"][0]["edit_class"] == "KEEP"


def test_paragraph_planner_invalid_edit_class_skipped_with_warning(caplog):
    """非法 ``edit_class`` → 跳过该行 + warning；其余行正常产出。"""
    chat = _chat(json.dumps({
        "edit_points": [
            {"edit_class": "DELETE", "scope_description": "非法类别"},
            {"edit_class": "KEEP"},
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    assert len(result["edit_points"]) == 1
    assert result["edit_points"][0]["edit_class"] == "KEEP"
    assert "非法 edit_class 'DELETE'" in caplog.text
    assert "p0001" in caplog.text


def test_paragraph_planner_clamps_to_max_edit_points(caplog):
    """行数超过 ``max_edit_points`` → 截断并 warning。"""
    chat = _chat(json.dumps({
        "edit_points": [{"edit_class": "KEEP", "scope_description": f"第{i}点"} for i in range(4)]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat, max_edit_points=2)

    points = result["edit_points"]
    assert len(points) == 2
    assert [p["scope_description"] for p in points] == ["第0点", "第1点"]
    assert "截断 2 个超出 max_edit_points=2 的改写点" in caplog.text


def test_paragraph_planner_invalid_class_filter_happens_before_clamp(caplog):
    """先过滤非法类别、再按 ``max_edit_points`` 截断。

    rows=[非法, KEEP, EDITORIAL]、max=2 → 非法行不占用截断名额，
    两个合法行都保留。
    """
    chat = _chat(json.dumps({
        "edit_points": [
            {"edit_class": "DELETE"},
            {"edit_class": "KEEP", "scope_description": "保留"},
            _editorial_row(scope_description="被切片丢掉"),
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat, max_edit_points=2)

    assert len(result["edit_points"]) == 2
    assert [p["edit_class"] for p in result["edit_points"]] == ["KEEP", "EDITORIAL"]


def test_paragraph_planner_whitelist_rendered_in_prompt_sorted():
    """``valid_prefetch_ids`` 排序后以「、」连接进 prompt；空集 → 占位文案。"""
    chat = _chat("{}")
    client = QwenParagraphPlannerLlmClient(chat)

    _planner_call(client, chat, valid_prefetch_ids=frozenset({"pf_002", "pf_001"}))
    assert "pf_001、pf_002" in chat.prompts[0]

    chat_empty = _chat("{}")
    _planner_call(QwenParagraphPlannerLlmClient(chat_empty), chat_empty)
    assert "（无可用预取 ID）" in chat_empty.prompts[0]


def test_paragraph_planner_empty_edit_points_returns_empty_lists():
    """夹档实际行为：``{}``（缺 edit_points）→ 两个 channel 均为空列表。

    prompt 要求「至少 1 个」，但 adapter 不做防御性填充（与 credibility_judge 的
    防御性 KEEP 不同），空结果直接透传给上层。
    """
    client = QwenParagraphPlannerLlmClient(_chat("{}"))

    result = _planner_call(client, _chat("{}"))

    assert result == {"edit_points": [], "suspected_arithmetic_claims": []}


def test_paragraph_planner_malformed_json_raises():
    """完全非 JSON 输出 → ``_invoke_json_fallback`` 抛 ``ValueError`` 向上传播。"""
    client = QwenParagraphPlannerLlmClient(_chat("这不是 JSON 输出"))

    with pytest.raises(ValueError, match="no valid JSON object"):
        _planner_call(client, _chat("这不是 JSON 输出"))


def test_paragraph_planner_markdown_fenced_json_parsed():
    """```json 围栏包裹的 JSON → fallback 剥围栏后正常解析。"""
    fenced = '```json\n{"edit_points": [{"edit_class": "KEEP"}]}\n```'
    client = QwenParagraphPlannerLlmClient(_chat(fenced))

    result = _planner_call(client, _chat(fenced))

    assert len(result["edit_points"]) == 1
    assert result["edit_points"][0]["edit_class"] == "KEEP"


# --------------------------------------------------------------------------- #
# 归一化交叉校验（issue #34 判别联合契约）
# --------------------------------------------------------------------------- #


def test_paragraph_planner_keep_row_strips_forbidden_fields_with_warning(caplog):
    """KEEP 行携带 7 个契约外字段 → 全部剥离 + warning，产三字段 KeepPoint。"""
    chat = _chat(json.dumps({
        "edit_points": [{
            "edit_class": "KEEP",
            "scope_description": "保持",
            "original_anchor": "不应填",
            "rewrite_instruction": "不应填",
            "retrieval_query": "不应填",
            "advantages": "不应填",
            "disadvantages": "不应填",
            "rewrite_direction": "不应填",
            "retrieval_direction": "不应填",
        }]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    assert result["edit_points"] == [{
        "paragraph_id": "p0001",
        "edit_class": "KEEP",
        "scope_description": "保持",
    }]
    assert "KEEP 改写点携带契约外字段" in caplog.text


def test_paragraph_planner_editorial_missing_required_field_dropped(caplog):
    """EDITORIAL 缺 rewrite_instruction（任一必填字段）→ 该点丢弃 + warning。"""
    chat = _chat(json.dumps({
        "edit_points": [
            _editorial_row(rewrite_instruction=None),
            {"edit_class": "KEEP", "scope_description": "保留"},
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    assert [p["edit_class"] for p in result["edit_points"]] == ["KEEP"]
    assert "EDITORIAL 改写点缺必填字段 ['rewrite_instruction']" in caplog.text
    assert "丢弃该改写点" in caplog.text


def test_paragraph_planner_retrieval_missing_query_dropped(caplog):
    """RETRIEVAL_AUGMENTED 缺 retrieval_query → 该点丢弃 + warning。"""
    chat = _chat(json.dumps({
        "edit_points": [
            _retrieval_row(retrieval_query="  "),
            _retrieval_row(),
        ]
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    assert len(result["edit_points"]) == 1
    assert result["edit_points"][0]["retrieval_query"] == "2025 年毕业生就业率是多少？"
    assert "RETRIEVAL_AUGMENTED 改写点缺必填字段 ['retrieval_query']" in caplog.text


def test_paragraph_planner_arithmetic_claims_normalized_into_result():
    """合法 suspected_arithmetic_claims → 归一化（strip / 盖章）进 ParagraphPlanResult。"""
    chat = _chat(json.dumps({
        "edit_points": [{"edit_class": "KEEP", "scope_description": "保持"}],
        "suspected_arithmetic_claims": [{
            "items": [" 分项一 10 人 ", "", "分项二 20 人"],
            "claimed_total": " 合计 30 人 ",
            "claimed_share": "占比 50%",
            "share_basis": "全校 60 人",
            "source_excerpt": " 出处片段 ",
        }],
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    assert result["suspected_arithmetic_claims"] == [{
        "paragraph_id": "p0001",
        "items": ["分项一 10 人", "分项二 20 人"],
        "claimed_total": "合计 30 人",
        "claimed_share": "占比 50%",
        "share_basis": "全校 60 人",
        "source_excerpt": "出处片段",
    }]


def test_paragraph_planner_arithmetic_claims_invalid_rows_dropped(caplog):
    """缺 source_excerpt / 空 items / 无合计与占比声称 / 占比无分母的声明被丢弃 + warning。

    夹档实际行为：占比无分母时只剥离该占比声称；行内仍有合计声称则保留该声明
    （``claimed_share`` 归一为 None），无合计则整行丢弃。
    """
    chat = _chat(json.dumps({
        "edit_points": [{"edit_class": "KEEP", "scope_description": "保持"}],
        "suspected_arithmetic_claims": [
            {  # 缺 source_excerpt → 整行丢弃
                "items": ["分项 5"],
                "claimed_total": "合计 5",
                "source_excerpt": "   ",
            },
            {  # 空 items → 整行丢弃
                "items": [],
                "claimed_total": "合计 5",
                "source_excerpt": "出处",
            },
            {  # 无合计/占比声称 → 整行丢弃
                "items": ["分项 5"],
                "source_excerpt": "出处",
            },
            {  # 占比无分母但有合计 → 剥离占比、保留声明
                "items": ["分项 5"],
                "claimed_total": "合计 10",
                "claimed_share": "占比 50%",
                "share_basis": None,
                "source_excerpt": "出处二",
            },
            {  # 占比无分母且无合计 → 整行丢弃
                "items": ["分项 3"],
                "claimed_share": "占比 30%",
                "source_excerpt": "出处三",
            },
        ],
    }))
    client = QwenParagraphPlannerLlmClient(chat)

    result = _planner_call(client, chat)

    assert result["suspected_arithmetic_claims"] == [{
        "paragraph_id": "p0001",
        "items": ["分项 5"],
        "claimed_total": "合计 10",
        "claimed_share": None,
        "share_basis": None,
        "source_excerpt": "出处二",
    }]
    assert caplog.text.count("缺出处片段或分项数值") == 2
    assert "无合计/占比声称" in caplog.text
    assert caplog.text.count("占比声称缺分母片段") == 2


def test_planner_model_discriminated_union_type_shape():
    """类型层断言：``EditPoint`` 是三成员判别联合；KeepPoint 无 original_anchor 注解。"""
    assert set(typing.get_args(EditPoint)) == {
        KeepPoint,
        EditorialPoint,
        RetrievalPoint,
    }
    assert "original_anchor" not in KeepPoint.__annotations__
    assert set(KeepPoint.__annotations__) == {
        "paragraph_id",
        "edit_class",
        "scope_description",
    }


def test_paragraph_planner_prompt_is_chinese_and_task_agnostic():
    """prompt 合规：指令段全中文、不含任务特定信息（专业名 / 地区 / trace id 等）。"""
    chat = _chat("{}")
    client = QwenParagraphPlannerLlmClient(chat)

    _planner_call(client, chat)

    prompt = chat.prompts[0]
    assert prompt.startswith("你是文档改写规划器")
    # 注入 payload 之前的固定指令段：除枚举值与 snake_case 字段名（单词）外无英文语句。
    instruction = prompt.split('{"paragraph_id"', 1)[0]
    assert not re.search(r"[A-Za-z_]+(?: [a-z]+){2,}", instruction)
    for token in ("trace", "paper_", "高职", "本科", "护理", "广东"):
        assert token not in instruction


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


def test_credibility_judge_prompt_rules_issue35():
    """issue #35：judge prompt 只裁决 RETRIEVAL_AUGMENTED 子集——

    旧规则「KEEP 翻案」「EDITORIAL 反思」已删除（KEEP / EDITORIAL 在 agent 层
    直接透传、不进 LLM）；新增「无可引用来源不得判 sufficient」规则。
    """
    chat = _chat(_judge_envelope())
    client = QwenCredibilityJudgeLlmClient(chat)

    _judge_call(client)

    prompt = chat.prompts[0]
    # 新规则：入列均为 RETRIEVAL_AUGMENTED；零源不得判 sufficient
    assert "RETRIEVAL_AUGMENTED" in prompt
    assert "sufficient 以存在可引用来源为前提" in prompt
    # 旧规则已删除：不再有 KEEP 翻案 / EDITORIAL 反思指令
    assert "改判" not in prompt
    assert "反思" not in prompt

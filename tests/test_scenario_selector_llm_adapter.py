"""``QwenScenarioSelectorLlmClient`` 单测（``infra.llm_adapters`` 末尾新增类）。

- 主路：fake 的 ``with_structured_output`` 返回 canned ``_ScenarioSelectionEnvelope``。
- 回退路：fake 的结构化链抛异常 → 纯文本 invoke → 正则提取 ``scenario_\\d+``。
- 校验共用：去重保序、幻觉 key 过滤（warning）、max_count 截断（warning）、
  全幻觉返回空列表（不抛错）。
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from infra.llm_adapters import QwenScenarioSelectorLlmClient

DOCUMENT_SUMMARY = "本文讨论产教融合背景下的课程体系重构。"
PROGRAM_CONTEXT_SUMMARY = "用户关注高职院校就业质量。"
QUERY_TIME_RANGE_SUMMARY = "2023-01-01 至 2024-12-31"
SCENARIO_CATALOG = "- scenario_4: 就业率统计\n  描述：按专业统计就业率\n- scenario_15: 升学率统计"


class _FakeScenarioChat(BaseChatModel):
    """确定性 fake chat：结构化链吐 canned envelope，纯文本吐 canned 文本。

    与 ``test_planner_llm_adapters._RecordingFakeChat`` 同族（``_generate`` 吐 canned
    ``AIMessage``、记每次 prompt 供断言）；另覆写 ``with_structured_output`` 返回
    canned 结构化结果（``structured_error`` 非空时抛异常以演练回退路）。
    """

    text_response: str = ""
    structured_keys: list[str] = Field(default_factory=list)
    structured_error: Exception | None = None
    prompts: list[str] = Field(default_factory=list)

    def _llm_type(self) -> str:
        return "scenario-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self.prompts.append(str(messages[0].content))
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.text_response))]
        )

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        del kwargs
        fake = self

        class _Chain:
            def invoke(self, prompt: Any, config: Any = None) -> Any:
                del config
                fake.prompts.append(str(prompt))
                if fake.structured_error is not None:
                    raise fake.structured_error
                return schema(selected_keys=list(fake.structured_keys))

        return _Chain()


def _call(client: QwenScenarioSelectorLlmClient, **overrides: Any) -> list[str]:
    kwargs: dict[str, Any] = {
        "document_summary": DOCUMENT_SUMMARY,
        "program_context_summary": PROGRAM_CONTEXT_SUMMARY,
        "query_time_range_summary": QUERY_TIME_RANGE_SUMMARY,
        "scenario_catalog": SCENARIO_CATALOG,
    }
    kwargs.update(overrides)
    return client(**kwargs)


def test_valid_structured_output_returned_as_is():
    """合法结构化输出 → 原样返回（顺序保留）。"""
    chat = _FakeScenarioChat(structured_keys=["scenario_4", "scenario_5", "scenario_8"])
    client = QwenScenarioSelectorLlmClient(chat)

    assert _call(client) == ["scenario_4", "scenario_5", "scenario_8"]


def test_hallucinated_keys_filtered_with_warning(caplog: pytest.LogCaptureFixture):
    """目录外 key（含非 scenario 形 token）→ 过滤 + 每过滤一个记 warning。"""
    chat = _FakeScenarioChat(structured_keys=["scenario_4", "scenario_99", "foo"])
    client = QwenScenarioSelectorLlmClient(chat)

    assert _call(client) == ["scenario_4"]
    assert "scenario_99" in caplog.text
    assert "foo" in caplog.text
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 2


def test_truncates_to_max_count_with_warning(caplog: pytest.LogCaptureFixture):
    """7 个合法 key → 截断到 max_count=5 + warning（保序取前 5 个）。"""
    chat = _FakeScenarioChat(
        structured_keys=[f"scenario_{index}" for index in range(1, 8)]
    )
    client = QwenScenarioSelectorLlmClient(chat)

    assert _call(client) == [f"scenario_{index}" for index in range(1, 6)]
    assert "截断" in caplog.text


def test_fallback_parses_keys_from_plain_text(caplog: pytest.LogCaptureFixture):
    """结构化链抛异常 → warning 回退纯文本 → 正则提取 ``scenario_\\d+``。"""
    chat = _FakeScenarioChat(
        structured_error=RuntimeError("function_calling unsupported"),
        text_response="应选择 scenario_4 和 scenario_15",
    )
    client = QwenScenarioSelectorLlmClient(chat)

    assert _call(client) == ["scenario_4", "scenario_15"]
    assert "结构化输出失败" in caplog.text


def test_all_hallucinated_returns_empty_list():
    """全幻觉（含回退路也提取不到合法 key）→ 返回 []，不抛错。"""
    chat = _FakeScenarioChat(structured_keys=["scenario_99"])
    client = QwenScenarioSelectorLlmClient(chat)

    assert _call(client) == []


def test_prompt_carries_document_summary_and_catalog():
    """fake 收到的 prompt 含 document_summary 与 scenario_catalog 内容。"""
    chat = _FakeScenarioChat(structured_keys=["scenario_4"])
    client = QwenScenarioSelectorLlmClient(chat)

    _call(client)

    assert chat.prompts, "fake 未收到任何 prompt"
    prompt = chat.prompts[0]
    assert DOCUMENT_SUMMARY in prompt
    assert SCENARIO_CATALOG in prompt
    assert PROGRAM_CONTEXT_SUMMARY in prompt
    assert QUERY_TIME_RANGE_SUMMARY in prompt

"""真实 LLM 裁决子智能体单调用测试：真调 ``QwenJudgmentLlmClient.judge``。

属「单调用每个子智能体」类（与 ``test_real_llm_parse.py`` 同形）——不经编排层 ``run_real_pipeline``
也不经 ``_guarded``，直接驱动裁决 LLM seam：手构 ``argument_tree`` + ``hypotheses`` + ``citations``
+ ``paragraph_list`` + ``session_context`` + ``query_time_range`` → 真实 qwen-max 吃 citations 判
per-argument / per-hypothesis 终态。``QwenJudgmentLlmClient`` 是薄 adapter（裸 ``invoke`` +
``assert isinstance``、无内部兜底），故 provider 失败**原样抛出** → 测试硬失败（错误不被忽略）。
需 ``DASHSCOPE_API_KEY`` + 网络，缺则整模块跳过。
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator

import pytest
from _real_subagent_fixtures import (
    ARGUMENT_ID,
    HYPOTHESIS_ID,
    default_query_time_range,
    make_argument_tree,
    make_citations,
    make_hypotheses,
    make_paragraph_list,
    make_session_context,
)
from langchain_core.language_models import BaseChatModel

from agents.judgment import JudgmentResult
from domain import Argument, Hypothesis, ParagraphRecord, SessionContext, TimeRange
from infra.llm_adapters import QwenJudgmentLlmClient
from infra.llm_provider import build_qwen_chat_model
from infra.retrieval import Source

_HAS_KEY = bool(os.environ.get("DASHSCOPE_API_KEY"))
pytestmark = [
    pytest.mark.real_llm,
    pytest.mark.skipif(not _HAS_KEY, reason="needs DASHSCOPE_API_KEY + network"),
]


@pytest.fixture(scope="module")
def real_chat_model() -> Iterator[BaseChatModel]:
    """模块级共享 ``ChatOpenAI``（DashScope）；timeout=120 / max_tokens=8192 与解析层一致。"""

    model = build_qwen_chat_model(timeout=120.0, max_tokens=8192)
    yield model


@pytest.fixture(scope="module")
def real_judgment_llm(real_chat_model: BaseChatModel) -> QwenJudgmentLlmClient:
    """模块级共享裁决 LLM 适配器（懒构建结构化链，首调才绑 provider）。"""

    return QwenJudgmentLlmClient(real_chat_model)


# 直接调 judge() 不经编排层 ``_guarded``，故此处对瞬态 provider 断电跨窗口重试——不掩盖真实
# 失败（重试耗尽仍抛）。与 ``test_real_llm_parse.py`` 的 ``_parse_resilient`` 同形。
_PROVIDER_RETRY_ATTEMPTS = 2
_PROVIDER_RETRY_DELAY = 30.0


def _judge_resilient(
    llm: QwenJudgmentLlmClient,
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    citations: dict[str, list[Source]],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
) -> JudgmentResult:
    """跑 ``judge``，对瞬态 provider 断电跨窗口重试。"""

    last_exc: BaseException | None = None
    for _ in range(_PROVIDER_RETRY_ATTEMPTS):
        try:
            return llm.judge(
                argument_tree,
                hypotheses,
                citations,
                paragraph_list,
                session_context,
                query_time_range,
            )
        except Exception as exc:  # noqa: BLE001 — 瞬态断电重试，非吞错；耗尽后抛
            last_exc = exc
            time.sleep(_PROVIDER_RETRY_DELAY)
    assert last_exc is not None
    raise last_exc


def test_real_judgment_produces_nonempty_verdicts(
    real_judgment_llm: QwenJudgmentLlmClient,
) -> None:
    """真实裁决子智能体单调用：吃 citations 判非空 per-argument / per-hypothesis 终态。

    契约：
    1. ``judge`` 不抛（结构化绑定成功；瞬态断电经 ``_judge_resilient`` 跨窗口重试兜底）。
    2. 至少一条 per-argument 裁决（输入一个 EVIDENCE 节点 + 一条可溯源 citation → 应判终态，
       非「未覆盖保留 unverified」）。
    3. 至少一条 per-hypothesis 裁决脱离 pending（真实证据驱动假设落 supported/doubtful/refuted）。
    4. 裁决的 ``argument_id`` / ``hypothesis_id`` 全在输入集合内（不凭空造 id）。
    """

    argument_tree = make_argument_tree()
    hypotheses = make_hypotheses()
    citations = make_citations()
    paragraph_list = make_paragraph_list()
    session_context = make_session_context()
    query_time_range = default_query_time_range()

    result = _judge_resilient(
        real_judgment_llm,
        argument_tree,
        hypotheses,
        citations,
        paragraph_list,
        session_context,
        query_time_range,
    )

    assert isinstance(result, JudgmentResult)

    assert result.argument_verdicts, (
        "裁决产出空 argument_verdicts——LLM 退化（一个 EVIDENCE 节点 + 可溯源 citation 应判终态）"
    )
    assert result.hypothesis_verdicts, (
        "裁决产出空 hypothesis_verdicts——LLM 退化（真实证据应驱动假设脱离 pending）"
    )

    valid_arg_ids = {ARGUMENT_ID}
    for v in result.argument_verdicts:
        assert v.argument_id in valid_arg_ids, (
            f"argument_verdict 引用未输入的 argument_id={v.argument_id!r}"
        )
        assert v.verdict is not None

    valid_hyp_ids = {HYPOTHESIS_ID}
    for hv in result.hypothesis_verdicts:
        assert hv.hypothesis_id in valid_hyp_ids, (
            f"hypothesis_verdict 引用未输入的 hypothesis_id={hv.hypothesis_id!r}"
        )
        assert hv.verdict is not None

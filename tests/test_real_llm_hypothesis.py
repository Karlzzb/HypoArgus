"""真实 LLM 开药子智能体单调用测试：真调 ``QwenHypothesisLlmClient.propose``。

属「单调用每个子智能体」类（与 ``test_real_llm_parse.py`` 同形）——不经编排层 ``run_real_pipeline``
也不经 ``_guarded``，直接驱动开药 LLM seam：一段「培养目标与培养规格」章原文 + 一个 EVIDENCE
节点 → 真实 qwen-max 产出可证伪假设提案。``QwenHypothesisLlmClient`` 是薄 adapter（裸 ``invoke``
+ ``assert isinstance``、无内部兜底），故 provider 失败**原样抛出** → 测试硬失败（错误不被忽略）。
需 ``DASHSCOPE_API_KEY`` + 网络，缺则整模块跳过。
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator

import pytest
from _real_subagent_fixtures import ARGUMENT, ORIGINAL_CONTENT, PARAGRAPH_SUMMARY
from langchain_core.language_models import BaseChatModel

from agents.hypothesis import HypothesisProposal
from domain import HypothesisRelation
from infra.llm_adapters import QwenHypothesisLlmClient
from infra.llm_provider import build_qwen_chat_model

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
def real_hypothesis_llm(real_chat_model: BaseChatModel) -> QwenHypothesisLlmClient:
    """模块级共享开药 LLM 适配器（懒构建结构化链，首调才绑 provider）。"""

    return QwenHypothesisLlmClient(real_chat_model)


# 直接调 propose() 不经编排层 ``_guarded``，故此处对瞬态 provider 断电跨窗口重试——不掩盖真实
# 失败（重试耗尽仍抛）。与 ``test_real_llm_parse.py`` 的 ``_parse_resilient`` 同形。
_PROVIDER_RETRY_ATTEMPTS = 2
_PROVIDER_RETRY_DELAY = 30.0


def _propose_resilient(
    llm: QwenHypothesisLlmClient,
) -> list[HypothesisProposal]:
    """跑 ``propose``，对瞬态 provider 断电跨窗口重试。"""

    last_exc: BaseException | None = None
    for _ in range(_PROVIDER_RETRY_ATTEMPTS):
        try:
            return llm.propose(ARGUMENT, PARAGRAPH_SUMMARY, ORIGINAL_CONTENT)
        except Exception as exc:  # noqa: BLE001 — 瞬态断电重试，非吞错；耗尽后抛
            last_exc = exc
            time.sleep(_PROVIDER_RETRY_DELAY)
    assert last_exc is not None
    raise last_exc


def test_real_hypothesis_proposes_valid_proposals(
    real_hypothesis_llm: QwenHypothesisLlmClient,
) -> None:
    """真实开药子智能体单调用：产出非空、结构合法的可证伪假设提案。

    契约：
    1. ``propose`` 不抛（结构化绑定成功；瞬态断电经 ``_propose_resilient`` 跨窗口重试兜底）。
    2. 产出非空（一段实质章文 + 一个 EVIDENCE 节点 → 至少一条假设提案；空 = LLM 退化）。
    3. 每条提案 ``text`` 非空、``relation`` 为合法枚举、``confidence`` ∈ [0, 1]。
    """

    proposals = _propose_resilient(real_hypothesis_llm)

    assert proposals, (
        "开药产出空提案列表——LLM 退化（一段实质章文 + EVIDENCE 节点应至少产一条假设）"
    )

    valid_relations = {r for r in HypothesisRelation}
    for i, p in enumerate(proposals):
        assert p.text and p.text.strip(), f"提案 {i} 的 text 为空"
        assert p.relation in valid_relations, (
            f"提案 {i} 的 relation={p.relation!r} 不在合法枚举 {valid_relations}"
        )
        assert 0.0 <= p.confidence <= 1.0, (
            f"提案 {i} 的 confidence={p.confidence} 越界 [0, 1]"
        )

"""真实 LLM 重写子智能体单调用测试：真调 ``QwenRewriteLlmClient.propose_rewrite``。

属「单调用每个子智能体」类（与 ``test_real_llm_parse.py`` 同形）——不经编排层 ``run_real_pipeline``
也不经 ``_guarded``，直接驱动重写 LLM seam（Writer 派生 full loop：draft→lint→audit→revise 一次）：
单触达段「培养目标与培养规格」章（含思政要求子节 + 一个 supported 假说 + 一条检索素材）→
真实 qwen-max 产带 ``[[source_id]]`` 标记的重写段。

折叠自原 ``scripts/smoke_rewrite.py``（marker + rubric 门）与 ``scripts/verify_langfuse_rewrite.py``
（langfuse GENERATION 落库门）——两脚本合一处 pytest，单一 CLI（pytest）、错误不忽略：
``propose_rewrite`` 抛错 / 空响应 / 缺标记 → 硬失败（``_guarded`` 兜底只在编排层，单调用不经之）。
rubric 阈值附近 LLM 非确定性抖动由有界重试吸收（非错误），与原 ``smoke_rewrite`` ``MAX_ATTEMPTS=3``
一致。需 ``DASHSCOPE_API_KEY`` + 网络，缺则整模块跳过。
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from typing import Any

import pytest
from _real_subagent_fixtures import (
    ARGUMENT,
    CITATION,
    ORIGINAL_CONTENT,
    PARAGRAPH_SUMMARY,
    PREV_PARAGRAPH_TEXT,
    SOURCE_ID,
    default_query_time_range,
    make_session_context,
)
from _rubric_helper import RUBRIC_THRESHOLD, grade_rewrite
from langchain_core.language_models import BaseChatModel
from langfuse import Langfuse, get_client, observe

from infra.llm_adapters import QwenRewriteLlmClient
from infra.llm_provider import build_qwen_chat_model
from infra.observability import build_langfuse_callback

_HAS_KEY = bool(os.environ.get("DASHSCOPE_API_KEY"))
pytestmark = [
    pytest.mark.real_llm,
    pytest.mark.skipif(not _HAS_KEY, reason="needs DASHSCOPE_API_KEY + network"),
]

MAX_ATTEMPTS = 3

# langfuse 落库门仅当 langfuse 真接入（凭证 + SDK）时才跑；缺则 skip 该子用例。
_LANGFUSE_CALLBACK = build_langfuse_callback()
_LANGFUSE_READY = _LANGFUSE_CALLBACK is not None


@pytest.fixture(scope="module")
def real_chat_model() -> Iterator[BaseChatModel]:
    """模块级共享 ``ChatOpenAI``（DashScope）；timeout=120 / max_tokens=8192 与解析层一致。"""

    model = build_qwen_chat_model(timeout=120.0, max_tokens=8192)
    yield model


@pytest.fixture(scope="module")
def real_rewrite_llm(real_chat_model: BaseChatModel) -> QwenRewriteLlmClient:
    """模块级共享重写 LLM 适配器（Writer 派生 full loop）。

    langfuse callbacks 经 ctor 透传（adapter 内 ``config={"callbacks": self._callbacks}``
    逐 invoke 透传到 ``@observe`` span）——与产线 ``run_real.py`` 注入同形。langfuse 未配置时
    ``callbacks=[]``，重写仍跑、只是不落 langfuse。
    """

    callbacks = [_LANGFUSE_CALLBACK] if _LANGFUSE_CALLBACK is not None else []
    return QwenRewriteLlmClient(real_chat_model, callbacks=callbacks)


def _propose_once(
    client: QwenRewriteLlmClient,
    chat: BaseChatModel,
    callbacks: list[Any],
) -> tuple[bool, float, str, str]:
    """单次 ``propose_rewrite`` + rubric 评分，返回 (marker_ok, score, reason, result)。

    抛错 / 空响应直接判该次失败（计入有界重试）；不吞异常——重试耗尽后由调用方硬失败。
    """

    try:
        result = client.propose_rewrite(
            paragraph_id="p0002",
            paragraph_summary=PARAGRAPH_SUMMARY,
            original_content=ORIGINAL_CONTENT,
            arguments=[ARGUMENT],
            citations=[CITATION],
            session_context=make_session_context(),
            query_time_range=default_query_time_range(),
            prev_paragraph_text=PREV_PARAGRAPH_TEXT,
        )
    except Exception as exc:  # noqa: BLE001 — 真跑异常计入失败 attempt、重试
        return False, 0.0, f"propose_rewrite 抛错：{type(exc).__name__}: {exc}", ""
    if not result:
        return False, 0.0, "adapter 选择不提议（空串）——LLM 未真接入 / 空响应", ""
    marker_ok = f"[[{SOURCE_ID}]]" in result
    score, reason = grade_rewrite(result, ORIGINAL_CONTENT, chat, callbacks=callbacks)
    return marker_ok, score, reason, result


def test_real_rewrite_produces_marker_and_rubric(
    real_rewrite_llm: QwenRewriteLlmClient,
    real_chat_model: BaseChatModel,
) -> None:
    """真实重写子智能体单调用：产 ``[[source_id]]`` 标记且风格 rubric ≥ 阈值。

    契约：
    1. ``propose_rewrite`` 不抛且产非空重写段（空 = LLM 未真接入 / 退化）。
    2. 重写段含 ``[[source_id]]`` 标记（标记纪律，迁移核心承诺）。
    3. 风格 rubric ≥ ``RUBRIC_THRESHOLD``（与同源段同一只手写）。
    rubric 阈值附近 LLM 抖动经 ``MAX_ATTEMPTS`` 有界重试吸收；标记缺失 / 抛错 / 空响应不重试免责，
    耗尽后硬失败（错误不被忽略）。
    """

    callbacks = [_LANGFUSE_CALLBACK] if _LANGFUSE_CALLBACK is not None else []
    best = (False, 0.0, "no attempt", "")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        marker_ok, score, reason, result = _propose_once(
            real_rewrite_llm, real_chat_model, callbacks
        )
        assert result, (
            f"attempt {attempt}/{MAX_ATTEMPTS}: {reason}——重写产出空（LLM 未真接入？）"
        )
        if score > best[1]:
            best = (marker_ok, score, reason, result)
        if marker_ok and score >= RUBRIC_THRESHOLD:
            return
        time.sleep(5.0)

    assert best[0], (
        f"{MAX_ATTEMPTS} 次尝试均缺 [[{SOURCE_ID}]] 标记（标记纪律破坏）"
    )
    raise AssertionError(
        f"{MAX_ATTEMPTS} 次尝试未达 rubric 门：best score={best[1]:.2f}"
        f"（阈值 {RUBRIC_THRESHOLD}）；reason={best[2]}"
    )


# --- langfuse GENERATION 落库门（折叠自 ``scripts/verify_langfuse_rewrite.py``） ---


def _find_generation(trace: object) -> object | None:
    """在 trace 的 observations 里找真 GENERATION（type=GENERATION 且带 model），取 input 用量最大者。

    ``propose_rewrite`` 一次跑 draft → audit（必要时 revise），每步都落一条 GENERATION；audit / revise
    的 input 远小于 draft（draft 含 ~15KB 风格指南 + system prompt）——取 input 最大者即锁定真实 draft。
    """

    obs: list[object] = list(getattr(trace, "observations", None) or [])
    gens: list[object] = [
        o
        for o in obs
        if str(getattr(o, "type", "") or "").upper() == "GENERATION"
        and getattr(o, "model", None)
    ]
    if not gens:
        gens = [o for o in obs if str(getattr(o, "type", "") or "").upper() == "GENERATION"]
    if not gens:
        return None
    return max(gens, key=lambda o: _usage_ints(o)[0])


def _usage_ints(o: object) -> tuple[int, int]:
    """从 generation 观测抽 (input_tokens, output_tokens)，兼容 dict/对象。"""

    usage = getattr(o, "usage", None) or getattr(o, "usage_details", None) or {}
    if isinstance(usage, dict):
        return int(usage.get("input", 0) or 0), int(usage.get("output", 0) or 0)
    return int(getattr(usage, "input", 0) or 0), int(getattr(usage, "output", 0) or 0)


@pytest.mark.skipif(not _LANGFUSE_READY, reason="needs LANGFUSE_* keys + langfuse SDK")
def test_real_rewrite_lands_langfuse_generation(
    real_rewrite_llm: QwenRewriteLlmClient,
) -> None:
    """真实重写子智能体单调用：langfuse 后端落 GENERATION 观测、带 model 与真实用量。

    折叠自 ``scripts/verify_langfuse_rewrite.py``——锁「promptfoo 绿但 langfuse 空」回归
    （``config={"callbacks":...}`` 透传 vs ``bind(callbacks=...)`` 失透传根因）。绿信号：
    trace 落库、内含 GENERATION、model=qwen-max、input>1000、output>0。红：trace 查不到 /
    无 generation / 无用量。抛错 / 空响应直接硬失败（错误不被忽略）。
    """

    model_expected = "qwen-max"
    trace_id_box: dict[str, str] = {}

    @observe(name="real-rewrite-langfuse")
    def _run() -> str | None:
        result = real_rewrite_llm.propose_rewrite(
            paragraph_id="p0002",
            paragraph_summary=PARAGRAPH_SUMMARY,
            original_content=ORIGINAL_CONTENT,
            arguments=[ARGUMENT],
            citations=[CITATION],
            session_context=make_session_context(),
            query_time_range=default_query_time_range(),
            prev_paragraph_text=PREV_PARAGRAPH_TEXT,
        )
        trace_id_box["id"] = get_client().get_current_trace_id() or ""
        return result

    result = _run()
    assert result, "propose_rewrite 产空重写段——LLM 未真接入 / 空响应"

    trace_id = trace_id_box.get("id", "")
    assert trace_id, "未取到 langfuse trace_id（observe 未生效 / callbacks 未透传）"

    # 强制导出，再轮询后端确认落库（langfuse 摄取异步；大 draft generation 落库较慢）。
    get_client().flush()
    query = Langfuse()  # 独立 REST 客户端，读同套 env
    trace = None
    for i in range(30):
        try:
            trace = query.api.trace.get(trace_id)
        except Exception as e:  # noqa: BLE001
            print(f"  查询 retry {i + 1}/30: {type(e).__name__}")
        if trace is not None:
            gen = _find_generation(trace)
            if gen is not None and _usage_ints(gen)[0] > 1000:
                break
        time.sleep(2)

    assert trace is not None, f"langfuse 后端查不到 trace {trace_id}（未真接入 / 未落库）"

    gen = _find_generation(trace)
    assert gen is not None, "trace 落库但无 GENERATION 观测（callbacks 未透传 / generation 未上报）"

    model = getattr(gen, "model", None)
    inp, outp = _usage_ints(gen)
    assert model == model_expected, f"generation.model={model!r} 期望 {model_expected!r}"
    assert inp > 1000, f"generation.input={inp} ≤ 1000（draft 应含 ~15KB 风格指南输入）"
    assert outp > 0, f"generation.output={outp} ≤ 0（无真实用量上报）"

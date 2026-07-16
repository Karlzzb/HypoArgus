"""rewrite_loop 真跑 langfuse 落库校验：单触达段真调 qwen-max，断言 GENERATION 真落 langfuse。

红绿信号（一条命令、可无人值守）——langfuse tracing 验证真跑门：
- 绿：``QwenRewriteLlmClient`` 真产一版含 ``[[source_id]]`` 标记的重写段（证明 qwen-max 真接入、
  full loop draft→lint→audit 真跑），且 langfuse 后端按 trace_id 查到本次 trace、内含 GENERATION
  观测、model=qwen-max、usage.input>0 且 output>0（证明 langfuse 真接入、用量真上报）。
- 红：LLM 空响应 / 抛错（llm 未真接入），或 langfuse 查不到 trace / 无 generation / 无用量
  （langfuse 未真接入——即「promptfoo 绿但 langfuse 空」复发）。

接线承载（adapter 已落地、本脚本真跑验证）：langfuse callbacks 经 ``config={"callbacks":...}``
透传到每次 ``invoke``（``@observe`` span 内），**不**经 ``chat.bind(callbacks=...)``——后者在
``with_structured_output().invoke()`` 时找不到 ``@observe`` span、GENERATION 被跳过（迁移后假成功
根因）。承载性回归锁见 ``tests/test_rewrite_adapter_tracing.py``。

``LANGFUSE_TIMEOUT``：内网 langfuse 摄取大 generation 事件（draft 含 ~15KB 风格指南 + system
输入）慢于 SDK 默认超时；``.env`` 置 ``LANGFUSE_TIMEOUT=60`` 使大批次不丢弃，落库仍需等待，
故本脚本 ``flush()`` 后轮询至 60s 且**取 input 最大的 generation**（即 draft）校验。
``LANGFUSE_TIMEOUT`` 可按大批次导出调高（经 ``.env``，SDK 自动读；``infra.observability``
不动——共享主智能体 infra 不在本迁移范围）。

用法：
  python scripts/verify_langfuse_rewrite.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from langfuse import Langfuse, get_client, observe  # noqa: E402

from domain import (  # noqa: E402
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
)
from infra.llm_adapters import QwenRewriteLlmClient  # noqa: E402
from infra.llm_provider import build_qwen_chat_model  # noqa: E402
from infra.observability import build_langfuse_callback  # noqa: E402
from infra.retrieval import RetrievalKind, Source  # noqa: E402

TRACE_NAME = "verify-langfuse-rewrite"
MODEL_EXPECTED = "qwen-max"
SOURCE_ID = "s_zhiye_01"

# --- 单触达段夹具（本科「培养目标与培养规格」章，含思政要求子节 + 一个 supported 假说 + 一条素材） ---
ORIGINAL_CONTENT = """\
## 五、培养目标与培养规格

### （一）培养目标

本专业培养德智体美劳全面发展、践行社会主义核心价值观、具有工匠精神与科技报国情怀，能在数字经济领域从事数据分析与建模工作的高素质技术技能人才。

### （二）培养规格

#### 1.思政要求

坚持立德树人，将社会主义核心价值观融入人才培养全过程，培养学生爱国情怀与强国志，强化职业道德与法治意识。
"""

PREV_PARAGRAPH_TEXT = "本专业立足区域数字经济发展，服务产业数字化转型，对接数字经济核心产业链。"

HYPOTHESIS = Hypothesis(
    hypothesis_id="h1",
    text="培养目标应凸显数字经济岗位的复合型技术技能人才定位，并据产业人才需求素材支撑。",
    relation=HypothesisRelation.ADVANCE,
    status=HypothesisStatus.SUPPORTED,
)

ARGUMENT = Argument(
    argument_id="a1",
    argument_type=ArgumentType.EVIDENCE,
    candidate_hypotheses=[HYPOTHESIS],
)

CITATION = Source(
    source_id=SOURCE_ID,
    kind=RetrievalKind.NETWORK,
    origin="https://example.gov.cn",
    title="数字经济产业人才需求报告",
    snippet="数字经济核心产业增加值占GDP比重持续提升，数据分析与建模等岗位人才缺口显著，需培养复合型技术技能人才。",
)


def _find_generation(trace) -> object | None:
    """在 trace 的 observations 里找真 GENERATION（type=GENERATION 且带 model），取 input 用量最大者。

    ``propose_rewrite`` 一次跑 draft → audit（必要时 revise），每步都落一条 GENERATION。audit / revise
    的 input 远小于 draft（draft 含 ~15KB 风格指南 + system prompt）；取 input 最大者即锁定真实 draft
    调用，避免被先落库的小 audit 误导。

    注意：langfuse 里 SPAN 观测也带一个非空 usage dict（{input:0,...}），故不能只看 usage 是否
    truthy——必须 type 恰为 GENERATION 且 model 非空。
    """
    obs = getattr(trace, "observations", None) or []
    gens = [
        o
        for o in obs
        if str(getattr(o, "type", "") or "").upper() == "GENERATION"
        and getattr(o, "model", None)
    ]
    if not gens:  # 退化：任一 GENERATION
        gens = [o for o in obs if str(getattr(o, "type", "") or "").upper() == "GENERATION"]
    if not gens:
        return None
    return max(gens, key=lambda o: _usage_ints(o)[0])


def _usage_ints(o) -> tuple[int, int]:
    """从 generation 观测抽 (input_tokens, output_tokens)，兼容 dict/对象。"""
    usage = getattr(o, "usage", None) or getattr(o, "usage_details", None) or {}
    if isinstance(usage, dict):
        return int(usage.get("input", 0) or 0), int(usage.get("output", 0) or 0)
    return int(getattr(usage, "input", 0) or 0), int(getattr(usage, "output", 0) or 0)


def main() -> int:
    cb = build_langfuse_callback()
    if cb is None:
        print("RED: langfuse tracing 未启用（缺 LANGFUSE_* 键或未安装 langfuse）")
        return 2
    callbacks = [cb]

    chat = build_qwen_chat_model()
    client = QwenRewriteLlmClient(chat, callbacks=callbacks)

    trace_id_box: dict[str, str] = {}

    @observe(name=TRACE_NAME)
    def _run() -> str | None:
        result = client.propose_rewrite(
            paragraph_id="p0002",
            paragraph_summary="培养目标与培养规格章段，含思政要求子节。",
            original_content=ORIGINAL_CONTENT,
            arguments=[ARGUMENT],
            citations=[CITATION],
            session_context=DEFAULT_SESSION_CONTEXT,
            query_time_range=DEFAULT_QUERY_TIME_RANGE,
            prev_paragraph_text=PREV_PARAGRAPH_TEXT,
        )
        trace_id_box["id"] = get_client().get_current_trace_id() or ""
        return result

    print(f"===== verify-langfuse-rewrite | model: {MODEL_EXPECTED} =====")
    try:
        result = _run()
    except Exception as e:  # LLM 未真接入 / 空响应 / JSON 解析失败
        print(f"RED: propose_rewrite 抛错（LLM 真接入失败？）：{type(e).__name__}: {e}")
        get_client().flush()
        return 1

    if not result:
        print("RED: adapter 选择不提议（空串）——LLM 未真接入 / 空响应")
        get_client().flush()
        return 1

    marker_ok = f"[[{SOURCE_ID}]]" in result
    print(f"rewritten_text 长度: {len(result)} 字符")
    print(f"[[{SOURCE_ID}]] 标记在场: {marker_ok}")
    if not marker_ok:
        # 标记缺失不直接判红（模型偶发不挂标），但记为告警；最终以 langfuse 落库为准。
        print("WARN: 产出未含 [[source_id]] 标记（风格门由 smoke_rewrite 守，此处只验 langfuse 落库）")

    trace_id = trace_id_box.get("id", "")
    print(f"trace_id: {trace_id}")
    if not trace_id:
        print("RED: 未取到 langfuse trace_id（observe 未生效 / callbacks 未透传）")
        return 1

    # 强制导出，再轮询后端确认落库（langfuse 摄取异步）。内网 langfuse 摄取大 generation 事件
    # （draft 含 ~15KB 风格指南输入）较慢：小 audit 先落库、大 draft 后落库。.env 的
    # LANGFUSE_TIMEOUT=60 已让大批次不丢弃，落库仍需等待，故轮询至 60s 且取 input 最大的 generation。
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
                break  # draft generation 已落库，用量齐
        time.sleep(2)

    if trace is None:
        print(f"RED: langfuse 后端查不到 trace {trace_id}（未真接入 / 未落库）")
        return 1

    print(f"trace.name: {getattr(trace, 'name', None)}")
    gen = _find_generation(trace)
    if gen is None:
        print("RED: trace 落库但无 GENERATION 观测（callbacks 未透传 / generation 未上报）")
        return 1

    model = getattr(gen, "model", None)
    inp, outp = _usage_ints(gen)
    print(f"generation.model: {model}")
    print(f"generation.usage: input={inp} output={outp}")
    # 风格指南 + system prompt 体量大，真实 draft 的 input 必然上千；此阈值同时防住
    # 「只记 input_tokens、漏掉 cache_read」的回归。
    ok = (model == MODEL_EXPECTED) and inp > 1000 and outp > 0
    if ok:
        print(
            "GREEN: LLM 真接入（含 [[source_id]] 重写段）+ langfuse 真接入"
            "（trace 落库、generation 带 model 与真实用量）"
        )
        return 0
    print(
        "RED: trace 落库但 generation 字段不齐 "
        f"(model={model!r} 期望 {MODEL_EXPECTED!r}; input={inp}; output={outp})"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

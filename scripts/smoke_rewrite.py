"""rewrite_loop 真跑 smoke：单触达段真调 qwen-max，验风格 rubric ≥0.7 + ``[[source_id]]`` 标记落地。

参照 Writer ``scripts/smoke_writer.py`` 之形（单章真跑 + rubric），但逐段：内联构造一段
「培养目标与培养规格」章段（本科、含思政要求子节、一个 SUPPORTED 假说、一条检索素材），
经真实 ``QwenRewriteLlmClient``（Writer 派生 full loop：draft→lint→audit→revise一次）产出
带 ``[[source_id]]`` 标记的重写段，再 ``grade_rewrite`` 按 style 维度打分。

退出码 0 iff 产出含 ``[[source_id]]`` 标记且 rubric ≥0.7（阈值附近 flaky 重试，不计回归）。
langfuse callbacks 经 ``config={"callbacks":...}`` 透传（``@observe`` span 内）——真跑 generation
落当前 trace（落库验证留 S6）。

用法：
  python scripts/smoke_rewrite.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))  # 供 ``from scripts.assert_rubric_rewrite import ...`` 解析

from langfuse import observe  # noqa: E402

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
from scripts.assert_rubric_rewrite import RUBRIC_THRESHOLD, grade_rewrite  # noqa: E402

MAX_ATTEMPTS = 3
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


def main() -> int:
    chat = build_qwen_chat_model()
    cb = build_langfuse_callback()
    callbacks = [cb] if cb is not None else []
    client = QwenRewriteLlmClient(chat, callbacks=callbacks)

    @observe(name="smoke-rewrite")
    def run_once() -> tuple[bool, float, str, str]:
        try:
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
        except Exception as exc:  # noqa: BLE001 — 真跑异常计入失败 attempt、重试
            return False, 0.0, f"propose_rewrite 抛错：{type(exc).__name__}: {exc}", ""
        if not result:
            return False, 0.0, "adapter 选择不提议（空串）", ""
        marker_ok = f"[[{SOURCE_ID}]]" in result
        score, reason = grade_rewrite(
            result, ORIGINAL_CONTENT, chat, callbacks=callbacks
        )
        return marker_ok, score, reason, result

    best = (False, 0.0, "no attempt", "")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        marker_ok, score, reason, result = run_once()
        print(f"===== attempt {attempt}/{MAX_ATTEMPTS} =====")
        print(f"===== marker [[{SOURCE_ID}]] present: {marker_ok} =====")
        print(f"===== rubric score: {score:.2f} (>= {RUBRIC_THRESHOLD}) =====")
        print(f"===== rubric reason: {reason} =====")
        print("===== rewritten_text =====")
        print(result or "(empty)")
        if marker_ok and score >= RUBRIC_THRESHOLD:
            return 0
        if score > best[1]:
            best = (marker_ok, score, reason, result)

    print(
        f"\n[SMOKE FAIL] {MAX_ATTEMPTS} 次尝试未达门：marker={best[0]}、"
        f"best rubric={best[1]:.2f}（阈值 {RUBRIC_THRESHOLD}）"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

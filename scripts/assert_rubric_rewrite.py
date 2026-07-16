"""rewrite 单段真跑 rubric 评分（从 Writer ``assert_rubric.py`` 移植，段级适配）。

rubric 是**风格一致性**评审（非内容忠实度）：给定「同源参照」（段原文 ``original_content``）
与「待评段」（adapter 重写产出），判断待评段是否与原文**同一只手写的**——关注风格维度，
**不**比内容是否逐字相同（具体岗位/课程/学分/证书等来自原文与检索素材，与原文不同是正常的）。

阈值 ``RUBRIC_THRESHOLD = 0.7``；``grade_rewrite`` 经 ``with_structured_output(RubricEnvelope)``
绑定、``config={"callbacks":...}`` 透传 langfuse（``@observe`` span 内），返回 ``(score, reason)``。
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from langfuse import observe  # noqa: E402

RUBRIC_THRESHOLD = 0.7


class RubricEnvelope(BaseModel):
    """flat 判分信封（适配 function-calling 对象 schema）。"""

    score: float
    reason: str = ""


RUBRIC_SYSTEM = """\
你是教务公文**风格**一致性评审（非内容忠实度）。给定「同源参照段」与「待评重写段」，判断待评段
是否与同源段**同一只手写的**——关注风格维度，**不**比内容是否逐字相同（岗位/课程/学分/证书等
具体内容来自原文与检索素材，与参照不同是正常的，不得据此扣分）。按下列维度打 0~1 总分：
1. 公文语感：第三人称/无主语祈使，无讲客体（无「我们」「上一章讲到」「接下来」等口语过渡）。
2. 段内结构：忠实于同源段既有的章型结构——原文是表则保表、是密集长段则保密集长段、是子节序号
   则保序号；不得把长段拆成无序 bullet、亦不得把表压成散文。本科培养规格四分（思政独立）/高职
   三分（思政并入素质）。
3. 术语与子风格：本科/高职学制措辞按层次；「职业面向」作大章权威词；不串层次术语。
4. 意识形态归位：政治理论逐字串精确复现、归位正确；不串域。
5. 承上启下：若待评段开头衔接上一段，用公文风格（「本专业…」「根据…」）而非讲客体。
6. 句式语感：行政公文长句、密集表述、boilerplate 句式与同源段同味。
**重要**：只要上述风格维度一致即高分；具体岗位名/课程名/学分数字/证书名与参照不同**不扣分**
（它们由原文与检索素材决定，非风格）。仅当风格维度偏离（讲客体、结构漂移到 bullet、缺思政归位、
语感口语化）才扣分。按提供的结构化 schema 填 ``score``（0.0~1.0）与 ``reason``（一句话）字段。
"""


@observe(name="smoke-rewrite-rubric")
def grade_rewrite(
    output: str,
    reference: str,
    chat_model: BaseChatModel,
    *,
    callbacks: list | None = None,
) -> tuple[float, str]:
    """调 LLM 对 output vs reference 按 style 维度打分，返回 (score, reason)。

    rubric 是判分型调用，thinking 恒关（``build_qwen_chat_model`` factory 无 thinking 旋钮）；
    结构化输出绑定保证总能拿到 typed ``RubricEnvelope``。``callbacks`` 经 ``config={"callbacks":...}``
    透传到 invoke——rubric generation 作为子观测落 rewrite trace（与 draft/audit/revise 同 trace）。
    """

    chain = chat_model.with_structured_output(RubricEnvelope, method="function_calling")
    user = (
        "### 风格指南维度\n见 system prompt 维度列表。\n\n"
        f"### 同源参照段（原文，同源语料）\n{reference}\n\n"
        f"### 待评重写段（adapter 产出）\n{output}\n\n"
        "请按维度打分，按结构化 schema 填 score 与 reason。"
    )
    env = chain.invoke(
        [SystemMessage(content=RUBRIC_SYSTEM), HumanMessage(content=user)],
        config={"callbacks": callbacks or []},
    )
    return float(env.score), str(env.reason).strip()

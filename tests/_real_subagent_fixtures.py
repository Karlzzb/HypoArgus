"""real_llm 子智能体单调用测试共用夹具。

把原先在 ``scripts/smoke_rewrite.py`` / ``verify_langfuse_rewrite.py`` 里逐字重复的内联
「培养目标与培养规格」章段 + ``HYPOTHESIS`` / ``ARGUMENT`` / ``CITATION`` 常量收拢至此一处，
并补 judgment / retrieval 单调用所需的 ``argument_tree`` / ``hypotheses`` / ``citations`` /
``paragraph_list`` 构造器。各子智能体单调用测试 import 此模块取夹具，避免漂移。

非测试模块（``_`` 前缀、无 ``test_`` 前缀）→ pytest 不收集；与 ``real_papers.py`` 同一 sys.path
机制（``tests/`` 在 rootdir 上）。
"""

from __future__ import annotations

from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    Argument,
    ArgumentType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)
from infra.retrieval import RetrievalKind, Source

SOURCE_ID = "s_zhiye_01"
PARAGRAPH_ID = "p0002"
ARGUMENT_ID = "a1"
HYPOTHESIS_ID = "h1"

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

PARAGRAPH_SUMMARY = "培养目标与培养规格章段，含思政要求子节。"

HYPOTHESIS = Hypothesis(
    hypothesis_id=HYPOTHESIS_ID,
    text="培养目标应凸显数字经济岗位的复合型技术技能人才定位，并据产业人才需求素材支撑。",
    relation=HypothesisRelation.ADVANCE,
    status=HypothesisStatus.SUPPORTED,
)

ARGUMENT = Argument(
    argument_id=ARGUMENT_ID,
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


def make_paragraph_list() -> list[ParagraphRecord]:
    """单段 paragraph_list：``p0002`` 拥有 ``a1`` 节点、原文与摘要就位。

    供 judgment / retrieval 单调用（二者读 ``paragraph_list`` 取段原文与 argument_tree_ids）。
    """

    return [
        ParagraphRecord(
            paragraph_id=PARAGRAPH_ID,
            summary=PARAGRAPH_SUMMARY,
            original_content=ORIGINAL_CONTENT,
            argument_tree_ids=[ARGUMENT_ID],
        )
    ]


def make_argument_tree() -> list[Argument]:
    """单节点 argument_tree（``a1`` EVIDENCE，挂 ``h1`` 假说）。"""

    return [ARGUMENT.model_copy(deep=True)]


def make_hypotheses() -> dict[str, list[Hypothesis]]:
    """``argument_id → [Hypothesis]`` 映射（``a1 → [h1]``）。"""

    return {ARGUMENT_ID: [HYPOTHESIS.model_copy(deep=True)]}


def make_citations() -> dict[str, list[Source]]:
    """``argument_id → [Source]`` 映射（``a1 → [s_zhiye_01]``）——judgment 取证输入。"""

    return {ARGUMENT_ID: [CITATION.model_copy(deep=True)]}


def make_session_context(session_id: str = "real-subagent-e2e") -> SessionContext:
    """固定 ``SessionContext``（非 ``DEFAULT_SESSION_CONTEXT`` 的空 session_id）。

    retrieval payload 用 ``session_context.session_id`` 作 ``request_id``；固定非空便于 langfuse
    / 日志对齐。``current_time`` 沿用默认桩（可测可复现，非 ``datetime.now()``）。
    """

    return SessionContext(
        session_id=session_id,
        user_id=session_id,
        current_time=DEFAULT_SESSION_CONTEXT.current_time,
        user_prompt="",
    )


def default_query_time_range() -> TimeRange:
    """贯穿背景的默认查询时间窗（与产线 ``parse+partition`` 注入同桩值）。"""

    return DEFAULT_QUERY_TIME_RANGE

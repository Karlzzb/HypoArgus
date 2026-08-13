"""新架构数据结构:EditPoint 判别联合、ArithmeticClaim、段落级判断结果(issue #22 / #34)。

这些 TypedDict 定义为 paragraph planner 架构的核心数据结构,替代 hypothesis-driven 架构。
见 issue #21 PRD 的 §2 数据结构。

issue #34:EditPoint 以 ``edit_class`` 为 discriminator 拆为判别联合
(:class:`KeepPoint` / :class:`EditorialPoint` / :class:`RetrievalPoint`),
让非法状态在类型层不可表示——KEEP 点类型上没有 original_anchor / rewrite_instruction /
retrieval_query / 推理字段,想填都填不了;EDITORIAL / RETRIEVAL_AUGMENTED 的必填字段
在类型层必填。
"""

from __future__ import annotations

from typing import Literal, TypedDict


class KeepPoint(TypedDict):
    """KEEP 改写点:段落保持原文不变(issue #34)。

    类型层面不携带 original_anchor / rewrite_instruction / retrieval_query /
    推理字段——KEEP 不产生任何局部定位依据。credibility_judge 把 KEEP 改判
    REWRITE 时语义为「整段改写」,不再有局部定位依据。
    """

    paragraph_id: str
    edit_class: Literal["KEEP"]
    scope_description: str


class EditorialPoint(TypedDict):
    """EDITORIAL 改写点:纯文字编辑,不依赖外部资料(issue #34)。

    original_anchor / rewrite_instruction / advantages / disadvantages /
    rewrite_direction 均为必填——adapter 归一化时缺失即丢弃该改写点。
    """

    paragraph_id: str
    edit_class: Literal["EDITORIAL"]
    original_anchor: str
    scope_description: str
    rewrite_instruction: str
    # hitl2 展示字段(planner 输出,不持久化到最终结果)
    advantages: str
    disadvantages: str
    rewrite_direction: str


class RetrievalPoint(TypedDict):
    """RETRIEVAL_AUGMENTED 改写点:需检索外部资料佐证或修正(issue #34)。

    original_anchor / retrieval_query / advantages / disadvantages /
    retrieval_direction 均为必填——adapter 归一化时缺失即丢弃该改写点。
    """

    paragraph_id: str
    edit_class: Literal["RETRIEVAL_AUGMENTED"]
    original_anchor: str
    scope_description: str
    retrieval_query: str
    # hitl2 展示字段(planner 输出,不持久化到最终结果)
    advantages: str
    disadvantages: str
    retrieval_direction: str


# 判别联合:以 edit_class 为 discriminator。消费方按 edit_class 收窄后,
# 字段访问在类型层就是精确的(KEEP 点访问 original_anchor 直接过不了 mypy)。
EditPoint = KeepPoint | EditorialPoint | RetrievalPoint


class ArithmeticClaim(TypedDict, total=False):
    """planner 上报的疑似算术声明(issue #34 根因三:算术权责倒置)。

    LLM 负责发现(recall 强),确定性代码负责裁决(解析数字、重算、判
    CONSISTENT/INCONSISTENT,见
    :func:`agents.verification.internal_arithmetic_check.check_internal_arithmetic`)。

    ``total=False`` 是 wire 宽进严出设计:LLM 输出不可信,声明的可选组合
    (合计/占比至少其一、占比须有分母)由 adapter 归一化层
    (:func:`infra.llm_adapters._normalize_arithmetic_claim_rows`)强制——
    通过归一化的声明保证 ``paragraph_id`` / ``items``(≥1) / ``source_excerpt``
    非空,且 ``claimed_total`` 与 ``claimed_share`` 至少其一。
    裁决侧 :func:`agents.verification.internal_calculator.adjudicate_suspected_claim`
    对字段缺失再行防御(``claim.get``),坏数据不向下传。

    字段:
        paragraph_id: 所属段落 ID
        items: 分项数值的原文片段列表(每段含一个数字)
        claimed_total: 文内声称的合计原文片段(无合计声称时为 None)
        claimed_share: 文内声称的占比原文片段(无占比声称时为 None)
        share_basis: 占比分母的原文片段(有占比声称时必填,否则为 None)
        source_excerpt: 该声明出处的原文片段
    """

    paragraph_id: str
    items: list[str]
    claimed_total: str | None
    claimed_share: str | None
    share_basis: str | None
    source_excerpt: str


class ParagraphPlanResult(TypedDict):
    """paragraph_planner 对单个段落的输出(issue #34):改写点 + 疑似算术声明。"""

    edit_points: list[EditPoint]
    suspected_arithmetic_claims: list[ArithmeticClaim]


class ParagraphPlans(TypedDict):
    """paragraph_planner 节点级输出:两个 channel 的内容(issue #34)。"""

    edit_points: dict[str, list[EditPoint]]
    suspected_arithmetic_claims: dict[str, list[ArithmeticClaim]]


class EditPointJudgment(TypedDict, total=False):
    """单个 edit_point 的质量判断结果(issue #22)。

    credibility_judge 节点对每个 edit_point 的判断输出。

    字段:
        edit_point_index: 对应 paragraph_edit_points[paragraph_id][index]
        citation_quality: 检索结果质量(EDITORIAL 时为 None)
        rewrite_signal: 是否应该改写(KEEP 保持原文 / REWRITE 执行改写)
        rewrite_reason: 判断理由
        refined_rewrite_instruction: 精炼后的改写指令(只对 RETRIEVAL_AUGMENTED + REWRITE 非空)
    """

    edit_point_index: int
    citation_quality: Literal["sufficient", "insufficient", "irrelevant"] | None
    rewrite_signal: Literal["KEEP", "REWRITE"]
    rewrite_reason: str
    refined_rewrite_instruction: str | None


class ParagraphCredibilityJudgment(TypedDict):
    """段落级可信度判断结果(issue #22)。

    credibility_judge 节点的输出单元,包含段落整体可信度判断和每个 edit_point 的判断。

    字段:
        paragraph_id: 段落 ID
        paragraph_credibility: 段落整体可信度评级
        edit_point_judgments: 该段落所有 edit_point 的判断列表
    """

    paragraph_id: str
    paragraph_credibility: Literal["credible", "doubtful", "error"]
    edit_point_judgments: list[EditPointJudgment]

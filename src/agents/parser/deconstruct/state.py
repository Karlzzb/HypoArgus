"""论证树 schema 与解构 Agent 状态。

节点输出契约遵循 ADR-0014：node_id / node_type(6类) / content / text_anchor /
parent_id / children_ids / depth(1-3) / chunk_id(align 回填)。
"""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from .scoring import keep_best


class NodeType(StrEnum):
    """核心逻辑节点 + 影子节点。与 CONTEXT.md / PRD 对齐。"""

    MAIN_CLAIM = "main_claim"
    SUB_CLAIM = "sub_claim"
    EVIDENCE = "evidence"
    NUMERIC_EVIDENCE = "numeric_evidence"
    QUALIFICATION = "qualification"
    BACKGROUND = "background"  # 影子
    EVALUATION = "evaluation"  # 影子


class ArgumentStatus(StrEnum):
    """节点状态机（STATE.md §2.2 / ADR-0011）。

    全状态机：unverified → pending_verification → (credible|doubtful|error) →
    adopted → corrected；invalid 由 impact 对上层论点单独判定。
    本模块（partition+parse）只设起点 unverified；后续推进全在下游模块
    （verify/impact/hitl2/writeback）。
    """

    UNVERIFIED = "unverified"                  # parse 建树即此态（本模块唯一写入）
    PENDING_VERIFICATION = "pending_verification"  # 下游：verify 进入
    CREDIBLE = "credible"                      # 下游：verify 终判
    DOUBTFUL = "doubtful"                      # 下游：verify 终判
    ERROR = "error"                            # 下游：verify 终判
    INVALID = "invalid"                        # 下游：impact 判上层
    ADOPTED = "adopted"                        # 下游：hitl2 采纳
    CORRECTED = "corrected"                    # 下游：writeback 成功


class ArgumentationNode(BaseModel):
    node_id: str = Field(description="全局唯一节点 id，如 node_001")
    node_type: NodeType
    content: str = Field(description="节点自身的论点/论据原话（一句/一小段，非整篇）")
    numeric_value: float | None = Field(
        default=None,
        description="仅 numeric_evidence 节点填：论据的具体数值（如 38.0、50.0、18.18）。"
        "其他类型一律 null",
    )
    text_anchor: str = Field(
        description="该节点在原文中对应的片段，用于 chunk↔节点对齐（LLM 提示，repair_anchors 会修成原文逐字切片）"
    )
    parent_id: str | None = Field(default=None, description="父节点 id；根为 null")
    children_ids: list[str] = Field(default_factory=list)
    depth: int = Field(ge=1, le=3, description="1=主论点 2=分论点 3=论据；qualification 挂 claim 不计层级")
    status: ArgumentStatus = Field(
        default=ArgumentStatus.UNVERIFIED,
        description="节点状态（STATE.md §2.2）。本模块只设 unverified 起点；代码控制，LLM 无权填",
    )
    paragraph_id: str | None = Field(
        default=None,
        description="段落ID（= chunk_id）。align 后回填，指向 chunks 里的原文段。下游通过此字段直接查原文",
    )
    argument_weight: int = Field(
        default=0, ge=0, le=100,
        description="论证权重 0-100（ADR-0013）。parse 按 rubric 提议→代码 clamp；影子节点(background/evaluation)恒 0。下游影响传导用它算剩余支撑率",
    )
    # chunk_id 不在此模型：它由 align 节点每轮回填到 alignment 映射里，
    # 树结构（content/text_anchor/parent/depth/status）在 loop 内保持不变。


class ArgumentationTree(BaseModel):
    nodes: list[ArgumentationNode]


class AlignmentResult(BaseModel):
    """align 节点的结构化输出：node_id → chunk_id。"""

    mapping: dict[str, str] = Field(
        default_factory=dict,
        description="node_id -> chunk_id 字符串（直接填清单里出现的 id，如 '0'/'3'，不要包成对象）",
    )


class ChunkScores(BaseModel):
    """一次 LLM 调用评完所有 chunk：每段深度分 + 每相邻段重合度分（只给分数，不解释，控输出量）。

    扁平 ``list[int]``（按段序 / 对序）——qwen-turbo 的 function-calling structured-output
    不填嵌套 ``list-of-object``（尤其含 ``pair: list[int]`` 的对象），稳定返空信封；
    扁平后稳定填满（实测 depth/overlap 计数正确）。分数按序排列：``depth[i]`` 为第 i 段
    深度、``overlap[i]`` 为第 i 对相邻段重合度。
    """

    depth: list[int] = Field(default_factory=list, description="每段语义深度分 1-10，按段序")
    overlap: list[int] = Field(default_factory=list, description="每对相邻段语义重合度 0-10，按对序")


class ParagraphSummaryItem(BaseModel):
    """段落总结项（paragraph_summaries 的结构化输出元素）。"""

    chunk_id: str
    summary: str = Field(description="该段落的总结")


class ParagraphSummaries(BaseModel):
    """段落总结的结构化输出：每个 chunk 一条总结。"""

    summaries: list[ParagraphSummaryItem]


class QueryTimeRange(BaseModel):
    """文档内容里提到的时间范围（论据/资料/事件的日期）。"""

    start_time: str = Field(description="内容里最早提到的时间节点，格式 YYYY-MM-DD")
    end_time: str = Field(description="内容里最晚提到的时间节点，格式 YYYY-MM-DD")


class DeconstructState(TypedDict, total=False):
    """解构 Agent 的 state channel。

    - tree / doc_text：parse_tree 建一次，loop 内不重生（评价基准固定）。
    - chunks / alignment：每轮覆盖（当前轮的 Bisheng 产物与对齐）。
    - best：best-so-far 候选，经 keep_best reducer 取复合分更优者（ADR-0014「提交不回退」）。
    - iter / started_at / status：loop 控制与诚实降级。
    """

    doc_path: str
    doc_text: str
    argument_tree: ArgumentationTree
    query_time_range: dict  # {start_time, end_time}，文档内容里提到的时间范围（YYYY-MM-DD）
    paragraph_summaries: dict  # {chunk_id: 段落总结}，segment_node 产出，给下游 hypothesis_propose/rewrite_loop

    chunks: list[dict]  # [{chunk_id, text, ...}] 当前轮
    alignment: dict  # node_id -> chunk_id 当前轮
    presigned: str  # Bisheng 上传后的预签名 URL，跨轮复用（避免每轮重复上传）
    params: dict  # 当前轮切分参数

    best: Annotated[dict, keep_best]  # best-so-far {chunks, alignment, score, params}
    iter: int
    params: dict  # 当前轮切分参数（自适应：由上轮 evaluate 规划）
    tried: list  # 已试过的参数指纹(param_key)，去重防震荡
    last_score: dict  # 上一轮 score（供 next_params 算 delta 趋势；末写覆盖、无 reducer）
    status: str  # "ok" | "capped"
    started_at: float

    original_paragraphs: list[dict]  # post_process 输出的逻辑段（= 只读原文段落表）

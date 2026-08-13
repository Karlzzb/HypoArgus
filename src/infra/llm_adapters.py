"""真实 LLM adapter：四个 LLM seam 的第二 adapter（DashScope / qwen-max 等 OpenAI-compatible）。

contract 层（``LlmClient`` / ``HypothesisLlmClient`` / ``JudgmentLlmClient`` / ``RewriteLlmClient`` Protocol）
provider-free；本模块把注入的 :class:`langchain_core.language_models.BaseChatModel` 经
``with_structured_output`` 绑到各 seam 的结构化输出契约（DEVELOPMENT.md §11）。

设计要点：

- **provider 无关**：构造器收任意 ``BaseChatModel``（DashScope / OpenAI / 自建网关 / 测试 fake）。
- **懒构建**：结构化链在首次 invoke 时才绑定，不在构造期触碰 provider 特性——故测试用 fake
  不会在构造期炸；真实 provider 在首次调用时绑定。
- 四个 seam 的 contract schema 均为扁平 BaseModel（``ParseResult`` / ``_ProposalsEnvelope``
  / ``JudgmentResult`` / ``RewriteDraftEnvelope``、无判别联合 ``oneOf``）。hypothesis / judgment /
  rewrite 三 seam 直接用 contract schema 经 ``with_structured_output`` 绑定；**parse 拆两阶段**
  ——绑内部信封 ``_ParseTreeEnvelope``（proposals-only）+ ``_SummariesEnvelope``（按 8 段分块的
  ``ParagraphSummary``），再折成 ``ParseResult``（P-01：单绑定下大论文摘要被系统性少填）。
- 任何结构化失败（LLM 抛、schema 非法、provider 不支持 method）由各 stage 的 ``_guarded``
  兜底（单向向前、就地降级，见 DEVELOPMENT.md §5）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, ClassVar, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, RootModel, create_model, model_validator

from agents.hypothesis import HypothesisProposal
from agents.hypothesis.contract import BOUNDED_UNRESOLVED_OWNER_REPAIR
from agents.hypothesis.table_checks import TABLE_DIAGNOSTIC_GENERATION_METHOD
from agents.judgment import JudgmentResult
from agents.parser import (
    WEIGHT_RUBRIC,
    ParagraphSummary,
    ParagraphView,
    ParsedNodeProposal,
    ParseResult,
)
from agents.rewrite_loop.contract import (
    JudgmentActionExecutionEnvelope,
    ParagraphRewritePlan,
    RewritePlanEnvelope,
    RewriteRepairRequest,
    RewriteWriteEnvelope,
)
from agents.rewrite_loop.loop import (
    AuditEnvelope,
    RewriteDraftEnvelope,
    RewriteLoopInput,
    run_rewrite_full_loop,
)
from agents.rewrite_loop.quality import normalize_for_comparison
from agents.rewrite_loop.style_linter import STYLE_GUIDE_PATH, Violation
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSourceConfidence,
    Argument,
    ArgumentType,
    ClaimType,
    EvidenceClaim,
    EvidenceClaimAdmission,
    EvidenceOutcome,
    Hypothesis,
    HypothesisAuthorityPolicy,
    HypothesisProblemAtom,
    HypothesisQueryPlan,
    HypothesisRelation,
    HypothesisScope,
    HypothesisVerificationRoute,
    ParagraphJudgmentAction,
    ParagraphJudgmentDecision,
    ParagraphJudgmentDecisionKind,
    ParagraphJudgmentDiagnosis,
    ParagraphJudgmentItemDecision,
    ParagraphJudgmentItemOrigin,
    ParagraphJudgmentRewritePlan,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    RewriteActionType,
    SearchRewriteDecision,
    SearchRewriteType,
    SemanticPatchEnvelope,
    SessionContext,
    TimeRange,
)
from infra.retrieval import Source

logger = logging.getLogger(__name__)

_REWRITE_RATE_LIMIT_LOCK = threading.Lock()
_REWRITE_RATE_LIMIT_UNTIL = 0.0


def _is_rate_limit_error(exc: BaseException) -> bool:
    value = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in value
        for marker in (
            "ratelimit",
            "rate limit",
            "429",
            "insufficient_quota",
            "token-limit",
            "tokens per minute",
            "tpm",
        )
    )


def _mark_rewrite_rate_limit() -> None:
    global _REWRITE_RATE_LIMIT_UNTIL
    delay = max(
        1.0,
        float(os.environ.get("HYPOARGUS_REWRITE_429_BACKOFF_SECONDS", "8")),
    )
    with _REWRITE_RATE_LIMIT_LOCK:
        _REWRITE_RATE_LIMIT_UNTIL = max(
            _REWRITE_RATE_LIMIT_UNTIL,
            time.monotonic() + delay,
        )


def _wait_for_rewrite_rate_limit_window() -> None:
    with _REWRITE_RATE_LIMIT_LOCK:
        remaining = _REWRITE_RATE_LIMIT_UNTIL - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)

__all__ = [
    "QwenParseLlmClient",
    "QwenHypothesisLlmClient",
    "QwenJudgmentLlmClient",
    "QwenRewriteLlmClient",
    "QwenParagraphRewriteLlmClient",
    "QwenSearchRewriteJudgmentLlmClient",
    "QwenParagraphJudgmentLlmClient",
    "build_paragraph_judgment_prompt",
    "paragraph_judgment_output_schema",
]


# --------------------------------------------------------------------------- #
# prompt 构造（纯函数）
# --------------------------------------------------------------------------- #


def _format_paragraphs(paragraphs: list[ParagraphView]) -> str:
    return "\n\n".join(f"[{p.paragraph_id}] {p.text}" for p in paragraphs)


def _message_text(value: Any) -> str:
    """Extract text from provider-specific chat responses without assuming AIMessage."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        # Some OpenAI-compatible gateways return the JSON object directly.
        try:
            return json.dumps(value, ensure_ascii=False)
        except TypeError:
            return str(value)
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content or value)


def _json_object_from_text(text: str) -> Any:
    """Parse the first complete JSON value from plain text or a fenced block."""

    value = (text or "").strip()
    if not value:
        raise ValueError("empty JSON fallback output")
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    decoder = json.JSONDecoder()
    starts = [index for index, char in enumerate(value) if char in "{["]
    last_error: Exception | None = None
    for start in starts:
        try:
            parsed, _ = decoder.raw_decode(value[start:])
            return parsed
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ValueError(f"no valid JSON object in fallback output: {last_error}")


def _json_object_from_delimiter_normalization(text: str) -> Any:
    """Balance only JSON object/array delimiters in one provider response.

    This is transport normalization, not semantic repair: no key, value, enum,
    or string content is created or changed. The caller must still validate the
    recovered object against the exact production Pydantic schema.
    """

    value = (text or "").strip()
    if not value:
        raise ValueError("empty tool arguments")
    start = next((index for index, char in enumerate(value) if char in "{["), -1)
    if start < 0:
        raise ValueError("tool arguments contain no JSON object")
    value = value[start:]
    pairs = {"{": "}", "[": "]"}
    openings = set(pairs)
    closings = set(pairs.values())
    stack: list[str] = []
    normalized: list[str] = []
    in_string = False
    escaped = False
    for char in value:
        if in_string:
            normalized.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            normalized.append(char)
            continue
        char = {"｛": "{", "｝": "}", "［": "[", "］": "]"}.get(char, char)
        if char in openings:
            stack.append(char)
            normalized.append(char)
            continue
        if char in closings:
            while stack and pairs[stack[-1]] != char:
                normalized.append(pairs[stack.pop()])
            if stack and pairs[stack[-1]] == char:
                stack.pop()
            normalized.append(char)
            continue
        normalized.append(char)
    if in_string:
        raise ValueError("unterminated JSON string cannot be normalized")
    while stack:
        normalized.append(pairs[stack.pop()])
    return json.loads("".join(normalized))


def _invoke_json_fallback(
    chat_model: BaseChatModel,
    prompt: str,
    model_type: type[BaseModel],
    *,
    config: dict[str, Any] | None = None,
) -> BaseModel:
    """Fallback for gateways that return ``None`` from function_calling.

    The same Pydantic schema remains authoritative.  This path only changes the
    transport from tool/function calling to strict JSON text; it does not relax
    validation or manufacture a default model.
    """

    schema = json.dumps(model_type.model_json_schema(), ensure_ascii=False)
    fallback_prompt = (
        f"{prompt}\n\n"
        "结构化函数调用未返回有效对象。现在只输出一个严格 JSON 对象："
        "不要 Markdown 代码块，不要解释，不要输出 JSON 之外的文字。"
        f"必须满足以下 JSON Schema：\n{schema}"
    )
    try:
        raw = chat_model.invoke(fallback_prompt, config=config or {})
    except TypeError:
        raw = chat_model.invoke(fallback_prompt)
    payload = raw if isinstance(raw, dict) else _json_object_from_text(_message_text(raw))
    return model_type.model_validate(payload)


def _build_tree_prompt(paragraphs: list[ParagraphView]) -> str:
    """阶段一（树）prompt：识别每段论证节点 + 父子归属 + parent_index + WEIGHT_RUBRIC。

    与旧 ``_build_parse_prompt`` 的唯一区别是**移除摘要生成指令**——
    proposals-only 输出更小，大论文（paper_07 62 段）的树也装得进 8K 输出预算，
    摘要交由阶段二分块产出。
    """

    return (
        "你是论证结构解析器。下列文本已按段给出（形如 [paragraph_id] 文本）。"
        "识别每段内的论证节点及其父子归属，输出节点列表。\n"
        "规则：一节点不跨段（paragraph_id 取自其所在段）；parent_index 指向你输出列表"
        "中父节点的位置（根节点为 null）；argument_weight 按下方 rubric 赋值。\n\n"
        f"{WEIGHT_RUBRIC}\n\n"
        f"段落：\n{_format_paragraphs(paragraphs)}"
    )


def _build_summaries_prompt(batch: list[ParagraphView]) -> str:
    """阶段二（摘要）prompt：为 batch 内每个 [paragraph_id] 各产一句内容摘要。

    强调：batch 内每个 paragraph_id 恰一条摘要，不遗漏、不空——
    逐块产出（每块远低于输出预算）避免大论文顺序产摘要触顶截断。
    """

    return (
        "你是文档内容摘要器。下列文本已按段给出（形如 [paragraph_id] 文本）。"
        "为上述每一个 [paragraph_id] 各产出一句该段的内容摘要，"
        "不得遗漏任何一段、不得返回空摘要（数组逐元素必填）。\n\n"
        f"段落：\n{_format_paragraphs(batch)}"
    )


def _build_propose_prompt(
    argument: Argument,
    paragraph_summary: str,
    original_content: str,
    user_prompt: str = "",
) -> str:
    """Build one executable, externally verifiable revision hypothesis."""

    summary_block = (
        f"段落摘要：\n{paragraph_summary}" if paragraph_summary else "段落摘要：（无）"
    )
    original_block = (
        f"节点所在段原文：\n{original_content}" if original_content else "节点所在段原文：（无）"
    )
    anchor = argument.source_anchor or argument.source_text or "（无）"
    return (
        "你是Step 1修订假说生成器。针对当前已定位原文节点，最多生成2条彼此独立的原子假说；"
        "没有明确问题时返回空列表。假说必须描述原文存在的一个可验证问题，而不是直接罗列想新增的技术或课程。"
        "每条必须填写verification_route、problem_atoms、selected_angle、verification_question、expected_revision_effect、routing_reason、target_fact_atoms、"
        "required_scope、forbidden_scope、authority_policy和query_terms；同时填写text、relation、confidence、source_claim、verification_query、evidence_requirement、supported_action、refuted_action、"
        "conflict_action、inconclusive_action。verification_query必须是可直接送入检索的原子主张或核验问题，不要包含“请搜索/请核验”等指令；evidence_requirement要明确什么类型的权威材料才能支持动作；"
        "source_claim必须逐字摘录节点所在段原文中的一个完整可定位主张，禁止改写或概括；"
        "四种动作必须分别说明证据支持、反驳、冲突和证据不足时如何处理正文。"
        "supported_action必须是可直接执行的正文动作；refuted_action必须明确不采用/保持原文；"
        "conflict_action必须写成条件化、分口径或并列处理；inconclusive_action必须只对原文已有主张"
        "执行降低确定性、限定口径、删除无证据强归因或标注待核验，禁止新增课程、技术、数据或事实。"
        "任何一个动作字段无法安全填写时返回空列表。INCONCLUSIVE不得把假说内容写入正文；"
        "REFUTED不得采用假说。"
        "禁止在原文未出现时自行命名政策、标准、指导意见、机构文件，禁止新增精确学分、学时、比例、"
        "年份、人数和机构名称，禁止使用‘最新标准明确要求’‘官方推荐’等无来源归因。"
        "外部核验必须保持中立：不得预设recommended_value、target_value或最终答案，不得先提出把"
        "原值改成某个新值再搜索支持；应询问当前适用要求，并区分原文得到支持、被否定或已严于最低要求。"
        "DOCUMENT_INTERNAL 必须事实封闭，只能修复错字、重复、句式、术语、结构或可确定的文内冲突；"
        "不得改变必修/选修属性，也不得填写签名、盖章、审批或人工日期字段。"
        "relation仅一种：oppose=原文可能需纠正，advance=在原意上深化，expand=补充经证据证明的缺失维度。\n\n"
        "用户修订指令只能用于确定核验重点，不能作为事实证据，不能授权修改受保护数值、"
        "规范强度或新增课程内容。\n"
        f"用户修订指令：{user_prompt or '（无）'}\n\n"
        f"节点类型：{argument.argument_type.value}\n"
        f"原文定位片段：{anchor}\n"
        f"{original_block}\n\n{summary_block}"
    )


def _build_paragraph_propose_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    user_prompt: str = "",
) -> str:
    """Build one paragraph-owned candidate that still requires external search."""

    return (
        "你是全文修订的Step 1原子假说生成器。"
        "对给定正文段落最多生成2条可定位、可裁决、可执行且目标互不重叠的候选假说；"
        "混合段落必须把文内问题与外部核验问题拆成两条；没有机器可验证缺陷时返回空列表。"
        "事实、政策、数值、机构和时效信息可走外部检索，规范强度、配置值、元数据、"
        "文内计算与纯表达问题可由后续路由判为文档内部核验。"
        "这不是直接改写：不得只提出排版、分段、标点或列表化建议。优先核验段落中的数值、比例、"
        "政策口径、资格证书、机构合作、行业岗位、课程能力匹配、培养效果、资源条件或绝对化表述。"
        "必须先在原文中选择一个真正存在核验风险的主张：数值/比例口径、时效性信息、"
        "既成成效、绝对化表述、强因果、外部归因或适用范围；不得凭空提出原文没有的课程、"
        "技术或政策建议。必须填写verification_route、problem_atoms、selected_angle、verification_question、expected_revision_effect、routing_reason、target_fact_atoms、"
        "required_scope、forbidden_scope、authority_policy、query_terms，以及text、relation、confidence、source_claim、verification_query、evidence_requirement、supported_action、"
        "refuted_action、conflict_action、inconclusive_action。source_claim必须逐字摘录段落原文中的一个完整、"
        "且在本段只出现一次的可定位主张；verification_query必须与source_claim核验同一主体、对象和关系，"
        "不得询问段内另一句话或新建议；可以围绕source_claim改写为原子核验问题，"
        "便于SearchAgent直接查询。SUPPORTED动作只能采用证据直接支持的内容；REFUTED动作必须纠正或删除；"
        "CONFLICT动作必须分口径或加条件；INCONCLUSIVE动作只能降低原文确定性、限定口径或标记待核验，"
        "不得把未证实的新事实写入正文。relation只允许oppose、advance、expand："
        "仅在原文存在明确事实冲突、过时、强因果、绝对化或无口径结论时使用oppose；"
        "原意基本成立、主要需要收紧范围、澄清逻辑或改善结构时优先使用advance；"
        "仅当外部证据可证明原文缺失的重要背景或适用边界时使用expand。不要默认oppose。"
        "普通正文也必须从时效、范围、口径或确定性中选择真实风险；只有标题、目录、纯编号、"
        "表头、图片标记或纯元数据才返回空列表。\n\n"
        "用户修订指令只影响问题相关性和核验重点，不是证据，也不得覆盖事实、保护值、"
        "规范强度和来源适用性约束。\n"
        f"用户修订指令：{user_prompt or '（无）'}\n"
        f"paragraph_id={paragraph_id}\n"
        f"段落摘要：{paragraph_summary or '（无）'}\n"
        f"段落原文：\n{original_content}"
    )


def _build_batch_propose_prompt(
    items: list[dict[str, str]],
    *,
    program_context: dict[str, object] | None = None,
) -> str:
    """Build a compact multi-owner hypothesis request.

    The previous production path repeated the complete system contract once
    for every paragraph.  A document with 70+ content paragraphs therefore
    spent several minutes before Search even started.  This prompt keeps the
    same output contract while amortising the instructions across a small
    batch.  Each owner is still independently validated by the domain layer.
    """

    is_resolution_repair = any(
        item.get("resolution_repair") == "true" for item in items
    )
    external_coverage_closure = any(
        item.get("external_coverage_closure") == "true" for item in items
    )
    challenge_prefix = (
        "重新检查上一轮 NO_ACTIONABLE_DEFECT。每个 owner 只能返回一条 proposal，"
        "并明确选择 DOCUMENT_INTERNAL、EXTERNAL_VERIFICATION 或 "
        "NO_ACTIONABLE_DEFECT。保留 NO_ACTIONABLE_DEFECT 前，必须重新检查："
        "可由段内确定的错字或截断、精确重复、算术或配置冲突、术语不一致、结构破损；"
        "可由外部权威核验的规范数字或比例、政策或标准、资格要求、机构状态、"
        "当前或本地适用性及时效性；以及与权威 ProgramContext 的显式冲突。"
        "输入若带 program_context_conflicts，必须读取 program_context_conflict_details 中的 expected、observed 和 source_excerpt，"
        "优先围绕该明确冲突生成可执行 proposal；尤其要定位表格中出现旧值的最小单元格，而不是改查表格第一行或其他无关内容。"
        "不得为了避免 NO_ACTIONABLE_DEFECT 而编造问题。\n\n"
        if any(item.get("no_action_challenge") == "true" for item in items)
        else ""
    )
    if external_coverage_closure:
        challenge_prefix = (
            "EXTERNAL COVERAGE CLOSURE: every owner was selected because its "
            "paragraph contains a concrete externally verifiable factual, "
            "normative, quantitative, institutional, qualification, currency, "
            "or applicability claim. Return exactly one complete "
            "EXTERNAL_VERIFICATION proposal per owner. Use an exact locatable "
            "source_claim and a neutral verification_query about that same claim. "
            "Do not predecide whether the original is right or wrong, and do not "
            "invent a new document fact. DOCUMENT_INTERNAL and "
            "NO_ACTIONABLE_DEFECT are not permitted in this batch.\n\n"
        )
    elif challenge_prefix:
        challenge_prefix = (
            "ACTIONABLE RESOLUTION OVERRIDE: every owner in this batch was selected "
            "because its original paragraph contains a strong machine-verifiable "
            "signal or an explicit ProgramContext conflict. Return exactly one "
            "complete DOCUMENT_INTERNAL or EXTERNAL_VERIFICATION proposal per owner. "
            "NO_ACTIONABLE_DEFECT is not permitted in this challenge batch; this "
            "owner-specific instruction overrides the general NO_ACTION guidance "
            "below. Do not invent a defect: choose EXTERNAL_VERIFICATION when an "
            "authoritative source can materially verify the exact source claim.\n\n"
        )
    shared_context = {
        key: value
        for key, value in dict(program_context or {}).items()
        if key
        in {
            "scheme_name",
            "major_name",
            "enrollment_year",
            "employment_region",
        }
        and value not in (None, "")
    }
    if is_resolution_repair:
        return (
            "这是每个 owner 唯一一次未解析修复。每个 owner 必须按输入顺序恰好返回一个完整 "
            "proposal，并只选择 DOCUMENT_INTERNAL、EXTERNAL_VERIFICATION 或 "
            "NO_ACTIONABLE_DEFECT；不得返回空 proposals 或 INVALID。\n"
            "DOCUMENT_INTERNAL：仅处理可由当前文档直接确认的具体问题。"
            "EXTERNAL_VERIFICATION：生成一个原子、中立、可由外部权威核验的原文命题。"
            "NO_ACTIONABLE_DEFECT：仅在前两条路线均不成立时使用，并填写 "
            "text=NO_ACTIONABLE_DEFECT、relation=advance、problem_atoms=[]、selected_angle、"
            "expected_revision_effect 和 routing_reason（具体说明已检查什么且为何无需动作）。\n"
            "Actionable proposal 必须完整填写 text、relation、confidence、source_claim、"
            "verification_query、evidence_requirement、supported_action、refuted_action、"
            "conflict_action、inconclusive_action、verification_route、problem_atoms、"
            "selected_angle、verification_question、expected_revision_effect、routing_reason、target_fact_atoms、required_scope、forbidden_scope、"
            "authority_policy、query_terms。source_claim 必须可在对应 original_content 中定位；"
            "外部 query 必须中立，不得预设答案；文内路线不得新增原文事实。\n"
            "ProgramContext："
            + json.dumps(shared_context, ensure_ascii=False, separators=(",", ":"))
            + "\n输入：\n"
            + json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        )
    context_block = (
        "共享 ProgramContext（API 提供的权威目标上下文）：\n"
        + json.dumps(shared_context, ensure_ascii=False, separators=(",", ":"))
        + "\n段落若显式冲突于 ProgramContext 自身提供的值，该冲突可执行；"
        "它只授权纠正对应显式值，不授权推断专业代码、政策 ID、标准编号、教师比例、"
        "本地流程、证书名称或其他未提供的相邻事实。\n\n"
    )
    verification_first_policy = (
        "对每个 owner 先在内部按六个视角检查：事实/时效、适用范围、政策标准、岗位课程匹配、"
        "文内一致性、外部证据可补充的专业维度；只输出影响最大的一项，不输出思考过程。\n"
        "人才培养方案的高价值章节不能只因表格格式完整就判为无问题：职业面向中的职业名称/职业代码、"
        "证书名称/等级，专业目录与专业代码，课程与岗位能力对应关系都属于可外部核验对象。"
        "遇到这类结构化段落，选择一行中最有修订价值的最小‘名称—代码’或‘岗位—能力’关系，"
        "生成 EXTERNAL_VERIFICATION；不要复制整张表，也不要把同一行拆成多条低价值查询。\n"
        "按顺序选择一条路线：\n"
        "1. DOCUMENT_INTERNAL（文档内部核验）：原文可直接证明的错字、残缺、重复、算术/配置冲突、术语或结构问题。\n"
        "2. EXTERNAL_VERIFICATION（外部核验）：原文含可纠错、更新或专业增强的外部命题。这里的 text 必须说明"
        "具体 Revision Gap（修订缺口），不能复制 source_claim。缺口既可以是错误/过时/范围错配，也可以是"
        "原文过于笼统，而现行权威资料可能提供可自然补入的具体方法、类别、能力、条件或限定。\n"
        "3. NO_ACTIONABLE_DEFECT（无可操作缺陷）：仅当前两类都不存在时选择；不得为标题、表头、签名空格或私人身份凑 Search。\n"
        "External verification is triggered by verifiability, not by a fixed quota.\n"
        "External 的 verification_question 必须让答案直接提供可写的纠正或增量内容，例如询问‘现行标准要求"
        "哪些具体项目/方法/条件’，而不是只问‘原文是否正确’。查询必须包含最小主体、关系、对象及必要范围；"
        "不得复制整段、课程清单或表格。列表只选一个类别关系；机构表格只选一个具名机构的一项关系。\n"
        "地区适配查询 ProgramContext 的目标地区，不能机械替换旧地区；跨领域资料可作为带‘可结合/可参考’"
        "边界的扩展，但不得写成当前专业已经实施。\n\n"
    )
    return (
        challenge_prefix
        + context_block
        + verification_first_policy
        + "你是全文修订的可核验假说生成器。请对下面每个 owner 独立处理。"
        "每个 owner 恰好返回一条 proposal。NO_ACTIONABLE_DEFECT 使用同名 text、advance relation，且 problem_atoms 必须为 []，不得写入 problem_atoms，"
        "并提供具体非空 routing_reason；禁止用泛泛的‘未发现问题’充当理由。"
        "其他路线的 source_claim 必须逐字摘录最小完整原文主张；不得凭空预设课程、政策、数字或机构。"
        "对于 DOCUMENT_INTERNAL 或 EXTERNAL_VERIFICATION，必须填写 verification_route、problem_atoms、selected_angle、verification_question、expected_revision_effect、routing_reason、target_fact_atoms、"
        "required_scope、forbidden_scope、authority_policy、query_terms，以及text、relation、confidence、source_claim、verification_query、"
        "evidence_requirement、supported_action、refuted_action、conflict_action、"
        "inconclusive_action。oppose 用于纠错，advance 用于澄清，expand 用于证据可提供的缺失专业维度。"
        "supported_action 必须说明证据命中后如何修改 source_claim；INCONCLUSIVE 只保留或做文内安全编辑，"
        "不得写检索失败、反问用户或研究建议。"
        "每项 user_prompt 只用于确定该 owner 的核验重点，不是证据，不能授权修改保护值、"
        "规范强度或新增无依据课程内容。"
        "输出 items，且每项 owner_id 必须与输入完全一致，不得合并或遗漏 owner。\n\n"
        "输入：\n"
        + json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    )


_HYPOTHESIS_SYSTEM_PROMPT = """你是人才培养方案修订Agent的 Hypothesis Generator（假说生成器）。
你的职责是从当前文档段落中识别真实、可定位、可验证的修订问题，并把问题路由到
DOCUMENT_INTERNAL（文档内部核验）或 EXTERNAL_VERIFICATION（外部核验）。
不要为了达到固定数量制造问题；不要把段落清单、模型常识或预设答案当作事实。
External Hypothesis（外部假说）必须生成中立的 verification_query（核验查询），
该查询将原样交给 AI Search（AI检索），并由 Search Agent（检索智能体）按意图选择
AI Search 或已注册的 Structured Query（结构化查询）。职业代码/名称、企业、岗位、
区域产业、实习与薪资等可由结构化数据核验的内容，应保留最小可识别实体与关系，
不要把整段正文或表格清单写入查询。对职业面向表，应优先核验一个最小的职业名称—职业代码关系，
使 Structured Query 能用职业名称或代码查询；对证书、专业目录、政策、企业和地区产业也采用同样的
最小实体—关系表达。所有输出必须符合随后提供的结构化Schema。"""


def _hypothesis_messages(user_prompt: str) -> list[SystemMessage | HumanMessage]:
    """Expose a real System/User prompt pair in provider traces."""

    return [
        SystemMessage(content=_HYPOTHESIS_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]


def _format_hypotheses(hypotheses: dict[str, list[Hypothesis]]) -> str:
    if not hypotheses:
        return "（暂无假设）"
    lines = []
    for arg_id, hyps in hypotheses.items():
        for h in hyps:
            lines.append(
                f"- [假设 {h.hypothesis_id}] 归属节点 {arg_id} | "
                f"关系 {h.relation.value}\n  {h.text}"
            )
    return "\n".join(lines)


def _format_citations(citations: dict[str, list[Source]]) -> str:
    if not citations:
        return "（暂无检索素材）"
    lines = []
    for key, sources in citations.items():
        for o in sources:
            locator = f" | locator={o.locator}" if o.locator else ""
            lines.append(
                f"- [素材 key={key} | citation_id={o.source_id} | "
                f"{o.kind.value} | {o.origin}{locator}] "
                f"{o.title or ''}\n  {o.snippet}"
            )
    return "\n".join(lines)


def _build_judgment_prompt(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    citations: dict[str, list[Source]],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
) -> str:
    """构造裁决 prompt（PRD §7 输入压缩铁律）。

    T-02：按段聚合节点——遍历 ``paragraph_list``，每段 ``original_content`` 出现一次、
    段内节点只列 ``argument_id`` / ``argument_type``（不再逐节点 ``Argument.content``）。
    只喂段原文 + 假说 ``text`` + citation 片段 + 运行背景（session_context /
    query_time_range）；**不回灌** status/argument_weight/parent_id/children_ids/issue_tags/
    merge_decision——这些由 :func:`agents.judgment.judge_and_adjudicate` 在调用前后管理。
    """

    by_id = {a.argument_id: a for a in argument_tree}
    para_lines: list[str] = []
    for record in paragraph_list:
        node_line = ", ".join(
            f"[节点 {aid} | type={by_id[aid].argument_type.value}]"
            for aid in record.argument_tree_ids
            if aid in by_id
        ) or "（无）"
        original_block = record.original_content or "（无）"
        para_lines.append(
            f"- [段落 {record.paragraph_id}]\n  原文：{original_block}\n  节点：{node_line}"
        )
    args_block = "\n".join(para_lines) or "（无）"
    return (
        "你是论证裁决器。据检索素材对覆盖范围内（main_claim / sub_claim / evidence）的节点"
        "判 per-argument 终态（credible / doubtful / error），并对各假设判终态"
        "（supported / doubtful / refuted）。未覆盖节点（qualification / 影子）不判。"
        "无据可判者可省略（不列入 verdicts 即视为未裁决）。\n\n"
        "约束优先级：事实与数据硬约束 > 证据及保护约束 > 已核验裁决 > user_prompt > "
        "默认编辑偏好。user_prompt 只影响相关性，不构成证据。\n\n"
        f"段落：\n{args_block}\n\n"
        f"假设：\n{_format_hypotheses(hypotheses)}\n\n"
        f"检索素材：\n{_format_citations(citations)}\n\n"
        f"运行背景：current_time={session_context.current_time.isoformat()}"
        f"、user_prompt={session_context.user_prompt or '（无）'}"
        f"、时间窗={query_time_range.start}~{query_time_range.end}"
    )


# --------------------------------------------------------------------------- #
# 信封 schema（扁平单 schema，provider 兼容）
# --------------------------------------------------------------------------- #


class _ProposalsEnvelope(BaseModel):
    """假设提案信封：包裹 list 以适配 function-calling 的对象 schema。"""

    proposals: list[HypothesisProposal] = []


class _OwnedProposalsEnvelope(BaseModel):
    owner_id: str
    proposals: list[HypothesisProposal] = Field(default_factory=list)


class _BatchProposalsEnvelope(BaseModel):
    items: list[_OwnedProposalsEnvelope] = Field(default_factory=list)


class _ResolutionRepairProposal(HypothesisProposal):
    """Compact three-route schema with deterministic completeness validation."""

    model_config = ConfigDict(extra="forbid")

    verification_route: Literal[
        HypothesisVerificationRoute.DOCUMENT_INTERNAL,
        HypothesisVerificationRoute.EXTERNAL_VERIFICATION,
        HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT,
    ]

    @model_validator(mode="before")
    @classmethod
    def derive_actionable_reasoning_fields(cls, value: Any) -> Any:
        """Backfill visible reasoning summaries from the same proposal.

        This preserves old replay payloads without inventing evidence: angle
        comes from the declared problem atom, effect from the declared action,
        and routing reason from the model's own hypothesis text. PASS is not
        backfilled because it must carry a concrete explicit reason.
        """

        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if str(normalized.get("verification_route") or "") == (
            HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT.value
        ):
            return normalized
        atoms = normalized.get("problem_atoms")
        if not str(normalized.get("selected_angle") or "").strip():
            normalized["selected_angle"] = str(
                atoms[0] if isinstance(atoms, list) and atoms else "ROUTE_SELECTION"
            )
        if not str(normalized.get("expected_revision_effect") or "").strip():
            normalized["expected_revision_effect"] = str(
                normalized.get("supported_action")
                or normalized.get("inconclusive_action")
                or ""
            ).strip()
        if not str(normalized.get("routing_reason") or "").strip():
            normalized["routing_reason"] = str(
                normalized.get("text") or ""
            ).strip()
        return normalized

    @model_validator(mode="after")
    def require_route_complete(self) -> _ResolutionRepairProposal:
        if self.verification_route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT:
            if (
                self.text != "NO_ACTIONABLE_DEFECT"
                or self.relation is not HypothesisRelation.ADVANCE
                or self.problem_atoms
                or not self.routing_reason.strip()
            ):
                raise ValueError("invalid explicit NO_ACTIONABLE_DEFECT proposal")
            return self
        required_fields = {
            "source_claim",
            "verification_query",
            "evidence_requirement",
            "supported_action",
            "refuted_action",
            "conflict_action",
            "inconclusive_action",
            "problem_atoms",
            "selected_angle",
            "verification_question",
            "expected_revision_effect",
            "routing_reason",
            "target_fact_atoms",
            "required_scope",
            "forbidden_scope",
            "authority_policy",
            "query_terms",
        }
        missing = required_fields - self.model_fields_set
        nonempty_text = (
            self.source_claim,
            self.verification_query,
            self.evidence_requirement,
            self.supported_action,
            self.refuted_action,
            self.conflict_action,
            self.inconclusive_action,
            self.selected_angle,
            self.verification_question,
            self.expected_revision_effect,
            self.routing_reason,
        )
        if (
            missing
            or not all(value.strip() for value in nonempty_text)
            or not self.problem_atoms
            or not self.target_fact_atoms
            or self.authority_policy is None
        ):
            raise ValueError("incomplete actionable resolution repair proposal")
        return self


class _ActionableResolutionProposal(_ResolutionRepairProposal):
    """Resolution used after a high-verifiability NO_ACTION challenge.

    The owner has already passed the deterministic challenge gate, so allowing
    ``NO_ACTIONABLE_DEFECT`` again would turn that gate into a no-op.  Keep the
    same complete actionable contract while narrowing the route at the schema
    layer used by the production function call.
    """

    verification_route: Literal[
        HypothesisVerificationRoute.DOCUMENT_INTERNAL,
        HypothesisVerificationRoute.EXTERNAL_VERIFICATION,
    ]
    source_claim: str = Field(min_length=1)
    verification_query: str = Field(min_length=1)
    evidence_requirement: str = Field(min_length=1)
    supported_action: str = Field(min_length=1)
    refuted_action: str = Field(min_length=1)
    conflict_action: str = Field(min_length=1)
    inconclusive_action: str = Field(min_length=1)
    problem_atoms: list[HypothesisProblemAtom] = Field(min_length=1)
    selected_angle: str = Field(min_length=1)
    verification_question: str = Field(min_length=1)
    expected_revision_effect: str = Field(min_length=1)
    routing_reason: str = Field(min_length=1)
    target_fact_atoms: list[str] = Field(min_length=1)
    required_scope: HypothesisScope = Field()
    forbidden_scope: list[str] = Field()
    authority_policy: HypothesisAuthorityPolicy = Field()
    query_terms: HypothesisQueryPlan = Field()


class _ExternalActionableResolutionProposal(_ActionableResolutionProposal):
    """Coverage-closure wire that can only create a real Search contract."""

    verification_route: Literal[
        HypothesisVerificationRoute.EXTERNAL_VERIFICATION
    ]


class _NoActionResolutionProposal(_ResolutionRepairProposal):
    """Schema-first explicit resolution for a genuinely non-actionable owner."""

    text: Literal["NO_ACTIONABLE_DEFECT"]
    relation: Literal[HypothesisRelation.ADVANCE]
    verification_route: Literal[
        HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT
    ]
    problem_atoms: list[HypothesisProblemAtom] = Field(
        default_factory=list,
        max_length=0,
    )
    selected_angle: str = Field(min_length=1)
    expected_revision_effect: str = Field(min_length=1)
    routing_reason: str = Field(min_length=1)


_ResolutionRepairProposalWire = Annotated[
    _ActionableResolutionProposal | _NoActionResolutionProposal,
    Field(discriminator="verification_route"),
]


class _ResolutionRepairBatchBase(BaseModel):
    """Compact shared envelope with exact-owner post-parse validation."""

    expected_owner_ids: ClassVar[tuple[str, ...]] = ()
    items: list[BaseModel]

    @model_validator(mode="after")
    def require_exact_owner_sequence(self) -> _ResolutionRepairBatchBase:
        actual = tuple(str(getattr(row, "owner_id", "")) for row in self.items)
        if actual != self.expected_owner_ids:
            raise ValueError(
                "resolution repair must cover every owner exactly once in input order"
            )
        return self


@lru_cache(maxsize=64)
def _resolution_repair_batch_schema(
    owner_ids: tuple[str, ...],
    *,
    actionable_only: bool = False,
    external_only: bool = False,
) -> type[BaseModel]:
    """Require every repaired owner once, with exactly one explicit route."""

    fingerprint = (
        f"{int(actionable_only)}|{int(external_only)}|" + "|".join(owner_ids)
    )
    suffix = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:8]
    owner_ref = Literal[owner_ids]
    proposal_list_annotation = (
        list[_ExternalActionableResolutionProposal]
        if external_only
        else list[_ActionableResolutionProposal]
        if actionable_only
        else list[_ResolutionRepairProposalWire]
    )
    route_description = (
        "Exactly one complete EXTERNAL_VERIFICATION proposal. The proposal "
        "must create a real, neutral Search contract for the exact source claim."
        if external_only
        else
        "Exactly one complete DOCUMENT_INTERNAL or EXTERNAL_VERIFICATION "
        "proposal. NO_ACTIONABLE_DEFECT is not allowed for this challenged "
        "high-verifiability owner."
        if actionable_only
        else (
            "Exactly one complete DOCUMENT_INTERNAL, EXTERNAL_VERIFICATION, "
            "or NO_ACTIONABLE_DEFECT proposal."
        )
    )
    owner_model = create_model(
        f"_ResolutionRepairOwner_{suffix}",
        owner_id=(owner_ref, Field(description="One of the exact input owner ids.")),
        proposals=(
            proposal_list_annotation,
            Field(
                min_length=1,
                max_length=1,
                description=route_description,
            ),
        ),
    )
    batch_model = create_model(
        f"_ResolutionRepairBatch_{suffix}",
        __base__=_ResolutionRepairBatchBase,
        items=(
            list[owner_model],
            Field(
                min_length=len(owner_ids),
                max_length=len(owner_ids),
                description="Every input owner exactly once and in input order.",
            ),
        ),
    )
    batch_model.expected_owner_ids = owner_ids
    return batch_model


def _normalize_hypothesis_proposal_payload(raw: Any) -> Any:
    """Normalize provider syntax aliases without making a semantic decision."""

    if not isinstance(raw, dict):
        return raw
    normalized = dict(raw)
    route = str(normalized.get("verification_route") or "")
    relation = str(normalized.get("relation") or "")
    raw_atoms = normalized.get("problem_atoms")
    atoms = list(raw_atoms) if isinstance(raw_atoms, list) else raw_atoms
    no_action_atom = isinstance(atoms, list) and any(
        str(atom) in {"NO_OP", "NO_ACTIONABLE_DEFECT"} for atom in atoms
    )
    if (
        route == HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT.value
        or relation == "NO_ACTIONABLE_DEFECT"
        or no_action_atom
    ):
        normalized.update(
            {
                "text": "NO_ACTIONABLE_DEFECT",
                "relation": HypothesisRelation.ADVANCE.value,
                "verification_route": (
                    HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT.value
                ),
                "problem_atoms": [],
            }
        )
    elif isinstance(atoms, list):
        legacy_atom_aliases = {
            "EXTERNAL_COMPLIANCE": (
                HypothesisProblemAtom.UNSUPPORTED_EXTERNAL_ASSERTION.value
            ),
            "REGION": HypothesisProblemAtom.POSSIBLE_SCOPE_MISMATCH.value,
            "REGION_MISMATCH": (
                HypothesisProblemAtom.POSSIBLE_SCOPE_MISMATCH.value
            ),
        }
        # Qwen occasionally emits the already-classified ClaimType in the
        # ``problem_atoms`` slot.  This is a transport-position alias, not a
        # new semantic routing rule: only an explicitly External proposal may
        # normalize the external quantified ClaimType to the existing generic
        # external-assertion problem atom.  The same malformed value on an
        # Internal/No-action proposal remains invalid and therefore visible.
        if route == HypothesisVerificationRoute.EXTERNAL_VERIFICATION.value:
            legacy_atom_aliases[ClaimType.EXTERNAL_QUANTIFIED_CLAIM.value] = (
                HypothesisProblemAtom.UNSUPPORTED_EXTERNAL_ASSERTION.value
            )
        normalized["problem_atoms"] = [
            legacy_atom_aliases.get(str(atom), atom) for atom in atoms
        ]
        if not str(normalized.get("selected_angle") or "").strip():
            normalized["selected_angle"] = str(
                normalized["problem_atoms"][0]
                if normalized["problem_atoms"]
                else route
            )
        if not str(normalized.get("expected_revision_effect") or "").strip():
            normalized["expected_revision_effect"] = str(
                normalized.get("supported_action")
                or normalized.get("inconclusive_action")
                or ""
            ).strip()
        if not str(normalized.get("routing_reason") or "").strip():
            normalized["routing_reason"] = str(
                normalized.get("text") or ""
            ).strip()
    forbidden_scope = normalized.get("forbidden_scope")
    if isinstance(forbidden_scope, dict):
        normalized["forbidden_scope"] = [
            f"{key}={value}" for key, value in forbidden_scope.items()
            if str(value).strip()
        ]
    elif isinstance(forbidden_scope, str):
        normalized["forbidden_scope"] = (
            [forbidden_scope] if forbidden_scope.strip() else []
        )
    return normalized


def _normalize_hypothesis_batch_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    items = normalized.get("items")
    if not isinstance(items, list):
        return normalized
    normalized["items"] = [
        {
            **raw_item,
            "proposals": [
                _normalize_hypothesis_proposal_payload(proposal)
                for proposal in raw_item.get("proposals", [])
            ],
        }
        if isinstance(raw_item, dict)
        and isinstance(raw_item.get("proposals"), list)
        else raw_item
        for raw_item in items
    ]
    return normalized


def _batch_proposals_from_payload(payload: dict[str, Any]) -> _BatchProposalsEnvelope:
    """Validate a batch without letting one malformed proposal erase valid owners."""

    payload = _normalize_hypothesis_batch_payload(payload)
    try:
        return _BatchProposalsEnvelope.model_validate(payload)
    except Exception as batch_error:  # noqa: BLE001
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            raise batch_error
        salvaged: list[_OwnedProposalsEnvelope] = []
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                continue
            owner_id = str(raw_item.get("owner_id") or "").strip()
            if not owner_id:
                continue
            raw_proposals = raw_item.get("proposals")
            if not isinstance(raw_proposals, list):
                raw_proposals = []
            valid: list[HypothesisProposal] = []
            for index, raw_proposal in enumerate(raw_proposals):
                try:
                    normalized = _normalize_hypothesis_proposal_payload(raw_proposal)
                    valid.append(HypothesisProposal.model_validate(normalized))
                except Exception as proposal_error:  # noqa: BLE001
                    logger.warning(
                        "hypothesis batch ignored invalid proposal owner_id=%s "
                        "proposal_index=%d error=%s detail=%s",
                        owner_id,
                        index,
                        type(proposal_error).__name__,
                        str(proposal_error)[:1200],
                    )
            salvaged.append(
                _OwnedProposalsEnvelope(owner_id=owner_id, proposals=valid)
            )
        if not salvaged and raw_items:
            raise batch_error
    return _BatchProposalsEnvelope(items=salvaged)


def _salvage_actionable_challenge_payload(
    payload: dict[str, Any],
    *,
    expected_owner_ids: tuple[str, ...],
    external_only: bool = False,
) -> dict[str, list[HypothesisProposal]]:
    """Keep valid challenged owners when one sibling breaks the batch schema.

    Qwen can return seven complete owner rows and one malformed row.  Validating
    that response only as one dynamic envelope discarded all seven good rows,
    restoring their earlier ``NO_ACTIONABLE_DEFECT`` resolutions and collapsing
    Search recall.  This is transport salvage of the same completion: each
    retained row still passes the production actionable proposal schema, and no
    new model call or semantic Python fallback is introduced.
    """

    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        return {}
    expected = set(expected_owner_ids)
    rows: dict[str, list[HypothesisProposal]] = {}
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        owner_id = str(raw_item.get("owner_id") or "").strip()
        if owner_id not in expected or owner_id in rows:
            continue
        proposals = raw_item.get("proposals")
        if not isinstance(proposals, list) or len(proposals) != 1:
            continue
        proposal_schema = (
            _ExternalActionableResolutionProposal
            if external_only
            else _ActionableResolutionProposal
        )
        raw_proposal = _normalize_hypothesis_proposal_payload(proposals[0])
        try:
            proposal = proposal_schema.model_validate(raw_proposal)
        except Exception:  # noqa: BLE001 - try transport-only salvage below
            # Coverage-closure completions have occasionally been complete in
            # every field except ``problem_atoms=[]``.  The strict provider
            # wire correctly rejects that shape, but dropping the whole owner
            # here also prevents the normal domain Admission layer from
            # deriving/validating the atom from the exact source claim and
            # neutral verification question.  Preserve the same completion
            # without inventing an atom; every other actionable field remains
            # mandatory and the downstream Admission contract stays the sole
            # semantic authority.
            if not isinstance(raw_proposal, dict) or raw_proposal.get(
                "problem_atoms"
            ) != []:
                continue
            try:
                relaxed = HypothesisProposal.model_validate(raw_proposal)
            except Exception:  # noqa: BLE001 - malformed owner stays unresolved
                continue
            expected_route = (
                HypothesisVerificationRoute.EXTERNAL_VERIFICATION
                if external_only
                else None
            )
            if expected_route is not None and relaxed.verification_route is not expected_route:
                continue
            if relaxed.verification_route not in {
                HypothesisVerificationRoute.DOCUMENT_INTERNAL,
                HypothesisVerificationRoute.EXTERNAL_VERIFICATION,
            }:
                continue
            required_text = (
                relaxed.text,
                relaxed.source_claim,
                relaxed.verification_query,
                relaxed.evidence_requirement,
                relaxed.supported_action,
                relaxed.refuted_action,
                relaxed.conflict_action,
                relaxed.inconclusive_action,
                relaxed.verification_question,
            )
            required_keys = {
                "required_scope",
                "forbidden_scope",
                "authority_policy",
                "query_terms",
                "target_fact_atoms",
            }
            if (
                not all(value.strip() for value in required_text)
                or not required_keys.issubset(raw_proposal)
                or not relaxed.target_fact_atoms
            ):
                continue
            proposal = relaxed
        rows[owner_id] = [proposal]
    return rows


class _ParseTreeEnvelope(BaseModel):
    """阶段一解析树信封：仅包裹节点提议（无摘要字段），输出更小以适配大论文。

    与 ``ParseResult`` 的区别：去掉 ``paragraph_summaries`` / ``query_time_range``，
    让阶段一只产 proposals——树装得进 8K 输出预算（paper_07 62 段不再被摘要挤占）。
    """

    proposals: list[ParsedNodeProposal] = Field(default_factory=list)


class _SummariesEnvelope(BaseModel):
    """阶段二摘要信封：按 chunk 包裹段落摘要，逐段独立产出。

    与阶段一解耦——每块远低于输出预算，逐块重试瞬态抖动而不影响已建好的树。
    """

    summaries: list[ParagraphSummary] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# adapter（懒构建结构化链；构造期不触碰 provider 特性）
# --------------------------------------------------------------------------- #


class QwenParseLlmClient:
    """解析 LLM seam 的真实 adapter（``LlmClient`` Protocol 的第二 adapter）——两阶段解析。

    两阶段设计把树（proposals）与摘要（summaries）拆为两个 LLM 关注点：

    - **阶段一·树**：一次调用、所有段落同进——保留跨段父子链接（parent_index 可指向
      他段节点）；proposals-only 输出更小、大论文（paper_07 62 段）也装得进 8K 输出预算。
    - **阶段二·摘要**：按 ``summary_chunk_size`` 分块、逐块产出——每块远低于输出预算，
      逐块重试瞬态抖动（glitch）而不影响已建好的树。

    退化判定要求同时存在 main_claim 与 evidence 节点（真实多段论文二者皆有，否则重试）。
    全部尝试都退化（返回了 envelope 但缺节点）时返回最后一次诚实输出——
    parser / 测试看到诚实结果而非崩溃（contract 1 不抛）。
    但若每次尝试都抛异常（从未返回任何 envelope），则重新抛出最后一个异常——
    真实 provider 故障不被静默吞掉为空树，编排层的 ``_guarded`` 兜底会处理。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        method: str = "function_calling",
        max_attempts: int = 5,
        summary_chunk_size: int = 8,
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._max_attempts = max_attempts
        self._summary_chunk_size = summary_chunk_size
        self._tree_chain: Any = None
        self._summaries_chain: Any = None

    def _get_tree_chain(self) -> Any:
        if self._tree_chain is None:
            self._tree_chain = self._chat.with_structured_output(
                _ParseTreeEnvelope, method=self._method
            )
        return self._tree_chain

    def _get_summaries_chain(self) -> Any:
        if self._summaries_chain is None:
            self._summaries_chain = self._chat.with_structured_output(
                _SummariesEnvelope, method=self._method
            )
        return self._summaries_chain

    # ---- 阶段一：树（全局、重试韧性） ----

    def _invoke_tree(
        self, paragraphs: list[ParagraphView]
    ) -> tuple[_ParseTreeEnvelope | None, str | None, BaseException | None]:
        """单次调用树链；返回 (结果 | None, 退化原因 | None, 异常 | None)。

        只在拿到**非退化**的 ``_ParseTreeEnvelope`` 时返回非 None 结果。
        退化定义：抛异常、或非 ``_ParseTreeEnvelope``、或 proposals 为空、
        或无任何 proposal 的 ``argument_type == MAIN_CLAIM``、
        或无任何 proposal 的 ``argument_type == EVIDENCE``。
        """

        try:
            result = self._get_tree_chain().invoke(_build_tree_prompt(paragraphs))
        except BaseException as exc:  # noqa: BLE001 — 重新抛出由调用方裁决
            return None, f"invoke 抛异常: {type(exc).__name__}: {exc}", exc
        if not isinstance(result, _ParseTreeEnvelope):
            return (
                None,
                f"非 _ParseTreeEnvelope 返回: {type(result).__name__}",
                None,
            )
        if len(result.proposals) == 0:
            return result, "proposals 为空（零提议退化）", None
        if not any(
            p.argument_type == ArgumentType.MAIN_CLAIM for p in result.proposals
        ):
            return result, "无 main_claim 提议（退化）", None
        if not any(
            p.argument_type == ArgumentType.EVIDENCE for p in result.proposals
        ):
            return result, "无 evidence 提议（退化）", None
        return result, None, None

    def _parse_tree(
        self, paragraphs: list[ParagraphView]
    ) -> list[ParsedNodeProposal]:
        last_result: _ParseTreeEnvelope | None = None
        last_exc: BaseException | None = None
        for attempt in range(1, self._max_attempts + 1):
            result, reason, exc = self._invoke_tree(paragraphs)
            if exc is not None:
                last_exc = exc
                logger.warning(
                    "parse[tree] 尝试 %d/%d 失败（异常）: %s",
                    attempt,
                    self._max_attempts,
                    reason,
                )
                continue
            if result is None:
                # isinstance 失败（reason 已含类型信息），无 envelope 可保留。
                logger.warning(
                    "parse[tree] 尝试 %d/%d 退化: %s",
                    attempt,
                    self._max_attempts,
                    reason,
                )
                continue
            # 到此 result 是 _ParseTreeEnvelope（可能退化：缺 main_claim/evidence / 空）。
            last_result = result
            if reason is None:
                if attempt > 1:
                    logger.info(
                        "parse[tree] 在第 %d/%d 次尝试后成功",
                        attempt,
                        self._max_attempts,
                    )
                return result.proposals
            logger.warning(
                "parse[tree] 尝试 %d/%d 退化: %s", attempt, self._max_attempts, reason
            )
        if last_result is not None:
            # 全部尝试退化但至少拿到过 _ParseTreeEnvelope：返回最后一次诚实输出。
            return last_result.proposals
        if last_exc is not None:
            # 从未拿到 envelope 但至少抛过一次异常：重新抛出，交由 _guarded 兜底。
            raise last_exc
        # 从未拿到 envelope 也从未抛异常（纯 isinstance 失败）：空提议（诚实、不抛）。
        return []

    # ---- 阶段二：摘要（分块、逐块重试韧性） ----

    def _invoke_summaries(
        self, batch: list[ParagraphView]
    ) -> tuple[_SummariesEnvelope | None, str | None, BaseException | None]:
        """单次调用摘要链；返回 (结果 | None, 不完备原因 | None, 异常 | None)。

        不完备定义：抛异常、或非 ``_SummariesEnvelope``、或 batch 中任一
        ``paragraph_id`` 缺失于 ``result.summaries``、或任一返回摘要为空。
        """

        batch_ids = {p.paragraph_id for p in batch}
        try:
            result = self._get_summaries_chain().invoke(_build_summaries_prompt(batch))
        except BaseException as exc:  # noqa: BLE001 — 重新抛出由调用方裁决
            return None, f"invoke 抛异常: {type(exc).__name__}: {exc}", exc
        if not isinstance(result, _SummariesEnvelope):
            return (
                None,
                f"非 _SummariesEnvelope 返回: {type(result).__name__}",
                None,
            )
        got_ids = {s.paragraph_id for s in result.summaries}
        missing = batch_ids - got_ids
        if missing:
            return result, f"缺失摘要段落: {sorted(missing)[:5]}", None
        empty = [
            s.paragraph_id for s in result.summaries if not s.summary.strip()
        ]
        if empty:
            return result, f"空摘要段落: {empty[:5]}", None
        return result, None, None

    def _parse_summaries(
        self, paragraphs: list[ParagraphView]
    ) -> list[ParagraphSummary]:
        merged: list[ParagraphSummary] = []
        for chunk_idx, start in enumerate(
            range(0, len(paragraphs), self._summary_chunk_size)
        ):
            batch = paragraphs[start : start + self._summary_chunk_size]
            batch_ids = {p.paragraph_id for p in batch}
            best: list[ParagraphSummary] = []
            best_cov = -1
            for attempt in range(1, self._max_attempts + 1):
                result, reason, exc = self._invoke_summaries(batch)
                if exc is not None:
                    logger.warning(
                        "parse[summaries] 块 %d 尝试 %d/%d 失败（异常）: %s",
                        chunk_idx,
                        attempt,
                        self._max_attempts,
                        reason,
                    )
                    continue
                if result is None:
                    # isinstance 失败（reason 已含类型信息），无 summaries 可保留。
                    logger.warning(
                        "parse[summaries] 块 %d 尝试 %d/%d 不完备: %s",
                        chunk_idx,
                        attempt,
                        self._max_attempts,
                        reason,
                    )
                    continue
                if reason is None:
                    if attempt > 1:
                        logger.info(
                            "parse[summaries] 块 %d 在第 %d/%d 次尝试后成功",
                            chunk_idx,
                            attempt,
                            self._max_attempts,
                        )
                    best = result.summaries
                    break
                # 不完备：保留覆盖最多 batch 段落的尝试作为 best-effort。
                cov = sum(
                    1
                    for s in result.summaries
                    if s.paragraph_id in batch_ids and s.summary.strip()
                )
                if cov > best_cov:
                    best_cov = cov
                    best = result.summaries
                logger.warning(
                    "parse[summaries] 块 %d 尝试 %d/%d 不完备: %s",
                    chunk_idx,
                    attempt,
                    self._max_attempts,
                    reason,
                )
            # 兜底：LLM 漏填 / 返空摘要素落（如纯标题段「# 标题」LLM 拒摘要）→ 用该段
            # 自身文本（去换行、截断 80 字）补非空摘要。摘要素自段落原文、非 LLM 虚构，
            # 使下游 paragraph_summaries 对每个喂入段全覆盖（契约 7 确定性、不弱化）。
            best_by_id: dict[str, str] = {s.paragraph_id: s.summary for s in best}
            for v in batch:
                if (best_by_id.get(v.paragraph_id) or "").strip():
                    continue
                snippet = v.text.strip().replace("\n", " ")[:80] or v.paragraph_id
                best_by_id[v.paragraph_id] = snippet
            merged.extend(
                ParagraphSummary(paragraph_id=v.paragraph_id, summary=best_by_id[v.paragraph_id])
                for v in batch
            )
        return merged

    def parse(self, paragraphs: list[ParagraphView]) -> ParseResult:
        proposals = self._parse_tree(paragraphs)
        summaries = self._parse_summaries(paragraphs)
        return ParseResult(proposals=proposals, paragraph_summaries=summaries)


class QwenHypothesisLlmClient:
    """开药 LLM seam 的真实 adapter（``HypothesisLlmClient`` Protocol 的第二 adapter）。

    重构后仅 ``propose``（不取证）；取证（吃 citations 判终态）属
    judgment adapter，不在此处。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        method: str = "function_calling",
        max_attempts: int = 2,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "hypothesis_propose",
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._max_attempts = max(1, int(max_attempts))
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "hypothesis_propose"
        self._propose_chain: Any = None
        self._batch_propose_chain: Any = None
        self._resolution_repair_chains: dict[type[BaseModel], Any] = {}

    def _invoke_config(self, operation: str) -> dict[str, Any]:
        run_name = str(getattr(self, "_run_name", "hypothesis_propose")).strip()
        config: dict[str, Any] = {
            "run_name": f"{run_name or 'hypothesis_propose'}:{operation}",
        }
        callbacks = list(getattr(self, "_callbacks", []) or [])
        metadata = dict(getattr(self, "_metadata", {}) or {})
        if callbacks:
            config["callbacks"] = callbacks
        if metadata:
            config["metadata"] = {**metadata, "hypothesis_operation": operation}
        return config

    def _invoke_chain(self, chain: Any, payload: Any, *, operation: str) -> Any:
        """Invoke with replay tracing while retaining lightweight test seams."""

        config = self._invoke_config(operation)
        try:
            return chain.invoke(payload, config=config)
        except TypeError:
            # Older compatible wrappers and focused fakes may not expose the
            # Runnable ``config`` keyword.  Production LangChain does.
            return chain.invoke(payload)

    def _get_propose_chain(self) -> Any:
        if self._propose_chain is None:
            self._propose_chain = self._chat.with_structured_output(
                _ProposalsEnvelope, method=self._method
            )
        return self._propose_chain

    def _get_batch_propose_chain(
        self,
        output_schema: type[BaseModel] = _BatchProposalsEnvelope,
    ) -> Any:
        if output_schema is _BatchProposalsEnvelope and self._batch_propose_chain is not None:
            return self._batch_propose_chain
        if (
            output_schema is not _BatchProposalsEnvelope
            and self._batch_propose_chain is not None
            and not hasattr(self._chat, "with_structured_output")
        ):
            # Lightweight replay/test adapters may expose one deterministic
            # chain without a chat-model factory.  The returned payload is
            # still revalidated against the strict dynamic repair schema.
            return self._batch_propose_chain
        repair_chains = getattr(self, "_resolution_repair_chains", None)
        if repair_chains is None:
            repair_chains = {}
            self._resolution_repair_chains = repair_chains
        if output_schema is not _BatchProposalsEnvelope and output_schema in repair_chains:
            return repair_chains[output_schema]
        try:
            chain = self._chat.with_structured_output(
                convert_to_openai_tool(output_schema, strict=True),
                method=self._method,
                include_raw=True,
            )
        except TypeError:
            chain = self._chat.with_structured_output(
                output_schema, method=self._method
            )
        if output_schema is _BatchProposalsEnvelope:
            self._batch_propose_chain = chain
        else:
            repair_chains[output_schema] = chain
        return chain

    def propose_batch(
        self,
        items: list[dict[str, str]],
        *,
        program_context: dict[str, object] | None = None,
    ) -> dict[str, list[HypothesisProposal]]:
        """Generate one bounded batch and repair omitted or empty owners once.

        Structured output occasionally returns only the first few owners.  The
        old caller treated every omitted owner as a rule fallback, which caused
        most hypotheses to become mechanical ``oppose`` candidates.  Use one
        strict-JSON repair for a failed batch and at most one smaller repair for
        unresolved owners.  Empty ``proposals`` is not a semantic resolution.
        """

        if not items:
            return {}
        prompt = _build_batch_propose_prompt(
            items,
            program_context=program_context,
        )
        no_action_challenge = any(
            item.get("no_action_challenge") == "true" for item in items
        )
        external_coverage_closure = any(
            item.get("external_coverage_closure") == "true" for item in items
        )
        strict_actionable = no_action_challenge or external_coverage_closure
        is_resolution_repair = all(
            item.get("resolution_repair") == "true" for item in items
        )
        owner_ids = tuple(str(item.get("owner_id") or "") for item in items)
        output_schema = (
            _resolution_repair_batch_schema(
                owner_ids,
                actionable_only=strict_actionable,
                external_only=external_coverage_closure,
            )
            if is_resolution_repair or strict_actionable
            else _BatchProposalsEnvelope
        )
        value: Any = None
        structured_error: Exception | None = None
        salvaged_challenge_rows: dict[str, list[HypothesisProposal]] | None = None

        def validate_payload(payload: dict[str, Any]) -> BaseModel:
            nonlocal salvaged_challenge_rows
            if output_schema is _BatchProposalsEnvelope:
                return _batch_proposals_from_payload(payload)
            try:
                return output_schema.model_validate(
                    _normalize_hypothesis_batch_payload(payload)
                )
            except Exception:
                if strict_actionable:
                    salvaged = _salvage_actionable_challenge_payload(
                        payload,
                        expected_owner_ids=owner_ids,
                        external_only=external_coverage_closure,
                    )
                    if salvaged:
                        salvaged_challenge_rows = salvaged
                        return _BatchProposalsEnvelope()
                raise

        try:
            value = self._invoke_chain(
                self._get_batch_propose_chain(output_schema),
                _hypothesis_messages(prompt),
                operation=(
                    "resolution-repair" if strict_actionable else "batch"
                ),
            )
            if isinstance(value, dict) and (
                "parsed" in value or "raw" in value or "parsing_error" in value
            ):
                raw_payload = _structured_payload_from_raw(value.get("raw"))
                parsed_value = value.get("parsed")
                if isinstance(parsed_value, output_schema):
                    value = parsed_value
                elif isinstance(parsed_value, dict):
                    value = validate_payload(parsed_value)
                elif raw_payload is not None:
                    value = validate_payload(raw_payload)
                else:
                    parsing_error = value.get("parsing_error")
                    if isinstance(parsing_error, BaseException):
                        raise parsing_error
                    raise TypeError(
                        str(parsing_error)
                        if parsing_error
                        else "hypothesis batch tool call returned no arguments"
                    )
            if isinstance(value, dict):
                value = validate_payload(value)
            elif isinstance(value, BaseModel) and not isinstance(value, output_schema):
                value = validate_payload(value.model_dump(mode="json"))
            if salvaged_challenge_rows is not None:
                return salvaged_challenge_rows
            if not isinstance(value, output_schema):
                raise TypeError(
                    f"unexpected hypothesis batch output: {type(value).__name__}"
                )
        except Exception as exc:  # noqa: BLE001
            structured_error = exc
            if strict_actionable:
                # One semantic re-check only. Preserve the original explicit
                # NO_ACTION resolution if this single challenge call fails.
                raise
            logger.warning(
                "hypothesis batch structured output failed; trying bounded JSON repair: %s",
                type(exc).__name__,
            )
            repaired = _invoke_json_fallback(
                self._chat,
                prompt,
                output_schema,
                config=self._invoke_config("batch-json-fallback"),
            )
            if not isinstance(repaired, output_schema):
                raise structured_error from None
            value = repaired

        expected_items = {
            str(item.get("owner_id") or ""): item
            for item in items
            if str(item.get("owner_id") or "")
        }
        rows: dict[str, list[HypothesisProposal]] = {
            row.owner_id: list(row.proposals)
            for row in value.items
            if row.owner_id in expected_items
        }
        # Missing/empty owners are resolved once by the Hypothesis agent after
        # all initial batches have passed admission. Repairing them here as well
        # created two competing closure paths and could hide an omitted owner
        # from the agent's single semantic recovery pass.
        for owner_id, item in expected_items.items():
            if item.get("resolution_repair") != "true" or not rows.get(owner_id):
                continue
            rows[owner_id] = [
                proposal.model_copy(
                    update={
                        "normalization_reasons": list(
                            dict.fromkeys(
                                [
                                    *proposal.normalization_reasons,
                                    BOUNDED_UNRESOLVED_OWNER_REPAIR,
                                ]
                            )
                        )
                    }
                )
                for proposal in rows[owner_id]
            ]
        return rows

    @staticmethod
    def _coerce_envelope(value: Any) -> _ProposalsEnvelope:
        if isinstance(value, _ProposalsEnvelope):
            return value
        if isinstance(value, dict):
            return _ProposalsEnvelope.model_validate(value)
        raise TypeError(
            f"unexpected hypothesis structured output: {type(value).__name__}"
        )

    def _invoke_proposals(self, prompt: str) -> list[HypothesisProposal]:
        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                value = self._invoke_chain(
                    self._get_propose_chain(),
                    _hypothesis_messages(prompt),
                    operation="single",
                )
                return self._coerce_envelope(value).proposals
            except Exception as structured_exc:  # noqa: BLE001
                last_error = structured_exc
                logger.warning(
                    "hypothesis propose structured attempt %d/%d failed: %s",
                    attempt,
                    self._max_attempts,
                    structured_exc,
                )
                # DashScope/OpenAI-compatible gateways occasionally return None
                # instead of a tool call. Retry the same schema through strict
                # JSON text before giving up or falling back to rule candidates.
                try:
                    envelope = _invoke_json_fallback(
                        self._chat,
                        prompt,
                        _ProposalsEnvelope,
                        config=self._invoke_config("single-json-fallback"),
                    )
                    assert isinstance(envelope, _ProposalsEnvelope)
                    logger.info(
                        "hypothesis propose JSON fallback succeeded on attempt %d/%d",
                        attempt,
                        self._max_attempts,
                    )
                    return envelope.proposals
                except Exception as fallback_exc:  # noqa: BLE001
                    last_error = fallback_exc
                    logger.warning(
                        "hypothesis propose JSON fallback %d/%d failed: %s",
                        attempt,
                        self._max_attempts,
                        fallback_exc,
                    )
        assert last_error is not None
        raise last_error

    def propose(
        self,
        argument: Argument,
        paragraph_summary: str,
        original_content: str,
        *,
        user_prompt: str = "",
    ) -> list[HypothesisProposal]:
        return self._invoke_proposals(
            _build_propose_prompt(
                argument,
                paragraph_summary,
                original_content,
                user_prompt,
            )
        )

    def propose_paragraph(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        *,
        user_prompt: str = "",
    ) -> list[HypothesisProposal]:
        return self._invoke_proposals(
            _build_paragraph_propose_prompt(
                paragraph_id,
                paragraph_summary,
                original_content,
                user_prompt,
            )
        )


class QwenJudgmentLlmClient:
    """裁决 LLM seam 的真实 adapter（``JudgmentLlmClient`` Protocol 的第二 adapter）。

    五合一：吃 citations 判 per-argument / per-hypothesis 终态。``JudgmentResult``
    本即扁平信封（``argument_verdicts`` + ``hypothesis_verdicts`` 两 list、无判别联合），
    故直接用 contract schema 经 ``with_structured_output`` 绑定、无需额外信封映射（与
    :class:`QwenParseLlmClient` 同形）。输入压缩铁律见 :func:`_build_judgment_prompt`。
    """

    def __init__(
        self, chat_model: BaseChatModel, *, method: str = "function_calling"
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._chain: Any = None

    def _get_chain(self) -> Any:
        if self._chain is None:
            self._chain = self._chat.with_structured_output(
                JudgmentResult, method=self._method
            )
        return self._chain

    def judge(
        self,
        argument_tree: list[Argument],
        hypotheses: dict[str, list[Hypothesis]],
        citations: dict[str, list[Source]],
        paragraph_list: list[ParagraphRecord],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> JudgmentResult:
        result = self._get_chain().invoke(
            _build_judgment_prompt(
                argument_tree,
                hypotheses,
                citations,
                paragraph_list,
                session_context,
                query_time_range,
            )
        )
        # qwen-max with function_calling 有时返 dict / AIMessage 而非 JudgmentResult 实例
        # (与 parse_tree 同病:大模型在 structured output 上不可靠)。
        # 防御性 coerce:dict → model_validate;其他 → 空裁决(全 KEEP → 未触达 → 逐字节忠实)。
        if isinstance(result, JudgmentResult):
            return result
        if isinstance(result, dict):
            try:
                return JudgmentResult.model_validate(result)
            except Exception:
                pass
        return JudgmentResult()


# --------------------------------------------------------------------------- #
# 重写提议 seam
# --------------------------------------------------------------------------- #


def _is_direct_rewrite_plan_for_prompt(plan: ParagraphRewritePlan | None) -> bool:
    if plan is None:
        return False
    actions = {value.value for value in SearchRewriteType}
    return any(unit.selected_action in actions for unit in plan.action_units) or any(
        action in actions for action in plan.selected_actions.values()
    )


def _build_direct_rewrite_prompt(
    paragraph_id: str,
    original_content: str,
    citations: list[Source],
    rewrite_plan: ParagraphRewritePlan,
) -> str:
    """Compact full-paragraph writer used only when exact-target execution cannot run."""

    units = [
        {
            "item_id": unit.item_id,
            "target_text": unit.target_text,
            "selected_action": unit.selected_action,
            "rewrite_instruction": unit.rewrite_instruction,
            "replacement_fact": unit.replacement_fact,
            "allowed_assertions": unit.allowed_assertions,
            "forbidden_assertions": unit.forbidden_assertions,
        "source_ids": list(unit.supporting_citation_ids),
        }
        for unit in rewrite_plan.action_units
    ]
    source_rows = []
    for source in citations:
        summary = re.sub(r"\s+", " ", source.snippet).strip()[:700]
        source_rows.append(
            f"- source_id={source.source_id}; title={source.title or ''}; "
            f"url={source.locator or ''}; summary={summary}"
        )
    sources = "\n".join(source_rows) or "（无合格外部来源）"
    instructions = " ".join(
        unit.rewrite_instruction or unit.selected_action for unit in rewrite_plan.action_units
    )
    explicit_expand = bool(re.search(r"(?:扩写|扩展|补充|增补|增加)", instructions))
    explicit_compress = bool(re.search(r"(?:压缩|精简|删去|删除|合并重复)", instructions))
    max_ratio = 1.80 if explicit_expand else 1.50
    min_ratio = 0.60 if explicit_compress else 0.70
    return (
        "你是 AI Search Direct 的 Action Rewrite 执行器。Unified Judgment 已完成，"
        "不得重新判断、重新搜索或选择其他动作。请返回完整修订段落。\n"
        "硬约束：\n"
        "1. 仅执行 action_units；未命中的句子尽量逐字保留。\n"
        "2. 标题、Markdown结构、列表项目、课程名、技术名、政策名、数字、单位和配置值必须保留，"
        "除非 FACT_CORRECTION/FACT_UPDATE 明确授权替换。\n"
        f"3. 新段落正文长度必须在原文的 {min_ratio:.0%}～{max_ratio:.0%}；"
        "不得把搜索摘要改写成长篇教材、案例或宣传内容。\n"
        "4. 每个事实补充最多落实一项与目标句直接相关的信息；禁止跨专业、跨层次、跨地区外推。"
        "外部院校、地区或项目的案例只能写成可参考的外部实践；其程序须以本校现行制度为准，"
        "其比例、门槛、学分、学时或成效不得变成本地既有事实或强制指标。国家材料只能表述为"
        "国家层面要求，不得推断为本地政策或已落实事实。\n"
        "5. 正文禁止输出 [[source_id]]、webbody、bocha-ai、URL、source_id、candidate_id。"
        "来源由系统结构化挂载。\n"
        "6. 没有安全且可见的动作时返回空 rewritten_text，不得用同义词替换冒充修订。\n"
        f"paragraph_id={paragraph_id}\n"
        f"action_units={json.dumps(units, ensure_ascii=False)}\n"
        f"admitted_sources=\n{sources}\n\n"
        f"段落原文：\n{original_content}\n"
    )


def _build_rewrite_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    arguments: list[Argument],
    citations: list[Source],
    session_context: SessionContext,
    query_time_range: TimeRange,
    prev_paragraph_text: str | None = None,
    decision_reasons: dict[str, str] | None = None,
    rewrite_plan: ParagraphRewritePlan | None = None,
) -> str:
    """构造重写提议 prompt（PRD §7 输入压缩铁律 + S4 输入 state 适配）。

    T-02：段原文改取 ``paragraph_list.original_content``（每段一份），prompt 按段聚合——
    段原文出现一次、节点只列 ``argument_id`` / ``argument_type``（不再逐节点拷 ``content``）。
    只喂段落摘要 + 段原文 + 段内 argument ``argument_type`` + 段内假说 ``text`` /
    ``relation`` + citation 片段 + 运行背景（session_context / query_time_range）；**不回灌**
    ``status`` / ``argument_weight`` / ``parent_id`` / ``children_ids`` / ``issue_tags`` /
    ``merge_decision``——这些不进 prompt（rewrite_loop 与 argument 状态解耦）。

    S4 输入 state 适配（Writer 风格写作映射 → HypoArgus 已产模型）：
    - **标记核心**：citation 块呈现 ``Source.source_id`` 作标记 id、指示产出文本内嵌
      ``[[source_id]]``（仅池内 id、禁杜撰/篡改）。``source_id`` 绑定 ``Source.source_id``
      （确定性、稳定），标记经主图纯字符串透传流进 ``final_document``，可见 ``[n]`` 与
      ``reference_list`` 装配是下游职责（不在本 adapter）。
    - **snippet 摘录**：citation 用 ``Source.snippet`` 作摘录/提示；HypoArgus ``Source`` 无
      ``formatted_text`` / ``link`` / ``summary`` / ``verbatim_excerpt``，本 prompt 直接从
      ``Source`` 字段构造、不要求主图新增 bibliographic 字段。
    - **链式承接（tier 链式）**：``prev_paragraph_text`` 非空时织入承接块（上一段在终稿里的
      真实文本），保证逐段连贯与层次口径延续；为 ``None``（首触达段前无可承接段）时省略。
    - **tier 忠实**：tier 不经 seam 显式传入——其源为 ``original_content``（原文段落已具象
      本科/高职的章型与编号范式），prompt 指示忠实于原文既有层次结构（重写保真、非从零强制）。
    """

    if _is_direct_rewrite_plan_for_prompt(rewrite_plan):
        assert rewrite_plan is not None
        return _build_direct_rewrite_prompt(
            paragraph_id,
            original_content,
            citations,
            rewrite_plan,
        )

    args_block = "\n".join(
        f"- [节点 {a.argument_id} | type={a.argument_type.value}]"
        for a in arguments
    ) or "（无）"
    # Do not expose every generated hypothesis to the writer.  The structured
    # rewrite plan is the sole authority: supported/conflict rows may be shown
    # with their exact evidence boundary; inconclusive rows are reduced to a
    # cautious direction; refuted rows remain only in forbidden assertions.
    hypothesis_lines: list[str] = []
    if rewrite_plan is not None:
        for row in rewrite_plan.reverse_decisions:
            item_id = str(row.get("item_id") or "")
            target = str(row.get("target_text") or "").strip()
            action = str(row.get("selected_action") or "").strip()
            rewrite_instruction = str(
                row.get("rewrite_instruction") or ""
            ).strip()
            replacement_fact = str(row.get("replacement_fact") or "").strip()
            requirement = str(row.get("evidence_requirement") or "").strip()
            verdict = str(row.get("effective_verdict") or "NO_EVIDENCE").upper()
            reason = str(row.get("reason") or "").strip()
            if verdict == "SUPPORTED" and action:
                evidence_role = str(row.get("evidence_role") or "").upper()
                judgment_mode = str(row.get("judgment_mode") or "").upper()
                if evidence_role == "RATIONALE_SUPPORT" or judgment_mode == "RECOMMENDATION_RATIONALE":
                    line = (
                        f"- [执行动作 {item_id} | SUPPORTED_RATIONALE] {action}"
                        "\n  约束：只能写成建议评估/可考虑，不得写成已经增加、已经实施或已经完成。"
                    )
                else:
                    line = f"- [执行动作 {item_id} | SUPPORTED] {action}"
                if target:
                    line += f"\n  已核验假说：{target}"
            elif verdict == "CONFLICT" and action:
                line = f"- [执行动作 {item_id} | CONFLICT] {action}"
                if target:
                    line += f"\n  存在分歧的假说：{target}"
            elif verdict == "INCONCLUSIVE" and action:
                allowed_citations = [
                    str(value)
                    for value in row.get("allowed_citation_ids", [])
                    if str(value)
                ]
                line = f"- [执行动作 {item_id} | INCONCLUSIVE] {action}"
                if target:
                    line += f"\n  待限定原文主张：{target}"
                if allowed_citations:
                    line += (
                        "\n  已准入局部证据："
                        + "、".join(allowed_citations)
                        + "\n  约束：整体假说仍未完全证实；但可把引用正文直接支持的"
                        "局部事实写入对应句并紧邻标注 Citation，或依据反驳证据删除/"
                        "纠正原文中的错误局部命题。不得把局部证据外推为当前学校已实施、"
                        "已达成或必须执行整个建议。"
                    )
                else:
                    line += (
                        "\n  约束：不得采用未证实假说，只能处理上述原文主张的"
                        "确定性或口径，不得新增外部事实。"
                    )
            else:
                continue
            if rewrite_instruction:
                line += f"\n  执行指令：{rewrite_instruction}"
            if replacement_fact:
                line += f"\n  必须落实的新事实：{replacement_fact}"
            if requirement:
                line += f"\n  证据要求：{requirement}"
            if reason:
                line += f"\n  裁决理由：{reason}"
            hypothesis_lines.append(line)
    hyp_block = "\n".join(hypothesis_lines) or "（无可写入假设；被反驳或未准入内容仅见禁止边界）"
    cit_block = (
        "\n".join(
            f"- [标记 id={o.source_id} | {o.kind.value} | {o.origin}] "
            f"{o.title or ''}\n  {o.snippet}"
            for o in citations
        )
        or "（无）"
    )
    summary_block = (
        f"段落摘要：\n{paragraph_summary}" if paragraph_summary else "段落摘要：（无）"
    )
    original_block = (
        f"段落原文：\n{original_content}" if original_content else "段落原文：（无）"
    )
    prev_block = ""
    if prev_paragraph_text:
        prev_block = (
            f"\n上一段终稿文本（承上启下衔接，本章开头不得加独立前言段，"
            f"以公文短语织入正文首句）：{prev_paragraph_text}\n"
        )
    plan_block = (
        json.dumps(
            rewrite_plan.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        )
        if rewrite_plan is not None
        else "（兼容调用：未提供结构化改写计划）"
    )
    retry_block = ""
    if rewrite_plan is not None and rewrite_plan.retry_candidate:
        retry_block = (
            "\n上一轮候选文本（仅用于定点修复，不得照搬其中的错误）：\n"
            f"{rewrite_plan.retry_candidate}\n"
            "上一轮质量违规："
            + "、".join(rewrite_plan.retry_violations or ["UNKNOWN_QUALITY_FAILURE"])
            + "\n修复原则：缺失事实从段落原文逐字恢复；Citation错配时删除错误新增断言及标记；"
            "不得换成另一条未经证实的政策或事实。\n"
        )
    return (
        "你是论证公文修订器。证据裁决已经完成；裁决决定改写力度和边界，不决定是否允许修改。"
        "请严格执行下方结构化改写计划，产出非空的完整修订段落。\n"
        "写作约束：\n"
        "- 替换单位是完整 paragraph_id：只修改诊断涉及的句子，未涉及部分尽量逐字保留；"
        "必须原样保留标题、图片 Markdown、表格行数与结构、列表编号、脚注和原始换行，禁止删除章节标题；\n"
        "- FORWARD_ORIGINAL_CLAIM 是原文主张：SUPPORTED 可保留并增强；REFUTED 必须纠错、"
        "删除或弱化；CONFLICT 改为条件化/分情况/并列观点；INCONCLUSIVE 只能降低确定性、"
        "删除无证据强归因或做编辑优化。\n"
        "- REVERSE_REVISION_HYPOTHESIS 是修订建议：SUPPORTED 可采用；REFUTED 不得采用，"
        "只作为负向约束；CONFLICT 仅部分或条件化采用；INCONCLUSIVE 不等于无证据："
        "若该 item 的 allowed_citation_ids 非空，可写入这些引用直接支持的局部事实或"
        "理由并逐句标注，但不得宣称整个假说已证实；若为空，则只能做原文封闭式审慎编辑。\n"
        "- 同一段落的兼容动作必须合并为一版文本。allowed_assertions 是可写边界，"
        "forbidden_assertions 与 rejected_hypothesis_ids 是硬禁止项。claim_evidence_map 按item_id"
        "绑定主张与允许Citation，任何新增断言只能使用其对应item允许的source_id，禁止在段落来源池中交叉取用。\n"
        "- RATIONALE_SUPPORT / RECOMMENDATION_RATIONALE 只能支持修订建议的理由，不能证明当前课程已经设置、增加或实施该内容；此类内容只能写成‘建议评估/可考虑’，且不得改写为既成事实。"
        "- paragraph_role 是段落业务角色：METADATA只能格式校正，禁止追加课程、政策或论证内容；"
        "TABLE必须保持行列、数值和项目集合，并保持每个Markdown表格物理行仍为单行，"
        "单元格内原有 `<br>` 数量不得改变，禁止把 `<br>` 替换为普通换行；"
        "COURSE_DESCRIPTION不得跨课程引入内容，必须保留共建企业、典型任务、教学内容等"
        "字段及其先后顺序，并逐字保留原文中的技术名词、产品名、缩写和证书名；"
        "GRADUATION_REQUIREMENT必须逐项保留条件、数字与证书名称。\n"
        "- protected_assertions 是由原文表格、上下文或文内计算验证的事实；必须完整保留其"
        "主体、关系、数字、单位和范围，不得删除、弱化或改写成模糊说法。\n"
        "- EDITORIAL_REWRITE 只做长句拆分、重复压缩、结构调整、术语统一、逻辑衔接、"
        "表达清晰化和绝对化措辞弱化；不得新增任何原文没有的事实、课程内容、技术实体、"
        "教师或基地条件、实施建议、因果关系、培养效果、行业价值判断。即使使用“可考虑、"
        "可能、有助于、尚待论证”等审慎措辞，也仍属于新增断言，禁止写入；assertions_added"
        " 必须为空。\n"
        "- EDITORIAL_REWRITE 的合格输出必须形成可审计的结构改进：NARRATIVE 将三个以上并列要求拆成完整句或项目；COURSE_DESCRIPTION 保留原字段和顺序，将典型任务、教学内容、能力要求分成至少两个清晰层次；TABLE 表体逐字节不动，仅将表后多个指标拆成独立说明。仅增加‘包括/课程要求/本表用于’，仅替换分号与句号，或只增加一处换行，均视为无效输出。\n"
        "- 保持正式教务公文文体，禁止新增‘我们/我们的/他们/学生们/毕业后，他们/致力于/旨在培养出’等口语化或宣传化表达；不得拆开中文专名，不得删除‘坚定理想信念、社会使命感、自觉遵守、较复杂、直接参与、完整、唯一’等要求、程度或范围限定词，也不得把‘产教孪生、厂中校模式’等具体机制替换为更宽泛概念。"
        "- 不得仅在原文前添加“具体而言/同时/此外/总体而言”，不得仅追加“沿用原有口径/"
        "进一步梳理”等泛化说明来冒充重写。除证据纠错外，至少完成一项可核验的实质编辑："
        "拆分过长句、合并重复表达、重组并列层次、修正指代或统一术语。若没有可执行机会，"
        "返回空文本，由质量门禁决定是否跳过。\n"
        "- 证据型改写的每条新增外部主张必须分别映射真实 Citation；Citation 必须与主张的"
        "主体、对象、关系、范围一致，不得从单一企业外推其他企业或学校要求，也不得用普通"
        "技术文章证明“官方推荐”或“最新行业标准”。技术介绍、厂商产品说明、培训机构课程宣传和就业岗位列表只能作为背景，不能单独支持‘本专业应增加某课程/技术’；修订建议的Citation必须明确涉及课程、教学、人才培养、专业标准、岗位能力或已识别的能力缺口。政策中的“应达到”只能证明规范要求，"
        "不能证明本专业“已经达到”；其他学校“达到100%”也不能证明当前学校达到100%。"
        "原文内部统计事实应原样保留且通常不附外部Citation。无Citation时，重写后的每个"
        "内容句都必须能够在段落原文中找到直接对应的信息，不得添加总结性效果句。\n"
        "- 忠实于段落原文 ``段落原文`` 既有的层次与章型结构（本科/高职的章型术语、编号范式、"
        "表格与密集长段口径），重写保真而非从零强制 tier 结构；\n"
        "- 支撑论点 / 数据 / 结论的句子须内嵌 `[[source_id]]` 中性双括号标记（内为下方"
        "「检索素材」给出的 ``标记 id``），把标记放在支撑对应论点的句子处；多论据可并列叠加"
        "（如 `[[id1]][[id2]]`），同一素材复用同 id；仅可使用下方已给定的池内 ``标记 id``，"
        "禁止新增 / 篡改 / 杜撰引用；不自行生成可见 ``[n]`` 序号。\n\n"
        f"[段落 {paragraph_id}]\n{summary_block}\n\n{original_block}\n\n"
        f"结构化改写计划：\n{plan_block}\n{retry_block}\n"
        f"节点：\n{args_block}\n\n假设：\n{hyp_block}\n\n"
        f"检索素材：\n{cit_block}{prev_block}\n\n"
        f"运行背景：current_time={session_context.current_time.isoformat()}"
        f"、user_prompt={session_context.user_prompt or '（无）'}"
        f"、时间窗={query_time_range.start}~{query_time_range.end}"
    )


REWRITE_SYSTEM_INSTRUCTIONS = """\
你是教务公文重写子智能体，对既有「人才培养方案」类公文的单个段落做风格忠实重写（非从零展开）。
你必须严格遵循下方「风格指南」：公文范式、对应层次（本科/高职）的子风格、术语与 _Avoid_、boilerplate、few-shot 范例章。
机械规则（中文数字编号、禁讲客体、意识形态逐字与归位、引用查臆造等）由 linter 兜底；下方只列风格指南散文未覆盖、模型须主动遵守的写作约束。

1. 重写保真：替换单位是完整 paragraph_id，只修改诊断涉及的句子，未涉及部分尽量逐字保留；原样保留标题、图片 Markdown、表格行数与结构、列表编号、脚注和原始换行，禁止删除章节标题。忠实于「段落原文」既有的层次与章型结构（本科/高职的章型术语、编号范式、表格与密集长段口径），重写而非从零强制 tier 结构——原文是表则保表、是密集长段则保密集长段、是子节序号则保子节序号，不得把长段拆成无序 bullet、亦不得把表压成散文。
   Markdown表格中的每个物理行必须保持为单行，原有 `<br>` 分隔符数量不得改变；课程条目必须保留共建企业、典型任务、教学内容等字段及其顺序，并逐字保留技术名词、产品名、缩写和证书名。
2. 衔接与开篇：经 ``prev_paragraph_text`` 与上一段衔接；段开头不加独立前言段、不加「如下表所示」式导引句——以公文短语织入正文首句，禁讲客体（无「我们」「接下来」等）。
3. 章型细结构（风格指南散文未细化、且 linter 不强制、模型易漂移者，重写时须忠实保留原文已有的细结构）：
   - 本科「培养目标与培养规格」合章的 `### （二）培养规格` = `#### 1.思政要求` `#### 2.素质要求` `#### 3.知识要求` `#### 4.能力要求` 四子节（思政独立成项）；`#### 1.思政要求` = **密集长段**（boilerplate 政治理论串整段论述，逐字串织入正文长句，不以 `1)2)3)` 编号条目拆散、亦不以无序 bullet 替）；`#### 4.能力要求` = `|职业能力|职业能力解构|` 式表（思政素质/通用基础/专业核心能力合并入表综合解构，多值单元格 `<br>` 编号密集列表）；素质/知识子节以密集长段或 `1)xxx<br>2)xxx` 编号条目展开。**本科培养规格不用无序 bullet 列表**（bullet 是高职合章口径）。
   - 高职「培养目标与培养规格」合章的 `### （二）培养规格` = `#### 1.素质` `#### 2.知识` `#### 3.能力` 三子节（思政并入素质、不设独立思政子项），各以无序密集 bullet 列表（`- xxx；`）展开，不以表格压缩、不以 `1)2)` 有序编号列表精简、不以叙述段替。
   - 独立「培养规格」章（无培养目标子节，不分本/高职）按黄金章型用单一指标表呈现，不适用上述列表/分节约束、须含表。
   - 课程设置章：课程设置列表用 `1.`/`（1）` 中文数字分点结构（公共课程/专业课程 → 通识必修/通识选修等），不以简略表替；学时学分总表用 markdown 表；专业核心课程教学内容与要求用 `#### N 课程名` 条目式（每条含共建企业/典型工作任务/教学内容等结构化散文，不以表替）；通识必修思政课须列课程全名逐字串（「习近平新时代中国特色社会主义思想概论」「思想道德与法治」「马克思主义基本原理」等），不以「思政类」「思政课程」等概括。
4. 各段禁 AI 空泛总结词（「旨在构建」「确保符合」「致力于」「助力」等），公文用密集列举与事实陈述。
   同时禁止只添加「具体而言」「同时」「此外」「总体而言」或泛化注释来形成表面差异；
   无Citation的编辑改写不得新增原文没有的教师/基地条件、技术实体、课程建议、因果效果、行业价值判断；使用“可考虑、可能、有助于、尚待论证”等审慎措辞也不能豁免。
   改写必须完成句法拆分、冗余压缩、并列结构重组、术语统一、事实纠错或证据增强中的至少一项。
5. 引用标注（仅当传入了检索素材池时）：支撑论点/数据/观点/结论的句子须附 `[[source_id]]` 内联标记（中性双括号、内为池中稳定 ``source_id``），把标记放在支撑对应论点的句子处；多论据可并列叠加 `[[id1]][[id2]]`，同一素材复用同 id；仅可使用池内 ``source_id``，禁止新增/篡改/编造引用；不自行生成可见 `[n]` 序号（由下游装配）。

输出字段（按提供的结构化 schema 给定，按字段填，不要再输出 JSON 文本）：
- revised_text / rewritten_text：两者填写相同的非空完整替换段落。
- change_summary：简述纠错、增强、平衡、审慎或编辑动作。
- rewrite_mode：使用结构化计划中的 primary_mode。
- used_citation_ids：仅列实际写入正文的 source_id；无证据的编辑改写必须为空。
- rejected_suggestions：列出未采纳的反向假说。
- confidence：对本次改写边界执行正确性的置信度。
- assertions_added：列出相对原文新增的断言；没有则为空。
- assertion_citation_map：每条新增事实断言必须映射到真实 source_id；编辑性改写不得新增事实。
"""

REWRITE_COMPACT_RETRY_INSTRUCTIONS = """\
你是人才培养方案段落修订器。上一轮为空、无实质变化或未通过质量校验，请只返回一版完整、
非空且有实质文字变化的 revised_text/rewritten_text。
硬约束：
1. 原样保留标题、表格、列表、图片及 protected_assertions 中的主体、关系、数字和单位；
2. EDITORIAL_REWRITE 不得新增事实、数字、机构、政策、标准或 Citation，assertions_added 为空；
3. 证据型新增外部主张必须逐条使用真实 [[source_id]]，且主体、对象、关系、范围与引文一致；
4. 不确定内容降级为审慎表述；不得伪造证据；
5. assertions_added 与 assertion_citation_map 必须如实填写。
6. 禁止以添加“具体而言/同时/此外”或通用说明作为唯一变化；至少完成一项实质句法或语义编辑。
7. 对 PROTECTED_ASSERTION_DROPPED / ORIGINAL_NUMERIC_FACT_DROPPED，必须从原文恢复全部数字、单位与对应指标；
8. 对 CITATION_CLAIM_MISMATCH，删除不受支持的新增断言和错误Citation。政策要求、其他学校案例不得证明当前专业已实现的结果；
9. 对表格或列表，只改表外说明或单元格内措辞，禁止减少行、列、编号与事实项。
10. 对 EDITORIAL_NOVEL_ASSERTION / NOVEL_ASSERTION_WITHOUT_CITATION，必须删除所有原文中
    不存在的新教师、新基地、新技术、新课程内容、新建议、新因果关系、新培养效果和行业价值判断；
    “可考虑/可能/有助于/尚待论证”不能作为保留新增内容的理由。
11. 对 REWRITE_CHANGED_TABLE_CELL_BREAKS / REWRITE_BROKEN_TABLE_ROW，恢复原表每个物理行与
    `<br>` 分隔，不得在表格单元格内插入普通换行。
12. 对 ORIGINAL_TECHNICAL_TERM_DROPPED / REWRITE_CHANGED_COURSE_FIELD_STRUCTURE，逐字恢复
    原文技术名词、缩写、共建企业、典型任务和教学内容字段，不得合并或调换字段。
13. 对 FORMAL_STYLE_VIOLATION / BROKEN_CJK_TOKEN_SPACING / ORIGINAL_DOMAIN_TERM_DROPPED /
    SEMANTIC_INTENSITY_CHANGED，恢复正式公文语气、中文专名、具体机制及程度范围限定词。
14. RATIONALE_SUPPORT 只能写成建议，禁止写成课程‘已增加/已设置/已实施’。
15. 对 EVIDENCE_REWRITE_WITHOUT_EVIDENCE_DELTA，不得只给原文已有句子挂 Citation；
    必须从准入引文中提取一条与目标命题直接相关的新局部事实、必要性理由或适用边界，
    写入对应句并紧邻标注 [[source_id]]。若素材不能提供这种证据增量，则返回空文本。
"""


REWRITE_ACTION_ONLY_RETRY_INSTRUCTIONS = """\
你是裁决动作执行器。前一候选未形成合格重写，本轮只执行结构化改写计划中的一条主 Hypothesis 动作。
必须定位 reverse_decisions 中 target_text 对应的原文句子并产生可见、实质且最小化的文本变化：
- SUPPORTED：保留事实边界，并把真实准入 Citation 紧贴到受支持的对应句；证据给出时间、范围或口径时按证据限定。
- REFUTED：仅按反驳证据纠正 target_text 对应主张，不改动无关句。
- CONFLICT：把 target_text 改为分条件、分口径或存在差异的平衡表述，并保留正反 Citation。
- INCONCLUSIVE：不得采用未证实新事实；必须把 target_text 中的实际成效、强归因、绝对化或无口径结论改为计划性、规范性、限定性或待核验表述。
禁止原样返回段落，禁止只加连接词或通用说明。未触及内容逐字保留；标题、表格、列表、数字、技术名词及 Markdown 结构必须完整保留。
输出仍须满足结构化 schema。
"""

_AUDIT_TAG = "【引用自审】"

_REWRITE_AUDIT_INSTRUCTIONS = """\
你是引用质检自审员，只做一件事：判断下面重写段是否存在「源自某条检索素材原文（改写或照搬）
却未挂对应 [[source_id]] 标记」之处。这是改写型「派生未标」自审——照抄型已由结构 lint 就地拦住，
不必再报照抄。

判定准则：
- 仅当重写段某处确系源自某条素材的原文（改写或照搬）且该处无对应 [[source_id]] 标记时方报违规。
- 不报「池内某条素材未被使用」——不使用某条引用不违规。
- 无违规时返回空数组，不要臆造违规。
"""


def _thinking_extra_body(enable_thinking: bool, thinking_budget: int | None) -> dict[str, Any] | None:
    """qwen3 thinking 经 OpenAI-compatible ``extra_body`` 注入（DashScope 透传）。

    qwen-max 非 thinking 模型，此旋钮为质量逃生舱（ADR-0006 唯一刻意分歧）。关（默认）时返回
    ``None``，链路与主智能体 factory 完全一致——draft 链 thinking 恒关，不付 thinking 延迟税。
    """

    if not enable_thinking:
        return None
    body: dict[str, Any] = {"enable_thinking": True}
    if thinking_budget is not None:
        body["thinking_budget"] = thinking_budget
    return body


def _infer_tier(original_content: str) -> str:
    """从段原文启发式继承 tier（本科/高职）——不经 seam 显式传入、不动主图。

    rewrite_loop 不从主图引 tier 字段（PRD：tier 经 ``original_content`` 继承 + 链式传播）。
    原文含高职/专科/基本修业年限标记 → 高职；否则默认本科（本科为人才培养方案常见口径）。
    tier 仅喂 linter 的 tier 门控规则（political_theory / affective）；推断不准只致漏报
    （不致假阳），意识形态逐字由 prompt + audit + rubric 兜底。
    """

    if (
        "高职" in original_content
        or "专科" in original_content
        or "基本修业年限" in original_content
    ):
        return "高职"
    return "本科"


def _build_rewrite_draft_prompt(
    inp: RewriteLoopInput,
    style_guide_prose: str,
    *,
    revise_violations: list[Violation] | None = None,
) -> str:
    """draft / revise 共用 prompt 串（system 指令 + 风格指南散文 + 段上下文 + 违规附录）。

    单串 invoke（非 ``[SystemMessage, HumanMessage]``）：``with_structured_output().invoke(str)``
    把串作 HumanMessage，经 ``config={"callbacks":...}`` 透传 langfuse。``revise_violations`` 置位
    时切修正口径（含违规清单），不回灌上一稿正文——违规 message 已含规则名与片段，足供定位规避。
    """

    base = _build_rewrite_prompt(
        inp.paragraph_id,
        inp.paragraph_summary,
        inp.original_content,
        inp.arguments,
        inp.citations,
        inp.session_context,
        inp.query_time_range,
        inp.prev_paragraph_text,
        inp.decision_reasons,
        inp.rewrite_plan,
    )
    suffix = ""
    if revise_violations:
        vlist = "\n".join(f"- [{v.rule}] {v.message}" for v in revise_violations)
        suffix = (
            "\n\n上一轮产出检出以下违规，请在重写该段时全部规避：\n"
            f"{vlist}\n"
        )
    if inp.rewrite_plan is not None and inp.rewrite_plan.prompt_variant == "COMPACT_RETRY":
        return f"{REWRITE_COMPACT_RETRY_INSTRUCTIONS}\n\n{base}{suffix}"
    if inp.rewrite_plan is not None and inp.rewrite_plan.prompt_variant == "ACTION_ONLY_RETRY":
        return f"{REWRITE_ACTION_ONLY_RETRY_INSTRUCTIONS}\n\n{base}{suffix}"
    return (
        f"{REWRITE_SYSTEM_INSTRUCTIONS}\n\n### 风格指南\n{style_guide_prose}\n\n{base}{suffix}"
    )


def _build_direct_judgment_action_prompt(
    paragraph_id: str,
    original_content: str,
    citations: list[Source],
    rewrite_plan: ParagraphRewritePlan,
) -> str:
    unit = rewrite_plan.action_units[0]
    target = unit.target_text.strip()
    target_index = original_content.find(target) if target else -1
    if target_index >= 0:
        radius = 1200
        local_context = original_content[
            max(0, target_index - radius): min(
                len(original_content), target_index + len(target) + radius
            )
        ]
    else:
        local_context = original_content[:2600]
    compact_source_rows = []
    for source in citations:
        summary = re.sub(r"\s+", " ", source.snippet).strip()[:650]
        compact_source_rows.append(
            f"- source_id={source.source_id}; title={source.title or ''}; "
            f"url={source.locator or ''}; summary={summary}"
        )
    source_rows = "\n".join(compact_source_rows) or "（无合格来源）"
    allowed_ids = list(unit.supporting_citation_ids)
    repair_block = ""
    if rewrite_plan.retry_candidate or rewrite_plan.retry_violations:
        repair_block = (
            "\n这是首次 Unified Rewrite 的唯一一次定向修复。"
            f"\nprevious_replacement={rewrite_plan.retry_candidate[:1800]}"
            f"\nquality_violations={json.dumps(rewrite_plan.retry_violations, ensure_ascii=False)}"
            "\n只修复这些明确问题，不得扩大修改范围。"
        )
    return (
        "你是 AI Search Direct 的精确 Action Rewrite 执行器。Unified Judgment 已经完成。"
        "只替换 target_before，不得重写整段，不得选择新动作。\n"
        "硬约束：\n"
        "1. target_before 必须逐字等于给定 target_text；replacement_text 只返回该目标句的新文本。\n"
        "2. 未被目标覆盖的原文由程序保留；不要在 replacement_text 中复制前后文。\n"
        "3. FACT_CORRECTION/FACT_UPDATE 只落实 replacement_fact；EVIDENCE_AUGMENT 最多补充一项"
        "由 admitted sources 直接支持、且与当前专业/层次/主体一致的信息。\n"
        "4. PARTIAL_SUPPORT_REWRITE 只修改支持或冲突的局部；CAUTIOUS_REWRITE 只降低绝对化、"
        "既成成效或强因果；EDITORIAL_REWRITE 不得新增事实。\n"
        "5. 保留目标句中的课程名、技术名、政策名、数字、单位和规范强度，除非动作明确授权纠正。\n"
        "6. 正文禁止输出 [[source_id]]、URL、webbody、bocha-ai、source_id、candidate_id。"
        "used_citation_ids 只填实际采用的 admitted source_id，最多3个；无新增外部事实时为空。\n"
        "7. epistemic_operation 对 Direct 动作统一返回 SEMANTIC_LOCKED_REWRITE。"
        "无法安全执行则 executed=false。\n"
        f"paragraph_id={paragraph_id}\n"
        f"hypothesis_id={unit.hypothesis_id}\n"
        f"selected_action={unit.selected_action}\n"
        f"rewrite_instruction={unit.rewrite_instruction}\n"
        f"replacement_fact={unit.replacement_fact}\n"
        f"target_text={target}\n"
        f"allowed_source_ids={json.dumps(allowed_ids, ensure_ascii=False)}\n"
        f"allowed_assertions={json.dumps(unit.allowed_assertions, ensure_ascii=False)}\n"
        f"forbidden_assertions={json.dumps(unit.forbidden_assertions, ensure_ascii=False)}\n"
        f"{repair_block}\n"
        f"admitted_sources=\n{source_rows}\n\n"
        f"目标附近上下文（只用于理解和定位）：\n{local_context}"
    )


def _build_judgment_action_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    citations: list[Source],
    rewrite_plan: ParagraphRewritePlan,
) -> str:
    """Compact final executor for one already searched and judged Hypothesis.

    This is not a coverage fallback.  It is invoked only after the normal
    writer failed and receives the same external Search/Judgment plan.  The
    outer semantic quality gate remains authoritative.
    """

    if (
        rewrite_plan.action_units
        and rewrite_plan.action_units[0].selected_action
        in {value.value for value in SearchRewriteType}
    ):
        return _build_direct_judgment_action_prompt(
            paragraph_id,
            original_content,
            citations,
            rewrite_plan,
        )

    unit = rewrite_plan.action_units[0] if rewrite_plan.action_units else None
    target = unit.target_text.strip() if unit is not None else ""
    verdict = (
        unit.effective_verdict.value.upper() if unit is not None else "NO_EVIDENCE"
    )
    action = unit.selected_action.strip() if unit is not None else ""
    hypothesis_id = unit.hypothesis_id if unit is not None else ""
    claim_type = unit.claim_type.value if unit is not None else "DESCRIPTIVE_CONTENT"
    rewrite_policy = unit.rewrite_policy.value if unit is not None else "NO_OP"
    execution_kind = (
        unit.rewrite_execution_kind.value if unit is not None else "PRESERVE_EXACT"
    )
    policy_instructions = {
        "CAUTIOUS_OUTCOME_REWRITE": (
            "仅处理未经证实的既成成效：可改为建设目标、实施方向或待评价结果；"
            "不得把规范要求、方案配置或文内事实改成“可能/计划/待核验”。"
        ),
        "CAUTIOUS_COMPLIANCE_REWRITE": (
            "仅处理与外部政策、标准或岗位要求的匹配结论：限定匹配范围或改成"
            "需要按对应标准逐项验证；不得新增标准名称，不得弱化方案内部要求。"
        ),
        "WEAKEN_CAUSALITY": (
            "仅处理强因果关系：弱化“确保、必然导致、直接提升”等因果强度，"
            "完整保留原主体、原因、结果和已有数字。"
        ),
        "CLARIFY_QUANTIFIED_SCOPE": (
            "仅处理外部量化结果：全部保留原数字和单位，明确其统计口径、计划值"
            "或方案列示值；不得编造实际完成情况，不得机械追加“待核验”。"
        ),
        "INTERNAL_CALCULATION_CORRECTION": (
            "仅按文内可复算结果纠正算术错误；不得修改其他配置和外部事实。"
        ),
        "INTERNAL_CONSISTENCY_CORRECTION": (
            "仅纠正文内可定位的前后矛盾；不得引入外部事实。"
        ),
        "PRESERVE_NORMATIVE_STRENGTH": (
            "允许重组句式、拆分长句和消除重复，但必须保留“应、须、必须、不得、"
            "方可”等规范强度和原有义务主体；不得增加可能、预期、努力或待核验。"
        ),
        "PRESERVE_CONFIGURATION": (
            "允许规范句式和结构，但必须逐字保留学制、学位类型、学分、学时、"
            "周数、课程属性和毕业门槛，不得引入通常、一般或待核验。"
        ),
        "PRESERVE_METADATA": (
            "只允许把元数据改成等价、清晰的规范表达；字段和值必须完整保留，"
            "不得增加解释、事实或不确定性。"
        ),
        "PRESERVE_FORM_FIELD": (
            "允许整理字段表达和并列结构，但字段、上传/审批动作及强制性必须完整保留。"
        ),
        "PRESERVE_AND_CLARIFY": (
            "允许拆分长句、压缩重复、统一术语和改善逻辑衔接；所有原有实体、"
            "技术名词、数字、关系和结论强度必须保持，不得新增事实。"
        ),
    }.get(rewrite_policy, "当前策略不允许语义执行，应返回executed=false。")
    reason = next(
        (
            str(row.get("reason") or "").strip()
            for row in rewrite_plan.reverse_decisions
            if str(row.get("item_id") or "") == hypothesis_id
        ),
        "",
    )
    citations_block = (
        "\n".join(
            f"- [{source.source_id}] {source.title or ''}\n  {source.snippet}"
            for source in citations
        )
        or "（无准入Citation）"
    )
    retry_block = ""
    if rewrite_plan.retry_violations or rewrite_plan.retry_candidate:
        violation_guidance: list[str] = []
        for violation in rewrite_plan.retry_violations:
            code = str(violation).split(":", 1)[0]
            guidance = {
                "GRAMMAR_PUNCTUATION_ERROR": (
                    "恢复成对标点和完整句末标点，删除重复逗号、句号或不配对括号。"
                ),
                "REWRITE_CHANGED_COURSE_FIELD_STRUCTURE": (
                    "保持课程字段名称、顺序和项目集合不变，只在字段值内部重组表达。"
                ),
                "REWRITE_CHANGED_TABLE_STRUCTURE": (
                    "逐行恢复原Markdown表格，不得增删行列，只改目标单元格内措辞。"
                ),
                "REWRITE_CHANGED_TABLE_COLUMNS": (
                    "每一表格行的竖线数量必须与原文完全一致。"
                ),
                "NORMATIVE_STRENGTH_WEAKENED": (
                    "原文的应、须、必须、不得、方可等规范词必须原样保留。"
                ),
                "EXTERNAL_ASSERTION_WITHOUT_CITATION": (
                    "删除上一候选新增的外部事实、效果、政策或行业判断，只保留原文已有信息。"
                ),
                "NOVEL_ASSERTION_WITHOUT_CITATION": (
                    "删除原文不存在的新主张，不要换成另一条新主张。"
                ),
                "CONFIGURATION_VALUE_CHANGED": (
                    "恢复全部学制、学位、学分、学时、周数、课程属性和毕业门槛。"
                ),
                "METADATA_CHANGED": "恢复原字段和值，只允许等义格式规范。",
                "FORM_FIELD_CHANGED": "恢复原表单字段、动作和强制性。",
                "EDITORIAL_MINOR_ONLY": (
                    "不要只增删个别虚词；若无法完成结构、重复或逻辑层面的改进，返回executed=false。"
                ),
                "INSUBSTANTIVE_REWRITE": (
                    "若无法完成可见的结构、重复或逻辑改进，返回executed=false。"
                ),
                "LOW_VALUE_SEMANTIC_LOCKED_REWRITE": (
                    "禁止只替换几个近义词。长段应压缩重复论述并重组至少两个句子或层次；"
                    "短句应完成明确的句法重组，否则返回executed=false。"
                ),
                "REWRITE_DUPLICATED_CONTENT": (
                    "删除新增的重复句、重复注释或重复列表项，每项信息只保留一次。"
                ),
                "COMPLIANCE_CLAIM_STRENGTHENED": (
                    "不得把“对接”强化成“逐项匹配/完全符合”；改为限定范围或需要逐项核验。"
                ),
                "COMPLIANCE_SCOPE_LIMITATION_NOT_VISIBLE": (
                    "必须明确写出适用条件、适用范围、需结合实际核验或仅供对照，"
                    "不能只换一个合规动词。"
                ),
                "OUTCOME_REWRITE_ACTION_NOT_VISIBLE": (
                    "只有原文明确声称成效已经发生时，才能改为目标、计划或待评价结果；"
                    "不得用近义词替换冒充成效降级。"
                ),
                "OUTCOME_POLICY_APPLIED_TO_NORMATIVE_REQUIREMENT": (
                    "该目标属于必须、至少、方可等规范要求，禁止改成目标、计划、争取或预期。"
                ),
            }.get(code)
            if guidance and guidance not in violation_guidance:
                violation_guidance.append(guidance)
        retry_block = (
            "\n这是唯一一次局部重试。上一轮局部候选："
            f"{rewrite_plan.retry_candidate or '（空）'}\n"
            "上一轮违规："
            f"{json.dumps(rewrite_plan.retry_violations, ensure_ascii=False)}\n"
            "逐项修复规则："
            + ("；".join(violation_guidance) if violation_guidance else "按违规代码恢复原文约束")
            + "\n"
            "必须逐项修复；仍只返回目标句 replacement_text，不得改写整段。\n"
        )
    return (
        "你是Judgment动作的最终执行器。检索与裁决已经完成，不得重新提出假说，也不得自行选择其他修改。"
        "只执行下方一条selected_action，并且只返回目标句的replacement_text，不得重写整段。\n"
        "硬约束：\n"
        "1. 必须对‘原文定位主张’产生可见且最小的实质变化；未涉及文字尽量逐字保留。\n"
        "2. 标题、Markdown表格行列、列表编号、数字、单位、技术名词、机构名和原有字段顺序必须保留；"
        "只有反驳证据明确授权的内容可纠正。\n"
        "3. INCONCLUSIVE不是统一降低确定性。必须严格依据claim_type与rewrite_policy执行："
        "规范要求、方案配置、元数据、表单字段和文内已核验事实不得改成“可能、通常、计划、"
        "待核验”；SUPPORTED/REFUTED/CONFLICT只能使用下方准入Citation支持的边界。\n"
        "4. 当前资料即使存在也只是RELATED（相关背景），不构成直接支持；正文不得输出"
        "[[source_id]]，assertions_added和used_citation_ids必须为空。\n"
        "5. 禁止原样返回；禁止只增删“显著、明显、进一步、有效”等程度词；"
        "禁止在原句后机械追加“待核验/以最终为准”而不改变核心主张。\n"
        "6. target_before必须逐字等于原文定位主张；executed=true时replacement_text必须"
        "是非空且有实质变化的局部替换文本；无法安全执行则executed=false并填写skip_reason。\n\n"
        "7. 质量要求：禁止只做“依据→根据、实行→实施、唯一→独特”等近义词替换。"
        "当target_before超过300字且策略为PRESERVE_*时，必须在不改变事实的前提下完成"
        "实质冗余压缩和句群重组：通常压缩5%～20%，至少重组两个句子或两个并列层次；"
        "不得把自然、准确的原词替换成抽象生硬词。表格不得增删行列，也不得重复注释。"
        "短目标必须完成明确的句法、范围、因果或规范表达改进，而不是只改几个字。\n"
        "8. epistemic_operation必须且只能选择下列一个枚举："
        "WEAKEN_ABSOLUTE_CLAIM、FACT_TO_GOAL、FACT_TO_PLAN、FACT_TO_CONDITION、"
        "ADD_SCOPE_LIMITATION、ADD_VERIFICATION_BOUNDARY、WEAKEN_CAUSALITY、"
        "CLARIFY_STATISTICAL_SCOPE、SEMANTIC_LOCKED_REWRITE、"
        "NO_SAFE_OPERATION，且 replacement_text 中必须能看见该操作。\n"
        "操作必须与rewrite_policy白名单一致，不能因为出现“应、必须、全部、确保”等单个词"
        "就跳过ClaimType判断。没有允许的安全操作时返回executed=false。\n"
        f"当前策略说明：{policy_instructions}\n"
        f"{retry_block}\n"
        f"paragraph_id={paragraph_id}\n"
        f"hypothesis_id={hypothesis_id}\n"
        f"段落摘要：{paragraph_summary or '（无）'}\n"
        f"原文定位主张：{target or '（未提供，必须依据selected_action在原文中定位）'}\n"
        f"证据结论：{verdict}\n"
        f"claim_type：{claim_type}\n"
        f"rewrite_policy：{rewrite_policy}\n"
        f"rewrite_execution_kind：{execution_kind}\n"
        f"selected_action：{action}\n"
        f"裁决理由：{reason or '（无）'}\n"
        f"allowed_assertions：{json.dumps(rewrite_plan.allowed_assertions, ensure_ascii=False)}\n"
        f"forbidden_assertions：{json.dumps(rewrite_plan.forbidden_assertions, ensure_ascii=False)}\n"
        f"protected_assertions：{json.dumps(rewrite_plan.protected_assertions, ensure_ascii=False)}\n"
        f"primary_mode：{rewrite_plan.primary_mode.value}\n\n"
        f"段落原文（只用于定位，禁止整段输出）：\n{original_content}\n\n"
        f"RELATED资料（仅供理解，不得作为正文支持依据）：\n{citations_block}"
    )


def _build_rewrite_audit_prompt(rewritten_text: str, citations: list[Source]) -> str:
    """构造自审 prompt：给重写段 + 检索素材池，要可机器判读的违规列表。"""

    cit_block = (
        "\n".join(
            f"- [标记 id={o.source_id} | {o.kind.value} | {o.origin}] "
            f"{o.title or ''}\n  {o.snippet}"
            for o in citations
        )
        or "（无）"
    )
    return (
        f"{_REWRITE_AUDIT_INSTRUCTIONS}\n\n"
        f"{_AUDIT_TAG}判断下面重写段是否存在改写自某条素材原文却未挂对应 [[source_id]] 标记之处。\n"
        f"检索素材池（仅可使用池内 ``source_id``）：\n{cit_block}\n\n"
        f"重写段：\n{rewritten_text}\n\n"
        "判断并返回 violations（无违规时为空数组，不要臆造）。"
    )


def _build_safe_editorial_prompt(
    paragraph_id: str,
    paragraph_summary: str,
    original_content: str,
    arguments: list[Argument],
    diagnosis: str,
    decision_reason: str,
    session_context: SessionContext,
    query_time_range: TimeRange,
    prev_paragraph_text: str | None,
    rewrite_plan: ParagraphRewritePlan | None = None,
) -> str:
    program = (
        session_context.program_context.model_dump(mode="json")
        if session_context.program_context is not None
        else {}
    )
    argument_block = "\n".join(
        f"- {row.argument_id}（{row.argument_type.value}）" for row in arguments
    ) or "（无）"

    protected_block = "（无）"
    retry_block = ""
    authorized_block = "（无）"
    if rewrite_plan is not None:
        protected_rows: list[str] = []
        for row in rewrite_plan.protected_assertions:
            text = str(row.get("text") or row.get("assertion") or "").strip()
            required = row.get("required_tokens") or []
            required_text = "、".join(str(token) for token in required if str(token).strip())
            if text:
                suffix = f"；必须保留：{required_text}" if required_text else ""
                protected_rows.append(f"- {text}{suffix}")
        if protected_rows:
            protected_block = "\n".join(protected_rows)

        authorized = [str(item).strip() for item in rewrite_plan.authorized_corrections if str(item).strip()]
        if authorized:
            authorized_block = "\n".join(f"- {item}" for item in authorized)

        retry_candidate = str(rewrite_plan.retry_candidate or "").strip()
        retry_violations = [
            str(item).strip() for item in rewrite_plan.retry_violations if str(item).strip()
        ]
        if retry_candidate or retry_violations:
            violations = "\n".join(f"- {item}" for item in retry_violations) or "（无）"
            retry_block = f"""
上一轮候选（只能修复，不得在其基础上继续扩写）：
{retry_candidate or '（无）'}
上一轮质量违规：
{violations}
重试要求：逐项修复上述违规；凡提示事实、数字、列表项或受保护断言被删除，必须从原文原样恢复；凡提示 Citation/Claim 不匹配，必须删除相应新增主张和引用，不得改写成另一条未经支持的政策或事实。
"""

    return f"""你是人才培养方案的保守修订编辑。当前没有形成可准入的外部证据，但产品需要一段真实、完整、可直接替换的审慎修订建议。

硬性边界：
1. 不得新增原文不存在的事实、数字、年份、比例、机构、企业案例、政策结论或来源；
2. 不得伪造 Citation，不得输出 [[source_id]] 或任何引用标记；
3. 不得把不确定结论改成确定结论，不得声称已获证据支持；
4. 只允许降低确定性、删除绝对化表达、改善结构与可读性；不得新增“建议补充来源后核验”等原文不存在的提示性事实或说明；
5. 保留原文核心方向、文体、段落结构与原文已有数字/年份/机构；
6. rewritten_text 必须是非空的完整替换段落，不要解释过程。
7. 只修改 Diagnosis 涉及的句子；未涉及部分尽量逐字保留，原样保留标题、图片 Markdown、表格行数与结构、列表编号、脚注和原始换行，禁止删除章节标题。
8. 不得仅添加“具体而言”“同时”“此外”“总体而言”，不得仅追加通用注释。必须依据 Diagnosis 完成长句拆分、重复压缩、并列层次重组、术语统一或绝对化措辞校准中的至少一项；确无可改之处可返回空文本。
9. 下列“受保护断言”中的数字、单位、指标、机构、文件名和列表项必须在 revised_text 中完整保留；除“允许纠正的原文主张”外，不得删除或弱化。
10. 表格、列表和编号段落必须保持原有行数、列数、编号和项目集合；可以改写单元格或项目措辞，但不得合并、漏项、重排或新增项目。
11. 本次为无 Citation 的安全编辑，任何外部政策、标准、机构观点、行业趋势、他校案例或新增效果结论都不得出现。

受保护断言：
{protected_block}
允许纠正的原文主张：
{authorized_block}
{retry_block}
[段落 {paragraph_id}]
段落摘要：{paragraph_summary or '（无）'}
段落原文：
{original_content}

当前 Argument：
{argument_block}

Diagnosis：{diagnosis}
EvidenceDecision.reason：{decision_reason or '当前未形成确定证据结论。'}
准入 Citation：无
ProgramContext：{program}
查询时间窗：{query_time_range.start}~{query_time_range.end}
上一段文本：{prev_paragraph_text or '（无）'}
"""


def _build_user_instruction_prompt(
    paragraph_id: str,
    original_content: str,
    comment: str,
    quotes: list[str],
    *,
    compact_retry: bool = False,
) -> str:
    quote_block = "\n".join(f"- {value}" for value in quotes) or "（整段）"
    retry = (
        "\n上一轮为空、与原文等同或未形成实质变化。本轮必须返回一版非空、"
        "可直接替换原段落且有实质变化的文本。\n"
        if compact_retry
        else ""
    )
    return f"""你是人才培养方案的用户指令重写器。本次请求来自用户主动划词或批注意见，
不经过 Search、Evidence Judge 或 Rewrite Gate；用户指令是本次唯一改写目标。

必须遵守：
1. 严格执行“用户意见”，输出完整段落，不只输出被划选的短语；
2. 划选文本仅用于定位和理解重点，不限制整段必要的句法调整；
3. 必须产生实质性改写：输出不得与完整段落原文相同，也不得与任一划选文本相同；
   禁止只改空格标点、只添加连接词，或直接复制划选文本作为结果；
4. 原样保护原文已有的数字、单位、专名、政策名称、课程名称、规范强度和事实关系；
5. 不得新增原文没有的外部事实、数字、政策、机构结论、行业结论或 Citation；
6. 若用户要求扩写，只能展开原文已有含义，不得补造事实；
7. 若用户意见同时包含“是否正确、对不对、核实”等事实核验请求：
   本接口不回答正误，不修改相关数字、代码、专名或事实值，不添加核验结论；
   但仍必须执行同一意见中其余口吻、结构、精简或表达类改写，不能原样返回；
8. 保持标题、Markdown 表格、列表编号、图片、脚注和换行结构；
9. rewritten_text/revised_text 填写同一份完整替换文本；used_citation_ids、
   assertions_added、assertion_citation_map 均为空。
{retry}
[段落 ID]
{paragraph_id}

[用户意见]
{comment}

[划选提示]
{quote_block}

[段落原文]
{original_content}
"""


class QwenRewriteLlmClient:
    """逐段重写提议 LLM seam 的真实 adapter（``RewriteLlmClient`` Protocol 的第二 adapter）。

    Writer 派生 full loop：``propose_rewrite`` 内部跑 ``draft → lint → audit → revise一次``
    （编排委托 :func:`agents.rewrite_loop.loop.run_rewrite_full_loop`，本类实现其内部子 seam
    :class:`RewriteDraftClient` 的 ``draft`` / ``audit``），emit **带 ``[[source_id]]`` 标记**
    的重写段落 str（``chapter_summary`` / ``reference_list`` / ``lint_report`` / ``revised``
    在 seam 边界丢弃）。构造器单必填参 ``chat_model``（runtime 注入点
    ``QwenRewriteLlmClient(chat)`` 不变），``style_guide`` 从包内路径加载（不经构造器传）、
    thinking 默认关（恒关）、callbacks / metadata 经每次 ``invoke`` 的 RunnableConfig 透传
    （不经 ``chat.bind(callbacks=...)``，避免 Langfuse GENERATION 被跳过）。

    draft 每个 Prompt 变体只调用一次，空输出由段落级编排切精简 Prompt；audit 使用
    ``max_attempts`` 做退化重试，``violations: []`` 合法且不阻断，耗尽返空
    ``AuditEnvelope()``。
    """

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        method: str = "function_calling",
        enable_thinking: bool = False,
        thinking_budget: int | None = None,
        max_attempts: int = 3,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "",
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._enable_thinking = enable_thinking
        self._thinking_budget = thinking_budget
        self._max_attempts = max_attempts
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip()
        self._draft_chain: Any = None
        self._audit_chain: Any = None
        self._action_chain: Any = None

    def with_observability(
        self,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "",
    ) -> QwenRewriteLlmClient:
        """Return a request-scoped clone with callbacks and trace metadata.

        The server keeps one process-wide rewrite adapter.  Mutating its callback
        list per request would mix concurrent users, so direct API flows create a
        lightweight clone that reuses the same chat model and immutable settings.
        """

        return QwenRewriteLlmClient(
            self._chat,
            method=self._method,
            enable_thinking=self._enable_thinking,
            thinking_budget=self._thinking_budget,
            max_attempts=self._max_attempts,
            callbacks=callbacks,
            metadata=metadata,
            run_name=run_name,
        )

    def _invoke_config(self, operation: str) -> dict[str, Any]:
        config: dict[str, Any] = {}
        # Do not overwrite the active LangGraph child CallbackManager with an
        # empty or process-global handler list.  Omitting this key allows
        # LangChain to inherit the current node parent, including in copied
        # worker-thread contexts.
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        base_name = self._run_name or "rewrite"
        config["run_name"] = f"{base_name}-{operation}"
        return config

    def _get_draft_chain(self) -> Any:
        if self._draft_chain is None:
            bound: Any = self._chat
            thinking = _thinking_extra_body(self._enable_thinking, self._thinking_budget)
            if thinking is not None:
                bound = bound.bind(extra_body=thinking)
            self._draft_chain = bound.with_structured_output(
                RewriteDraftEnvelope, method=self._method
            )
        return self._draft_chain

    def _get_audit_chain(self) -> Any:
        if self._audit_chain is None:
            # audit thinking 恒关——判分型调用，不付 thinking 延迟税。
            self._audit_chain = self._chat.with_structured_output(
                AuditEnvelope, method=self._method
            )
        return self._audit_chain

    def _get_action_chain(self) -> Any:
        if self._action_chain is None:
            bound: Any = self._chat
            thinking = _thinking_extra_body(self._enable_thinking, self._thinking_budget)
            if thinking is not None:
                bound = bound.bind(extra_body=thinking)
            self._action_chain = bound.with_structured_output(
                JudgmentActionExecutionEnvelope, method=self._method
            )
        return self._action_chain

    def _invoke_draft_prompt_with_rate_limit(
        self,
        prompt: str,
    ) -> RewriteDraftEnvelope:
        """Invoke one draft with shared TPM backoff and bounded fallback."""

        chain = self._get_draft_chain()
        last_exc: BaseException | None = None
        for provider_attempt in (1, 2):
            _wait_for_rewrite_rate_limit_window()
            try:
                structured = chain.invoke(
                    prompt,
                    config=self._invoke_config("draft"),
                )
                if isinstance(structured, RewriteDraftEnvelope):
                    if structured.rewritten_text.strip():
                        return structured
                    break
                logger.warning(
                    "rewrite[draft] structured returned %s",
                    type(structured).__name__,
                )
                break
            except BaseException as exc:  # noqa: BLE001
                last_exc = exc
                if _is_rate_limit_error(exc) and provider_attempt == 1:
                    _mark_rewrite_rate_limit()
                    logger.warning(
                        "rewrite[draft] provider rate limited; applying one "
                        "shared backoff retry without JSON fallback"
                    )
                    continue
                break

        if last_exc is not None and _is_rate_limit_error(last_exc):
            raise last_exc
        try:
            fallback = _invoke_json_fallback(
                self._chat,
                prompt,
                RewriteDraftEnvelope,
                config=self._invoke_config("draft-fallback"),
            )
            assert isinstance(fallback, RewriteDraftEnvelope)
            return fallback
        except BaseException as exc:  # noqa: BLE001
            if last_exc is not None:
                raise last_exc from exc
            raise

    def draft(
        self,
        inp: RewriteLoopInput,
        style_guide_prose: str,
        *,
        revise_violations: list[Violation] | None = None,
    ) -> RewriteDraftEnvelope:
        """初稿或 revise：``revise_violations`` 置位切修正 prompt。

        每个 prompt 变体只调用一次；退化或异常交给段落级编排切换精简 Prompt，
        避免在 adapter 内重复相同完整 Prompt。draft 链 thinking 恒关。
        """

        chain = self._get_draft_chain()
        prompt = _build_rewrite_draft_prompt(
            inp, style_guide_prose, revise_violations=revise_violations
        )
        return self._invoke_draft_prompt_with_rate_limit(prompt)

        last_result: RewriteDraftEnvelope | None = None
        last_exc: BaseException | None = None
        # Paragraph-level orchestration owns the one compact retry. Repeating
        # the same full prompt here would multiply latency and defeat that
        # contract, so one draft invocation is made per prompt variant.
        attempt_limit = 1
        for attempt in range(1, attempt_limit + 1):
            result: RewriteDraftEnvelope | None = None
            try:
                structured = chain.invoke(
                    prompt, config=self._invoke_config("draft")
                )
                if isinstance(structured, RewriteDraftEnvelope):
                    result = structured
                else:
                    logger.warning(
                        "rewrite[draft] 尝试 %d/%d 退化: 非 RewriteDraftEnvelope: %s",
                        attempt, attempt_limit, type(structured).__name__,
                    )
            except BaseException as exc:  # noqa: BLE001 — fallback 后由外层裁决
                last_exc = exc
                logger.warning(
                    "rewrite[draft] structured 尝试 %d/%d 失败: %s: %s",
                    attempt, attempt_limit, type(exc).__name__, exc,
                )

            if result is None or not result.rewritten_text.strip():
                try:
                    fallback = _invoke_json_fallback(
                        self._chat,
                        prompt,
                        RewriteDraftEnvelope,
                        config=self._invoke_config("draft-fallback"),
                    )
                    assert isinstance(fallback, RewriteDraftEnvelope)
                    result = fallback
                    logger.info(
                        "rewrite[draft] JSON fallback succeeded on attempt %d/%d",
                        attempt,
                        attempt_limit,
                    )
                except BaseException as exc:  # noqa: BLE001
                    last_exc = exc
                    logger.warning(
                        "rewrite[draft] JSON fallback %d/%d failed: %s: %s",
                        attempt, attempt_limit, type(exc).__name__, exc,
                    )

            if result is None:
                continue
            last_result = result
            if result.rewritten_text.strip():
                return result
            logger.warning(
                "rewrite[draft] 尝试 %d/%d 退化: 空 rewritten_text",
                attempt, attempt_limit,
            )
        if last_result is not None:
            return last_result
        if last_exc is not None:
            raise last_exc
        return RewriteDraftEnvelope(rewritten_text="")

    def audit(self, rewritten_text: str, inp: RewriteLoopInput) -> AuditEnvelope:
        """改写型「派生未标」自审；``violations: []`` 合法非退化（不重试、不阻断）。

        每次都抛 / 非 ``AuditEnvelope`` 视为退化 → 重试；耗尽后返回空 ``AuditEnvelope()``——
        自审永不阻断主链（真实 provider 故障降级为「未发现违规」交下游语义 QA）。audit thinking 恒关。
        """

        chain = self._get_audit_chain()
        prompt = _build_rewrite_audit_prompt(rewritten_text, inp.citations)
        last_exc: BaseException | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                result = chain.invoke(
                    prompt, config=self._invoke_config("audit")
                )
            except BaseException as exc:  # noqa: BLE001 — 自审不抛、降级为空
                last_exc = exc
                logger.warning(
                    "rewrite[audit] 尝试 %d/%d 失败（异常）: %s: %s",
                    attempt, self._max_attempts, type(exc).__name__, exc,
                )
                continue
            if isinstance(result, AuditEnvelope):
                if attempt > 1:
                    logger.info("rewrite[audit] 在第 %d/%d 次尝试后成功", attempt, self._max_attempts)
                return result
            logger.warning(
                "rewrite[audit] 尝试 %d/%d 退化: 非 AuditEnvelope: %s",
                attempt, self._max_attempts, type(result).__name__,
            )
        logger.warning(
            "rewrite[audit] 全部 %d 次尝试退化%s；降级为空裁决（不阻断生成）",
            self._max_attempts,
            f"（last exc: {type(last_exc).__name__}）" if last_exc else "",
        )
        return AuditEnvelope()

    def propose_rewrite(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str] | None = None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None:
        # 链式承接入参 prev_paragraph_text（子智能体契约、主图不可见）+ tier 经 original_content
        # 继承。propose_rewrite 装配 RewriteLoopInput 后委托 full loop（draft→lint→audit→revise一次），
        # emit str | None（带 [[source_id]] 标记）。外层 per-段降级（agent.py try/except）兜底 full loop 抛错。
        inp = RewriteLoopInput(
            paragraph_id=paragraph_id,
            original_content=original_content,
            paragraph_summary=paragraph_summary,
            arguments=arguments,
            citations=citations,
            prev_paragraph_text=prev_paragraph_text,
            tier=_infer_tier(original_content),
            domain=None,
            session_context=session_context,
            query_time_range=query_time_range,
            decision_reasons=dict(decision_reasons or {}),
            rewrite_plan=rewrite_plan,
        )
        return run_rewrite_full_loop(
            inp,
            self,
            STYLE_GUIDE_PATH,
            enable_llm_repair=False,
        )

    def execute_judgment_action(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        citations: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        decision_reasons: dict[str, str] | None = None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> JudgmentActionExecutionEnvelope | None:
        """Execute one searched/judged action through a compact final prompt.

        The caller still performs the full semantic/structure/Citation quality
        review.  This method never runs for an unsearched or internal candidate.
        """

        if rewrite_plan is None or len(rewrite_plan.action_units) != 1:
            return None
        prompt = _build_judgment_action_prompt(
            paragraph_id,
            paragraph_summary,
            original_content,
            citations,
            rewrite_plan,
        )
        chain = self._get_action_chain()
        result: JudgmentActionExecutionEnvelope | None = None
        operation = (
            "unified-rewrite-repair"
            if rewrite_plan.prompt_variant == "UNIFIED_REWRITE_REPAIR"
            else "judgment-action"
        )
        try:
            value = chain.invoke(
                prompt, config=self._invoke_config(operation)
            )
            if isinstance(value, JudgmentActionExecutionEnvelope):
                result = value
        except BaseException as exc:  # noqa: BLE001
            logger.warning(
                "rewrite[judgment_action] structured failed: %s: %s",
                type(exc).__name__,
                exc,
            )
            if _is_rate_limit_error(exc):
                _mark_rewrite_rate_limit()
                return None
        if result is None:
            try:
                fallback = _invoke_json_fallback(
                    self._chat,
                    prompt,
                    JudgmentActionExecutionEnvelope,
                    config=self._invoke_config(f"{operation}-fallback"),
                )
                assert isinstance(fallback, JudgmentActionExecutionEnvelope)
                result = fallback
            except BaseException as exc:  # noqa: BLE001
                logger.warning(
                    "rewrite[judgment_action] JSON fallback failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                return None
        return result

    def propose_user_instruction(
        self,
        paragraph_id: str,
        original_content: str,
        comment: str,
        quotes: list[str],
    ) -> str | None:
        """Rewrite a user-selected paragraph without entering evidence judgment."""

        chain = self._get_draft_chain()
        for attempt in (1, 2):
            prompt = _build_user_instruction_prompt(
                paragraph_id,
                original_content,
                comment,
                quotes,
                compact_retry=attempt == 2,
            )
            try:
                result = chain.invoke(
                    prompt,
                    config=self._invoke_config(
                        "user-instruction"
                        if attempt == 1
                        else "user-instruction-retry"
                    ),
                )
            except BaseException as exc:  # noqa: BLE001
                logger.warning(
                    "rewrite[user_instruction] attempt %d failed: %s: %s",
                    attempt,
                    type(exc).__name__,
                    exc,
                )
                continue
            if isinstance(result, RewriteDraftEnvelope):
                # Gate both schema aliases independently.  Do not let an
                # unchanged ``rewritten_text`` hide a valid ``revised_text``.
                for raw_value in (result.rewritten_text, result.revised_text):
                    value = str(raw_value or "").strip()
                    if not value:
                        continue
                    normalized_value = normalize_for_comparison(value)
                    same_as_original = (
                        normalized_value == normalize_for_comparison(original_content)
                    )
                    same_as_quote = any(
                        quote.strip()
                        and normalized_value == normalize_for_comparison(quote)
                        for quote in quotes
                    )
                    if normalized_value and not same_as_original and not same_as_quote:
                        return value
        return None

    def propose_safe_editorial(
        self,
        paragraph_id: str,
        paragraph_summary: str,
        original_content: str,
        arguments: list[Argument],
        diagnosis: str,
        decision_reason: str,
        session_context: SessionContext,
        query_time_range: TimeRange,
        prev_paragraph_text: str | None,
        rewrite_plan: ParagraphRewritePlan | None = None,
    ) -> str | None:
        """Call the Rewrite LLM with the citation-free SAFE_EDITORIAL contract."""

        prompt = _build_safe_editorial_prompt(
            paragraph_id,
            paragraph_summary,
            original_content,
            arguments,
            diagnosis,
            decision_reason,
            session_context,
            query_time_range,
            prev_paragraph_text,
            rewrite_plan,
        )
        chain = self._get_draft_chain()
        last_exc: BaseException | None = None
        # Paragraph-level orchestration owns the compact, violation-aware retry.
        # A single provider call per prompt variant avoids multiplying latency.
        attempt_limit = 1
        for attempt in range(1, attempt_limit + 1):
            try:
                result = chain.invoke(
                    prompt, config=self._invoke_config("safe-editorial")
                )
            except BaseException as exc:  # noqa: BLE001 - outer loop records failure
                last_exc = exc
                logger.warning(
                    "rewrite[safe_editorial] 尝试 %d/%d 失败: %s: %s",
                    attempt,
                    attempt_limit,
                    type(exc).__name__,
                    exc,
                )
                continue
            if isinstance(result, RewriteDraftEnvelope) and result.rewritten_text.strip():
                return result.rewritten_text.strip()
        if last_exc is not None:
            raise last_exc
        return None


def _bounded_paragraph_context(
    paragraph_text: str,
    target_text: str,
    *,
    max_chars: int = 9000,
) -> str:
    """Return a target-centred paragraph view for Judgment prompts."""

    text = paragraph_text or ""
    if len(text) <= max_chars:
        return text
    target = (target_text or "").strip()
    index = text.find(target) if target else -1
    if index < 0:
        heading = "\n".join(
            line for line in text.splitlines()[:4] if line.lstrip().startswith("#")
        )
        remaining = max(0, max_chars - len(heading) - 32)
        return f"{heading}\n[段落已裁剪]\n{text[:remaining]}".strip()
    radius = max(1200, (max_chars - len(target)) // 2)
    start = max(0, index - radius)
    end = min(len(text), index + len(target) + radius)
    heading = "\n".join(
        line for line in text[:index].splitlines() if line.lstrip().startswith("#")
    ).splitlines()[-2:]
    return "\n".join(
        [*heading, "[目标附近上下文]", text[start:end]]
    ).strip()[:max_chars]


def _build_search_rewrite_prompt(
    bundle: AISearchEvidenceBundle,
    paragraph: ParagraphRecord,
    session_context: SessionContext,
    query_time_range: TimeRange,
) -> str:
    """Build one compact Judgment+Rewrite prompt.

    Search and source admission have already finished.  This prompt therefore
    contains only the exact claim, a bounded local paragraph window, the AI
    Search synthesis and at most three admitted source excerpts.  The same
    model call must return both the KEEP/REWRITE decision and the final local
    replacement text, eliminating the normal second rewrite-model call.
    """

    source_rows: list[str] = []
    for source in bundle.sources:
        summary = re.sub(r"\s+", " ", source.summary or source.snippet or "").strip()[:520]
        source_rows.append(
            " | ".join(
                [
                    f"source_id={source.source_id}",
                    f"title={source.title}",
                    f"url={source.url or ''}",
                    f"site={source.site_name}",
                    f"summary={summary}",
                ]
            )
        )
    sources = "\n".join(f"- {row}" for row in source_rows) or "(none)"

    paragraph_context = _bounded_paragraph_context(
        paragraph.original_content,
        bundle.target_text,
        max_chars=5200,
    )
    answer = re.sub(r"\s+", " ", bundle.answer or "").strip()[:2600]
    structured_context = list(bundle.metadata.get("structured_context") or [])[:1]
    structured_block = (
        json.dumps(structured_context, ensure_ascii=False)[:1200]
        if structured_context
        else "(none)"
    )
    is_document_internal = (
        str(bundle.metadata.get("verification_route") or "")
        == "DOCUMENT_INTERNAL"
    )
    route_rule = (
        "文内任务：只能 KEEP、CAUTIOUS_REWRITE 或 EDITORIAL_REWRITE；"
        "不得新增外部事实或改变方案配置。"
        if is_document_internal
        else
        "外部任务：事实型动作只能使用 admitted_sources 中直接相关的来源；"
        "没有合格来源时改为谨慎表达或 KEEP。"
    )
    program_context = session_context.program_context
    business_context = "; ".join(
        f"{key}={value}"
        for key, value in (
            ("major", program_context.major_name if program_context else None),
            ("region", program_context.employment_region if program_context else None),
            (
                "enrollment_year",
                program_context.enrollment_year if program_context else None,
            ),
        )
        if value is not None and value != ""
    )

    return (
        "你是人才培养方案的 Unified Judgment + First Rewrite 模型。"
        "检索已经结束，不得再次搜索。一次调用完成是否修改、修改类型和最终局部改写。\n"
        f"路由规则：{route_rule}\n"
        "动作：FACT_CORRECTION、FACT_UPDATE、EVIDENCE_AUGMENT、"
        "PARTIAL_SUPPORT_REWRITE、CAUTIOUS_REWRITE、EDITORIAL_REWRITE、KEEP。\n"
        "输出要求：\n"
        "1. KEEP：target_text、replacement_text、source_ids 均为空。\n"
        "2. REWRITE：target_text 必须逐字复制 paragraph_text 中最小完整句；"
        "replacement_text 必须是可直接替换该句的最终文本，不得输出整段。\n"
        "3. replacement_text 必须保留目标句中的课程名、技术名、数字、单位、"
        "制度强度和主体；除非 FACT_CORRECTION/FACT_UPDATE 有来源直接授权。\n"
        "4. EVIDENCE_AUGMENT 最多补充一项必要信息；CAUTIOUS_REWRITE 只处理"
        "绝对化、强因果或把目标写成既成结果；EDITORIAL_REWRITE 不新增事实。\n"
        "5. source_ids 最多3个且只能来自 admitted_sources；正文不得出现URL或内部source标识。\n"
        "6. reason 用一句话说明问题与修改目标；replacement_fact 仅事实纠错/更新时填写。\n"
        "只返回以下必要字段：item_id、paragraph_id、search_rewrite_type、reason、"
        "target_text、replacement_text、replacement_fact、source_ids。\n\n"
        f"item_id={bundle.item_id}\n"
        f"paragraph_id={paragraph.paragraph_id}\n"
        f"business_context={business_context}\n"
        f"query_time_range={query_time_range.start}~{query_time_range.end}\n"
        f"query={bundle.query}\n"
        f"search_target_text={bundle.target_text}\n"
        f"paragraph_text=\n{paragraph_context}\n\n"
        f"ai_search_answer={answer or '(none)'}\n"
        f"admitted_sources=\n{sources}\n"
        f"structured_context={structured_block}\n"
    )


class _SearchRewriteDecisionStructured(BaseModel):
    """Permissive provider wire schema for Unified Judgment.

    The provider-facing contract must never be the place where Qwen's harmless
    shape drift aborts the business flow.  OpenAI-compatible gateways may emit
    ``null``, scalars instead of arrays, enum aliases, nested objects, or extra
    keys.  Every field is therefore accepted as ``Any`` here and normalized by
    :func:`_normalize_search_rewrite_structured` into the strict domain model.
    """

    model_config = ConfigDict(extra="allow")

    item_id: Any = None
    paragraph_id: Any = None
    rewrite_required: Any = True
    eligible: Any = True
    search_rewrite_type: Any = None
    public_rewrite_type: Any = None
    reason: Any = None
    basis: Any = None
    target_text: Any = None
    rewrite_instruction: Any = None
    replacement_fact: Any = None
    replacement_text: Any = None
    source_ids: Any = None
    source_urls: Any = None
    answer: Any = None
    evidence_type: Any = None
    source_confidence: Any = None
    metadata: Any = None
    source_ids_by_paragraph: Any = None


def _structured_payload_from_raw(value: Any) -> dict[str, Any] | None:
    """Recover tool arguments from ``include_raw=True`` structured output.

    LangChain may set ``parsed=None`` and attach a Pydantic ``parsing_error``
    even though the provider returned perfectly usable JSON tool arguments.
    Recover those arguments locally instead of issuing a second LLM request.
    """

    if value is None:
        return None
    if isinstance(value, BaseModel) and not getattr(value, "tool_calls", None):
        # ``AIMessage`` is itself a Pydantic model.  Returning its model dump
        # here used to hide a provider response that put JSON in ``content``
        # instead of emitting the requested tool call.  Preserve direct
        # structured Pydantic payloads, but let message objects reach the text
        # recovery path below.
        dumped = value.model_dump()
        if not hasattr(value, "content"):
            return dumped if isinstance(dumped, dict) else None
    if isinstance(value, dict):
        # LangChain normalized tool-call shape.
        args = value.get("args")
        if isinstance(args, dict):
            return args
        if isinstance(args, str):
            try:
                parsed = json.loads(args.strip())
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                try:
                    parsed = _json_object_from_delimiter_normalization(args)
                    return parsed if isinstance(parsed, dict) else None
                except Exception:
                    pass
        # OpenAI raw tool-call shape.
        function = value.get("function")
        if isinstance(function, dict):
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                return arguments
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments.strip())
                    return parsed if isinstance(parsed, dict) else None
                except Exception:
                    try:
                        parsed = _json_object_from_delimiter_normalization(arguments)
                        return parsed if isinstance(parsed, dict) else None
                    except Exception:
                        pass
        # Direct JSON object from a gateway.
        if any(
            key in value
            for key in (
                "items",
                "search_rewrite_type",
                "rewrite_type",
                "action",
                "rewrite_required",
                "target_text",
            )
        ):
            return value
        invalid_calls = value.get("invalid_tool_calls")
        if isinstance(invalid_calls, list):
            for call in invalid_calls:
                payload = _structured_payload_from_raw(call)
                if payload is not None:
                    return payload

    tool_calls = getattr(value, "tool_calls", None)
    if isinstance(tool_calls, list):
        for call in tool_calls:
            payload = _structured_payload_from_raw(call)
            if payload is not None:
                return payload

    invalid_tool_calls = getattr(value, "invalid_tool_calls", None)
    if isinstance(invalid_tool_calls, list):
        for call in invalid_tool_calls:
            payload = _structured_payload_from_raw(call)
            if payload is not None:
                return payload

    additional_kwargs = getattr(value, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        calls = additional_kwargs.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                payload = _structured_payload_from_raw(call)
                if payload is not None:
                    return payload
        function_call = additional_kwargs.get("function_call")
        payload = _structured_payload_from_raw(function_call)
        if payload is not None:
            return payload

    text = _message_text(value)
    if text.strip():
        try:
            parsed = _json_object_from_text(text)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _wire_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("value", "text", "type", "name", "action"):
            candidate = value.get(key)
            if candidate is not None:
                return str(candidate).strip()
    return str(value).strip()


def _coerce_wire_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "是", "需要", "required"}:
        return True
    if normalized in {"false", "0", "no", "n", "否", "不需要", "keep"}:
        return False
    return default


def _coerce_wire_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        candidates: list[Any] = re.split(r"[,，;；\n]+", value)
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]
    result: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if isinstance(item, dict):
            item = next(
                (
                    item.get(key)
                    for key in ("source_id", "id", "url", "value", "text")
                    if item.get(key) is not None
                ),
                None,
            )
        text = _wire_text(item)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _normalize_search_rewrite_type(value: Any) -> SearchRewriteType:
    raw = re.sub(r"[^A-Z0-9]+", "_", str(value or "").strip().upper()).strip("_")
    aliases = {
        "": SearchRewriteType.KEEP,
        "NO_REWRITE": SearchRewriteType.KEEP,
        "PRESERVE": SearchRewriteType.KEEP,
        "PRESERVE_EXACT": SearchRewriteType.KEEP,
        "FACTUAL_CORRECTION": SearchRewriteType.FACT_CORRECTION,
        "CORRECTION": SearchRewriteType.FACT_CORRECTION,
        "FACTUAL_UPDATE": SearchRewriteType.FACT_UPDATE,
        "UPDATE": SearchRewriteType.FACT_UPDATE,
        "EVIDENCE_ENHANCEMENT": SearchRewriteType.EVIDENCE_AUGMENT,
        "EVIDENCE_AUGMENTATION": SearchRewriteType.EVIDENCE_AUGMENT,
        "AUGMENT": SearchRewriteType.EVIDENCE_AUGMENT,
        "PARTIAL_SUPPORT": SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
        "PARTIAL_REWRITE": SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
        "CAUTIOUS": SearchRewriteType.CAUTIOUS_REWRITE,
        "JUDGMENT_DRIVEN": SearchRewriteType.CAUTIOUS_REWRITE,
        "EDITORIAL": SearchRewriteType.EDITORIAL_REWRITE,
        "DOCUMENT_INTERNAL": SearchRewriteType.EDITORIAL_REWRITE,
    }
    if raw in aliases:
        return aliases[raw]
    try:
        return SearchRewriteType(raw)
    except ValueError:
        return SearchRewriteType.KEEP


def _normalize_search_rewrite_structured(
    value: _SearchRewriteDecisionStructured | dict[str, Any],
    *,
    bundle: AISearchEvidenceBundle,
    paragraph: ParagraphRecord,
) -> SearchRewriteDecision:
    row = value.model_dump() if isinstance(value, BaseModel) else dict(value)
    action = _normalize_search_rewrite_type(
        row.get("search_rewrite_type")
        or row.get("rewrite_type")
        or row.get("action")
    )

    admitted_by_id = {source.source_id: source for source in bundle.sources}
    admitted_urls = {str(source.url or "").strip() for source in bundle.sources if source.url}
    source_ids = [
        source_id
        for source_id in _coerce_wire_strings(row.get("source_ids"))
        if source_id in admitted_by_id
    ]
    source_urls = [
        url
        for url in _coerce_wire_strings(row.get("source_urls"))
        if url in admitted_urls
    ]
    # The model often returns only ids or only urls.  Complete the paired fields
    # from the admitted bundle instead of treating that as a validation failure.
    if source_ids and not source_urls:
        source_urls = [
            str(admitted_by_id[source_id].url or "").strip()
            for source_id in source_ids
            if admitted_by_id[source_id].url
        ]
    if source_urls and not source_ids:
        url_to_id = {
            str(source.url or "").strip(): source.source_id
            for source in bundle.sources
            if source.url
        }
        source_ids = [url_to_id[url] for url in source_urls if url in url_to_id]

    source_ids_by_paragraph: dict[str, list[str]] = {}
    raw_by_paragraph = row.get("source_ids_by_paragraph")
    if isinstance(raw_by_paragraph, dict):
        for paragraph_id, ids in raw_by_paragraph.items():
            valid_ids = [
                source_id
                for source_id in _coerce_wire_strings(ids)
                if source_id in admitted_by_id
            ]
            if valid_ids:
                source_ids_by_paragraph[str(paragraph_id)] = valid_ids

    evidence_type = None
    raw_evidence_type = _wire_text(row.get("evidence_type")).upper()
    if raw_evidence_type:
        try:
            evidence_type = AISearchEvidenceType(raw_evidence_type)
        except ValueError:
            evidence_type = bundle.evidence_type
    else:
        evidence_type = bundle.evidence_type

    raw_confidence = _wire_text(row.get("source_confidence")).upper()
    try:
        source_confidence = AISearchSourceConfidence(raw_confidence)
    except ValueError:
        source_confidence = bundle.source_confidence

    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    rewrite_required = _coerce_wire_bool(
        row.get("rewrite_required"),
        default=action is not SearchRewriteType.KEEP,
    )
    eligible = _coerce_wire_bool(
        row.get("eligible"),
        default=action is not SearchRewriteType.KEEP,
    )
    replacement_text = _wire_text(
        row.get("replacement_text")
        or row.get("rewritten_text")
        or row.get("replacement")
    )
    if action is SearchRewriteType.KEEP:
        rewrite_required = False
        eligible = False
        source_ids = []
        source_urls = []
        replacement_text = ""

    rewrite_instruction = _wire_text(row.get("rewrite_instruction"))
    if not rewrite_instruction and action is not SearchRewriteType.KEEP:
        rewrite_instruction = _wire_text(row.get("reason")) or action.value

    public_rewrite_type = _wire_text(row.get("public_rewrite_type"))
    if not public_rewrite_type:
        public_rewrite_type = (
            "EVIDENCE_BACKED"
            if action
            in {
                SearchRewriteType.FACT_CORRECTION,
                SearchRewriteType.FACT_UPDATE,
                SearchRewriteType.EVIDENCE_AUGMENT,
                SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
            }
            else "JUDGMENT_DRIVEN"
            if action is SearchRewriteType.CAUTIOUS_REWRITE
            else "DOCUMENT_INTERNAL"
            if action is SearchRewriteType.EDITORIAL_REWRITE
            else "SAFE_EDITORIAL"
        )

    return SearchRewriteDecision(
        item_id=_wire_text(row.get("item_id")) or bundle.item_id,
        paragraph_id=(
            _wire_text(row.get("paragraph_id"))
            or bundle.paragraph_id
            or paragraph.paragraph_id
        ),
        rewrite_required=rewrite_required,
        eligible=eligible,
        search_rewrite_type=action,
        public_rewrite_type=public_rewrite_type,
        reason=_wire_text(row.get("reason")),
        basis=_wire_text(row.get("basis")),
        target_text=_wire_text(row.get("target_text")),
        rewrite_instruction=rewrite_instruction,
        replacement_fact=_wire_text(row.get("replacement_fact")),
        replacement_text=replacement_text,
        source_ids=source_ids,
        source_urls=source_urls,
        answer=(
            _wire_text(row.get("answer"))
            if row.get("answer") is not None
            else bundle.answer
        ),
        evidence_type=evidence_type,
        source_confidence=source_confidence,
        metadata={
            **dict(bundle.metadata),
            **metadata,
            "unified_rewrite_generated": bool(replacement_text),
            "direct_decision_source": "UNIFIED_JUDGMENT_WITH_FIRST_REWRITE",
        },
        source_ids_by_paragraph=source_ids_by_paragraph,
    )


class QwenSearchRewriteJudgmentLlmClient:
    """AI Search direct rewrite judgment adapter."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        method: str = "function_calling",
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "search_rewrite",
    ) -> None:
        self._chat = chat_model
        self._method = method
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "search_rewrite"
        self._chain: Any | None = None

    def _invoke_config(self, operation: str) -> dict[str, Any]:
        config: dict[str, Any] = {
            "run_name": f"{self._run_name}.{operation}",
        }
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def _get_chain(self):
        if self._chain is None:
            try:
                self._chain = self._chat.with_structured_output(
                    _SearchRewriteDecisionStructured,
                    method=self._method,
                    include_raw=True,
                )
            except TypeError:
                # Compatibility with older LangChain providers.
                try:
                    self._chain = self._chat.with_structured_output(
                        _SearchRewriteDecisionStructured,
                        method=self._method,
                    )
                except Exception:
                    self._chain = None
            except Exception:
                self._chain = None
        return self._chain

    def judge(
        self,
        bundle: AISearchEvidenceBundle,
        paragraph: ParagraphRecord,
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> SearchRewriteDecision:
        prompt = _build_search_rewrite_prompt(
            bundle,
            paragraph,
            session_context,
            query_time_range,
        )
        chain = self._get_chain()
        if chain is not None:
            try:
                result = chain.invoke(
                    prompt,
                    config=self._invoke_config("unified_judgment"),
                )
                if isinstance(result, dict) and (
                    "parsed" in result or "raw" in result or "parsing_error" in result
                ):
                    parsed = result.get("parsed")
                    if isinstance(parsed, SearchRewriteDecision):
                        return parsed
                    if isinstance(parsed, (_SearchRewriteDecisionStructured, dict)):
                        return _normalize_search_rewrite_structured(
                            parsed,
                            bundle=bundle,
                            paragraph=paragraph,
                        )
                    recovered = _structured_payload_from_raw(result.get("raw"))
                    if recovered is not None:
                        return _normalize_search_rewrite_structured(
                            recovered,
                            bundle=bundle,
                            paragraph=paragraph,
                        )
                    parsing_error = result.get("parsing_error")
                    if parsing_error is not None:
                        raise parsing_error
                if isinstance(result, (_SearchRewriteDecisionStructured, dict)):
                    return _normalize_search_rewrite_structured(
                        result,
                        bundle=bundle,
                        paragraph=paragraph,
                    )
                if isinstance(result, SearchRewriteDecision):
                    return result
                recovered = _structured_payload_from_raw(result)
                if recovered is not None:
                    return _normalize_search_rewrite_structured(
                        recovered,
                        bundle=bundle,
                        paragraph=paragraph,
                    )
            except Exception as exc:
                compact = re.sub(r"\s+", " ", str(exc)).strip()[:800]
                logger.warning(
                    "search rewrite unified judgment structured output failed: %s: %s",
                    type(exc).__name__,
                    compact,
                )
        fallback = _invoke_json_fallback(
            self._chat,
            prompt,
            _SearchRewriteDecisionStructured,
            config=self._invoke_config("unified_judgment_fallback"),
        )
        assert isinstance(fallback, _SearchRewriteDecisionStructured)
        return _normalize_search_rewrite_structured(
            fallback,
            bundle=bundle,
            paragraph=paragraph,
        )


_ParagraphJudgmentClaimRef = Annotated[
    str,
    Field(pattern=r"^C[1-9][0-9]*$"),
]
_ParagraphJudgmentStructuredRef = Annotated[
    str,
    Field(pattern=r"^R[1-9][0-9]*$"),
]


class _ParagraphJudgmentActionWire(ParagraphJudgmentAction):
    """Strict nested Action shape exposed to the production model."""

    model_config = ConfigDict(extra="forbid")

    used_claim_refs: list[_ParagraphJudgmentClaimRef] = Field(
        default_factory=list,
        description=(
            "The complete evidence authority actually used by this Action: only "
            "same-item admitted C refs. Every C ref mentioned or consumed by "
            "instruction must appear here; empty means no Claim was used."
        ),
    )
    used_structured_refs: list[_ParagraphJudgmentStructuredRef] = Field(
        default_factory=list,
        description=(
            "The complete structured-evidence authority actually used by this "
            "Action: only same-item R refs. Every R ref mentioned or consumed by "
            "instruction must appear here; empty means no structured result was used."
        ),
    )


class _ParagraphJudgmentProtectiveActionWire(_ParagraphJudgmentActionWire):
    """The only Action operations permitted on a KEEP branch."""

    type: Literal[
        RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
        RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
        RewriteActionType.PRESERVE_VALUE,
        RewriteActionType.PRESERVE_COURSE_ATTRIBUTE,
        RewriteActionType.PROTECT_FIELD,
    ] = Field(description="KEEP 分支只能选择保护原文的具体操作。")


_PARAGRAPH_JUDGMENT_PROTECTIVE_ACTION_TYPES = frozenset(
    {
        RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
        RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
        RewriteActionType.PRESERVE_VALUE,
        RewriteActionType.PRESERVE_COURSE_ATTRIBUTE,
        RewriteActionType.PROTECT_FIELD,
    }
)

_PARAGRAPH_JUDGMENT_CLAIM_GROUNDED_OUTCOMES = frozenset(
    {
        EvidenceOutcome.SUPPORTS_HYPOTHESIS,
        EvidenceOutcome.REFUTES_HYPOTHESIS,
        EvidenceOutcome.SUPPORTS_ORIGINAL,
        EvidenceOutcome.ORIGINAL_ALREADY_STRICTER,
        EvidenceOutcome.PARTIALLY_SUPPORTS,
        EvidenceOutcome.CONTRADICTS_ORIGINAL,
        EvidenceOutcome.SUPPORTS_ADDITION,
        EvidenceOutcome.CONFIRMED,
    }
)


class _ParagraphJudgmentClaimMaterializingActionWire(_ParagraphJudgmentActionWire):
    """Action operations that cannot execute without a writable Claim."""

    type: Literal[
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.INSERT_EVIDENCE,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
    ] = Field(description="该具体操作必须使用至少一个 WRITABLE Claim。")
    used_claim_refs: list[_ParagraphJudgmentClaimRef] = Field(
        min_length=1,
        description="至少一个输入中实际采用的 C 前缀 WRITABLE Claim 短引用。",
    )


class _ParagraphJudgmentOtherActionWire(_ParagraphJudgmentActionWire):
    """Action operations without the executable contract's hard Claim requirement."""

    type: Literal[
        RewriteActionType.FIX_TYPO,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESTRUCTURE_SENTENCE,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REPAIR_STRUCTURE,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
        RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
        RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
        RewriteActionType.NARROW_CLAIM,
        RewriteActionType.STATE_EVIDENCE_BOUNDARY,
        RewriteActionType.ADD_SCOPE_BOUNDARY,
        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        RewriteActionType.LINK_EXISTING_REQUIREMENTS,
        RewriteActionType.PRESERVE_VALUE,
        RewriteActionType.PRESERVE_COURSE_ATTRIBUTE,
        RewriteActionType.PROTECT_FIELD,
    ] = Field(
        description=(
            "Non-materializing operation. Scope/qualification Actions may narrow, "
            "qualify, preserve, or state an evidence boundary; they do not authorize "
            "inserting new external factual, skill, policy, or numeric details. Use "
            "RESOLVE_INTERNAL_CONFLICT for arithmetic, totals, or contradictions "
            "derivable entirely from the paragraph; FACT_CORRECTION is Claim-gated."
        )
    )


class _ParagraphJudgmentMutatingOtherActionWire(_ParagraphJudgmentActionWire):
    """Non-materializing operations that still produce a real paragraph diff."""

    type: Literal[
        RewriteActionType.FIX_TYPO,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESTRUCTURE_SENTENCE,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REPAIR_STRUCTURE,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
        RewriteActionType.NARROW_CLAIM,
        RewriteActionType.STATE_EVIDENCE_BOUNDARY,
        RewriteActionType.ADD_SCOPE_BOUNDARY,
        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        RewriteActionType.LINK_EXISTING_REQUIREMENTS,
    ] = Field(
        description=(
            "A concrete document mutation that changes the supplied target_text. "
            "Protective/preserve-only operations are unavailable on an External "
            "REWRITE item."
        )
    )



class _ParagraphJudgmentExternalMutatingActionWire(_ParagraphJudgmentActionWire):
    """Single provider branch for every concrete External paragraph mutation."""

    type: Literal[
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.INSERT_EVIDENCE,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
        RewriteActionType.FIX_TYPO,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESTRUCTURE_SENTENCE,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REPAIR_STRUCTURE,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
        RewriteActionType.NARROW_CLAIM,
        RewriteActionType.STATE_EVIDENCE_BOUNDARY,
        RewriteActionType.ADD_SCOPE_BOUNDARY,
        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        RewriteActionType.LINK_EXISTING_REQUIREMENTS,
    ] = Field(
        description=(
            "One concrete paragraph mutation. FACT_CORRECTION, INSERT_EVIDENCE, "
            "and STRENGTHEN_WITH_EVIDENCE still require at least one WRITABLE "
            "Claim and are checked again after parsing."
        )
    )


_ParagraphJudgmentRewriteActionWire = Annotated[
    _ParagraphJudgmentClaimMaterializingActionWire
    | _ParagraphJudgmentOtherActionWire,
    Field(discriminator="type"),
]


class _ParagraphJudgmentKeepItemWire(ParagraphJudgmentItemDecision):
    """An item decision on the structurally non-rewriting branch."""

    model_config = ConfigDict(extra="forbid")

    supporting_claim_refs: list[_ParagraphJudgmentClaimRef] = Field(
        default_factory=list,
        description=(
            "Same-item admitted C refs that actually ground this EvidenceOutcome. "
            "Support, refutation, partial-support, or stricter-original outcomes "
            "require at least one; uncertainty/absence outcomes may be empty."
        ),
    )

    action: _ParagraphJudgmentProtectiveActionWire | None = Field(
        default=None,
        description="KEEP 时无需操作可为 null；如填写，只能是保护性 Action。",
    )


class _ParagraphJudgmentRewriteItemWire(ParagraphJudgmentItemDecision):
    """An item decision on the structurally rewriting branch."""

    model_config = ConfigDict(extra="forbid")

    supporting_claim_refs: list[_ParagraphJudgmentClaimRef] = Field(
        default_factory=list,
        description=(
            "Same-item admitted C refs that actually ground this EvidenceOutcome. "
            "Support, refutation, partial-support, or stricter-original outcomes "
            "require at least one; uncertainty/absence outcomes may be empty."
        ),
    )

    action: _ParagraphJudgmentRewriteActionWire | None = Field(
        default=None,
        description=(
            "Only items that independently justify a document change receive an Action. "
            "A paragraph may be REWRITE because another item is actionable, while this "
            "item correctly ends with action=null. Across the paragraph, at least one "
            "Action must still produce a real document change."
        ),
    )


class _ParagraphJudgmentKeepWire(BaseModel):
    """JSON Schema branch for a paragraph that needs no prose change."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal[ParagraphJudgmentDecisionKind.KEEP] = Field(
        description=(
            "KEEP when no prose change is required."
        )
    )
    rewrite_type: None = Field(
        default=None,
        description="KEEP branch requires null.",
    )
    diagnosis: ParagraphJudgmentDiagnosis = Field(
        description="Required paragraph-specific user-facing KEEP diagnosis."
    )
    item_decisions: list[_ParagraphJudgmentKeepItemWire] = Field(
        default_factory=list,
        description="Exactly one decision for every required_item_refs entry.",
    )
    rewrite_plan: None = Field(
        default=None,
        description="KEEP branch requires null.",
    )


class _ParagraphJudgmentRewriteWire(BaseModel):
    """JSON Schema branch whose required fields form an executable Judgment."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal[ParagraphJudgmentDecisionKind.REWRITE] = Field(
        description=(
            "REWRITE only when at least one concrete mutating item Action must change "
            "the paragraph; rewrite_type and rewrite_plan are then mandatory."
        )
    )
    rewrite_type: ParagraphJudgmentRewriteType = Field(
        description=(
            "Required. FACT_CORRECTION corrects a verified factual conflict; "
            "EVIDENCE_ENHANCEMENT adds or qualifies content using admitted evidence; "
            "EDITORIAL_REWRITE handles duplication, terminology, clarity, consistency, "
            "structure, or scope wording."
        )
    )
    diagnosis: ParagraphJudgmentDiagnosis = Field(
        description="Required paragraph-specific user-facing REWRITE diagnosis."
    )
    item_decisions: list[_ParagraphJudgmentRewriteItemWire] = Field(
        min_length=1,
        description=(
            "Exactly one decision for every required_item_refs entry. Non-actionable "
            "items remain visible with action=null; at least one item in a REWRITE "
            "paragraph must carry a concrete mutating Action. No required item may be "
            "replaced by PARAGRAPH_DIRECT. With no required refs, include one "
            "PARAGRAPH_DIRECT item."
        ),
    )
    rewrite_plan: ParagraphJudgmentRewritePlan = Field(
        description="Required non-null unified rewrite plan."
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_action_label_in_rewrite_type(cls, value: Any) -> Any:
        """Map an Action enum accidentally copied into the paragraph label.

        This changes no semantic decision or Action.  Missing internal labels
        and arbitrary strings remain invalid; only a known RewriteActionType is
        compatible with this deterministic paragraph-level classification.
        """

        if not isinstance(value, dict):
            return value
        raw = str(value.get("rewrite_type") or "")
        valid = {item.value for item in ParagraphJudgmentRewriteType}
        if not raw or raw in valid:
            return value
        action_values = {item.value for item in RewriteActionType}
        if raw not in action_values:
            return value
        action_types = {
            str(action.get("type") or "")
            for item in value.get("item_decisions") or []
            if isinstance(item, dict)
            for action in [item.get("action")]
            if isinstance(action, dict)
        }
        if RewriteActionType.FACT_CORRECTION.value in action_types:
            rewrite_type = ParagraphJudgmentRewriteType.FACT_CORRECTION
        elif action_types.intersection(
            {
                RewriteActionType.INSERT_EVIDENCE.value,
                RewriteActionType.STRENGTHEN_WITH_EVIDENCE.value,
            }
        ):
            rewrite_type = ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
        else:
            rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
        return {**value, "rewrite_type": rewrite_type.value}


class _ParagraphJudgmentExternalRewriteWire(_ParagraphJudgmentRewriteWire):
    """External-only wire with deterministic rewrite-kind compatibility.

    The provider occasionally returns a complete REWRITE, diagnosis, plan and
    typed Actions but omits only the paragraph-level ``rewrite_type`` label.
    Derive that label from the already explicit Action enum without changing
    the decision, outcome, Action, target, instruction or evidence refs.
    Internal-only Judgment keeps the original required-field rejection.
    """

    @model_validator(mode="before")
    @classmethod
    def derive_missing_rewrite_type(cls, value: Any) -> Any:
        if not isinstance(value, dict) or value.get("rewrite_type") not in (None, ""):
            return value
        action_types = {
            str(action.get("type") or "")
            for item in value.get("item_decisions") or []
            if isinstance(item, dict)
            for action in [item.get("action")]
            if isinstance(action, dict)
        }
        if RewriteActionType.FACT_CORRECTION.value in action_types:
            rewrite_type = ParagraphJudgmentRewriteType.FACT_CORRECTION
        elif action_types.intersection(
            {
                RewriteActionType.INSERT_EVIDENCE.value,
                RewriteActionType.STRENGTHEN_WITH_EVIDENCE.value,
            }
        ):
            rewrite_type = ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
        else:
            rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
        return {**value, "rewrite_type": rewrite_type.value}


class _ParagraphJudgmentStructured(
    RootModel[
        Annotated[
            _ParagraphJudgmentKeepWire | _ParagraphJudgmentRewriteWire,
            Field(discriminator="decision"),
        ]
    ]
):
    """Discriminated KEEP/REWRITE wire contract rendered into the real prompt."""


class _ParagraphJudgmentLeanTransport(BaseModel):
    """Provider-facing Judgment shape without nested decision/action unions.

    Exact item ownership, branch compatibility, Claim authority and Action
    semantics are still validated against the paragraph-specific canonical
    schema and the post-parse checks below.  Keeping those checks out of the
    tool schema avoids asking an OpenAI-compatible provider to reproduce a
    deeply nested union solely for transport.
    """

    model_config = ConfigDict(extra="forbid")

    decision: ParagraphJudgmentDecisionKind
    rewrite_type: ParagraphJudgmentRewriteType | None = None
    diagnosis: ParagraphJudgmentDiagnosis
    item_decisions: list[ParagraphJudgmentItemDecision] = Field(
        description="One item decision for each required_item_ref, in input order."
    )
    rewrite_plan: ParagraphJudgmentRewritePlan | None = None


def _paragraph_judgment_transport_schema(
    prompt: ParagraphJudgmentPromptBundle,
) -> type[BaseModel]:
    """Build a shallow provider schema aligned with each item's real options.

    Canonical validation remains authoritative below.  This transport schema
    deliberately avoids the old nested KEEP/REWRITE and outcome/action unions,
    but it no longer tells the provider that impossible no-Claim outcomes or
    Claim-gated Actions are available.  That prevents invalid tool arguments at
    generation time without growing another semantic rule layer.
    """

    rows_by_ref: dict[str, dict[str, Any]] = {}
    for key in ("internal_issues", "external_evidence"):
        for row in list(prompt.payload.get(key) or []):
            if isinstance(row, dict) and row.get("ref"):
                rows_by_ref[str(row["ref"])] = row
    if not rows_by_ref:
        return _ParagraphJudgmentLeanTransport

    force_keep_without_evidence = all(
        prompt.item_origins_by_ref[item_ref]
        is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
        and not list(
            dict(rows_by_ref[item_ref].get("output_contract") or {}).get(
                "supporting_claim_refs_allowed"
            )
            or []
        )
        and not list(
            dict(rows_by_ref[item_ref].get("output_contract") or {}).get(
                "action_used_structured_refs_allowed"
            )
            or []
        )
        for item_ref in prompt.item_ids_by_ref
    )

    def parameterize(origin: Any, parameters: Any) -> Any:
        return origin[parameters]

    item_models: list[type[BaseModel]] = []
    for index, item_ref in enumerate(prompt.item_ids_by_ref, start=1):
        row = rows_by_ref[item_ref]
        contract = dict(row.get("output_contract") or {})
        outcomes = tuple(
            EvidenceOutcome(str(value))
            for value in contract.get("outcomes_allowed") or []
        )
        action_types = tuple(
            RewriteActionType(str(value))
            for value in contract.get("action_types_allowed") or []
        )
        claim_refs = tuple(
            str(value)
            for value in contract.get("supporting_claim_refs_allowed") or []
        )
        action_claim_refs = tuple(
            str(value)
            for value in contract.get("action_used_claim_refs_allowed") or []
        )
        structured_refs = tuple(
            str(value)
            for value in contract.get("action_used_structured_refs_allowed") or []
        )

        def bounded_refs(values: tuple[str, ...], *, description: str) -> tuple[Any, Any]:
            if values:
                literal = parameterize(Literal, values)
                return parameterize(list, literal), Field(
                    default_factory=list,
                    description=description,
                )
            return list[str], Field(default_factory=list, max_length=0, description=description)

        action_claim_type, action_claim_field = bounded_refs(
            action_claim_refs,
            description="Only same-item WRITABLE Claim refs exposed in the input.",
        )
        structured_type, structured_field = bounded_refs(
            structured_refs,
            description="Only same-item Structured refs exposed in the input.",
        )
        action_model = (
            create_model(
                f"_ParagraphJudgmentLeanAction_{prompt.output_schema.__name__}_{index}",
                __base__=ParagraphJudgmentAction,
                type=(
                    parameterize(Literal, action_types),
                    Field(description="Choose only an Action type available to this item."),
                ),
                used_claim_refs=(action_claim_type, action_claim_field),
                used_structured_refs=(structured_type, structured_field),
            )
            if action_types and not force_keep_without_evidence
            else None
        )
        supporting_type, supporting_field = bounded_refs(
            claim_refs,
            description="Only same-item admitted Claim refs exposed in the input.",
        )
        item_models.append(
            create_model(
                f"_ParagraphJudgmentLeanItem_{prompt.output_schema.__name__}_{index}",
                __base__=ParagraphJudgmentItemDecision,
                item_ref=(parameterize(Literal, (item_ref,)), Field()),
                origin=(
                    parameterize(
                        Literal,
                        (prompt.item_origins_by_ref[item_ref],),
                    ),
                    Field(),
                ),
                outcome=(parameterize(Literal, outcomes), Field()),
                supporting_claim_refs=(supporting_type, supporting_field),
                action=(
                    action_model | None if action_model is not None else type(None),
                    Field(default=None),
                ),
            )
        )

    item_union: Any = item_models[0]
    for model in item_models[1:]:
        item_union = item_union | model
    discriminated_item = parameterize(
        Annotated,
        (item_union, Field(discriminator="item_ref")),
    )
    suffix = hashlib.sha1(
        prompt.output_schema.__name__.encode("utf-8")
    ).hexdigest()[:8]
    branch_fields: dict[str, tuple[Any, Any]] = {}
    if force_keep_without_evidence:
        branch_fields = {
            "decision": (
                Literal[ParagraphJudgmentDecisionKind.KEEP],
                Field(description="No admitted evidence exists; preserve the paragraph."),
            ),
            "rewrite_type": (type(None), Field(default=None)),
            "rewrite_plan": (type(None), Field(default=None)),
        }
    return create_model(
        f"_ParagraphJudgmentLeanTransport_{suffix}",
        __base__=_ParagraphJudgmentLeanTransport,
        item_decisions=(
            parameterize(list, discriminated_item),
            Field(
                min_length=len(item_models),
                max_length=len(item_models),
                description="Every required item exactly once, in input order.",
            ),
        ),
        **branch_fields,
    )


class _ParagraphJudgmentNoClaimProtectiveActionWire(
    _ParagraphJudgmentProtectiveActionWire
):
    """Protective Action contract when the prompt exposes no admitted Claim."""

    used_claim_refs: list[_ParagraphJudgmentClaimRef] = Field(
        default_factory=list,
        max_length=0,
        description="No Claim refs are available in this paragraph input.",
    )


class _ParagraphJudgmentNoClaimOtherActionWire(_ParagraphJudgmentOtherActionWire):
    """Non-materializing Action contract when no admitted Claim is available."""

    used_claim_refs: list[_ParagraphJudgmentClaimRef] = Field(
        default_factory=list,
        max_length=0,
        description="No Claim refs are available in this paragraph input.",
    )


class _ParagraphJudgmentNoClaimKeepItemWire(_ParagraphJudgmentKeepItemWire):
    """KEEP item contract for an input with no admitted Claim."""

    action: _ParagraphJudgmentNoClaimProtectiveActionWire | None = Field(
        default=None,
        description="KEEP may omit Action; any protective Action must use no Claim refs.",
    )


class _ParagraphJudgmentNoClaimRewriteItemWire(_ParagraphJudgmentRewriteItemWire):
    """REWRITE item contract that excludes Claim-materializing Action types."""

    action: _ParagraphJudgmentNoClaimOtherActionWire = Field(
        description=(
            "Required non-Claim-materializing Action. No admitted Claim is available. "
            "Use RESOLVE_INTERNAL_CONFLICT for a contradiction deterministically "
            "derivable from this paragraph; FACT_CORRECTION is unavailable."
        )
    )


class _ParagraphJudgmentNoClaimKeepWire(_ParagraphJudgmentKeepWire):
    """KEEP branch for an input with no admitted Claim."""

    item_decisions: list[_ParagraphJudgmentNoClaimKeepItemWire] = Field(
        default_factory=list,
        description="Exactly one decision for every required_item_refs entry.",
    )


class _ParagraphJudgmentNoClaimRewriteWire(_ParagraphJudgmentRewriteWire):
    """REWRITE branch for an input with no admitted Claim."""

    item_decisions: list[_ParagraphJudgmentNoClaimRewriteItemWire] = Field(
        min_length=1,
        description=(
            "Exactly one non-Claim-materializing decision for every required item."
        ),
    )


class _ParagraphJudgmentNoClaimStructured(
    RootModel[
        Annotated[
            _ParagraphJudgmentNoClaimKeepWire
            | _ParagraphJudgmentNoClaimRewriteWire,
            Field(discriminator="decision"),
        ]
    ]
):
    """Dynamic production contract used when no admitted Claim is exposed."""


class _ParagraphJudgmentNoWritableRewriteItemWire(_ParagraphJudgmentRewriteItemWire):
    """REWRITE item contract when only non-writable Claims are exposed."""

    action: _ParagraphJudgmentOtherActionWire = Field(
        description=(
            "Required non-materializing Action. No WRITABLE Claim is available. Use "
            "RESOLVE_INTERNAL_CONFLICT for a contradiction deterministically derivable "
            "from this paragraph; FACT_CORRECTION is unavailable."
        )
    )


class _ParagraphJudgmentNoWritableRewriteWire(_ParagraphJudgmentRewriteWire):
    """REWRITE branch that cannot perform factual writing from Claims."""

    item_decisions: list[_ParagraphJudgmentNoWritableRewriteItemWire] = Field(
        min_length=1,
        description=(
            "Exactly one non-materializing decision for every required item."
        ),
    )


class _ParagraphJudgmentNoWritableStructured(
    RootModel[
        Annotated[
            _ParagraphJudgmentKeepWire
            | _ParagraphJudgmentNoWritableRewriteWire,
            Field(discriminator="decision"),
        ]
    ]
):
    """Production contract used when Claims exist but none is WRITABLE."""


_ParagraphJudgmentItemSchemaSpec = tuple[
    str,
    ParagraphJudgmentItemOrigin,
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]


@lru_cache(maxsize=64)
def _paragraph_judgment_schema_for_items(
    item_specs: tuple[_ParagraphJudgmentItemSchemaSpec, ...],
) -> type[BaseModel]:
    """Build the provider schema from exact item and Claim ownership.

    The LLM sees only the C-refs owned by the selected item.  Every required
    item receives an auditable outcome, while only independently actionable
    items receive a document-facing Action.  Paragraph-level REWRITE still
    requires at least one real mutating Action.  The existing post-LLM
    ownership checks remain the final defense-in-depth layer.
    """

    def runtime_parameterize(origin: Any, parameters: Any) -> Any:
        return origin[parameters]

    def runtime_union(types: tuple[type[Any], ...]) -> Any:
        union: Any = types[0]
        for member in types[1:]:
            union = union | member
        return union

    fingerprint = "|".join(
        (
            f"{item_ref}:{origin.value}:"
            f"{','.join(claim_refs)}:{','.join(writable_refs)}:"
            f"{','.join(structured_refs)}"
        )
        for item_ref, origin, claim_refs, writable_refs, structured_refs in item_specs
    )
    suffix = hashlib.sha1(fingerprint.encode("ascii")).hexdigest()[:8]

    # PARAGRAPH_DIRECT may supplement required upstream items, but it never
    # owns an External Claim.
    schema_specs: tuple[
        tuple[
            str | None,
            ParagraphJudgmentItemOrigin,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
        ],
        ...,
    ] = (
        *item_specs,
        (None, ParagraphJudgmentItemOrigin.PARAGRAPH_DIRECT, (), (), ()),
    )
    has_external_item = any(
        origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
        for _item_ref, origin, _claim_refs, _writable_refs, _structured_refs in item_specs
    )
    keep_items: list[type[BaseModel]] = []
    rewrite_items: list[Any] = []

    ungrounded_outcome_literal = runtime_parameterize(
        Literal,
        tuple(
            outcome
            for outcome in EvidenceOutcome
            if outcome not in _PARAGRAPH_JUDGMENT_CLAIM_GROUNDED_OUTCOMES
        ),
    )

    for index, (
        item_ref,
        origin,
        claim_refs,
        writable_refs,
        structured_refs,
    ) in enumerate(
        schema_specs, start=1
    ):
        item_suffix = f"{suffix}_{index}"
        item_ref_literal = runtime_parameterize(Literal, (item_ref,))
        origin_literal = runtime_parameterize(Literal, (origin,))

        if claim_refs:
            claim_ref_literal = runtime_parameterize(Literal, claim_refs)
            claim_ref_list = runtime_parameterize(list, claim_ref_literal)
            claim_ref_field = Field(
                default_factory=list,
                description="Only admitted C-refs owned by this exact item.",
            )
        else:
            claim_ref_list = list[_ParagraphJudgmentClaimRef]
            claim_ref_field = Field(
                default_factory=list,
                max_length=0,
                description="This item owns no External Claim refs.",
            )

        if structured_refs:
            structured_ref_literal = runtime_parameterize(Literal, structured_refs)
            structured_ref_list = runtime_parameterize(list, structured_ref_literal)
            structured_ref_field = Field(
                default_factory=list,
                description="Only R-refs owned by this exact item.",
            )
        else:
            structured_ref_list = list[_ParagraphJudgmentStructuredRef]
            structured_ref_field = Field(
                default_factory=list,
                max_length=0,
                description="This item owns no Structured Result refs.",
            )

        localized_target_field = Field(
            min_length=1,
            max_length=1200,
            description=(
                "The shortest exact continuous source span that identifies the "
                "edit location; never copy the whole paragraph."
            ),
        )
        localized_instruction_field = Field(
            min_length=1,
            max_length=600,
            description=(
                "Describe the concrete document change in prose. Never mention "
                "C/R refs here; declare all evidence only in used_claim_refs and "
                "used_structured_refs."
            ),
        )
        protective_action = create_model(
            f"_ParagraphJudgmentProtectiveAction_{item_suffix}",
            __base__=_ParagraphJudgmentProtectiveActionWire,
            used_claim_refs=(claim_ref_list, claim_ref_field),
            used_structured_refs=(structured_ref_list, structured_ref_field),
            target_text=(str, localized_target_field),
            instruction=(str, localized_instruction_field),
        )
        other_action_base = _ParagraphJudgmentOtherActionWire
        other_action = create_model(
            f"_ParagraphJudgmentOtherAction_{item_suffix}",
            __base__=other_action_base,
            used_claim_refs=(claim_ref_list, claim_ref_field),
            used_structured_refs=(structured_ref_list, structured_ref_field),
            target_text=(str, localized_target_field),
            instruction=(str, localized_instruction_field),
        )

        rewrite_action: Any = other_action
        if origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE:
            if writable_refs:
                writable_ref_literal = runtime_parameterize(Literal, writable_refs)
                external_ref_list = runtime_parameterize(list, writable_ref_literal)
                external_ref_field = Field(
                    default_factory=list,
                    description=(
                        "Only WRITABLE C-refs owned by this exact item; SUPPORT_ONLY "
                        "and REFERENCE_ONLY refs may ground the outcome but cannot "
                        "authorize the document Action."
                    ),
                )
            else:
                external_ref_list = list[_ParagraphJudgmentClaimRef]
                external_ref_field = Field(
                    default_factory=list,
                    max_length=0,
                    description=(
                        "This item has no WRITABLE Claim; use a scope/qualification "
                        "Action without Claim authority."
                    ),
                )
            external_action_base = (
                _ParagraphJudgmentExternalMutatingActionWire
                if writable_refs or structured_refs
                else _ParagraphJudgmentMutatingOtherActionWire
            )
            rewrite_action = create_model(
                f"_ParagraphJudgmentExternalAction_{item_suffix}",
                __base__=external_action_base,
                target_text=(str, localized_target_field),
                instruction=(str, localized_instruction_field),
                used_claim_refs=(external_ref_list, external_ref_field),
                used_structured_refs=(structured_ref_list, structured_ref_field),
            )
        elif writable_refs:
            writable_ref_literal = runtime_parameterize(Literal, writable_refs)
            writable_ref_list = runtime_parameterize(list, writable_ref_literal)
            materializing_action = create_model(
                f"_ParagraphJudgmentMaterializingAction_{item_suffix}",
                __base__=_ParagraphJudgmentClaimMaterializingActionWire,
                target_text=(str, localized_target_field),
                instruction=(str, localized_instruction_field),
                used_claim_refs=(
                    writable_ref_list,
                    Field(
                        min_length=1,
                        description=(
                            "At least one WRITABLE C-ref owned by this exact item."
                        ),
                    ),
                ),
                used_structured_refs=(structured_ref_list, structured_ref_field),
            )
            rewrite_action = runtime_parameterize(
                Annotated,
                (
                    materializing_action | other_action,
                    Field(discriminator="type"),
                ),
            )

        keep_action_annotation: Any = runtime_union((protective_action, type(None)))
        keep_action_field: Any = Field(
            default=None,
            description=(
                "Optional non-mutating protection for KEEP. External evidence that "
                "does not justify a useful document change may end with action=null."
            ),
        )

        keep_item = create_model(
            f"_ParagraphJudgmentKeepItem_{item_suffix}",
            __base__=_ParagraphJudgmentKeepItemWire,
            item_ref=(item_ref_literal, Field(description="Exact required item ref.")),
            origin=(origin_literal, Field(description="Exact item origin.")),
            **(
                {
                    "outcome": (
                        ungrounded_outcome_literal,
                        Field(
                            description=(
                                "Only uncertainty, insufficiency or scope-mismatch "
                                "outcomes are available because this External item "
                                "owns no admitted Claim. Do not claim that evidence "
                                "supports the original."
                            )
                        ),
                    )
                }
                if origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
                and not claim_refs
                else {}
            ),
            supporting_claim_refs=(claim_ref_list, claim_ref_field),
            action=(keep_action_annotation, keep_action_field),
        )
        rewrite_item_fields = {
            "item_ref": (
                item_ref_literal,
                Field(description="Exact required item ref."),
            ),
            "origin": (
                origin_literal,
                Field(description="Exact item origin."),
            ),
            "action": (
                rewrite_action | None,
                Field(
                    default=None,
                    description=(
                        "Item-owned document-facing Action, or null when the evidence "
                        "supports/preserves the original without useful new content."
                    ),
                ),
            ),
        }
        if origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE:
            if claim_refs:
                # One item model is materially easier for Qwen to emit than an
                # outcome-discriminated union repeated once per enum member.
                # Do not require a Claim merely because this item owns one: an
                # admitted Claim can still be irrelevant, insufficient, or outside
                # the paragraph's scope.  The post-parse check below requires a
                # same-item Claim only for outcomes that actually assert a positive
                # or refuting evidence relationship.
                rewrite_item = create_model(
                    f"_ParagraphJudgmentClaimedRewriteItem_{item_suffix}",
                    __base__=_ParagraphJudgmentRewriteItemWire,
                    **rewrite_item_fields,
                    supporting_claim_refs=(claim_ref_list, claim_ref_field),
                )
            elif structured_refs:
                rewrite_item = create_model(
                    f"_ParagraphJudgmentStructuredRewriteItem_{item_suffix}",
                    __base__=_ParagraphJudgmentRewriteItemWire,
                    **rewrite_item_fields,
                    supporting_claim_refs=(claim_ref_list, claim_ref_field),
                )
            else:
                rewrite_item = create_model(
                    f"_ParagraphJudgmentNoClaimRewriteItem_{item_suffix}",
                    __base__=_ParagraphJudgmentRewriteItemWire,
                    **rewrite_item_fields,
                    outcome=(
                        ungrounded_outcome_literal,
                        Field(
                            description=(
                                "Only uncertainty, absence, insufficiency, or "
                                "scope-mismatch outcomes are available because "
                                "this item owns no admitted Claim."
                            )
                        ),
                    ),
                    supporting_claim_refs=(claim_ref_list, claim_ref_field),
                )
        else:
            rewrite_item = create_model(
                f"_ParagraphJudgmentRewriteItem_{item_suffix}",
                __base__=_ParagraphJudgmentRewriteItemWire,
                **rewrite_item_fields,
                supporting_claim_refs=(claim_ref_list, claim_ref_field),
            )
        keep_items.append(keep_item)
        rewrite_items.append(rewrite_item)

    def exact_item_sequence_type(models: list[type[BaseModel]]) -> Any:
        """Select each canonical item model by its exact ``item_ref``.

        The old plain ``items:anyOf`` union tried I2 against I1 first and could
        reject an otherwise valid multi-item response. A discriminated item
        union keeps the regular array shape while routing every row directly to
        the owner-specific model identified by its Literal item reference.
        """

        available_models = tuple(
            models[: len(item_specs)] if has_external_item else models
        )
        item_union = runtime_union(available_models)
        discriminated_item = runtime_parameterize(
            Annotated,
            (item_union, Field(discriminator="item_ref")),
        )
        return runtime_parameterize(list, discriminated_item)

    required_item_refs = tuple(item_ref for item_ref, *_rest in item_specs)
    permitted_item_ref_sequences = {required_item_refs}
    if not has_external_item:
        permitted_item_ref_sequences.add((*required_item_refs, None))

    @model_validator(mode="after")
    def validate_exact_item_sequence(value: Any) -> Any:
        actual = tuple(item.item_ref for item in value.item_decisions)
        if actual not in permitted_item_ref_sequences:
            raise ValueError(
                "item_decisions must match required_item_refs exactly and in order"
            )
        return value

    @model_validator(mode="after")
    def validate_grounded_external_outcomes(value: Any) -> Any:
        """Keep positive/refuting evidence outcomes owned by explicit evidence.

        Literal ref types already constrain ownership to the current Item.  This
        validator only enforces presence; it does not judge applicability or
        select a Claim on the model's behalf.
        """

        for item in value.item_decisions:
            if (
                item.origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
                and item.outcome in _PARAGRAPH_JUDGMENT_CLAIM_GROUNDED_OUTCOMES
                and not item.supporting_claim_refs
                and not (
                    item.action is not None
                    and item.action.used_structured_refs
                )
            ):
                raise ValueError(
                    "grounded External EvidenceOutcome requires a same-item "
                    "supporting Claim ref or Structured ref"
                )
        return value

    item_sequence_field = Field(
        min_length=len(item_specs),
        max_length=len(item_specs) + (0 if has_external_item else 1),
        description=(
            "Required items exactly once, in required_item_refs order; "
            "one optional PARAGRAPH_DIRECT item may follow."
        ),
    )
    keep_wire = create_model(
        f"_ParagraphJudgmentKeep_{suffix}",
        __base__=_ParagraphJudgmentKeepWire,
        __validators__={
            "validate_exact_item_sequence": validate_exact_item_sequence,
            "validate_grounded_external_outcomes": (
                validate_grounded_external_outcomes
            ),
        },
        item_decisions=(
            exact_item_sequence_type(keep_items),
            item_sequence_field,
        ),
    )
    rewrite_wire = create_model(
        f"_ParagraphJudgmentRewrite_{suffix}",
        __base__=(
            _ParagraphJudgmentExternalRewriteWire
            if has_external_item
            else _ParagraphJudgmentRewriteWire
        ),
        __validators__={
            "validate_exact_item_sequence": validate_exact_item_sequence,
            "validate_grounded_external_outcomes": (
                validate_grounded_external_outcomes
            ),
        },
        item_decisions=(
            exact_item_sequence_type(rewrite_items),
            item_sequence_field,
        ),
    )
    root_annotation = runtime_parameterize(
        Annotated,
        (
            keep_wire | rewrite_wire,
            Field(discriminator="decision"),
        ),
    )
    root_type = runtime_parameterize(RootModel, root_annotation)
    return create_model(
        f"_ParagraphJudgmentStructured_{suffix}",
        __base__=root_type,
    )


def _paragraph_judgment_system_message(
    output_schema: type[BaseModel] = _ParagraphJudgmentStructured,
) -> str:
    """Return concise semantics; function calling carries ownership details."""

    del output_schema
    return """你是人才培养方案的 Paragraph Judgment（段落裁决）节点。你只判断当前段落是否应修改、为什么修改以及执行什么 Action（动作）；不要生成最终正文。

请按以下顺序思考并直接返回结构化结果：
1. 先理解段落、ProgramContext（项目上下文）和每个 required item（必审事项），再判断证据实际证明了什么。Evidence Admission（证据准入）只是可用上限，不代表 Claim（主张）与当前段落相关，也不代表必须采用。
   Hypothesis text、target 和 proposed wording（假说文本、目标和建议写法）都只是待验证方案，不是证据，也不证明其中的新地区、数字、等级、称号或事实值正确。若没有直接 WRITABLE Claim 证明该新值，不能执行替换；当唯一设想的修改就是这种替换时选择 KEEP。
2. 每个 required item 必须恰好生成一个 ItemDecision（事项裁决），所以执行过 Search（检索）不会静默丢失；但“执行过 Search”不等于“必须修改正文”。
   对每个 WRITABLE Claim 先逐条比较 paragraph：区分“原文已完整包含”“提供了可自然补入的新内容”“与本段修改目标无关”。只要存在第二类，就必须优先把该新增内容规划成 EVIDENCE_ENHANCEMENT（证据增强）；只有全部属于第一类或第三类时才可 KEEP。不要把“证据支持原文”误当成“证据没有新增可写内容”。例如原文列出同类事项 A、B，权威 Claim 在同一适用范围内列出 A、B、C，则 C 是可写增量，应补入而不是 KEEP。
   “原文已完整包含”按语义判断，不要求逐字相同：若原文已经具有质量监控、评价、分析反馈和持续改进机制，Claim 仅把同一机制换一种说法，就不构成新增内容；不得为消耗 Claim 在段尾追加同义句。
3. 只有存在具体、可执行且能提高正文质量的修改时才选择 REWRITE。若外部证据仅支持原文、与当前主体/教育层次/地区不匹配、没有可写增量，且原文本身不存在需要收窄的断言，可以选择 KEEP，External Item 的 action=null；Diagnosis（诊断）应说明原文为何可保留。
   同一段落含多个 Item 时，可由其中一个可执行 Item 触发段落级 REWRITE；其余仅支持原文、没有信息增量或与修改目标无关的 Item 仍应如实返回 action=null，不得为了凑齐 Action 制造正文修改。
4. 禁止为了消耗 Search 结果而把“未找到证据、现有资料不足、建议进一步研究、请用户补充、实际情况可能不同”等后台过程写入正文。STATE_EVIDENCE_BOUNDARY、ADD_SCOPE_BOUNDARY 等 Action 只有在原文确实作出了超出证据的事实断言时才使用，而且 instruction 必须给出自然的正文改法，不能要求写检索免责声明。
5. External Evidence（外部证据）只有在 Claim 的主体、对象、教育层次、地区、时间和规范强度与修改目标相容时才能授权正文事实。其他地区或其他学校资料可以作为有明确边界的参考扩展，但不能写成当前地区已经实施的政策或当前专业已经具备的事实。
   发布网页的 Authority（权威性）不等于网页中案例主体的 Authority。主管部门转载某学校案例，只能证明该学校的做法；机构名称包含地区名，也不能推导成该地区全部学校、目标学校或“我们”已经实施。案例若要迁移，只能提炼证据直接支持的方法并明确写成可参考做法，不能迁移案例学校的数量、合作单位或既成成果。
   若当前 Item 的 WRITABLE Claim 提供了原文尚未写出的具体技术方法、岗位能力、建设条件、课程/实训实施要求或可核验限定，并且能以“可结合、可采用、可参考”等边界写法自然补入当前段落，应优先选择 REWRITE + EVIDENCE_ENHANCEMENT，而不是仅因 Claim 没有否定原文就 KEEP。只有 Claim 与修改目标没有实质新增信息时才 KEEP。
6. Internal Issue（内部问题）不需要 Claim，可直接修复错字、重复、算术冲突、术语、句法或结构问题；其中可由原文确定的冲突使用 RESOLVE_INTERNAL_CONFLICT。FACT_CORRECTION 仅用于有直接 WRITABLE Claim 或精确 Structured Result 授权的外部事实纠正。地区冲突不能机械替换：ProgramContext 指向新地区而原文属于旧地区时，如需新增新地区事实，应由目标地区证据支持。
   但 Internal Issue 仍是待复核事项，不是既定事实：只有 paragraph 本身能直接确认缺陷时才能 CONFIRMED 并修改。若所谓“错字”实际改变国家级/省级/国际级等事实等级，所谓“术语不一致”没有在原文中出现两个可定位术语，或所谓“结构问题”只能通过新增地区、机构、政策或专业事实来解决，应判为未确认并 KEEP，不得照抄上游建议。
   独立段落没有重复写出年级、专业名称或地区不构成冲突，不得仅凭 ProgramContext 的存在制造补写任务。
7. SUPPORTS、REFUTES、PARTIALLY_SUPPORTS 等证据关系必须使用当前 Item 自己的 supporting_claim_refs；需要证据授权的 Action 也只能在 used_claim_refs 中使用当前 Item 自己的 WRITABLE Claim。Internal/PARAGRAPH_DIRECT 不得引用 External Claim。
8. 选择 REWRITE 时，rewrite_type、非空 rewrite_plan、非空 item_decisions 均为必填，并且至少有一个面向正文的 mutating Action（修改动作）。Action 的 target_text 必须可在原文定位；instruction 必须写清可验收的内容变化，不得只写“根据证据调整、增强、完善”或“优化、加强、完善”。KEEP 不得携带 mutating Action。
   若选择 REWRITE，rewrite_type 只能是 FACT_CORRECTION、EVIDENCE_ENHANCEMENT、EDITORIAL_REWRITE 之一且绝不能遗漏；每个 ItemDecision.outcome 必须逐字选自 output_contract.outcomes_allowed，每个 Action.type 必须逐字选自 output_contract.action_types_allowed。outcome 描述裁决结果，Action.type 描述如何修改，绝不能把 Action.type 填进 outcome。
9. 保留原文中未被证据否定的主体、课程名、数值、适用范围和规范强度。不要将不适用教育层次、其他院校或其他行业案例直接嫁接为当前方案所述专业的既有事实。
10. FACT_CORRECTION（事实纠正）、INSERT_EVIDENCE（插入证据）和 STRENGTHEN_WITH_EVIDENCE（证据增强）必须绑定至少一个直接证明拟写内容、且属于当前 Item 的 WRITABLE Claim 或 Structured Result。若证据只提供宏观背景、相邻主题或一般倡议，不能用它纠正具体称号、数字或事实；此时选择 KEEP，不要输出无证据授权的事实型 Action。NARROW_CLAIM（收窄主张）只能删除、弱化或限定原文中未获支持的具体性，不能把一个地区、数字、等级、称号或事实值替换成另一个值；这种替换仍属于 FACT_CORRECTION，必须有直接 WRITABLE Claim 或精确匹配主体的 Structured Result。
11. Structured Result（结构化结果）若与当前专业、地区、企业或岗位主题直接相关，可以作为补充性证据形成有边界的专业增强，不要求它先否定或证明原文。如果结果中的具名主体与当前段落主体精确一致，并提供原文尚未包含的中性事实（如企业状态、资质标签、实习规模或专业分布），应优先将该事实规划为独立的 EVIDENCE_ENHANCEMENT，而不是仅因它不能证明原断言就 KEEP。使用时必须在 Action.used_structured_refs 中引用当前 Item 自己的 R-ref，并准确保留指标名称、口径和数值；补充事实与原断言必须分开表达，不得把企业资质或实习数据写成其已经开展具体校企合作的证明，也不得把专业总体分布写成某一家企业或某个地区的既有事实。

严格遵守 Dynamic Schema（动态结构约束），只返回裁决对象。"""


# Public compatibility constant and the production builder intentionally share
# one source.  Keeping two independently edited Judgment prompts previously let
# obsolete forced-rewrite semantics survive in tests and diagnostic scripts.
PARAGRAPH_JUDGMENT_SYSTEM_PROMPT = _paragraph_judgment_system_message()


@dataclass(frozen=True)
class ParagraphJudgmentPromptBundle:
    """Production prompt plus deterministic short-reference maps."""

    system_prompt: str
    user_prompt: str
    output_schema: type[BaseModel]
    payload: dict[str, Any]
    item_ids_by_ref: dict[str, str]
    item_origins_by_ref: dict[str, ParagraphJudgmentItemOrigin]
    claim_by_ref: dict[str, EvidenceClaim]
    claim_task_by_ref: dict[str, str]
    claim_item_ref_by_ref: dict[str, str]
    structured_ids_by_ref: dict[str, str]
    structured_item_ref_by_ref: dict[str, str]


def _populated(values: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in values.items()
        if value is not None and value != "" and value != [] and value != {}
    }


def _bounded_text(value: Any, limit: int = 1200) -> str:
    return str(value or "").strip()[:limit]


def _paragraph_judgment_item_output_contract(
    *,
    item_ref: str,
    origin: ParagraphJudgmentItemOrigin,
    admitted_claim_refs: list[str],
    writable_claim_refs: list[str],
    structured_refs: list[str] | None = None,
    non_executable_diagnostic: bool = False,
) -> dict[str, Any]:
    """Project the exact dynamic Schema branch beside each model-facing item.

    Function-calling still owns enforcement.  This compact projection prevents
    the model from guessing the first global ``C1`` or an Action type belonging
    to another ``anyOf`` item branch.
    """

    non_materializing = [
        RewriteActionType.FIX_TYPO.value,
        RewriteActionType.REMOVE_DUPLICATION.value,
        RewriteActionType.RESTRUCTURE_SENTENCE.value,
        RewriteActionType.NORMALIZE_TERM.value,
        RewriteActionType.REPAIR_STRUCTURE.value,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT.value,
        RewriteActionType.NARROW_CLAIM.value,
        RewriteActionType.STATE_EVIDENCE_BOUNDARY.value,
        RewriteActionType.ADD_SCOPE_BOUNDARY.value,
        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION.value,
        RewriteActionType.LINK_EXISTING_REQUIREMENTS.value,
    ]
    materializing = [
        RewriteActionType.FACT_CORRECTION.value,
        RewriteActionType.INSERT_EVIDENCE.value,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE.value,
    ]
    structured_refs = list(structured_refs or [])
    has_materializing_evidence = bool(writable_claim_refs or structured_refs)
    if origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE:
        action_types = [
            *materializing,
            *non_materializing,
        ] if has_materializing_evidence else non_materializing
    else:
        action_types = [
            *(materializing if writable_claim_refs else []),
            *non_materializing,
            RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS.value,
            RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT.value,
            RewriteActionType.PRESERVE_VALUE.value,
            RewriteActionType.PRESERVE_COURSE_ATTRIBUTE.value,
            RewriteActionType.PROTECT_FIELD.value,
        ]
    outcomes_allowed = [outcome.value for outcome in EvidenceOutcome]
    if non_executable_diagnostic:
        outcomes_allowed = [EvidenceOutcome.INCONCLUSIVE.value]
        action_types = []
    if (
        origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
        and not admitted_claim_refs
        and not structured_refs
    ):
        outcomes_allowed = [
            outcome.value
            for outcome in EvidenceOutcome
            if outcome not in _PARAGRAPH_JUDGMENT_CLAIM_GROUNDED_OUTCOMES
        ]
    return {
        "item_ref": item_ref,
        "outcomes_allowed": outcomes_allowed,
        "supporting_claim_refs_allowed": admitted_claim_refs,
        "action_used_claim_refs_allowed": writable_claim_refs,
        "action_used_structured_refs_allowed": structured_refs,
        "action_types_allowed": action_types,
        "claim_required_action_types": (
            materializing if writable_claim_refs and not structured_refs else []
        ),
        "claim_or_structured_required_action_types": (
            materializing if has_materializing_evidence else []
        ),
        "action_must_be_null": non_executable_diagnostic,
    }


def _snapshot_task_ids(row: dict[str, object]) -> set[str]:
    values = row.get("task_ids") or row.get("target_task_ids") or []
    result = {str(value) for value in values if value}
    result.update(
        str(value) for value in (row.get("origin_task_ids") or []) if value
    )
    task_id = row.get("task_id")
    if task_id:
        result.add(str(task_id))
    return result


def _structured_context_for_judgment(
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Project successful Structured results into the replay/public context.

    Production Judgment consumes the richer snapshots directly, but replay
    fixtures and public diagnostics still rely on this compact, stable shape.
    Keeping the projection independent of Web/AI bundles guarantees that a
    Structured-only SUCCESS remains visible to Judgment and later replays.
    """

    projected: list[dict[str, object]] = []
    seen: set[str] = set()
    for row in rows:
        result_id = str(row.get("structured_result_id") or "").strip()
        if (
            not result_id
            or str(row.get("status") or "").upper() != "SUCCESS"
            or result_id in seen
        ):
            continue
        seen.add(result_id)
        task_ids = [
            str(value)
            for value in (
                row.get("task_ids")
                or row.get("target_task_ids")
                or row.get("origin_task_ids")
                or []
            )
            if value
        ]
        explicit_task_id = str(row.get("task_id") or "").strip()
        if explicit_task_id and explicit_task_id not in task_ids:
            task_ids.insert(0, explicit_task_id)
        projected.append(
            {
                "structured_result_id": result_id,
                "task_id": explicit_task_id or (task_ids[0] if task_ids else ""),
                "task_ids": task_ids,
                "paragraph_id": str(row.get("paragraph_id") or ""),
                "scenario_key": str(
                    row.get("scenario_key") or row.get("scenario") or ""
                ),
                "tool_name": str(row.get("tool_name") or ""),
                "status": "SUCCESS",
                "summary": str(
                    row.get("result_summary") or row.get("summary") or ""
                ),
                "query_summary": str(row.get("query_summary") or ""),
                "row_count": int(row.get("row_count") or 0),
                "column_count": int(
                    row.get("column_count")
                    or row.get("structured_column_count")
                    or 0
                ),
            }
        )
    return projected


def _bounded_structured_projection(
    row: dict[str, object],
    *,
    structured_ref: str,
) -> dict[str, Any]:
    # ``rows`` is the canonical provider payload.  ``preview_rows`` is only a
    # bounded observability aid and must never shadow the canonical rows when a
    # Structured result is handed to Judgment.
    raw_canonical_rows = row.get("rows") or row.get("canonical_rows") or []
    canonical_rows = (
        list(raw_canonical_rows) if isinstance(raw_canonical_rows, list) else []
    )
    raw_preview_rows = row.get("preview_rows")
    preview_rows = (
        list(raw_preview_rows)[:5]
        if isinstance(raw_preview_rows, list)
        else canonical_rows[:5]
    )
    bounded_rows: list[Any] = []
    for value in preview_rows:
        if isinstance(value, dict):
            bounded_rows.append(
                {str(key): _bounded_text(cell, 300) for key, cell in list(value.items())[:20]}
            )
        else:
            bounded_rows.append(_bounded_text(value, 600))
    raw_columns = row.get("columns") or []
    columns = list(raw_columns) if isinstance(raw_columns, list) else []
    row_count = row.get("row_count") or len(canonical_rows)
    provider_limit_reached = bool(row.get("provider_limit_reached"))
    preview_truncated = bool(
        row.get("preview_truncated")
        or len(canonical_rows) > len(preview_rows)
    )
    projection = _populated(
        {
            "ref": structured_ref,
            "scenario": row.get("scenario_key") or row.get("scenario"),
            "query_arguments": row.get("query_arguments") or row.get("arguments"),
            "status": row.get("status"),
            "data_type": row.get("structured_data_type") or row.get("data_type"),
            "row_count": row_count,
            "column_count": row.get("column_count")
            or row.get("structured_column_count"),
            "page_size": row.get("structured_page_size") or row.get("page_size"),
            "page_count": row.get("structured_page_count") or row.get("page_count"),
            "columns": columns,
            # Full canonical rows are visible to Judgment.  The preview below
            # remains bounded for quick inspection and backward compatibility.
            "rows": canonical_rows,
            "canonical_row_count": len(canonical_rows),
            "canonical_column_count": len(columns),
            "preview_rows": bounded_rows,
            "truncated": bool(
                row.get("truncated")
                or provider_limit_reached
                or preview_truncated
                or (isinstance(row_count, int) and row_count > len(canonical_rows))
            ),
            "preview_truncated": preview_truncated,
            "provider_row_limit": row.get("provider_row_limit"),
            "provider_limit_reached": provider_limit_reached,
            "provider_limit_reason": row.get("provider_limit_reason"),
            "summary": _bounded_text(
                row.get("result_summary") or row.get("query_summary"), 800
            ),
            "document_action_authority": "ALLOWED_INDEPENDENT_SUPPLEMENT",
            "usage_boundary": (
                "May add an exact neutral fact from this result as a separate "
                "supplement. It does not prove any other assertion in the paragraph."
            ),
        }
    )
    return projection


def build_paragraph_judgment_prompt(
    *,
    paragraph: ParagraphRecord,
    internal_claims: list[Hypothesis],
    external_tasks: list[Hypothesis],
    ai_search_bundles: list[AISearchEvidenceBundle],
    structured_snapshots: list[dict[str, object]],
    session_context: SessionContext,
    query_time_range: TimeRange,
) -> ParagraphJudgmentPromptBundle:
    """Build the exact production System/User prompt and short-reference maps."""

    del query_time_range  # Placeholder ranges are deliberately not sent to Judgment.
    context: dict[str, Any] = {}
    if session_context.program_context is not None:
        program = session_context.program_context
        context = _populated(
            {
                "scheme_name": program.scheme_name,
                "major_name": program.major_name,
                "enrollment_year": program.enrollment_year,
                "employment_region": program.employment_region,
            }
        )

    item_ids_by_ref: dict[str, str] = {}
    item_origins_by_ref: dict[str, ParagraphJudgmentItemOrigin] = {}
    internal_rows: list[dict[str, Any]] = []
    for index, item in enumerate(internal_claims, start=1):
        item_ref = f"I{index}"
        item_ids_by_ref[item_ref] = item.hypothesis_id
        item_origins_by_ref[item_ref] = ParagraphJudgmentItemOrigin.INTERNAL_ISSUE
        contract = item.contract
        non_executable_diagnostic = bool(
            item.generation_method == TABLE_DIAGNOSTIC_GENERATION_METHOD
            and contract is not None
            and "NON_EXECUTABLE_DIAGNOSTIC" in contract.admission_reasons
        )
        targets = []
        if contract is not None:
            targets = [
                _populated(
                    {
                        "text": span.anchor_text,
                        "fact_atoms": list(span.target_fact_atoms),
                    }
                )
                for span in contract.target_spans
            ]
        internal_rows.append(
            _populated(
                {
                    "ref": item_ref,
                    "output_contract": _paragraph_judgment_item_output_contract(
                        item_ref=item_ref,
                        origin=ParagraphJudgmentItemOrigin.INTERNAL_ISSUE,
                        admitted_claim_refs=[],
                        writable_claim_refs=[],
                        non_executable_diagnostic=non_executable_diagnostic,
                    ),
                    "issue": item.text or item.source_claim,
                    "problem_atoms": [
                        atom.value for atom in contract.problem_atoms
                    ]
                    if contract is not None
                    else [],
                    "targets": targets,
                    "verification_question": contract.verification_question
                    if contract is not None
                    else "",
                    "factual_diagnostics": list(item.internal_diagnostics),
                    "action_policy": (
                        "MUST_BE_NULL_NON_EXECUTABLE_DIAGNOSTIC"
                        if non_executable_diagnostic
                        else None
                    ),
                }
            )
        )

    claim_by_ref: dict[str, EvidenceClaim] = {}
    claim_task_by_ref: dict[str, str] = {}
    claim_item_ref_by_ref: dict[str, str] = {}
    structured_ids_by_ref: dict[str, str] = {}
    structured_item_ref_by_ref: dict[str, str] = {}
    source_ref_by_id: dict[str, str] = {}
    external_rows: list[dict[str, Any]] = []
    claim_counter = source_counter = structured_counter = 0

    for index, task in enumerate(external_tasks, start=1):
        item_ref = f"E{index}"
        task_id = task.hypothesis_id
        item_ids_by_ref[item_ref] = task_id
        item_origins_by_ref[item_ref] = ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
        matching_bundles = [
            bundle
            for bundle in ai_search_bundles
            if task_id in {bundle.item_id, bundle.task_id, bundle.query_id}
        ]
        claims: list[EvidenceClaim] = []
        for bundle in matching_bundles:
            if bundle.verified_packet is not None:
                claims.extend(
                    claim
                    for claim in bundle.verified_packet.claims
                    if not claim.origin_task_id or claim.origin_task_id == task_id
                )
        claims = list({claim.claim_id: claim for claim in claims}.values())
        grouped: dict[str, list[dict[str, Any]]] = {
            "writable": [],
            "support_only": [],
            "reference_only": [],
        }
        sources: list[dict[str, Any]] = []
        rejected_reasons: list[str] = []
        rejected_count = 0
        for claim in claims:
            if claim.admission is EvidenceClaimAdmission.REJECTED:
                rejected_count += 1
                rejected_reasons.extend(
                    [*claim.admission_reasons, claim.rejection_reason]
                )
                continue
            is_model_referable = claim.admission in {
                EvidenceClaimAdmission.WRITABLE,
                EvidenceClaimAdmission.SUPPORT_ONLY,
            }
            claim_ref = ""
            if is_model_referable:
                claim_counter += 1
                claim_ref = f"C{claim_counter}"
                claim_by_ref[claim_ref] = claim
                claim_task_by_ref[claim_ref] = task_id
                claim_item_ref_by_ref[claim_ref] = item_ref
            source_ref = ""
            if claim.source_id:
                source_ref = source_ref_by_id.get(claim.source_id, "")
                if not source_ref:
                    source_counter += 1
                    source_ref = f"S{source_counter}"
                    source_ref_by_id[claim.source_id] = source_ref
                if not any(row.get("ref") == source_ref for row in sources):
                    sources.append(
                        _populated(
                            {
                                "ref": source_ref,
                                "title": claim.source_title,
                                "authority_type": claim.authority_type,
                            }
                        )
                    )
            claim_row = _populated(
                {
                    "claim_ref": claim_ref,
                    "document_action_authority": (
                        "ALLOWED_WRITABLE"
                        if claim.admission is EvidenceClaimAdmission.WRITABLE
                        else "OUTCOME_ONLY_NOT_ALLOWED_IN_ACTION"
                        if claim.admission is EvidenceClaimAdmission.SUPPORT_ONLY
                        else "CONTEXT_ONLY_NO_C_REF"
                    ),
                    "claim_text": claim.atomic_claim_text or claim.claim_text,
                    "supporting_excerpt": _bounded_text(claim.source_summary, 900),
                    "authority_type": claim.authority_type,
                    "derived_from": claim.derived_from.value,
                    "admission_reasons": list(claim.admission_reasons),
                    "scope_mismatch_dimensions": list(
                        claim.scope_mismatch_dimensions
                    ),
                    "source_ref": source_ref,
                    "source_title": claim.source_title,
                }
            )
            grouped[claim.admission.value.lower()].append(claim_row)

        structured_rows: list[dict[str, Any]] = []
        for snapshot in structured_snapshots:
            if task_id not in _snapshot_task_ids(snapshot):
                continue
            result_id = str(snapshot.get("structured_result_id") or "")
            if not result_id:
                continue
            structured_counter += 1
            structured_ref = f"R{structured_counter}"
            structured_ids_by_ref[structured_ref] = result_id
            structured_item_ref_by_ref[structured_ref] = item_ref
            structured_rows.append(
                _bounded_structured_projection(
                    snapshot,
                    structured_ref=structured_ref,
                )
            )

        contract = task.contract
        target = _populated(
            {
                "text": task.source_claim or task.text,
                "fact_atoms": list(contract.target_fact_atoms)
                if contract is not None
                else [],
            }
        )
        external_rows.append(
            _populated(
                {
                    "ref": item_ref,
                    "output_contract": _paragraph_judgment_item_output_contract(
                        item_ref=item_ref,
                        origin=ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE,
                        admitted_claim_refs=[
                            row["claim_ref"]
                            for bucket in ("writable", "support_only")
                            for row in grouped[bucket]
                        ],
                        writable_claim_refs=[
                            row["claim_ref"] for row in grouped["writable"]
                        ],
                        structured_refs=[row["ref"] for row in structured_rows],
                    ),
                    "issue": task.text,
                    "target": target,
                    "verification_question": contract.verification_question
                    if contract is not None
                    else task.evidence_requirement or task.verification_query,
                    "required_scope": contract.required_scope.model_dump(
                        mode="json", exclude_none=True
                    )
                    if contract is not None
                    else {},
                    "sources": sources,
                    "source_count": len(sources),
                    "visible_source_refs": [row.get("ref") for row in sources],
                    "action_allowed_claim_refs": [
                        row["claim_ref"] for row in grouped["writable"]
                    ],
                    "outcome_only_claim_refs": [
                        row["claim_ref"] for row in grouped["support_only"]
                    ],
                    "reference_only_claim_refs": [
                        row["claim_ref"]
                        for row in grouped["reference_only"]
                        if row.get("claim_ref")
                    ],
                    "claims": {key: value for key, value in grouped.items() if value},
                    "claim_count": sum(len(value) for value in grouped.values()),
                    "writable_claim_count": len(grouped["writable"]),
                    "support_only_claim_count": len(grouped["support_only"]),
                    "reference_only_claim_count": len(grouped["reference_only"]),
                    "rejected_summary": _populated(
                        {
                            "count": rejected_count,
                            "reasons": list(
                                dict.fromkeys(
                                    reason
                                    for reason in rejected_reasons
                                    if reason
                                )
                            )[:8],
                        }
                    )
                    if rejected_count
                    else {},
                    "structured_evidence": structured_rows,
                }
            )
        )
        if contract is not None and any(
            atom.value == "POSSIBLY_OUTDATED_NORMATIVE_REQUIREMENT"
            for atom in contract.problem_atoms
        ):
            context["current_date"] = session_context.current_time.date().isoformat()

    payload: dict[str, Any] = {
        "paragraph": {
            "id": paragraph.paragraph_id,
            "role": paragraph.role.value,
            "content": paragraph.original_content,
        },
        "context": context,
        "required_item_refs": [
            {
                "item_ref": item_ref,
                "origin": item_origins_by_ref[item_ref].value,
            }
            for item_ref in item_ids_by_ref
        ],
        "response_contract": {
            "KEEP": {
                "required": ["decision", "diagnosis", "item_decisions"],
                "rewrite_type": None,
                "rewrite_plan": None,
            },
            "REWRITE": {
                "required": [
                    "decision",
                    "rewrite_type",
                    "diagnosis",
                    "item_decisions",
                    "rewrite_plan",
                ],
                "rewrite_type_allowed": [
                    item.value for item in ParagraphJudgmentRewriteType
                ],
                "action_type_rule": (
                    "each Action.type must exactly match its Item output_contract."
                    "action_types_allowed"
                ),
            },
        },
    }
    if session_context.user_prompt.strip():
        payload["user_instruction"] = session_context.user_prompt.strip()
    if internal_rows:
        payload["internal_issues"] = internal_rows
    if external_rows:
        payload["external_evidence"] = external_rows
    item_schema_specs: tuple[_ParagraphJudgmentItemSchemaSpec, ...] = tuple(
        (
            item_ref,
            item_origins_by_ref[item_ref],
            tuple(
                claim_ref
                for claim_ref, owner_ref in claim_item_ref_by_ref.items()
                if owner_ref == item_ref
                and claim_by_ref[claim_ref].admission
                in {
                    EvidenceClaimAdmission.WRITABLE,
                    EvidenceClaimAdmission.SUPPORT_ONLY,
                }
            ),
            tuple(
                claim_ref
                for claim_ref, owner_ref in claim_item_ref_by_ref.items()
                if owner_ref == item_ref
                and claim_by_ref[claim_ref].admission
                is EvidenceClaimAdmission.WRITABLE
            ),
            tuple(
                structured_ref
                for structured_ref, owner_ref in structured_item_ref_by_ref.items()
                if owner_ref == item_ref
            ),
        )
        for item_ref in item_ids_by_ref
    )
    if item_schema_specs:
        output_schema = _paragraph_judgment_schema_for_items(item_schema_specs)
    elif not claim_by_ref:
        output_schema = _ParagraphJudgmentNoClaimStructured
    else:
        output_schema = _ParagraphJudgmentStructured
    return ParagraphJudgmentPromptBundle(
        system_prompt=_paragraph_judgment_system_message(output_schema),
        user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
        output_schema=output_schema,
        payload=payload,
        item_ids_by_ref=item_ids_by_ref,
        item_origins_by_ref=item_origins_by_ref,
        claim_by_ref=claim_by_ref,
        claim_task_by_ref=claim_task_by_ref,
        claim_item_ref_by_ref=claim_item_ref_by_ref,
        structured_ids_by_ref=structured_ids_by_ref,
        structured_item_ref_by_ref=structured_item_ref_by_ref,
    )


def paragraph_judgment_output_schema() -> dict[str, Any]:
    return _ParagraphJudgmentStructured.model_json_schema()


def _paragraph_judgment_contract_rejection(
    *,
    paragraph: ParagraphRecord,
    prompt: ParagraphJudgmentPromptBundle,
    payload: dict[str, Any] | None,
    error: BaseException | str,
    error_code: str,
) -> ParagraphJudgmentDecision:
    """Quarantine one invalid tool payload without inventing semantic output."""

    raw = dict(payload or {})
    diagnosis_from_llm = True
    try:
        diagnosis = ParagraphJudgmentDiagnosis.model_validate(raw.get("diagnosis"))
    except Exception:
        diagnosis_from_llm = False
        diagnosis = ParagraphJudgmentDiagnosis(
            title="Judgment output unavailable",
            content=(
                "The paragraph's single LLM Judgment response did not contain a "
                "parseable diagnosis. No Action from this response is executable."
            ),
        )
    try:
        reported_decision = ParagraphJudgmentDecisionKind(
            str(raw.get("decision") or "")
        )
        decision_from_llm = True
    except Exception:
        # KEEP is only the transport value required by the canonical model.
        # ``judgment_contract_rejected`` keeps this result non-executable and
        # the metadata below makes clear that KEEP was not an LLM judgment.
        reported_decision = ParagraphJudgmentDecisionKind.KEEP
        decision_from_llm = False

    raw_item_decisions = raw.get("item_decisions")
    if not isinstance(raw_item_decisions, list):
        raw_item_decisions = []
    detail = re.sub(r"\s+", " ", str(error)).strip()[:1200]
    if error_code == "ITEM_COVERAGE_INVALID":
        expected_refs = list(prompt.item_ids_by_ref)
        decided_refs = [
            str(item.get("item_ref"))
            for item in raw_item_decisions
            if isinstance(item, dict) and item.get("item_ref") is not None
        ]
        missing_refs = [ref for ref in expected_refs if ref not in decided_refs]
        extra_refs = [ref for ref in decided_refs if ref not in expected_refs]
        duplicate_refs = list(
            dict.fromkeys(ref for ref in decided_refs if decided_refs.count(ref) > 1)
        )
        detail = (
            "Judgment item_decisions must cover each supplied item exactly once: "
            f"missing={missing_refs}, extra={extra_refs}, "
            f"duplicates={duplicate_refs}; {detail}"
        )[:1200]
    action_types = list(
        dict.fromkeys(
            str(action.get("type") or "")
            for item in raw_item_decisions
            if isinstance(item, dict)
            and isinstance((action := item.get("action")), dict)
            and action.get("type")
        )
    )
    logger.warning(
        "paragraph_judgment contract rejected paragraph_id=%s code=%s detail=%s",
        paragraph.paragraph_id,
        error_code,
        detail,
    )
    return ParagraphJudgmentDecision(
        paragraph_id=paragraph.paragraph_id,
        decision=reported_decision,
        diagnosis=diagnosis,
        diagnosis_title=diagnosis.title,
        diagnosis_content=diagnosis.content,
        reason=diagnosis.content if diagnosis_from_llm else "",
        basis=diagnosis.content if diagnosis_from_llm else "",
        rewrite_required=False,
        internal_claim_ids=[
            item_id
            for ref, item_id in prompt.item_ids_by_ref.items()
            if prompt.item_origins_by_ref[ref]
            is ParagraphJudgmentItemOrigin.INTERNAL_ISSUE
        ],
        external_task_ids=[
            item_id
            for ref, item_id in prompt.item_ids_by_ref.items()
            if prompt.item_origins_by_ref[ref]
            is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
        ],
        metadata={
            "canonical_judgment_v2": True,
            "judgment_provider": "openai_compatible",
            "judgment_contract_rejected": True,
            "judgment_contract_error_code": error_code,
            "judgment_contract_error_detail": detail,
            "judgment_output_schema": prompt.output_schema.__name__,
            "llm_reported_decision": (
                reported_decision.value if decision_from_llm else ""
            ),
            "llm_reported_diagnosis_available": diagnosis_from_llm,
            "judgment_semantic_output_available": (
                decision_from_llm and diagnosis_from_llm
            ),
            "llm_reported_action_types": action_types,
            "item_ref_map": dict(prompt.item_ids_by_ref),
            "item_origin_map": {
                ref: origin.value
                for ref, origin in prompt.item_origins_by_ref.items()
            },
        },
    )


def _paragraph_judgment_parse_error_code(
    prompt: ParagraphJudgmentPromptBundle,
    payload: dict[str, Any] | None,
) -> str:
    """Preserve a precise semantic code when dynamic parsing fails early."""

    raw_items = list((payload or {}).get("item_decisions") or [])
    expected_refs = list(prompt.item_ids_by_ref)
    decided_refs = [
        str(item.get("item_ref"))
        for item in raw_items
        if isinstance(item, dict) and item.get("item_ref") is not None
    ]
    if decided_refs != expected_refs:
        return "ITEM_COVERAGE_INVALID"

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        item_ref = str(item.get("item_ref") or "")
        if (
            prompt.item_origins_by_ref.get(item_ref)
            is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
            and str(item.get("outcome") or "")
            in {value.value for value in _PARAGRAPH_JUDGMENT_CLAIM_GROUNDED_OUTCOMES}
            and not list(item.get("supporting_claim_refs") or [])
        ):
            return "EVIDENCE_OUTCOME_UNGROUNDED"
    return "STRUCTURED_OUTPUT_INVALID"


def _normalize_paragraph_judgment_transport_payload(
    prompt: ParagraphJudgmentPromptBundle,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Fill only an omitted grounding field from the same selected Claim refs.

    Action types are semantic authority and are never rewritten here.  In
    particular, an ungrounded ``FACT_CORRECTION`` must not be converted into an
    internal-conflict edit: that could turn an unsupported factual replacement
    into an executable Action.  The only accepted normalization copies the
    Action's already-declared same-item Claim refs into an omitted
    ``supporting_claim_refs`` field for a grounded outcome.
    """

    normalized = dict(payload)
    rows: list[Any] = []
    for value in list(payload.get("item_decisions") or []):
        if not isinstance(value, dict):
            rows.append(value)
            continue
        item = dict(value)
        action_value = item.get("action")
        if isinstance(action_value, dict):
            action = dict(action_value)
            item["action"] = action
            if (
                str(item.get("outcome") or "")
                in {
                    outcome.value
                    for outcome in _PARAGRAPH_JUDGMENT_CLAIM_GROUNDED_OUTCOMES
                }
                and not list(item.get("supporting_claim_refs") or [])
                and list(action.get("used_claim_refs") or [])
            ):
                # The Action already selected same-item evidence authority; use
                # that exact selection to fill the omitted outcome-grounding
                # field. No Claim choice or semantic outcome is invented.
                item["supporting_claim_refs"] = list(
                    action.get("used_claim_refs") or []
                )
        rows.append(item)
    normalized["item_decisions"] = rows
    return normalized


class QwenParagraphJudgmentLlmClient:
    """Single-call paragraph Judgment adapter and sole semantic authority."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "paragraph_judgment",
    ) -> None:
        self._chat = chat_model
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "paragraph_judgment"
        self._chains: dict[type[BaseModel], Any] = {}
        self._chain_lock = threading.Lock()

    def _config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"run_name": self._run_name}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def judge_paragraph(
        self,
        paragraph: ParagraphRecord,
        internal_claims: list[Hypothesis],
        external_tasks: list[Hypothesis],
        ai_search_bundles: list[AISearchEvidenceBundle],
        structured_snapshots: list[dict[str, object]],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> ParagraphJudgmentDecision:
        prompt = build_paragraph_judgment_prompt(
            paragraph=paragraph,
            internal_claims=internal_claims,
            external_tasks=external_tasks,
            ai_search_bundles=ai_search_bundles,
            structured_snapshots=structured_snapshots,
            session_context=session_context,
            query_time_range=query_time_range,
        )
        output_schema = prompt.output_schema
        # Keep the exact canonical Pydantic schema as the provider-facing tool
        # definition, but ask LangChain to return raw tool arguments as a dict.
        # PydanticToolsParser otherwise records an ERROR span before our
        # existing contract-rejection path can quarantine a malformed payload.
        # Canonical validation still happens below with ``output_schema``.
        # Provider transport stays deliberately shallow.  The previous dynamic
        # tool schema repeated decision and Action unions per Claim owner; Qwen
        # occasionally timed out and returned ``invalid_tool_call`` before our
        # canonical validation could run.  Semantic authority is unchanged:
        # the same paragraph-specific schema and post-parse ownership checks
        # validate the single response below.
        transport_schema = convert_to_openai_tool(
            _paragraph_judgment_transport_schema(prompt),
            strict=True,
        )
        with self._chain_lock:
            chain = self._chains.get(output_schema)
            if chain is None:
                try:
                    chain = self._chat.with_structured_output(
                        transport_schema,
                        method="function_calling",
                        include_raw=True,
                    )
                except TypeError:
                    # Focused fakes and older compatible wrappers may not
                    # expose include_raw. Production LangChain does.
                    chain = self._chat.with_structured_output(
                        transport_schema,
                        method="function_calling",
                    )
                self._chains[output_schema] = chain
        result = chain.invoke(
            [
                SystemMessage(content=prompt.system_prompt),
                HumanMessage(content=prompt.user_prompt),
            ],
            config=self._config(),
        )
        raw_payload: dict[str, Any] | None = None
        if isinstance(result, dict) and (
            "parsed" in result or "raw" in result or "parsing_error" in result
        ):
            raw_payload = _structured_payload_from_raw(result.get("raw"))
            parsed = result.get("parsed")
            parsing_error = result.get("parsing_error")
            if parsed is None:
                if raw_payload is not None:
                    try:
                        # Deterministic recovery of the same response only. A
                        # provider may return schema-valid JSON in message
                        # content without populating LangChain's ``parsed``.
                        raw_payload = _normalize_paragraph_judgment_transport_payload(
                            prompt,
                            raw_payload,
                        )
                        parsed = output_schema.model_validate(raw_payload)
                    except Exception as exc:
                        return _paragraph_judgment_contract_rejection(
                            paragraph=paragraph,
                            prompt=prompt,
                            payload=raw_payload,
                            error=parsing_error or exc,
                            error_code=_paragraph_judgment_parse_error_code(
                                prompt,
                                raw_payload,
                            ),
                        )
                else:
                    return _paragraph_judgment_contract_rejection(
                        paragraph=paragraph,
                        prompt=prompt,
                        payload=None,
                        error=parsing_error
                        or ValueError("structured output was not parsed"),
                        error_code="STRUCTURED_OUTPUT_INVALID",
                    )
        else:
            parsed = result
        if not isinstance(parsed, output_schema):
            try:
                if isinstance(parsed, dict):
                    parsed = _normalize_paragraph_judgment_transport_payload(
                        prompt,
                        parsed,
                    )
                parsed = output_schema.model_validate(parsed)
            except Exception as exc:
                return _paragraph_judgment_contract_rejection(
                    paragraph=paragraph,
                    prompt=prompt,
                    payload=(parsed if isinstance(parsed, dict) else raw_payload),
                    error=exc,
                    error_code=_paragraph_judgment_parse_error_code(
                        prompt,
                        parsed if isinstance(parsed, dict) else raw_payload,
                    ),
                )
        parsed = parsed.root
        parsed_payload = parsed.model_dump(mode="json")

        def reject(error_code: str, detail: str) -> ParagraphJudgmentDecision:
            return _paragraph_judgment_contract_rejection(
                paragraph=paragraph,
                prompt=prompt,
                payload=parsed_payload,
                error=detail,
                error_code=error_code,
            )

        expected_refs = set(prompt.item_ids_by_ref)
        decided_refs = [
            item.item_ref for item in parsed.item_decisions if item.item_ref is not None
        ]
        decided_ref_set = set(decided_refs)
        duplicate_refs = sorted(
            ref for ref in decided_ref_set if decided_refs.count(ref) > 1
        )
        missing_refs = sorted(expected_refs - decided_ref_set)
        extra_refs = sorted(decided_ref_set - expected_refs)
        if duplicate_refs or missing_refs or extra_refs:
            return reject(
                "ITEM_COVERAGE_INVALID",
                "Judgment item_decisions must cover each supplied item exactly once: "
                f"missing={missing_refs}, extra={extra_refs}, duplicates={duplicate_refs}"
            )
        if (
            parsed.decision is ParagraphJudgmentDecisionKind.REWRITE
            and not any(
                item.action is not None
                and item.action.type
                not in _PARAGRAPH_JUDGMENT_PROTECTIVE_ACTION_TYPES
                for item in parsed.item_decisions
            )
        ):
            return reject(
                "REWRITE_WITHOUT_MUTATING_ACTION",
                "REWRITE requires at least one concrete mutating item Action; "
                "protective Actions alone require KEEP",
            )

        materializing_actions = {
            "FACT_CORRECTION",
            "INSERT_EVIDENCE",
            "STRENGTHEN_WITH_EVIDENCE",
        }
        used_claim_refs: list[str] = []
        used_structured_refs: list[str] = []
        invalid_structured_refs: list[dict[str, str]] = []
        sanitized_item_decisions: list[ParagraphJudgmentItemDecision] = []
        for item in parsed.item_decisions:
            if item.item_ref is None:
                if item.origin is not ParagraphJudgmentItemOrigin.PARAGRAPH_DIRECT:
                    return reject(
                        "ITEM_ORIGIN_INVALID",
                        "item_ref=null is reserved for PARAGRAPH_DIRECT",
                    )
            elif prompt.item_origins_by_ref[item.item_ref] is not item.origin:
                return reject(
                    "ITEM_ORIGIN_INVALID",
                    "Judgment item origin does not match supplied item_ref",
                )
            if item.origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE:
                if (
                    item.outcome in _PARAGRAPH_JUDGMENT_CLAIM_GROUNDED_OUTCOMES
                    and not item.supporting_claim_refs
                    and not (
                        item.action is not None
                        and item.action.used_structured_refs
                    )
                ):
                    return reject(
                        "EVIDENCE_OUTCOME_UNGROUNDED",
                        "Evidence relationship outcome requires at least one same-item "
                        "admitted Claim ref or Structured ref: "
                        f"item_ref={item.item_ref}, outcome={item.outcome.value}",
                    )
            for claim_ref in item.supporting_claim_refs:
                if claim_ref not in prompt.claim_by_ref:
                    return reject(
                        "UNKNOWN_SUPPORTING_CLAIM_REF",
                        "unknown Judgment supporting Claim ref: "
                        f"item_ref={item.item_ref}, ref={claim_ref}",
                    )
                if prompt.claim_item_ref_by_ref.get(claim_ref) != item.item_ref:
                    return reject(
                        "CROSS_ITEM_SUPPORTING_CLAIM_REF",
                        "Judgment supporting Claim ref belongs to another evidence item: "
                        f"item_ref={item.item_ref}, claim_ref={claim_ref}, "
                        f"owner={prompt.claim_item_ref_by_ref.get(claim_ref)}",
                    )
                if (
                    prompt.claim_by_ref[claim_ref].admission
                    is EvidenceClaimAdmission.REFERENCE_ONLY
                ):
                    return reject(
                        "REFERENCE_ONLY_SUPPORTING_CLAIM_REF",
                        "REFERENCE_ONLY Claim cannot ground a positive/refuting "
                        f"EvidenceOutcome: item_ref={item.item_ref}, claim_ref={claim_ref}",
                    )
            if item.action is None:
                sanitized_item_decisions.append(item)
                continue
            if (
                item.action.type.value in materializing_actions
                and not (
                    item.action.used_claim_refs
                    or item.action.used_structured_refs
                )
            ):
                return reject(
                    "MATERIALIZING_ACTION_REQUIRES_EVIDENCE_REF",
                    "FACT_CORRECTION/INSERT_EVIDENCE/STRENGTHEN_WITH_EVIDENCE "
                    "requires at least one same-item WRITABLE Claim or Structured ref: "
                    f"item_ref={item.item_ref}",
                )
            instruction_refs = {
                value.upper()
                for value in re.findall(
                    r"(?<![A-Za-z0-9])([CR][1-9][0-9]*)(?![A-Za-z0-9])",
                    item.action.instruction,
                    flags=re.IGNORECASE,
                )
            }
            declared_refs = {
                *item.action.used_claim_refs,
                *item.action.used_structured_refs,
            }
            undeclared_instruction_refs = sorted(instruction_refs - declared_refs)
            if undeclared_instruction_refs:
                return reject(
                    "UNDECLARED_INSTRUCTION_REF",
                    "Judgment instruction cites undeclared evidence refs: "
                    f"item_ref={item.item_ref}, refs={undeclared_instruction_refs}",
                )
            for claim_ref in item.action.used_claim_refs:
                claim = prompt.claim_by_ref.get(claim_ref)
                if claim is None:
                    return reject(
                        "UNKNOWN_CLAIM_REF",
                        f"unknown Judgment claim ref: item_ref={item.item_ref}, ref={claim_ref}",
                    )
                if prompt.claim_item_ref_by_ref.get(claim_ref) != item.item_ref:
                    return reject(
                        "CROSS_ITEM_CLAIM_REF",
                        "Judgment Claim ref belongs to another evidence item: "
                        f"item_ref={item.item_ref}, claim_ref={claim_ref}, "
                        f"owner={prompt.claim_item_ref_by_ref.get(claim_ref)}",
                    )
                if (
                    item.action.type.value in materializing_actions
                    and claim.admission is not EvidenceClaimAdmission.WRITABLE
                ):
                    return reject(
                        "NON_WRITABLE_MATERIALIZING_CLAIM",
                        "SUPPORT_ONLY/REFERENCE_ONLY Claim cannot authorize factual writing: "
                        f"item_ref={item.item_ref}, claim_ref={claim_ref}",
                    )
                used_claim_refs.append(claim_ref)
            valid_item_structured_refs: list[str] = []
            for structured_ref in item.action.used_structured_refs:
                reason = ""
                if structured_ref not in prompt.structured_ids_by_ref:
                    reason = "UNKNOWN_STRUCTURED_REF"
                elif prompt.structured_item_ref_by_ref.get(structured_ref) != item.item_ref:
                    reason = "CROSS_ITEM_STRUCTURED_REF"
                if reason:
                    diagnostic = {
                        "item_ref": item.item_ref or "",
                        "structured_ref": structured_ref,
                        "reason": reason,
                    }
                    invalid_structured_refs.append(diagnostic)
                    logger.warning(
                        "paragraph_judgment ignored invalid structured ref "
                        "paragraph_id=%s item_ref=%s ref=%s reason=%s",
                        paragraph.paragraph_id,
                        item.item_ref or "",
                        structured_ref,
                        reason,
                    )
                    continue
                valid_item_structured_refs.append(structured_ref)
                used_structured_refs.append(structured_ref)
            if valid_item_structured_refs != item.action.used_structured_refs:
                item = item.model_copy(
                    update={
                        "action": item.action.model_copy(
                            update={
                                "used_structured_refs": valid_item_structured_refs
                            }
                        )
                    }
                )
            sanitized_item_decisions.append(item)

        parsed = parsed.model_copy(
            update={"item_decisions": sanitized_item_decisions}
        )

        selected_claims = [
            prompt.claim_by_ref[ref]
            for ref in dict.fromkeys(used_claim_refs)
        ]
        selected_source_ids = list(
            dict.fromkeys(claim.source_id for claim in selected_claims if claim.source_id)
        )
        selected_source_urls = list(
            dict.fromkeys(claim.source_url for claim in selected_claims if claim.source_url)
        )
        selected_structured_ids = [
            prompt.structured_ids_by_ref[ref]
            for ref in dict.fromkeys(used_structured_refs)
        ]
        rewrite_plan = parsed.rewrite_plan
        rewrite_instruction = "；".join(
            item.action.instruction
            for item in parsed.item_decisions
            if item.action is not None
        )
        protected_constraints = list(
            dict.fromkeys(
                [
                    *(rewrite_plan.must_preserve if rewrite_plan else []),
                    *(rewrite_plan.forbidden_changes if rewrite_plan else []),
                ]
            )
        )
        metadata = {
            "canonical_judgment_v2": True,
            "judgment_provider": "openai_compatible",
            "item_ref_map": dict(prompt.item_ids_by_ref),
            "item_origin_map": {
                ref: origin.value for ref, origin in prompt.item_origins_by_ref.items()
            },
            "claim_ref_map": {
                ref: claim.claim_id for ref, claim in prompt.claim_by_ref.items()
            },
            "claim_item_ref_map": dict(prompt.claim_item_ref_by_ref),
            "structured_ref_map": dict(prompt.structured_ids_by_ref),
            "structured_item_ref_map": dict(prompt.structured_item_ref_by_ref),
        }
        if invalid_structured_refs:
            metadata["invalid_structured_refs"] = invalid_structured_refs
        return ParagraphJudgmentDecision(
            paragraph_id=paragraph.paragraph_id,
            decision=parsed.decision,
            diagnosis=parsed.diagnosis,
            item_decisions=parsed.item_decisions,
            rewrite_plan=rewrite_plan,
            rewrite_required=parsed.decision is ParagraphJudgmentDecisionKind.REWRITE,
            rewrite_type=parsed.rewrite_type,
            diagnosis_title=parsed.diagnosis.title,
            diagnosis_content=parsed.diagnosis.content,
            revision_reason_plan=rewrite_plan.reason if rewrite_plan else "",
            revision_basis=rewrite_plan.basis if rewrite_plan else "",
            reason=rewrite_plan.reason if rewrite_plan else parsed.diagnosis.content,
            basis=rewrite_plan.basis if rewrite_plan else parsed.diagnosis.content,
            rewrite_instruction=rewrite_instruction,
            protected_constraints=protected_constraints,
            source_ids=selected_source_ids,
            source_urls=selected_source_urls,
            structured_result_ids=selected_structured_ids,
            evidence_type=(
                AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
                if selected_claims
                else None
            ),
            source_confidence=(
                AISearchSourceConfidence.MULTI_SOURCE
                if selected_claims
                else AISearchSourceConfidence.UNKNOWN
            ),
            metadata=metadata,
        )


@dataclass(frozen=True)
class ParagraphRewritePromptBundle:
    """Exact production messages and dynamic tool schema for one Rewrite call."""

    system_prompt: str
    user_prompt: str
    output_schema: type[BaseModel]
    payload: dict[str, Any]


@lru_cache(maxsize=256)
def _paragraph_rewrite_output_schema(
    span_ids: tuple[str, ...],
    action_ids: tuple[str, ...],
    claim_ids: tuple[str, ...],
) -> type[BaseModel]:
    """Build a provider-facing schema whose IDs are limited to this paragraph."""

    if not span_ids or not action_ids:
        raise ValueError("paragraph Rewrite schema requires active spans and Actions")
    suffix = hashlib.sha1(
        "|".join([*span_ids, "--", *action_ids, "--", *claim_ids]).encode("utf-8")
    ).hexdigest()[:12]
    span_id_type = Literal[span_ids]  # type: ignore[valid-type]
    action_id_type = Literal[action_ids]  # type: ignore[valid-type]
    if claim_ids:
        claim_id_type = Literal[claim_ids]  # type: ignore[valid-type]
        claim_field: tuple[Any, Any] = (
            list[claim_id_type],
            Field(
                default_factory=list,
                description=(
                    "Only Claim IDs whose factual semantics are actually written into "
                    "replacement_text. Keep this list minimal."
                ),
            ),
        )
    else:
        claim_field = (
            list[str],
            Field(
                default_factory=list,
                max_length=0,
                description="No Claim is available for this paragraph; must be empty.",
            ),
        )
    patch_model = create_model(
        f"_ParagraphRewritePatch_{suffix}",
        __config__=ConfigDict(extra="forbid"),
        patch_id=(
            str,
            Field(description="Unique patch ID chosen for this response."),
        ),
        span_id=(
            span_id_type,
            Field(description="One exact span_id supplied in the user message."),
        ),
        action_ids=(
            list[action_id_type],
            Field(
                min_length=1,
                description="Every Action executed by this replacement.",
            ),
        ),
        claim_ids=claim_field,
        replacement_text=(
            str,
            Field(
                description=(
                    "Complete replacement for this span only. Empty is permitted only "
                    "when an Action explicitly deletes the entire target span."
                )
            ),
        ),
    )
    return create_model(
        f"_ParagraphRewriteEnvelope_{suffix}",
        __config__=ConfigDict(extra="forbid"),
        patches=(
            list[patch_model],
            Field(
                min_length=1,
                max_length=len(span_ids),
                description="At most one patch for each supplied span_id.",
            ),
        ),
    )


def _paragraph_rewrite_system_message(*, repair: bool) -> str:
    mode = (
        "这是唯一一次修复调用，只修复失败 span，不重做已通过 span。"
        if repair
        else "这是首次改写调用。"
    )
    return (
        "你是人才培养方案的正文修订执行器。你的职责不是重新裁决，而是严格执行已批准的 "
        "Action，并返回目标 span 的替换文本。\n"
        f"{mode}\n"
        "执行原则：\n"
        "1. 只修改给出的目标 span；不得返回整段、整张表、标题块、解释或自检。\n"
        "2. 同一 span 的全部 Action 必须在一个 replacement_text 中共同完成。\n"
        "3. 非确定性 Action 必须产生可辨认的实质变化；只改标点、语序、同义词，或只增加“具体而言”"
        "“进一步”“本方案”“等多方面的支持”等套话，均视为未完成。\n"
        "4. 只能写入原文已有事实或 WRITABLE Claim 授权的事实。claim_ids 只填写正文中实际落地的最少 Claim；"
        "不得为了引用而填写未写入正文的 Claim。未在原文或当前 WRITABLE Claim 出现的政策名、文件名、地区和机构不得写入。"
        "SUPPORT_ONLY Claim 不得授权新增或替换正文事实。\n"
        "5. 保留未授权的数值、课程属性、规范强度、表单字段、Markdown/HTML 结构及上下文事实。\n"
        "6. 地域替换时，不得把原地区专属的产业体系、政策、规划或项目名称直接冠到新地区；"
        "没有新地区证据时，删除专属名称并保留可由原文支持的通用行业范围。\n"
        "7. EvidenceOutcome 为 SCOPE_MISMATCH 时，可以把跨地区、跨行业或跨专业 Claim 作为有归属的参考扩展，"
        "使用‘可结合’‘可参考’‘可用于’等边界表达；不得把来源案例直接写成目标课程或目标地区已经具备的事实。\n"
        "8. 使用客观、简洁的正式公文语体；不得新增“我们”“包括但不限于”等第一人称或空泛开放式套话。\n"
        "9. replacement_text 正文不得出现“目标文本”“target_text”“Action”“Claim”“span”等内部契约术语，"
        "也不得使用“来源事实”“相关事实”“与上下文一致的术语”“目标术语”等占位表达；必须改写为实际对象或证据命题。\n"
        "10. 不得写入“带书名号的”等编辑说明，不得形成“实训基地实训基地”等词语重复，也不得仅追加"
        "“具体情况可能有所不同”“以实际为准”等免责式说明。\n"
        "11. replacement_text 必须与 prefix_context、suffix_context 自然衔接，避免形成“。，”“，，”等重复或冲突标点。\n"
        "12. 只有 Action 明确要求删除整个目标 span 时，replacement_text 才能为空。\n"
        "13. 必须通过提供的结构化工具返回结果，不得输出 Markdown 代码块或工具之外的文字。"
    )


def build_paragraph_rewrite_prompt(
    *,
    paragraph: ParagraphRecord,
    session_context: SessionContext,
    query_time_range: TimeRange,
    target_spans: list[dict[str, Any]],
    authorized_claims: list[dict[str, Any]],
    citation_obligations: list[dict[str, Any]],
    preserved_fact_atoms: list[str],
    forbidden_effects: list[str],
    locked_structure: list[str],
    repair_contract: dict[str, Any] | None = None,
) -> ParagraphRewritePromptBundle:
    """Build the exact production System/User messages used by Rewrite."""

    active_span_ids = tuple(
        str(row.get("span_id") or "") for row in target_spans if row.get("span_id")
    )
    active_action_ids = tuple(
        dict.fromkeys(
            str(action.get("action_id") or "")
            for row in target_spans
            for action in row.get("actions", [])
            if isinstance(action, dict) and action.get("action_id")
        )
    )
    active_claim_ids = tuple(
        str(row.get("claim_id") or "")
        for row in authorized_claims
        if row.get("claim_id")
    )
    obligation_groups: list[dict[str, Any]] = []
    for action_id in active_action_ids:
        candidates = [
            str(row.get("claim_id") or "")
            for row in citation_obligations
            if row.get("action_id") == action_id and row.get("claim_id")
        ]
        if candidates:
            obligation_groups.append(
                {
                    "action_id": action_id,
                    "candidate_claim_ids": list(dict.fromkeys(candidates)),
                    "requirement": (
                        "至少选择并在 replacement_text 中实际落地一条能支撑该 Action 的 "
                        "WRITABLE Claim；只申报实际使用的 Claim。"
                    ),
                }
            )
    program_context = (
        session_context.program_context.model_dump(mode="json", exclude_none=True)
        if session_context.program_context is not None
        else {}
    )
    payload: dict[str, Any] = {
        "mode": "ONE_SHOT_REPAIR" if repair_contract else "FIRST_PASS",
        "paragraph": {
            "paragraph_id": paragraph.paragraph_id,
            "role": paragraph.role.value,
            "full_content": paragraph.original_content,
        },
        "document_context": {
            "program_context": program_context,
            "user_instruction": session_context.user_prompt.strip(),
            "query_time_range": query_time_range.model_dump(
                mode="json", exclude_none=True
            ),
        },
        "target_spans": target_spans,
        "authorized_claims": authorized_claims,
        "evidence_materialization_requirements": obligation_groups,
        "global_constraints": {
            "preserved_fact_atoms": preserved_fact_atoms,
            "forbidden_effects": forbidden_effects,
            "locked_structure": locked_structure,
        },
    }
    if repair_contract:
        payload["repair_failure_contract"] = repair_contract
    output_schema = _paragraph_rewrite_output_schema(
        active_span_ids,
        active_action_ids,
        active_claim_ids,
    )
    return ParagraphRewritePromptBundle(
        system_prompt=_paragraph_rewrite_system_message(repair=bool(repair_contract)),
        user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
        output_schema=output_schema,
        payload=payload,
    )


class QwenParagraphRewriteLlmClient:
    """Plan/Write adapter with the legacy span-patch seam kept for rollback."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        callbacks: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str = "paragraph_rewrite",
    ) -> None:
        self._chat = chat_model
        self._callbacks = list(callbacks) if callbacks else []
        self._metadata = dict(metadata) if metadata else {}
        self._run_name = run_name.strip() or "paragraph_rewrite"
        self._chains: dict[object, Any] = {}
        self._chain_lock = threading.Lock()
        self._plan_thinking = os.environ.get(
            "HYPOARGUS_REWRITE_PLAN_ENABLE_THINKING", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        raw_budget = os.environ.get("HYPOARGUS_REWRITE_PLAN_THINKING_BUDGET", "")
        self._plan_thinking_budget = int(raw_budget) if raw_budget.strip() else None

    def _config(self, *, repair: bool) -> dict[str, Any]:
        config: dict[str, Any] = {
            "run_name": f"{self._run_name}_repair" if repair else self._run_name
        }
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = self._metadata
        return config

    def _plan_write_config(self, stage: str) -> dict[str, Any]:
        config: dict[str, Any] = {"run_name": f"{self._run_name}_{stage}"}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        if self._metadata:
            config["metadata"] = {**self._metadata, "rewrite_stage": stage}
        return config

    def _invoke_plan_write_structured(
        self,
        *,
        model_type: type[BaseModel],
        system_prompt: str,
        user_prompt: str,
        stage: str,
        thinking: bool,
    ) -> BaseModel:
        key = (model_type, stage, thinking)
        with self._chain_lock:
            chain = self._chains.get(key)
            if chain is None:
                bound: Any = self._chat
                if thinking:
                    extra_body = _thinking_extra_body(
                        True, self._plan_thinking_budget
                    )
                    if extra_body is not None:
                        bound = bound.bind(extra_body=extra_body)
                transport_schema = convert_to_openai_tool(model_type, strict=True)
                try:
                    chain = bound.with_structured_output(
                        transport_schema,
                        method="function_calling",
                        include_raw=True,
                    )
                except TypeError:
                    chain = bound.with_structured_output(
                        transport_schema,
                        method="function_calling",
                    )
                self._chains[key] = chain
        result = chain.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ],
            config=self._plan_write_config(stage),
        )
        raw_payload: dict[str, Any] | None = None
        if isinstance(result, dict) and (
            "parsed" in result or "raw" in result or "parsing_error" in result
        ):
            parsed = result.get("parsed")
            raw_payload = _structured_payload_from_raw(result.get("raw"))
            if parsed is None:
                if raw_payload is None:
                    raise ValueError(
                        f"{stage.upper()}_STRUCTURED_OUTPUT_INVALID:"
                        + str(result.get("parsing_error") or "missing tool arguments")
                    )
                parsed = raw_payload
        else:
            parsed = result
        if isinstance(parsed, model_type):
            return parsed
        return model_type.model_validate(parsed or raw_payload)

    def plan_rewrite(
        self,
        *,
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        sources: list[Source],
        session_context: SessionContext,
    ) -> RewritePlanEnvelope:
        from agents.rewrite.plan_prompt import build_plan_prompt

        prompt = build_plan_prompt(
            paragraph=paragraph,
            decision=decision,
            sources=sources,
            session_context=session_context,
        )
        return RewritePlanEnvelope.model_validate(
            self._invoke_plan_write_structured(
                model_type=RewritePlanEnvelope,
                system_prompt=prompt.system_prompt,
                user_prompt=prompt.user_prompt,
                stage="plan",
                thinking=self._plan_thinking,
            )
        )

    def write_rewrite(
        self,
        *,
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        rewrite_plan: RewritePlanEnvelope,
        sources: list[Source],
        session_context: SessionContext,
    ) -> RewriteWriteEnvelope:
        from agents.rewrite.write_prompt import build_write_prompt

        prompt = build_write_prompt(
            paragraph=paragraph,
            decision=decision,
            rewrite_plan=rewrite_plan,
            sources=sources,
            session_context=session_context,
        )
        return RewriteWriteEnvelope.model_validate(
            self._invoke_plan_write_structured(
                model_type=RewriteWriteEnvelope,
                system_prompt=prompt.system_prompt,
                user_prompt=prompt.user_prompt,
                stage="write",
                thinking=False,
            )
        )

    def review_rewrite(
        self,
        *,
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        rewrite_plan: RewritePlanEnvelope,
        draft: RewriteWriteEnvelope,
        sources: list[Source],
        session_context: SessionContext,
    ) -> RewriteWriteEnvelope:
        from agents.rewrite.review_prompt import build_review_prompt

        prompt = build_review_prompt(
            paragraph=paragraph,
            decision=decision,
            rewrite_plan=rewrite_plan,
            draft=draft,
            sources=sources,
            session_context=session_context,
        )
        return RewriteWriteEnvelope.model_validate(
            self._invoke_plan_write_structured(
                model_type=RewriteWriteEnvelope,
                system_prompt=prompt.system_prompt,
                user_prompt=prompt.user_prompt,
                stage="review",
                thinking=False,
            )
        )

    def rewrite_paragraph(
        self,
        *,
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        sources: list[Source],
        session_context: SessionContext,
        query_time_range: TimeRange,
        rewrite_plan: ParagraphRewritePlan | None = None,
        repair_request: RewriteRepairRequest | None = None,
    ) -> SemanticPatchEnvelope:
        contract = decision.semantic_contract
        if contract is None:
            raise ValueError("SEMANTIC_CONTRACT_REQUIRED")
        plan = contract.plan
        preapplied = set(rewrite_plan.preapplied_action_ids if rewrite_plan else [])
        action_by_id = {action.action_id: action for action in plan.ordered_actions}
        failed_action_ids = set(repair_request.failed_action_ids if repair_request else [])
        previous_by_original = {
            item.original_text: item.candidate_text
            for item in (repair_request.affected_spans if repair_request else [])
        }
        target_spans: list[dict[str, Any]] = []
        for span in plan.exact_target_spans:
            editable_ids = [
                action_id
                for action_id in span.action_ids
                if action_id not in preapplied
                and action_id in action_by_id
                and action_by_id[action_id].document_patch_required
                and (not failed_action_ids or action_id in failed_action_ids)
            ]
            if not editable_ids:
                continue
            target_spans.append(
                {
                    "span_id": span.span_id,
                    "original_text": span.anchor,
                    "prefix_context": span.prefix_context,
                    "suffix_context": span.suffix_context,
                    "previous_replacement": previous_by_original.get(span.anchor, ""),
                    "actions": [
                        _populated(
                            {
                                "action_id": action_by_id[action_id].action_id,
                                "action_type": action_by_id[action_id].action_type.value,
                                "origin_type": action_by_id[action_id].origin_type.value,
                                "evidence_outcome": (
                                    action_by_id[action_id].evidence_outcome.value
                                    if action_by_id[action_id].evidence_outcome is not None
                                    else ""
                                ),
                                "target_text": action_by_id[action_id].target_text,
                                "expected_change": action_by_id[action_id].expected_change,
                                "must_preserve": list(
                                    action_by_id[action_id].must_preserve
                                ),
                                "forbidden_changes": list(
                                    action_by_id[action_id].forbidden_changes
                                ),
                                "candidate_claim_ids": list(
                                    action_by_id[action_id].selected_claim_ids
                                ),
                                "scope_mismatch_execution_contract": (
                                    {
                                        "preserve_target_facts": True,
                                        "proof_clause_subject": (
                                            "Claim 的来源主体和目标对象必须可区分；"
                                            "允许作为课程建设、实训场景或能力训练的参考扩展"
                                        ),
                                        "sentence_pattern": (
                                            "将 Claim 的原子事实自然写入正文，并用‘可结合’‘可参考’"
                                            "‘可用于’说明其与目标内容的应用关系"
                                        ),
                                    }
                                    if action_by_id[action_id].evidence_outcome
                                    is EvidenceOutcome.SCOPE_MISMATCH
                                    else {}
                                ),
                            }
                        )
                        for action_id in editable_ids
                        if action_id in action_by_id
                    ],
                    "acceptance_predicates": [
                        _populated(
                            {
                                "predicate_type": predicate.predicate_type.value,
                                "old_text": predicate.old_text,
                                "new_text": predicate.new_text,
                                "expected_count": predicate.expected_count,
                                "expected_value": predicate.expected_value,
                                "required_atoms": list(predicate.required_atoms),
                            }
                        )
                        for action_id in editable_ids
                        for predicate in plan.action_acceptance_predicates.get(action_id, [])
                    ],
                }
            )
        if not target_spans:
            return SemanticPatchEnvelope()
        active_action_ids = {
            str(action.get("action_id") or "")
            for span in target_spans
            for action in span["actions"]
        }
        active_claim_ids = {
            claim_id
            for action in plan.ordered_actions
            if action.action_id in active_action_ids
            for claim_id in action.selected_claim_ids
        }
        authorized_claims = [
            _populated(
                {
                    "claim_id": claim.claim_id,
                    "claim_text": claim.atomic_claim_text or claim.claim_text,
                    "admission": claim.admission.value,
                    "allowed_operations": [
                        value.value
                        for value in plan.claim_allowed_operations.get(
                            claim.claim_id, []
                        )
                    ],
                    "subject": claim.subject,
                    "relation": claim.relation,
                    "object": claim.object,
                    "value": claim.value,
                    "unit": claim.unit,
                    "entity_scope": claim.entity_scope,
                    "region": claim.region,
                    "time_scope": claim.time_scope,
                    "normative_strength": claim.normative_strength,
                    "source_id": claim.source_id,
                    "source_url": claim.source_url,
                    "source_title": claim.source_title,
                }
            )
            for claim in plan.authorized_claims
            if claim.claim_id in active_claim_ids
        ]
        repair_contract: dict[str, Any] = {}
        if repair_request is not None:
            reason_codes = list(repair_request.validation_reason_codes)
            required_corrections: list[str] = []

            def has_reason(prefix: str) -> bool:
                return any(code.startswith(prefix) for code in reason_codes)

            if any(
                action_by_id[action_id].evidence_outcome
                is EvidenceOutcome.SCOPE_MISMATCH
                for action_id in active_action_ids
                if action_id in action_by_id
            ):
                required_corrections.append(
                    "这是 SCOPE_MISMATCH Action：保留原目标事实，将 WRITABLE Claim 作为有来源边界的参考扩展；"
                    "使用‘可结合’‘可参考’或‘可用于’，不要把来源案例写成目标对象已经具备的事实。"
                )

            if has_reason("SCOPE_MISMATCH_BOUNDARY_MISSING"):
                required_corrections.append(
                    "正文必须保留来源与目标之间的应用边界，可写成‘可结合该场景’‘可作为训练参考’或‘可用于拓展’；"
                    "不得把 Claim 的来源行业或技术方向改写成目标岗位群的既定属性。"
                )
            if has_reason("CITATION_OBLIGATION_NOT_MATERIALIZED") or has_reason(
                "ACTION_PREDICATE_FAILED"
            ):
                required_corrections.append(
                    "从当前 Action 的 candidate_claim_ids 中选择至少一条与 Action 直接相关的 "
                    "WRITABLE Claim，把其原子事实自然写入 replacement_text，并在 claim_ids "
                    "中只申报实际写入的 Claim。"
                )
            if has_reason("INFORMAL_FIRST_PERSON_VOICE") or has_reason(
                "UNNECESSARY_OPEN_ENDED_BOILERPLATE"
            ):
                required_corrections.append(
                    "删除新增的第一人称和空泛开放式套话，改用直接、客观的正式公文表述。"
                )
            if has_reason("GENERIC_SUFFIX_ONLY_REWRITE"):
                required_corrections.append(
                    "不得只添加‘等多方面的支持’等概括性尾语；必须完成 Action 指定的具体内容变化。"
                )
            if has_reason("GENERIC_SCOPE_DISCLAIMER"):
                required_corrections.append(
                    "删除‘具体情况可能有所不同’‘以实际为准’等免责式说明；使用具体、可执行的范围限定。"
                )
            if has_reason("DUPLICATED_DOMAIN_PHRASE"):
                required_corrections.append(
                    "消除‘实训基地实训基地’等相邻词语重复，并恢复被误删的原文事实。"
                )
            if has_reason("UNSUPPORTED_EXTERNAL_ATTRIBUTION"):
                required_corrections.append(
                    "删除原文和当前 WRITABLE Claim 均未出现的文件名、政策名、地区或机构归因。"
                )
            if has_reason("REGION_SPECIFIC_LABEL_TRANSFER"):
                required_corrections.append(
                    "不得把原地区专属名称冠到新地区；删除无新地区证据的专属名称，"
                    "只保留原文可支持的通用行业范围。"
                )
            if has_reason("UNPLANNED_DIFF"):
                required_corrections.append(
                    "恢复 Action 未授权的事实、范围、数值和结构，只保留完成失败 Action "
                    "所必需的差异。"
                )
            if has_reason("MALFORMED_PUNCTUATION_BOUNDARY"):
                required_corrections.append(
                    "结合 prefix_context 和 suffix_context 调整 replacement_text 末尾，"
                    "消除“。，”“，，”等重复或冲突标点。"
                )
            if has_reason("DOCUMENT_META_LANGUAGE"):
                required_corrections.append(
                    "删除“目标文本”“target_text”“Action”“Claim”“span”“与上下文一致的术语”"
                    "“目标术语”等内部契约或占位表达，改为正文中的实际岗位、课程、机构或事实名称。"
                )
            if has_reason("VAGUE_EVIDENCE_META_OBJECT"):
                required_corrections.append(
                    "删除“来源事实”“相关事实”等含糊代称，明确写出证据中的实际行业、"
                    "技术方向或对象，以及它不能证明的直接对应关系。"
                )
            repair_contract = {
                "failed_action_ids": list(repair_request.failed_action_ids),
                "failure_reason_codes": reason_codes,
                "required_corrections": required_corrections,
                "protected_items_to_restore": list(
                    repair_request.protected_items_to_restore
                ),
                "locked_structure": list(repair_request.locked_structure),
                "instruction": repair_request.repair_instruction,
            }
        prompt = build_paragraph_rewrite_prompt(
            paragraph=paragraph,
            session_context=session_context,
            query_time_range=query_time_range,
            target_spans=target_spans,
            authorized_claims=authorized_claims,
            citation_obligations=[
                item.model_dump(mode="json") for item in plan.citation_obligations
            ],
            preserved_fact_atoms=list(plan.preserved_fact_atoms),
            forbidden_effects=list(plan.forbidden_effects),
            locked_structure=list(plan.locked_structure),
            repair_contract=repair_contract,
        )
        transport_schema = convert_to_openai_tool(prompt.output_schema, strict=True)
        with self._chain_lock:
            chain = self._chains.get(prompt.output_schema)
            if chain is None:
                try:
                    chain = self._chat.with_structured_output(
                        transport_schema,
                        method="function_calling",
                        include_raw=True,
                    )
                except TypeError:
                    chain = self._chat.with_structured_output(
                        transport_schema,
                        method="function_calling",
                    )
                self._chains[prompt.output_schema] = chain
        result = chain.invoke(
            [
                SystemMessage(content=prompt.system_prompt),
                HumanMessage(content=prompt.user_prompt),
            ],
            config=self._config(repair=repair_request is not None),
        )
        raw_payload: dict[str, Any] | None = None
        if isinstance(result, dict) and (
            "parsed" in result or "raw" in result or "parsing_error" in result
        ):
            parsed = result.get("parsed")
            raw_payload = _structured_payload_from_raw(result.get("raw"))
            if (
                isinstance(parsed, dict)
                and parsed.get("type") == "invalid_tool_call"
            ):
                raw_payload = _structured_payload_from_raw(parsed) or raw_payload
                parsed = None
            if parsed is None:
                if raw_payload is None:
                    raise ValueError(
                        "SEMANTIC_PATCH_STRUCTURED_OUTPUT_INVALID:"
                        + str(result.get("parsing_error") or "missing tool arguments")
                    )
                parsed = prompt.output_schema.model_validate(raw_payload)
        else:
            parsed = result
        if not isinstance(parsed, prompt.output_schema):
            parsed = prompt.output_schema.model_validate(parsed or raw_payload)
        return SemanticPatchEnvelope.model_validate(parsed.model_dump(mode="python"))

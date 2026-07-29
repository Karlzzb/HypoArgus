"""rewrite_loop full-loop 内部子 seam + 纯编排（provider-free）。

镜像 Writer ``write_chapter`` + ``FakeWriterLlmClient`` 之形，但**逐段**化：真实 adapter
``QwenRewriteLlmClient.propose_rewrite``（外层 ``RewriteLlmClient`` Protocol 的单方法 seam）
内部委托 :func:`run_rewrite_full_loop`，经内部子 seam（``RewriteDraftClient`` 的 ``draft`` /
``audit`` 两方法）跑 ``draft → lint → audit → revise一次``、emit **带 ``[[source_id]]`` 标记**
的重写段落 str（``chapter_summary`` / ``reference_list`` / ``lint_report`` / ``revised`` 在
seam 边界丢弃）。revise 仅在 lint/audit 检出违规时触发一次、之后不再二次校验。

外层 ``propose_rewrite`` 单方法 seam 与 S1–S3 ``FakeRewriteLlmClient``（脚本化最终文本）不变；
本内部子 seam 是包私有，主图不感知。离线经 :class:`FakeRewriteDraftClient`（脚本化 draft/audit
+ spy）确定性复现控制流（revise-once / no-reaudit / no-citations-skips-audit）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from pydantic import BaseModel, Field, model_validator

from agents.rewrite_loop.contract import ParagraphRewritePlan
from agents.rewrite_loop.style_linter import Violation, lint, load_prose
from domain import Argument, SessionContext, TimeRange
from infra.retrieval import Source

__all__ = [
    "RewriteDraftEnvelope",
    "AuditViolation",
    "AuditEnvelope",
    "RewriteLoopInput",
    "RewriteDraftClient",
    "FakeRewriteDraftClient",
    "run_rewrite_full_loop",
]


# --------------------------------------------------------------------------- #
# flat 信封（适配 function-calling 对象 schema，无判别联合）
# --------------------------------------------------------------------------- #


class RewriteDraftEnvelope(BaseModel):
    """draft / revise 共用产出信封（flat）。

    ``rewritten_text`` 为带内联 ``[[source_id]]`` 标记的重写段落 str；空串 = 选择不提议
    （→ hitl2 逐字节拷回原文）。``chapter_summary`` / ``reference_list`` 在逐段 seam 边界丢弃
    （链式承接用上一段**全文** ``prev_paragraph_text``、非摘要；reference_list 装配是下游职责）。
    """

    rewritten_text: str = ""
    revised_text: str = ""
    change_summary: str = ""
    rewrite_mode: str = ""
    citations_used: list[str] = Field(default_factory=list)
    used_citation_ids: list[str] = Field(default_factory=list)
    rejected_suggestions: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    assertions_added: list[str] = Field(default_factory=list)
    assertion_citation_map: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def synchronize_text_aliases(self) -> RewriteDraftEnvelope:
        if not self.rewritten_text and self.revised_text:
            self.rewritten_text = self.revised_text
        elif not self.revised_text and self.rewritten_text:
            self.revised_text = self.rewritten_text
        if not self.used_citation_ids and self.citations_used:
            self.used_citation_ids = list(self.citations_used)
        elif not self.citations_used and self.used_citation_ids:
            self.citations_used = list(self.used_citation_ids)
        return self


class AuditViolation(BaseModel):
    """自审单条违规：池内 ``source_id`` + 正文疑似改写派生未标片段。"""

    citation_id: str
    excerpt: str = ""


class AuditEnvelope(BaseModel):
    """自审裁决信封。``violations: []`` 合法非退化（不触发重试、不阻断生成）。"""

    violations: list[AuditViolation] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 逐段 full-loop 输入（adapter 从外层 seam 入参 + ``original_content`` 继承 tier 装配）
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RewriteLoopInput:
    """单段 full-loop 输入：外层 ``propose_rewrite`` 入参的不可变快照。

    ``tier`` 经 ``original_content`` 启发式继承（本科/高职）；``domain`` 暂为 ``None``
    （来源 open 项）。``session_context`` / ``query_time_range`` 为贯穿只读背景，供 draft
    prompt 构造（``_build_rewrite_prompt`` 之 S4 形）。
    """

    paragraph_id: str
    original_content: str
    paragraph_summary: str
    arguments: list[Argument]
    citations: list[Source]
    prev_paragraph_text: str | None
    tier: str
    domain: str | None
    session_context: SessionContext
    query_time_range: TimeRange
    decision_reasons: dict[str, str] = field(default_factory=dict)
    rewrite_plan: ParagraphRewritePlan | None = None


# --------------------------------------------------------------------------- #
# 内部子 seam：draft / audit 两方法（revise 复用 draft 缝、``revise_violations`` 置位切修正口径）
# --------------------------------------------------------------------------- #


class RewriteDraftClient(Protocol):
    """逐段重写 full-loop 的内部 LLM 子 seam（provider-free 契约）。"""

    def draft(
        self,
        inp: RewriteLoopInput,
        style_guide_prose: str,
        *,
        revise_violations: list[Violation] | None = None,
    ) -> RewriteDraftEnvelope:
        """初稿或 revise（``revise_violations`` 置位切修正 prompt，不回灌上一稿正文）。"""

    def audit(self, rewritten_text: str, inp: RewriteLoopInput) -> AuditEnvelope:
        """改写型「派生未标」自审；``violations: []`` 合法、不阻断。"""


class FakeRewriteDraftClient:
    """离线 full-loop LLM 桩：确定性、可脚本化（镜像 ``FakeWriterLlmClient``）。

    ``draft_script`` / ``audit_script`` 按调用顺序 FIFO 消费、耗尽抛 ``IndexError``
    （意外多调一次显式失败，不假阴性）。spy：

    - ``draft_inputs``：每次 draft 收到的 ``revise_violations``（``None``=初稿、list=revise）；
    - ``draft_count`` / ``audit_count``：调用次数（锁 revise-once / no-reaudit）。
    """

    def __init__(
        self,
        draft_script: list[RewriteDraftEnvelope],
        audit_script: list[AuditEnvelope],
    ) -> None:
        self._draft_script: list[RewriteDraftEnvelope] = list(draft_script)
        self._audit_script: list[AuditEnvelope] = list(audit_script)
        self.draft_inputs: list[list[Violation] | None] = []
        self.draft_count: int = 0
        self.audit_count: int = 0
        self.audit_inputs: list[str] = []

    def draft(
        self,
        inp: RewriteLoopInput,
        style_guide_prose: str,
        *,
        revise_violations: list[Violation] | None = None,
    ) -> RewriteDraftEnvelope:
        self.draft_inputs.append(revise_violations)
        self.draft_count += 1
        return self._draft_script.pop(0)

    def audit(self, rewritten_text: str, inp: RewriteLoopInput) -> AuditEnvelope:
        self.audit_count += 1
        self.audit_inputs.append(rewritten_text)
        return self._audit_script.pop(0)


# --------------------------------------------------------------------------- #
# 编排（纯函数）
# --------------------------------------------------------------------------- #

_AUDIT_RULE = "self_audit_unmarked_derived_content"


def _audit_violations_to_lint(audit_violations: list[AuditViolation]) -> list[Violation]:
    """把 seam 的 ``AuditViolation`` 折成 lint ``Violation``，并入 revise 驱动清单。

    规则名 ``self_audit_unmarked_derived_content``（与 Writer 一致），保下游消费方
    （reference_list 装配 / 报告）不受 seam 迁移影响。message 含池内 ``source_id`` 与片段。
    """

    out: list[Violation] = []
    for v in audit_violations:
        snippet = (v.excerpt or "")[:80]
        out.append(
            Violation(
                rule=_AUDIT_RULE,
                message=(
                    f"自审发现正文疑似改写自引用「{v.citation_id}」原文却未挂 [[{v.citation_id}]] 标记"
                    + (f"：{snippet}" if snippet else "")
                ),
            )
        )
    return out


def _lint_citations(citations: list[Source]) -> list[SimpleNamespace]:
    """把段聚合 ``Source`` 映射为 linter duck-typed citation 池（规则仅读 ``.id``）。"""

    return [SimpleNamespace(id=s.source_id) for s in citations]


def _envelope_evidence_violations(
    env: RewriteDraftEnvelope,
    citations: list[Source],
) -> list[Violation]:
    """Validate the structured assertion-to-Citation contract."""

    allowed = {source.source_id for source in citations}
    violations: list[Violation] = []
    unknown_used = set(env.used_citation_ids) - allowed
    if unknown_used:
        violations.append(
            Violation(
                rule="rewrite_unknown_used_citation",
                message=f"used_citation_ids 包含池外 Citation: {sorted(unknown_used)}",
            )
        )
    for assertion in env.assertions_added:
        mapped = env.assertion_citation_map.get(assertion, [])
        if not mapped:
            violations.append(
                Violation(
                    rule="rewrite_assertion_without_citation",
                    message=f"新增外部事实未映射 Citation: {assertion[:80]}",
                )
            )
            continue
        unknown = set(mapped) - allowed
        if unknown:
            violations.append(
                Violation(
                    rule="rewrite_assertion_unknown_citation",
                    message=f"新增断言映射了池外 Citation: {sorted(unknown)}",
                )
            )
    return violations


def run_rewrite_full_loop(
    inp: RewriteLoopInput,
    draft_client: RewriteDraftClient,
    style_guide_path: str | Path,
    *,
    enable_llm_repair: bool = True,
) -> str | None:
    """逐段 ``draft → lint → audit → revise一次`` full loop，emit ``str | None``。

    - draft：初稿（``revise_violations=None``），拿 ``rewritten_text``；空串 → 选择不提议 →
      返回 ``None``（不进 lint/audit）。
    - lint：段本地机械规则子集（``style_linter.lint``，重写保真口径）。
    - audit：``inp.citations`` 非空才调、否则空 ``AuditEnvelope``；折为 ``self_audit_*`` 违规。
    - revise：lint/audit 任一违规 → ``draft(revise_violations=violations)`` 一次、不再二次校验。
    - emit：``rewritten_text or None``（``chapter_summary``/`reference_list`/`lint_report`/`revised` 丢弃）。
    """

    style_guide_prose = load_prose(style_guide_path)
    env = draft_client.draft(inp, style_guide_prose)
    rewritten = env.rewritten_text
    if not rewritten.strip():
        return None

    violations: list[Violation] = list(
        lint(
            rewritten,
            inp.tier,
            style_guide_path,
            domain=inp.domain,
            citations=_lint_citations(inp.citations),
        )
    )
    violations.extend(_envelope_evidence_violations(env, inp.citations))
    if not enable_llm_repair:
        # Production performs the authoritative comparison, assertion/Citation
        # gate and policy checks in ``semantic_agent._review_candidate``.  Do
        # not multiply every paragraph into draft→audit→revise here.  Structured
        # evidence-contract violations are still fail-closed; local prose/style
        # violations are returned to the outer deterministic gate.
        if _envelope_evidence_violations(env, inp.citations):
            return None
        return rewritten or None
    if inp.citations:
        audit_env = draft_client.audit(rewritten, inp)
        violations.extend(_audit_violations_to_lint(audit_env.violations))

    if violations:
        env = draft_client.draft(inp, style_guide_prose, revise_violations=violations)
        rewritten = env.rewritten_text
        if _envelope_evidence_violations(env, inp.citations):
            return None

    return rewritten or None

"""Single source of truth for Verdict × Claim Type rewrite routing."""

from __future__ import annotations

from typing import Any

from domain import (
    ClaimType,
    EvidenceVerdict,
    RewriteExecutionKind,
    RewritePolicy,
)

__all__ = [
    "inconclusive_action_for_policy",
    "policy_execution_kind",
    "policy_is_rewrite_attempt",
    "select_rewrite_policy",
]


def _internal_status(internal_check: Any | None) -> str:
    status = getattr(internal_check, "status", "")
    return str(getattr(status, "value", status) or "").upper()


def select_rewrite_policy(
    verdict: EvidenceVerdict,
    claim_type: ClaimType,
    internal_check: Any | None = None,
) -> RewritePolicy:
    """Return one auditable policy; INCONCLUSIVE never means uniform weakening."""

    internal_status = _internal_status(internal_check)
    if claim_type is ClaimType.INTERNAL_ARITHMETIC:
        if internal_status == "INCONSISTENT":
            return RewritePolicy.INTERNAL_CALCULATION_CORRECTION
        return RewritePolicy.KEEP_OR_ENHANCE
    if claim_type is ClaimType.INTERNAL_CONSISTENCY:
        if internal_status == "INCONSISTENT":
            return RewritePolicy.INTERNAL_CONSISTENCY_CORRECTION
        return RewritePolicy.KEEP_OR_ENHANCE

    if verdict is EvidenceVerdict.CONFLICT:
        return RewritePolicy.BALANCED_REWRITE
    if verdict is EvidenceVerdict.SUPPORTED:
        protected_supported = {
            ClaimType.NORMATIVE_REQUIREMENT: RewritePolicy.PRESERVE_NORMATIVE_STRENGTH,
            ClaimType.PROGRAM_CONFIGURATION: RewritePolicy.PRESERVE_CONFIGURATION,
            ClaimType.METADATA_FACT: RewritePolicy.PRESERVE_METADATA,
            ClaimType.FORM_FIELD: RewritePolicy.PRESERVE_FORM_FIELD,
        }
        if claim_type in protected_supported:
            return protected_supported[claim_type]
        if claim_type is ClaimType.DESCRIPTIVE_CONTENT:
            return RewritePolicy.PRESERVE_AND_CLARIFY
        return RewritePolicy.EVIDENCE_ENHANCEMENT
    if verdict is EvidenceVerdict.REFUTED:
        if claim_type in {
            ClaimType.PROGRAM_CONFIGURATION,
            ClaimType.METADATA_FACT,
            ClaimType.NORMATIVE_REQUIREMENT,
            ClaimType.FORM_FIELD,
        }:
            # Eligibility performs the stricter direct-authority check. Until
            # then the safe policy is preserve, never background-driven weaken.
            return {
                ClaimType.PROGRAM_CONFIGURATION: RewritePolicy.PRESERVE_CONFIGURATION,
                ClaimType.METADATA_FACT: RewritePolicy.PRESERVE_METADATA,
                ClaimType.NORMATIVE_REQUIREMENT: RewritePolicy.PRESERVE_NORMATIVE_STRENGTH,
                ClaimType.FORM_FIELD: RewritePolicy.PRESERVE_FORM_FIELD,
            }[claim_type]
        return RewritePolicy.EVIDENCE_CORRECTION

    if claim_type is ClaimType.EMPIRICAL_OUTCOME:
        return RewritePolicy.CAUTIOUS_OUTCOME_REWRITE
    if claim_type is ClaimType.EXTERNAL_COMPLIANCE:
        return RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE
    if claim_type is ClaimType.CAUSAL_CLAIM:
        return RewritePolicy.WEAKEN_CAUSALITY
    if claim_type is ClaimType.EXTERNAL_QUANTIFIED_CLAIM:
        return RewritePolicy.CLARIFY_QUANTIFIED_SCOPE
    if claim_type is ClaimType.NORMATIVE_REQUIREMENT:
        return RewritePolicy.PRESERVE_NORMATIVE_STRENGTH
    if claim_type is ClaimType.PROGRAM_CONFIGURATION:
        return RewritePolicy.PRESERVE_CONFIGURATION
    if claim_type is ClaimType.METADATA_FACT:
        return RewritePolicy.PRESERVE_METADATA
    if claim_type is ClaimType.FORM_FIELD:
        return RewritePolicy.PRESERVE_FORM_FIELD
    return RewritePolicy.PRESERVE_AND_CLARIFY


def policy_is_rewrite_attempt(policy: RewritePolicy) -> bool:
    """Compatibility helper: semantic locks are rewriteable, not NO_OP."""

    return policy_execution_kind(policy) is not RewriteExecutionKind.PRESERVE_EXACT


def policy_execution_kind(
    policy: RewritePolicy,
    internal_check: Any | None = None,
) -> RewriteExecutionKind:
    """Separate exact preservation from semantic-locked rewriting."""

    if policy in {RewritePolicy.NO_OP, RewritePolicy.KEEP_OR_ENHANCE}:
        return RewriteExecutionKind.PRESERVE_EXACT
    if policy in {
        RewritePolicy.PRESERVE_NORMATIVE_STRENGTH,
        RewritePolicy.PRESERVE_CONFIGURATION,
        RewritePolicy.PRESERVE_METADATA,
        RewritePolicy.PRESERVE_FORM_FIELD,
        RewritePolicy.PRESERVE_AND_CLARIFY,
    }:
        return RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
    if policy in {
        RewritePolicy.INTERNAL_CALCULATION_CORRECTION,
        RewritePolicy.INTERNAL_CONSISTENCY_CORRECTION,
    }:
        return RewriteExecutionKind.INTERNAL_VERIFIED_REWRITE
    return RewriteExecutionKind.EVIDENCE_REWRITE


def inconclusive_action_for_policy(
    policy: RewritePolicy,
    target_text: str,
) -> str:
    """Build a source-closed action whose semantics match the selected policy."""

    target = (target_text or "").strip()
    prefix = f"只修改原文中的“{target}”：" if target else ""
    actions = {
        RewritePolicy.CAUTIOUS_OUTCOME_REWRITE: (
            "仅将未经充分验证的既成成效改为建设目标、实施方向或待评价结果；"
            "不得修改规范要求、方案配置、数字或字段，不得新增外部事实。"
        ),
        RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE: (
            "仅限定原文与外部政策、标准或岗位要求的匹配程度；不得凭空添加标准名称，"
            "不得修改方案内部配置或规范性要求。"
        ),
        RewritePolicy.WEAKEN_CAUSALITY: (
            "只弱化“确保、必然导致、直接提升”等强因果关系，保留原主体、原因和结果，"
            "不得增加新的原因、结果或事实。"
        ),
        RewritePolicy.CLARIFY_QUANTIFIED_SCOPE: (
            "保留全部数字和单位，只澄清其为方案列示值、计划值或文内统计值；"
            "不得编造实际完成情况，也不得机械追加待核验。"
        ),
        RewritePolicy.PRESERVE_NORMATIVE_STRENGTH: (
            "保持“应、须、要求、执行、达到”等规范强度；禁止改成可能、通常、努力、"
            "预期、个人差异或待核验；允许在核心义务完全不变的前提下拆分长句、"
            "调整语序和明确动作对象。"
        ),
        RewritePolicy.PRESERVE_CONFIGURATION: (
            "保持学制、学位、学分、学时、周数、学期和课程属性；禁止加入通常、一般、"
            "招生简章、计划为或待核验；允许将配置项改写为更清晰的规范句式。"
        ),
        RewritePolicy.PRESERVE_METADATA: (
            "锁定元数据字段和值；仅允许字段格式标准化或改写为简短等义句，"
            "不得增加说明、评价或外部事实。"
        ),
        RewritePolicy.PRESERVE_FORM_FIELD: (
            "锁定表单字段、上传要求和审批要求；允许等义规范化字段表达，"
            "不得添加待核验或改变办理要求。"
        ),
        RewritePolicy.PRESERVE_AND_CLARIFY: (
            "保留全部事实、技术名词、任务、能力、数字和结论；允许拆分长句、压缩重复、"
            "调整信息顺序和补足原文已有逻辑关系，但不得新增事实。纯同义替换不算实质修改。"
        ),
        RewritePolicy.KEEP_OR_ENHANCE: "内部核验未发现错误时保持原文。",
    }
    return prefix + actions.get(policy, "保持原文，不执行无依据弱化。")

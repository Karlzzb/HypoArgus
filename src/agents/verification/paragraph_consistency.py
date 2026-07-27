"""Post-replacement paragraph consistency, modality and grammar checks."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

__all__ = ["ParagraphConsistencyResult", "check_paragraph_consistency"]


class ParagraphConsistencyResult(BaseModel):
    consistent: bool = True
    contradictions: list[str] = Field(default_factory=list)
    duplicated_claims: list[str] = Field(default_factory=list)
    numeric_conflicts: list[str] = Field(default_factory=list)
    modality_conflicts: list[str] = Field(default_factory=list)
    semantic_conflicts: list[str] = Field(default_factory=list)
    grammar_punctuation_errors: list[str] = Field(default_factory=list)


_TENTATIVE = ("待核验", "可能", "一般情况下", "通常", "视情况", "以最终")
_MANDATORY = ("硬性要求", "必须", "须", "应当", "全部执行", "不得")
_BAD_PUNCTUATION = ("。，", "，。", "。；", "；。", "，，", "。。", "；；", "：：")
_PERMANENT_VALIDITY = ("终身有效", "长期有效", "永久有效", "无需续证", "无需定期登记")
_EXPIRY_CAUTION = ("注意证书的有效期", "注意证书有效期", "毕业时仍有效", "到期前", "证书到期")


def _sentences(text: str) -> list[str]:
    return [
        value.strip()
        for value in re.split(r"(?<=[。！？；\n])", text or "")
        if value.strip()
    ]


def check_paragraph_consistency(
    original_text: str,
    revised_text: str,
) -> ParagraphConsistencyResult:
    """Detect contradictions introduced by a paragraph-local replacement."""

    revised = revised_text or ""
    punctuation = [
        marker
        for marker in _BAD_PUNCTUATION
        if marker in revised and marker not in (original_text or "")
    ]
    sentences = _sentences(revised)
    modality_conflicts: list[str] = []
    for index, left in enumerate(sentences):
        left_numbers = set(re.findall(r"\d+(?:\.\d+)?", left))
        if not left_numbers or not any(marker in left for marker in _TENTATIVE):
            continue
        for right in sentences[index + 1 :]:
            if not (left_numbers & set(re.findall(r"\d+(?:\.\d+)?", right))):
                continue
            if any(marker in right for marker in _MANDATORY):
                modality_conflicts.append(
                    f"同一数值同时出现待核验与强制口径：{sorted(left_numbers)}"
                )

    normalized_seen: set[str] = set()
    duplicates: list[str] = []
    for sentence in sentences:
        normalized = re.sub(r"[\W_]+", "", sentence)
        if len(normalized) < 12:
            continue
        if normalized in normalized_seen:
            duplicates.append(sentence[:80])
        normalized_seen.add(normalized)

    numeric_conflicts: list[str] = []
    label_values: dict[str, set[str]] = {}
    for match in re.finditer(
        r"([\u4e00-\u9fffA-Za-z]{2,16})(\d+(?:\.\d+)?)\s*(学分|学时|周|%)",
        revised,
    ):
        label = match.group(1)[-8:] + match.group(3)
        label_values.setdefault(label, set()).add(match.group(2))
    for label, values in label_values.items():
        if len(values) > 1:
            numeric_conflicts.append(f"{label}存在不同数值：{sorted(values)}")

    semantic_conflicts: list[str] = []
    if (
        any(marker in revised for marker in _PERMANENT_VALIDITY)
        and any(marker in revised for marker in _EXPIRY_CAUTION)
    ):
        semantic_conflicts.append("证书被表述为长期或终身有效，却同时要求关注到期")

    contradictions = [
        *modality_conflicts,
        *numeric_conflicts,
        *semantic_conflicts,
    ]
    return ParagraphConsistencyResult(
        consistent=not (contradictions or punctuation),
        contradictions=contradictions,
        duplicated_claims=duplicates,
        numeric_conflicts=numeric_conflicts,
        modality_conflicts=modality_conflicts,
        semantic_conflicts=semantic_conflicts,
        grammar_punctuation_errors=punctuation,
    )

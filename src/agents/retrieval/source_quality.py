"""Deterministic WEB source safety checks for the full-document route.

The configuration and matching live here so retrieval, Judgment, and public
projection use the same hard blacklist.  This is deliberately local and
non-generative: it only removes sources that cannot safely support a rewrite.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from domain import (
    AISearchEvidenceBundle,
    ClaimType,
    EvidenceClaimAdmission,
    ParagraphRecord,
    SessionContext,
)

logger = logging.getLogger(__name__)

WEB_SOURCE_BLACKLIST = {
    "source_names": (
        "Tencent News",
        "腾讯新闻",
        "Sohu",
        "搜狐",
        "北京小升初网",
        "北京小升初",
        "今日头条",
        "Toutiao",
    ),
    "domain_patterns": (
        "news.qq.com",
        "inews.qq.com",
        "sohu.com",
        "xiaoshengchu.com",
        "xiaoshengchu.cn",
        "toutiao.com",
        "toutiaocdn.com",
        "zuoyebang.com",
        "zuoyebang.cn",
        "questionbank",
        "tiku",
        "safetyexam",
        "anquanexam",
        "gongwen.com",
        "gongwenku.com",
        "docin.com",
    ),
    "title_keywords": (
        "腾讯新闻",
        "搜狐新闻",
        "北京小升初",
        "小升初网",
        "今日头条",
        "刷题app",
        "题库",
        "题库答案",
        "安全生产考试",
        "安全生产题库",
        "公文模板",
        "公文素材",
        "公文材料",
    ),
}

_HIGHER_VOCATIONAL_MARKERS = (
    "高等职业",
    "高职",
    "职业教育",
    "专科",
    "职业技术学院",
    "职业学院",
    "higher vocational",
    "vocational education",
)
_LOWER_EDUCATION_MARKERS = (
    "小升初",
    "初中招生",
    "中考",
    "高中招生",
    "义务教育",
    "普通本科",
    "本科人才培养",
    "学士学位",
    "undergraduate curriculum",
    "undergraduate",
    "bachelor degree",
)
_OFFICIAL_DOMAIN_SUFFIXES = (".gov.cn", ".edu.cn")
_CENTRAL_AUTHORITY_DOMAINS = (
    "gov.cn",
    "moe.gov.cn",
    "mohrss.gov.cn",
    "ndrc.gov.cn",
    "samr.gov.cn",
    "stats.gov.cn",
)
_QUESTION_ANSWER_MARKERS = (
    "查看答案",
    "点击查看答案",
    "搜题",
    "相关的问题",
    "题库",
    "试题答案",
    "question and answer",
    "answer key",
)
def _normalized(value: object) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", str(value or "").casefold())


def _source_value(source: Any, *names: str) -> str:
    for name in names:
        value = getattr(source, name, None)
        if value:
            return str(value)
    return ""


def _source_text(source: Any) -> str:
    return " ".join(
        _source_value(source, name)
        for name in ("title", "site_name", "summary", "snippet", "url", "locator")
    ).casefold()


def _source_host(source: Any) -> str:
    url = _source_value(source, "url", "locator")
    return (urlparse(url).hostname or "").casefold()


def web_source_blacklist_reason(source: Any) -> str | None:
    """Return a stable reason when a source matches the centralized blacklist."""

    source_name = _normalized(_source_value(source, "site_name", "source_name", "origin"))
    title = _normalized(_source_value(source, "title"))
    host = _source_host(source)
    for value in WEB_SOURCE_BLACKLIST["source_names"]:
        if _normalized(value) and _normalized(value) in source_name:
            return f"SOURCE_NAME:{_normalized(value)}"
    for pattern in WEB_SOURCE_BLACKLIST["domain_patterns"]:
        pattern = str(pattern).casefold()
        if host == pattern or host.endswith(f".{pattern}"):
            return f"DOMAIN:{pattern}"
    for value in WEB_SOURCE_BLACKLIST["title_keywords"]:
        if _normalized(value) and _normalized(value) in title:
            return f"TITLE_KEYWORD:{_normalized(value)}"
    body = _source_text(source)
    matched_qa_markers = sum(marker in body for marker in _QUESTION_ANSWER_MARKERS)
    if matched_qa_markers >= 2:
        return "CONTENT_TYPE:QUESTION_ANSWER"
    return None


def source_authority_type(source: Any) -> str:
    """Classify the publisher, never an organisation merely quoted in the body."""

    host = _source_host(source)
    publisher_text = " ".join(
        _source_value(source, name)
        for name in ("title", "site_name", "source_name", "origin")
    ).casefold()
    if host == "gov.cn" or host.endswith(".gov.cn"):
        central_domain = host == "gov.cn" or any(
            host == domain or host.endswith(f".{domain}")
            for domain in _CENTRAL_AUTHORITY_DOMAINS
            if domain != "gov.cn"
        )
        central_publisher = any(
            marker in publisher_text
            for marker in (
                "国务院",
                "中华人民共和国教育部",
                "中华人民共和国人力资源和社会保障部",
                "国家发展和改革委员会",
                "国家市场监督管理总局",
                "国家统计局",
            )
        )
        return "MINISTRY" if central_domain or central_publisher else "LOCAL_AUTHORITY"
    if host == "edu.cn" or host.endswith(".edu.cn"):
        return "UNIVERSITY"
    if any(
        marker in publisher_text
        for marker in ("国家标准", "行业标准", "标准化管理委员会")
    ):
        return "STANDARD_BODY"
    if any(marker in publisher_text for marker in ("官方文档", "技术文档", "产品文档")):
        return "FIRST_PARTY"
    return "OTHER"


def source_claim_admission(
    source: Any,
    *,
    claim_type: ClaimType,
) -> tuple[EvidenceClaimAdmission, str, str]:
    """Apply deterministic source-type gates and expose publisher authority.

    Authority sufficiency for a particular claim, professional/region scope,
    transferability and information gain are semantic Judgment concerns.  This
    helper therefore rejects only the shared blacklist and downgrades clear
    navigation/marketing content types; it never decides that a valid source is
    inapplicable merely because of its publisher category.
    """

    blacklist_reason = web_source_blacklist_reason(source)
    authority = source_authority_type(source)
    if blacklist_reason is not None:
        return EvidenceClaimAdmission.REJECTED, authority, blacklist_reason
    text = _source_text(source)
    source_url = _source_value(source, "url", "locator")
    source_path = urlparse(source_url).path.casefold()
    source_title = _source_value(source, "title").strip()
    listing_page = bool(
        source_path.endswith("/")
        and not re.search(r"\.(?:pdf|docx?|xlsx?|pptx?)$", source_path)
        and (
            re.search(r"(?:局|厅|委|政府|门户网站|专题)$", source_title)
            or re.search(
                r"(?:通知|公告|公示|政策|文件|新闻|资讯).{0,6}(?:列表|栏目)$",
                source_title,
            )
        )
        and len(re.findall(r"20\d{2}(?:[-年]\d{1,2})?", text)) >= 3
    )
    if listing_page:
        return (
            EvidenceClaimAdmission.REFERENCE_ONLY,
            authority,
            "NAVIGATION_OR_LISTING_PAGE",
        )
    if any(marker in text for marker in ("广告", "营销", "推广", "软文")):
        return EvidenceClaimAdmission.REFERENCE_ONLY, authority, "MARKETING_OR_PROMOTIONAL"
    return EvidenceClaimAdmission.WRITABLE, authority, "ADMITTED"


def source_applicability_reason(
    source: Any,
    *,
    paragraph: ParagraphRecord | None,
    session_context: SessionContext,
) -> str | None:
    """Reject only clear, high-confidence subject mismatches before Judgment."""

    if paragraph is None:
        return None
    source_text = _source_text(source)
    expected_text = " ".join(
        value
        for value in (
            paragraph.original_content,
            paragraph.summary,
            session_context.program_context.major_name or ""
            if session_context.program_context is not None
            else "",
        )
        if value
    ).casefold()
    host = _source_host(source)
    source_is_official = host in {"gov.cn", "edu.cn"} or host.endswith(_OFFICIAL_DOMAIN_SUFFIXES)
    if (
        any(marker in expected_text for marker in _HIGHER_VOCATIONAL_MARKERS)
        and any(marker in source_text for marker in _LOWER_EDUCATION_MARKERS)
    ):
        return "EDUCATION_LEVEL_MISMATCH"
    if (
        "安全生产" in source_text
        and any(marker in source_text for marker in ("考试", "题库", "试题"))
        and "安全生产" not in expected_text
    ):
        return "POLICY_SUBJECT_MISMATCH"
    if (
        any(marker in expected_text for marker in ("必须", "应当", "不得", "严禁", "学分", "学时"))
        and "新闻" in source_text
        and not source_is_official
    ):
        return "NON_OFFICIAL_NEWS_FOR_NORMATIVE_REQUIREMENT"
    major_name = (
        (session_context.program_context.major_name or "").strip()
        if session_context.program_context is not None
        else ""
    )
    if (
        major_name
        and "培养方案" in source_text
        and "专业" in source_text
        and major_name.casefold() not in source_text
        and not source_is_official
    ):
        return "PROFESSIONAL_FIELD_MISMATCH"
    return None


@dataclass
class SourceFilterMetrics:
    web_source_count_before_blacklist: int = 0
    web_source_count_after_blacklist: int = 0
    web_source_blacklist_rejection_count: int = 0
    web_source_blacklist_rejection_by_reason: dict[str, int] = field(default_factory=dict)
    source_applicability_rejection_count: int = 0
    source_applicability_rejection_by_reason: dict[str, int] = field(default_factory=dict)

    def add(self, other: SourceFilterMetrics) -> None:
        self.web_source_count_before_blacklist += other.web_source_count_before_blacklist
        self.web_source_count_after_blacklist += other.web_source_count_after_blacklist
        self.web_source_blacklist_rejection_count += other.web_source_blacklist_rejection_count
        self.source_applicability_rejection_count += other.source_applicability_rejection_count
        for target, incoming in (
            (self.web_source_blacklist_rejection_by_reason, other.web_source_blacklist_rejection_by_reason),
            (self.source_applicability_rejection_by_reason, other.source_applicability_rejection_by_reason),
        ):
            for reason, count in incoming.items():
                target[reason] = target.get(reason, 0) + count


def filter_web_bundle_sources(
    bundle: AISearchEvidenceBundle,
    *,
    paragraph: ParagraphRecord | None,
    session_context: SessionContext,
) -> tuple[AISearchEvidenceBundle, SourceFilterMetrics]:
    """Apply deterministic source safety without deciding applicability.

    Region, education level, professional field, authority sufficiency and
    transferability are visible to Unified Judgment and are never classified
    here.  This boundary removes only the shared hard blacklist.
    """

    metrics = SourceFilterMetrics(web_source_count_before_blacklist=len(bundle.sources))
    accepted = []
    for source in bundle.sources:
        blacklist_reason = web_source_blacklist_reason(source)
        if blacklist_reason is not None:
            metrics.web_source_blacklist_rejection_count += 1
            metrics.web_source_blacklist_rejection_by_reason[blacklist_reason] = (
                metrics.web_source_blacklist_rejection_by_reason.get(blacklist_reason, 0) + 1
            )
            logger.info(
                "WEB source rejected by blacklist: source_id=%s reason=%s",
                getattr(source, "source_id", ""),
                blacklist_reason,
            )
            continue
        metrics.web_source_count_after_blacklist += 1
        accepted.append(source)
    metadata = {
        **bundle.metadata,
        "web_source_filter": {
            "before_blacklist": metrics.web_source_count_before_blacklist,
            "after_blacklist": metrics.web_source_count_after_blacklist,
            "blacklist_rejections": metrics.web_source_blacklist_rejection_by_reason,
            "applicability_rejections": metrics.source_applicability_rejection_by_reason,
            "applicability_flags": [],
        },
    }
    return (
        bundle.model_copy(
            update={
                "sources": accepted,
                "source_ids": [source.source_id for source in accepted if source.source_id],
                "source_urls": [source.url for source in accepted if source.url],
                "metadata": metadata,
            }
        ),
        metrics,
    )


__all__ = [
    "WEB_SOURCE_BLACKLIST",
    "SourceFilterMetrics",
    "filter_web_bundle_sources",
    "source_authority_type",
    "source_claim_admission",
    "source_applicability_reason",
    "web_source_blacklist_reason",
]

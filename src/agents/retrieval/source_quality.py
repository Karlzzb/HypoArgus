"""Deterministic WEB source safety blacklist for the full-document route.

ADR-0029：候选直通、下游 judgment 唯一裁决。检索层不做任何相关性/适用性
打分——唯一保留的上游确定性过滤是**安全黑名单**（低质源模式 + host 黑名单），
只移除不可能安全支撑改写的来源。黑名单的丢弃理由逐源落盘到 bundle
metadata（``web_source_filter.dropped_sources``），保证事后可取证。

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
    AISearchEvidenceType,
    AISearchSourceConfidence,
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


def _normalized(value: object) -> str:
    return re.sub(r"[^\w一-鿿]+", "", str(value or "").casefold())


def _source_value(source: Any, *names: str) -> str:
    for name in names:
        value = getattr(source, name, None)
        if value:
            return str(value)
    return ""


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
    return None


@dataclass
class SourceFilterMetrics:
    web_source_count_before_blacklist: int = 0
    web_source_count_after_blacklist: int = 0
    web_source_blacklist_rejection_count: int = 0
    web_source_blacklist_rejection_by_reason: dict[str, int] = field(default_factory=dict)

    def add(self, other: SourceFilterMetrics) -> None:
        self.web_source_count_before_blacklist += other.web_source_count_before_blacklist
        self.web_source_count_after_blacklist += other.web_source_count_after_blacklist
        self.web_source_blacklist_rejection_count += other.web_source_blacklist_rejection_count
        for reason, count in other.web_source_blacklist_rejection_by_reason.items():
            self.web_source_blacklist_rejection_by_reason[reason] = (
                self.web_source_blacklist_rejection_by_reason.get(reason, 0) + count
            )


def filter_web_bundle_sources(
    bundle: AISearchEvidenceBundle,
) -> tuple[AISearchEvidenceBundle, SourceFilterMetrics]:
    """Apply the safety blacklist to a normalized WEB bundle (ADR-0029 直通).

    只执行安全黑名单过滤，不做任何相关性/适用性裁决（那是下游 judgment 的
    专属权责）。被丢弃来源的 ``source_id`` / ``url`` / 理由逐条落盘到
    ``metadata["web_source_filter"]["dropped_sources"]``。过滤后重推导
    ``evidence_type`` / ``source_confidence``，保证 bundle 自洽（零源且有
    answer → ANSWER_ONLY）。
    """

    metrics = SourceFilterMetrics(web_source_count_before_blacklist=len(bundle.sources))
    accepted = []
    dropped_sources: list[dict[str, str]] = []
    for source in bundle.sources:
        blacklist_reason = web_source_blacklist_reason(source)
        if blacklist_reason is not None:
            metrics.web_source_blacklist_rejection_count += 1
            metrics.web_source_blacklist_rejection_by_reason[blacklist_reason] = (
                metrics.web_source_blacklist_rejection_by_reason.get(blacklist_reason, 0) + 1
            )
            dropped_sources.append(
                {
                    "source_id": str(getattr(source, "source_id", "") or ""),
                    "url": str(getattr(source, "url", "") or ""),
                    "reason": blacklist_reason,
                }
            )
            logger.info(
                "WEB source rejected by blacklist: source_id=%s reason=%s",
                getattr(source, "source_id", ""),
                blacklist_reason,
            )
            continue
        metrics.web_source_count_after_blacklist += 1
        accepted.append(source)
    answer = (bundle.answer or "").strip() or None
    evidence_type = (
        AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
        if accepted
        else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
        if answer
        else bundle.evidence_type
    )
    source_confidence = (
        AISearchSourceConfidence.MULTI_SOURCE
        if accepted
        else AISearchSourceConfidence.ANSWER_ONLY
        if answer
        else AISearchSourceConfidence.UNKNOWN
    )
    metadata = {
        **bundle.metadata,
        "web_source_filter": {
            "before_blacklist": metrics.web_source_count_before_blacklist,
            "after_blacklist": metrics.web_source_count_after_blacklist,
            "blacklist_rejections": metrics.web_source_blacklist_rejection_by_reason,
            "dropped_sources": dropped_sources,
        },
    }
    return (
        bundle.model_copy(
            update={
                "answer": answer,
                "sources": accepted,
                "source_ids": [source.source_id for source in accepted if source.source_id],
                "source_urls": [source.url for source in accepted if source.url],
                "evidence_type": evidence_type,
                "source_confidence": source_confidence,
                "metadata": metadata,
            }
        ),
        metrics,
    )


__all__ = [
    "WEB_SOURCE_BLACKLIST",
    "SourceFilterMetrics",
    "filter_web_bundle_sources",
    "web_source_blacklist_reason",
]

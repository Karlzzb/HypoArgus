"""Opt-in, fail-open diagnostics for Web Search and Fetch.

The audit file is intentionally separate from application logs.  It is meant
to answer "what did Web Search actually return?" before we tune allow/deny
lists or ranking rules. It is disabled by default because per-result file I/O
adds noticeable latency to full-document retrieval.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from typing import Any

from .providers.web_content_fetcher import FetchResult
from .schemas import EvidenceCandidate, QueryItem, RetrievalTask


_WRITE_LOCK = threading.Lock()
_DEFAULT_PATH = Path("logs") / "web_search_diagnostics.txt"
_SENSITIVE_QUERY_KEYS = {"key", "api_key", "apikey", "token", "auth", "signature", "sig", "password"}


def _audit_enabled() -> bool:
    return os.getenv("HYPOARGUS_WEB_SEARCH_LOG_ENABLED", "").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _max_chars() -> int:
    try:
        return max(200, int(os.getenv("HYPOARGUS_WEB_SEARCH_LOG_MAX_CHARS", "2000")))
    except ValueError:
        return 2000


def _clip(value: Any, limit: int | None = None) -> str:
    text = "" if value is None else str(value)
    size = limit or _max_chars()
    return text if len(text) <= size else text[:size] + "…"


def _safe_url(url: str | None) -> str:
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        query = urlencode(
            [
                (key, "[REDACTED]" if key.lower() in _SENSITIVE_QUERY_KEYS else value)
                for key, value in parse_qsl(parts.query, keep_blank_values=True)
            ]
        )
        return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment)).replace(
            "%5BREDACTED%5D", "[REDACTED]"
        )
    except Exception:
        return _clip(url, 1000)


def _task_context(task: RetrievalTask) -> dict[str, str]:
    is_hypothesis = task.item_type == "hypothesis" or task.line_type.value == "reverse"
    hypothesis = task.target_text if is_hypothesis else (task.normalized_hypothesis or "")
    evidence = task.existing_evidence_text or ""
    if task.item_type in {"evidence", "original_evidence"} and not evidence:
        evidence = task.target_text
    return {
        "request_id": task.request_id,
        "task_id": task.task_id,
        "paragraph_id": task.paragraph_id,
        "item_id": task.item_id,
        "任务类型": task.item_type,
        "线路": task.line_type.value,
        "假说": _clip(hypothesis),
        "论据": _clip(evidence),
        "目标文本": _clip(task.target_text),
        "关系": task.relation_to_original or "",
        "必须工具": ",".join(getattr(task, "required_tools", None) or []) or "（未指定）",
    }


def _write(kind: str, fields: dict[str, Any]) -> None:
    """Append one record; diagnostics must never break retrieval."""
    try:
        configured = os.getenv("HYPOARGUS_WEB_SEARCH_LOG_PATH")
        path = Path(configured) if configured else _DEFAULT_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "=" * 96,
            f"时间：{datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}",
            f"记录类型：{kind}",
        ]
        for key, value in fields.items():
            if isinstance(value, (list, tuple, set)):
                value = "\n".join(f"  - {item}" for item in value) or "（无）"
            lines.append(f"{key}：{value if value not in (None, '') else '（无）'}")
        lines.append("")
        with _WRITE_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines))
    except Exception:
        return


def write_web_search_audit(
    task: RetrievalTask,
    query: QueryItem,
    rows: list[EvidenceCandidate] | None = None,
    *,
    error: str | None = None,
    timed_out: bool = False,
) -> None:
    """Record one Web Search call and all URLs returned by it."""
    if not _audit_enabled():
        return
    rows = rows or []
    context = _task_context(task)
    _write(
        "Web Search",
        {
            **context,
            "查询文本": _clip(query.query),
            "查询编号": query.query_id,
            "查询到的连接": [_safe_url(row.source_ref.url) for row in rows if row.source_ref.url],
            "查询结果数量": len(rows),
            "是否超时": "是" if timed_out else "否",
            "搜索失败原因": _clip(error),
            "结果标题": [_clip(row.title, 300) for row in rows if row.title],
        },
    )


def write_web_fetch_audit(
    task: RetrievalTask,
    candidate: EvidenceCandidate,
    result: FetchResult | None = None,
    *,
    error: BaseException | str | None = None,
    elapsed_ms: int | None = None,
) -> None:
    """Record one Fetch attempt, including PDF and snippet-fallback status."""
    if not _audit_enabled():
        return
    result = result or FetchResult()
    if isinstance(error, BaseException):
        exception_name = type(error).__name__
        exception_message = str(error).strip()
        error_text = f"{exception_name}: {exception_message or 'no exception message'}"
    else:
        exception_name = ""
        error_text = str(error).strip() if error else ""
    error_code = ""
    reasons: list[str] = []
    if result.errors:
        for detail in result.errors:
            code = str(detail.code)
            error_code = error_code or code
            reasons.append(f"{code}: {detail.reason}")
    if error_text:
        reasons.append(error_text)
    url = candidate.source_ref.url or ""
    is_pdf = ".pdf" in urlsplit(url).path.lower() or "pdf" in str(candidate.metadata.get("content_type", "")).lower()
    timed_out = (
        "timeout" in (exception_name + " " + error_text + " " + " ".join(reasons)).lower()
        or error_code == "WEB_TIMEOUT"
    )
    if not error_code and exception_name:
        error_code = exception_name
    success = not error and not result.errors and not result.degraded_to_snippet
    _write(
        "Web Fetch",
        {
            **_task_context(task),
            "查询文本": _clip(candidate.metadata.get("query_variant") or ""),
            "查询到的连接": _safe_url(url),
            "来源标题": _clip(candidate.title, 300),
            "是否成功Fetch": "是" if success else "否",
            "是否超时": "是" if timed_out else "否",
            "是否PDF": "是" if is_pdf else "否",
            "是否降级为Snippet": "是" if result.degraded_to_snippet else "否",
            "Fetch候选数量": len(result.candidates),
            "无法Fetch原因": reasons,
            "错误代码": error_code,
            "耗时毫秒": elapsed_ms,
        },
    )

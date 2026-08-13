"""Content-addressed cache for the expensive document-to-Markdown boundary.

The cache is intentionally independent of the public API contract.  It stores
only the parser output and provenance metadata; every subsequent graph run
still creates its own job and Trace (链路记录), so cached input never hides a
new downstream run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from infra.doc_parse import (
    DocumentProfile,
    MarkdownProfile,
    PdfParseError,
    profile_pdf_document,
    validate_parsed_markdown,
)

_DEFAULT_VERSION = "parse-markdown-v2"
_DEFAULT_TREE_SCHEMA_VERSION = "parse-tree-v3-deterministic-tables"


class ParseCache:
    def __init__(self, root: str | Path | None = None) -> None:
        configured = root or os.getenv(
            "HYPOARGUS_PARSE_CACHE_DIR", ".cache/hypoargus/parse"
        )
        self.root = Path(configured)
        self.enabled = os.getenv("HYPOARGUS_PARSE_CACHE", "1").strip().lower() not in {
            "0",
            "false",
            "off",
            "no",
        }
        self.version = os.getenv("HYPOARGUS_PARSE_CACHE_VERSION", _DEFAULT_VERSION)
        self.tree_schema_version = os.getenv(
            "HYPOARGUS_PARSE_TREE_CACHE_VERSION", _DEFAULT_TREE_SCHEMA_VERSION
        )

    @staticmethod
    def _safe_name(filename: str) -> str:
        stem = Path(filename or "document").stem
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)[:80] or "document"

    def key(self, content: bytes, *, filename: str) -> str:
        digest = hashlib.sha256(content).hexdigest()
        version = hashlib.sha256(self.version.encode("utf-8")).hexdigest()[:12]
        return f"{digest}-{version}-{self._safe_name(filename)}"

    def snapshot_key(self, content: bytes, *, filename: str) -> str:
        """Content key for Parse Tree snapshots, independent of Markdown cache."""

        digest = hashlib.sha256(content).hexdigest()
        schema = hashlib.sha256(self.tree_schema_version.encode("utf-8")).hexdigest()[:12]
        return f"{digest}-{schema}-{self._safe_name(filename)}"

    @staticmethod
    def _valid_tree_parse_output(parse_output: object) -> bool:
        """Reject pre-table snapshots that Pydantic would silently default-fill.

        ``ParagraphRecord.tables`` has a backward-compatible default for live
        state/API compatibility.  A cache boundary must be stricter: accepting
        an old snapshot without the field would silently skip deterministic
        table extraction until the cache expired.
        """

        if not isinstance(parse_output, dict):
            return False
        paragraph_list = parse_output.get("paragraph_list")
        if not isinstance(paragraph_list, list) or not paragraph_list:
            return False
        required = {
            "paragraph_id",
            "summary",
            "original_content",
            "role",
            "argument_tree_ids",
            "tables",
        }
        return all(
            isinstance(record, dict)
            and required.issubset(record)
            and isinstance(record.get("tables"), list)
            for record in paragraph_list
        )

    @staticmethod
    def _document_profile(
        content: bytes,
        *,
        filename: str,
        supplied: DocumentProfile | None,
    ) -> DocumentProfile | None:
        if supplied is not None:
            return supplied
        return profile_pdf_document(content) if Path(filename).suffix.lower() == ".pdf" else None

    def load(
        self,
        content: bytes,
        *,
        filename: str,
        document_profile: DocumentProfile | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self.root / f"{self.key(content, filename=filename)}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if payload.get("cache_version") != self.version:
            return None
        if not isinstance(payload.get("markdown"), str) or not payload["markdown"].strip():
            return None
        profile = self._document_profile(
            content,
            filename=filename,
            supplied=document_profile,
        )
        try:
            markdown_profile = validate_parsed_markdown(
                payload["markdown"],
                document_profile=profile,
                source="parse-cache",
            )
        except PdfParseError:
            # Old cache entries predate the OCR/image-shell gate.  Treat them as
            # misses so the caller reparses instead of forwarding a bad shell.
            return None
        payload["document_profile"] = profile.as_dict() if profile is not None else None
        payload["markdown_profile"] = markdown_profile.as_dict()
        return payload

    def store(
        self,
        content: bytes,
        *,
        filename: str,
        markdown: str,
        parser_task_id: str | None = None,
        document_profile: DocumentProfile | None = None,
        markdown_profile: MarkdownProfile | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled or not markdown.strip():
            return None
        profile = self._document_profile(
            content,
            filename=filename,
            supplied=document_profile,
        )
        try:
            validated_profile = validate_parsed_markdown(
                markdown,
                document_profile=profile,
                source="parse-cache-store",
            )
        except PdfParseError:
            return None
        if markdown_profile != validated_profile:
            markdown_profile = validated_profile
        payload: dict[str, Any] = {
            "cache_version": self.version,
            "content_sha256": hashlib.sha256(content).hexdigest(),
            "filename": filename,
            "markdown": markdown,
            "parser_task_id": parser_task_id,
            "character_count": len(markdown),
            "document_profile": profile.as_dict() if profile is not None else None,
            "markdown_profile": markdown_profile.as_dict(),
        }
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / f"{self.key(content, filename=filename)}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temp.replace(path)
        except OSError:
            # Cache degradation must never fail a revision job.
            return None
        return payload

    def load_snapshot(self, content: bytes, *, filename: str) -> dict[str, Any] | None:
        """Load the downstream parse-tree snapshot for a parsed document.

        The snapshot is deliberately keyed by the same immutable document bytes
        as the Markdown cache, but has a separate version so parser/tree changes
        invalidate it without invalidating the expensive file conversion.
        """
        if not self.enabled:
            return None
        path = self.root / f"{self.snapshot_key(content, filename=filename)}-tree.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if payload.get("cache_version") != self.tree_schema_version:
            return None
        if not self._valid_tree_parse_output(payload.get("parse_output")):
            return None
        return payload

    def store_snapshot(
        self,
        content: bytes,
        *,
        filename: str,
        parse_output: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not self.enabled or not self._valid_tree_parse_output(parse_output):
            return None
        payload: dict[str, Any] = {
            "cache_version": self.tree_schema_version,
            "markdown_cache_version": self.version,
            "content_sha256": hashlib.sha256(content).hexdigest(),
            "filename": filename,
            "parse_output": parse_output,
        }
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root / f"{self.snapshot_key(content, filename=filename)}-tree.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        except (OSError, TypeError, ValueError):
            return None
        return payload


__all__ = ["ParseCache"]

"""``markdown/`` 文档只读加载（S1·PRD §4.9）。

列仓库根 ``markdown/*.md`` 供前端选择器选择后整篇以内容传入 ``POST /api/agent/run``
（``document`` 契约不动——文档以内容传入，不由端点引用解析，ADR-0024）。

``id`` 方案：``paper_NN_<slug>``——按文件名稳定排序后零填充编号（跨机器/跨运行不变）+
去扩展名、去前导「N.」编号、取前导 CJK 连续段的可读 slug（无 CJK 取整 stem）。
目录缺失或无 ``*.md`` → 空列表（不抛）。
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

__all__ = ["DocumentSummary", "DocumentContent", "list_documents", "read_document"]


class DocumentSummary(BaseModel):
    """列表项：稳定 id / 文件名 / 字节大小 / 首行预览。"""

    id: str
    name: str
    size: int
    preview: str


class DocumentContent(BaseModel):
    """详情项：同 id / 文件名 / 全文内容。"""

    id: str
    name: str
    content: str


def _slug(filename: str) -> str:
    """去扩展名、去前导「N.」编号、取前导 CJK 连续段；无 CJK 取整 stem。"""

    stem = Path(filename).stem
    stem = re.sub(r"^\s*\d+\.\s*", "", stem)
    m = re.match(r"[一-鿿]+", stem)
    return m.group(0) if m is not None else stem


def _md_files(doc_dir: Path) -> list[Path]:
    """``doc_dir`` 下顶层 ``*.md`` 按文件名稳定排序；目录缺失 → 空。"""

    if not doc_dir.is_dir():
        return []
    return sorted(doc_dir.glob("*.md"), key=lambda p: p.name)


def list_documents(doc_dir: Path | None) -> list[DocumentSummary]:
    """列 ``doc_dir`` 下 ``*.md`` 为摘要；``doc_dir`` 为 ``None``/缺失 → 空。"""

    if doc_dir is None:
        return []
    summaries: list[DocumentSummary] = []
    for idx, path in enumerate(_md_files(doc_dir), start=1):
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
        text = text.replace("\r\n", "\n")
        first_line = text.splitlines()[0] if text else ""
        summaries.append(
            DocumentSummary(
                id=f"paper_{idx:02d}_{_slug(path.name)}",
                name=path.name,
                # Report the UTF-8 size of the normalized text returned by the
                # API, independent of Windows CRLF translation on disk.
                size=len(text.encode("utf-8")),
                preview=first_line,
            )
        )
    return summaries


def read_document(doc_dir: Path | None, doc_id: str) -> DocumentContent | None:
    """按 ``doc_id`` 取文档全文；未命中 → ``None``（端点据此返 404）。"""

    if doc_dir is None:
        return None
    for idx, path in enumerate(_md_files(doc_dir), start=1):
        if f"paper_{idx:02d}_{_slug(path.name)}" == doc_id:
            raw = path.read_bytes()
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError:
                content = raw.decode("utf-8", errors="replace")
            content = content.replace("\r\n", "\n")
            return DocumentContent(id=doc_id, name=path.name, content=content)
    return None

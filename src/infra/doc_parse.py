"""外部 PDF→Markdown 解析服务客户端。

parser 流水线只吃 markdown/text bytes（``partition_sections`` 按 ``#`` 标题切节段），
PDF 需先转成 markdown。本模块封装外部解析服务（``POST /api/parse``），在 ingestion
时把 PDF bytes 转成 markdown 文本。

- **外网地址**经 ``DOC_PARSE_BASE_URL`` 环境变量配置（``.env``），默认占位值；
  endpoint 固定 ``/api/parse``（multipart 上传 PDF，返回 markdown）。
- **响应格式自适应**：JSON 取 ``markdown``/``content``/``text``/``data.markdown`` 字段，
  ZIP 包则按候选规则选 ``.md``，否则按纯文本 ``response.text``。
- **ZIP 硬化**：过滤 ``__MACOSX`` 与隐藏文件；优先 ``hybrid_auto``；无则取最大 .md；
  无候选抛错。
- **结果校验**：提取后拒绝 ``PK`` 头、``\\x00`` 异常字符、空内容，防止 ZIP 二进制
  被当作 Markdown 流入下游 Parse LLM。
- 失败抛异常（由调用方兜底/提示）。
"""

from __future__ import annotations

import io
import os
import zipfile
from dataclasses import dataclass

import requests

__all__ = [
    "parse_pdf_to_markdown",
    "parse_file_to_markdown",
    "ParseResult",
    "DEFAULT_DOC_PARSE_BASE_URL",
    "PdfParseError",
]

DEFAULT_DOC_PARSE_BASE_URL = "https://shx1.dc.huixingyun.com:53932"
DOC_PARSE_TIMEOUT = float(os.environ.get("DOC_PARSE_TIMEOUT", "300"))

# 按 extension 选 multipart content-type；未知扩展名当 PDF（兜底）。
_DOC_CONTENT_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


class PdfParseError(RuntimeError):
    """PDF 解析服务返回的内容无法转为合法 Markdown 文本。"""


@dataclass(frozen=True)
class ParseResult:
    """PDF/DOCX 解析结果：markdown + MinIO 图片 task_id（MinerU 响应头 ``X-Task-Id``）。

    MinerU 服务解析后把图片上传 MinIO，响应头 ``X-Task-Id`` 是图片的 task_id
    （MinIO 路径前缀）。markdown 正文里引用图片用相对路径，前端可据 ``task_id``
    拼 MinIO 图片 URL。无图片时 ``task_id`` 为 ``None``。
    """

    markdown: str
    task_id: str | None = None


def _is_zip_payload(payload: bytes) -> bool:
    return payload.startswith(b"PK\x03\x04") or zipfile.is_zipfile(io.BytesIO(payload))


def _is_unwanted_zip_entry(name: str) -> bool:
    """过滤 macOS 元数据、隐藏文件、非正文干扰项。"""
    normalized = name.replace("\\", "/").casefold()
    if normalized.startswith("__macosx/") or "/__macosx/" in normalized:
        return True
    parts = normalized.split("/")
    if any(part.startswith(".") for part in parts if part):
        return True
    base = parts[-1] if parts else normalized
    stem = base.rsplit(".", 1)[0] if "." in base else base
    return stem in {"readme", "index", "license"}


def _extract_markdown_from_zip(payload: bytes) -> str:
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise PdfParseError(f"解析结果 ZIP 损坏或非合法 ZIP：{exc}") from exc
    with archive:
        candidates: list[tuple[str, int]] = []
        for info in archive.infolist():
            if info.is_dir() or info.file_size <= 0:
                continue
            name = info.filename
            if not name.casefold().endswith((".md", ".markdown")):
                continue
            if _is_unwanted_zip_entry(name):
                continue
            candidates.append((name, info.file_size))
        if not candidates:
            raise PdfParseError("解析结果 ZIP 中未找到 Markdown 文件")
        # 优先 hybrid_auto 路径；同优先级取最大文本；最后以路径稳定排序。
        candidates.sort(
            key=lambda item: (
                0 if "/hybrid_auto/" in f"/{item[0].casefold()}" else 1,
                -item[1],
                item[0],
            )
        )
        target = candidates[0][0]
        markdown = archive.read(target).decode("utf-8-sig", errors="strict")
        _validate_markdown_text(markdown, source=f"zip:{target}")
        return markdown


def _validate_markdown_text(markdown: str, *, source: str) -> None:
    """提取后的最终 Markdown 不得是 ZIP 二进制或有损解码乱码。"""
    if not markdown or not markdown.strip():
        raise PdfParseError(f"{source}: Markdown 内容为空")
    if markdown.startswith("PK"):
        raise PdfParseError(f"{source}: Markdown 提取失败，当前内容仍为 ZIP 二进制")
    head = markdown[:1000]
    if "\x00" in head:
        raise PdfParseError(f"{source}: 解析结果包含异常二进制字符（NUL）")
    if markdown.lstrip().startswith("PK\x03\x04"):
        raise PdfParseError(f"{source}: Markdown 头部疑似 ZIP 文件签名")


def _extract_markdown(resp: requests.Response) -> str:
    """从 /api/parse 响应里取 markdown（JSON / ZIP / 纯文本）。"""
    ctype = resp.headers.get("content-type", "").lower()
    if "json" in ctype:
        data = resp.json()
        if isinstance(data, dict):
            for key in ("markdown", "content", "text", "md"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    _validate_markdown_text(value, source="json")
                    return value
            nested = data.get("data")
            if isinstance(nested, dict):
                for key in ("markdown", "content", "text", "md"):
                    value = nested.get(key)
                    if isinstance(value, str) and value.strip():
                        _validate_markdown_text(value, source="json.data")
                        return value
        # JSON 但无已知字段 → 兜底用整个响应文本（仍校验）
        text = resp.text
        _validate_markdown_text(text, source="json-fallback")
        return text

    payload = bytes(resp.content or b"")
    if _is_zip_payload(payload):
        return _extract_markdown_from_zip(payload)

    # 非 JSON 非 ZIP → 纯文本 markdown；仍防御 ZIP 头被 content-type 误判。
    text = resp.text
    _validate_markdown_text(text, source="text")
    return text


def _post_to_parse(
    file_bytes: bytes,
    *,
    filename: str,
    content_type: str,
    base_url: str | None,
    timeout: float | None,
) -> ParseResult:
    """POST /api/parse 上传文件 bytes、取 markdown + MinIO 图片 task_id（响应头）。"""

    base = (base_url or os.environ.get("DOC_PARSE_BASE_URL") or DEFAULT_DOC_PARSE_BASE_URL).rstrip("/")
    url = f"{base}/api/parse"
    resp = requests.post(
        url,
        files={"file": (filename, file_bytes, content_type)},
        timeout=timeout or DOC_PARSE_TIMEOUT,
    )
    resp.raise_for_status()
    markdown = _extract_markdown(resp)
    # 剥离 MinerU 的图片文字 OCR 块（见 image_text_strip）：<details><summary>
    # text_image</summary>…</details> 是图片内文字的 OCR 副本，非正文，整段删掉使其
    # 不进段落表 / 终稿；图片引用 ![](images/...) 保留。仅 PDF→md 边界做一次，且在
    # 标题归元化之前（避免对块内章节号行误补 ## ）。
    from image_text_strip import strip_image_text_details

    markdown = strip_image_text_details(markdown)
    # 补回 MinerU 漏发的章节标题前缀（见 heading_normalize）：纯文本章节号行 → ## ，
    # 避免 partition_sections 把整章并入相邻节、章节顺序断裂。仅 PDF→md 边界做一次。
    from heading_normalize import promote_chapter_headings

    markdown = promote_chapter_headings(markdown)
    # MinerU 把图片上传 MinIO 后，响应头带 X-Task-Id（图片路径前缀）
    task_id = resp.headers.get("X-Task-Id")
    return ParseResult(markdown=markdown, task_id=task_id)


def parse_pdf_to_markdown(
    pdf_bytes: bytes,
    *,
    filename: str = "doc.pdf",
    base_url: str | None = None,
    timeout: float | None = None,
) -> ParseResult:
    """调外部 ``POST /api/parse`` 把 PDF bytes 转 markdown + MinIO 图片 task_id（content-type 固定 pdf）。

    :param pdf_bytes: PDF 文件原始 bytes。
    :param filename: 上传文件名（仅用于 multipart，不影响解析）。
    :param base_url: 服务根地址；默认读 ``DOC_PARSE_BASE_URL`` 环境变量、再缺省
        :data:`DEFAULT_DOC_PARSE_BASE_URL`。
    :param timeout: 单次请求超时秒；默认 :data:`DOC_PARSE_TIMEOUT`（300s，大 PDF 解析慢）。
    :return: markdown 文本（供 ``partition_sections`` 切节段）。
    :raises requests.RequestException: 网络/HTTP 错误。
    :raises PdfParseError: 响应体无法转为合法 Markdown（含 ZIP 无 .md、含二进制等）。
    """

    return _post_to_parse(
        pdf_bytes,
        filename=filename,
        content_type="application/pdf",
        base_url=base_url,
        timeout=timeout,
    )


def parse_file_to_markdown(
    file_bytes: bytes,
    *,
    filename: str = "doc.pdf",
    base_url: str | None = None,
    timeout: float | None = None,
) -> ParseResult:
    """调外部 ``POST /api/parse`` 把 PDF/DOCX bytes 转 markdown + MinIO 图片 task_id（按 extension 选 content-type）。

    与 :func:`parse_pdf_to_markdown` 的区别：按 ``filename`` 扩展名选 content-type
    （``.pdf``→application/pdf、``.docx``→docx 类型），未知扩展名兜底当 PDF。
    供 revision-jobs 上传 pdf/docx 走转换服务用。

    :param file_bytes: 文件原始 bytes（PDF 或 DOCX）。
    :param filename: 文件名（决定 content-type）。
    :raises requests.RequestException: 网络/HTTP 错误。
    :raises PdfParseError: 响应体无法转为合法 Markdown。
    """

    ext = os.path.splitext(filename)[1].lower()
    content_type = _DOC_CONTENT_TYPES.get(ext, "application/pdf")
    return _post_to_parse(
        file_bytes,
        filename=filename,
        content_type=content_type,
        base_url=base_url,
        timeout=timeout,
    )

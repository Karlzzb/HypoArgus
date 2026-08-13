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
import re
import zipfile
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import requests
from pypdf import PdfReader

__all__ = [
    "parse_pdf_to_markdown",
    "parse_file_to_markdown",
    "ParseResult",
    "DocumentProfile",
    "DocumentTextMode",
    "MarkdownProfile",
    "DEFAULT_DOC_PARSE_BASE_URL",
    "PdfParseError",
    "profile_pdf_document",
    "profile_markdown",
    "validate_parsed_markdown",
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


class DocumentTextMode(StrEnum):
    """PDF 页面的可提取文本画像。"""

    TEXT = "TEXT"
    SCANNED = "SCANNED"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class DocumentProfile:
    """不调用 OCR 的轻量 PDF 画像。

    ``analysis_failed`` 只表示本地 pypdf 预检失败，不代表远程 MinerU 一定无法
    解析。失败时按 ``UNKNOWN``/``ocr_required=True`` 安全降级，同时允许远程服务
    用其更完整的 PDF 引擎继续处理。
    """

    text_mode: DocumentTextMode
    page_count: int
    text_page_count: int
    scanned_page_count: int
    blank_page_count: int
    extracted_character_count: int
    ocr_required: bool
    analysis_failed: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "text_mode": self.text_mode.value,
            "page_count": self.page_count,
            "text_page_count": self.text_page_count,
            "scanned_page_count": self.scanned_page_count,
            "blank_page_count": self.blank_page_count,
            "extracted_character_count": self.extracted_character_count,
            "ocr_required": self.ocr_required,
            "analysis_failed": self.analysis_failed,
        }


@dataclass(frozen=True)
class MarkdownProfile:
    """远程结果中真正可交给下游的正文画像。"""

    effective_text_character_count: int
    image_reference_count: int
    nonempty_line_count: int

    def as_dict(self) -> dict[str, int]:
        return {
            "effective_text_character_count": self.effective_text_character_count,
            "image_reference_count": self.image_reference_count,
            "nonempty_line_count": self.nonempty_line_count,
        }


@dataclass(frozen=True)
class ParseResult:
    """PDF/DOCX 解析结果：markdown + MinIO 图片 task_id（MinerU 响应头 ``X-Task-Id``）。

    MinerU 服务解析后把图片上传 MinIO，响应头 ``X-Task-Id`` 是图片的 task_id
    （MinIO 路径前缀）。markdown 正文里引用图片用相对路径，前端可据 ``task_id``
    拼 MinIO 图片 URL。无图片时 ``task_id`` 为 ``None``。
    """

    markdown: str
    task_id: str | None = None
    document_profile: DocumentProfile | None = None
    markdown_profile: MarkdownProfile | None = None


_MARKDOWN_IMAGE_RE = re.compile(
    r"!\[[^\]]*\]\([^\r\n)]*\)|!\[[^\]]*\]\[[^\]]*\]",
    re.IGNORECASE,
)
_HTML_IMAGE_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?|minio)://\S+", re.IGNORECASE)


def _meaningful_character_count(value: str) -> int:
    """Count Unicode letters/digits without treating Markdown punctuation as body."""

    return sum(1 for character in value if character.isalnum())


def _resolve_pdf_object(value: Any) -> Any:
    getter = getattr(value, "get_object", None)
    if callable(getter):
        try:
            return getter()
        except Exception:
            return None
    return value


def _page_has_visual_content(page: Any) -> bool:
    """检查图片/表单资源，不解码像素或渲染矢量内容。

    一些扫描/扁平化 PDF 把整页包在 Form XObject 中，内部可能是图片，也可能是
    文字轮廓；两者都没有可提取文本层，都需要远程页面级 OCR。
    """

    try:
        resources = _resolve_pdf_object(page.get("/Resources")) or {}
        xobjects = _resolve_pdf_object(resources.get("/XObject")) or {}
        values = xobjects.values() if hasattr(xobjects, "values") else ()
        for candidate in values:
            obj = _resolve_pdf_object(candidate)
            if obj is not None and str(obj.get("/Subtype", "")) in {"/Image", "/Form"}:
                return True
    except Exception:
        return False
    return False


def profile_pdf_document(pdf_bytes: bytes) -> DocumentProfile:
    """用 pypdf 对 PDF bytes 做 TEXT/SCANNED/MIXED 轻量分类。

    画像只读取页面文本层和 resource 元数据，不渲染页面、不执行 OCR。空白页不参与
    TEXT/SCANNED 二选一，避免封底空页把纯文本文件误判为 MIXED。
    """

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)
        pages = list(reader.pages)
    except Exception:
        return DocumentProfile(
            text_mode=DocumentTextMode.UNKNOWN,
            page_count=0,
            text_page_count=0,
            scanned_page_count=0,
            blank_page_count=0,
            extracted_character_count=0,
            ocr_required=True,
            analysis_failed=True,
        )

    text_pages = 0
    scanned_pages = 0
    blank_pages = 0
    extracted_characters = 0
    for page in pages:
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
        meaningful = _meaningful_character_count(str(extracted))
        extracted_characters += meaningful
        has_visual_content = _page_has_visual_content(page)
        if meaningful:
            # A short OCR text layer over a full-page image is still scan-like.
            if has_visual_content and meaningful < 24:
                scanned_pages += 1
            else:
                text_pages += 1
        elif has_visual_content:
            scanned_pages += 1
        else:
            blank_pages += 1

    # A valid, non-empty PDF with no extractable text layer is scan-like even
    # when pypdf cannot expose its rendering resources (inline graphics,
    # malformed resource inheritance, or vector-outlined text).
    if pages and not text_pages and not scanned_pages:
        scanned_pages = len(pages)
        blank_pages = 0

    if text_pages and scanned_pages:
        mode = DocumentTextMode.MIXED
    elif scanned_pages:
        mode = DocumentTextMode.SCANNED
    elif text_pages:
        mode = DocumentTextMode.TEXT
    else:
        mode = DocumentTextMode.UNKNOWN
    return DocumentProfile(
        text_mode=mode,
        page_count=len(pages),
        text_page_count=text_pages,
        scanned_page_count=scanned_pages,
        blank_page_count=blank_pages,
        extracted_character_count=extracted_characters,
        ocr_required=mode in {
            DocumentTextMode.SCANNED,
            DocumentTextMode.MIXED,
            DocumentTextMode.UNKNOWN,
        },
        analysis_failed=False,
    )


def profile_markdown(markdown: str) -> MarkdownProfile:
    """统计移除图片引用、URL 与 Markdown/HTML 标记后的有效正文。"""

    image_reference_count = len(_MARKDOWN_IMAGE_RE.findall(markdown)) + len(
        _HTML_IMAGE_RE.findall(markdown)
    )
    text = _MARKDOWN_IMAGE_RE.sub(" ", markdown)
    text = _HTML_IMAGE_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    effective = _meaningful_character_count(text)
    return MarkdownProfile(
        effective_text_character_count=effective,
        image_reference_count=image_reference_count,
        nonempty_line_count=sum(1 for line in markdown.splitlines() if line.strip()),
    )


def validate_parsed_markdown(
    markdown: str,
    *,
    document_profile: DocumentProfile | None = None,
    source: str = "parse-result",
) -> MarkdownProfile:
    """阻止图片壳或极低正文结果进入 Parse/Hypothesis。

    对已确认的 SCANNED/MIXED PDF，最低正文量随扫描页数增长；阈值故意很低，
    只拦截明显没有完成 OCR 的结果，不把正常的短段落误当失败。pypdf 分析失败的
    UNKNOWN 文件仍交给远程服务，但图片引用壳在所有模式下都会被拒绝。
    """

    _validate_markdown_text(markdown, source=source)
    result_profile = profile_markdown(markdown)
    effective = result_profile.effective_text_character_count
    if result_profile.image_reference_count and effective < 20:
        raise PdfParseError(f"{source}: 解析结果只有图片引用，缺少可用正文")
    if document_profile is not None and document_profile.text_mode in {
        DocumentTextMode.SCANNED,
        DocumentTextMode.MIXED,
    }:
        scan_pages = max(document_profile.scanned_page_count, 1)
        # 人才培养方案是文本/表格密集型文档。旧门槛每扫描页只要
        # 16 个有效字符，25 页文档只 OCR 出少量页面也可能被误放行。
        # 改为与扫描页数成比例的低保真门槛；它仍只拦截明显不完整的
        # OCR，页面旋转、裁边和表格结构质量由后续视觉验收确认。
        minimum = max(120, min(scan_pages, 100) * 120)
        if effective < minimum:
            raise PdfParseError(
                f"{source}: 扫描型文档 OCR 正文不足"
                f"（有效字符 {effective}，最低门禁 {minimum}）"
            )
    return result_profile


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
    document_profile: DocumentProfile | None = None,
) -> ParseResult:
    """POST /api/parse 上传文件 bytes、取 markdown + MinIO 图片 task_id（响应头）。"""

    base = (base_url or os.environ.get("DOC_PARSE_BASE_URL") or DEFAULT_DOC_PARSE_BASE_URL).rstrip("/")
    url = f"{base}/api/parse"
    # 当前仓库确认的 MinerU 契约只有 multipart ``file``。不增加未经
    # 确认的表单字段或自定义请求头；本地文档画像只进入 Trace 与返回
    # 正文的 fail-closed 门禁，不改变现有远程 API 请求结构。
    resp = requests.post(
        url,
        files={"file": (filename, file_bytes, content_type)},
        timeout=timeout or DOC_PARSE_TIMEOUT,
    )
    resp.raise_for_status()
    markdown = _extract_markdown(resp)
    # 剥离 MinerU 的图片附属信息块（见 image_details_strip）：<details>…</details>
    # 是图片附属信息（图片内文字 OCR / 图片描述 caption），非正文，整段删掉使其不进
    # 段落表 / 终稿；图片引用 ![](images/...) 保留。仅 PDF→md 边界做一次，且在标题归元化
    # 之前（避免对块内章节号行误补 ## ）。
    from image_details_strip import strip_image_details

    markdown = strip_image_details(markdown)
    # 补回 MinerU 漏发的章节标题前缀（见 heading_normalize）：纯文本章节号行 → ## ，
    # 避免 partition_sections 把整章并入相邻节、章节顺序断裂。仅 PDF→md 边界做一次。
    from heading_normalize import promote_chapter_headings

    markdown = promote_chapter_headings(markdown)
    markdown_profile = validate_parsed_markdown(
        markdown,
        document_profile=document_profile,
        source="remote-parse-result",
    )
    # MinerU 把图片上传 MinIO 后，响应头带 X-Task-Id（图片路径前缀）
    task_id = resp.headers.get("X-Task-Id")
    return ParseResult(
        markdown=markdown,
        task_id=task_id,
        document_profile=document_profile,
        markdown_profile=markdown_profile,
    )


def parse_pdf_to_markdown(
    pdf_bytes: bytes,
    *,
    filename: str = "doc.pdf",
    base_url: str | None = None,
    timeout: float | None = None,
    document_profile: DocumentProfile | None = None,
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

    profile = document_profile or profile_pdf_document(pdf_bytes)
    return _post_to_parse(
        pdf_bytes,
        filename=filename,
        content_type="application/pdf",
        base_url=base_url,
        timeout=timeout,
        document_profile=profile,
    )


def parse_file_to_markdown(
    file_bytes: bytes,
    *,
    filename: str = "doc.pdf",
    base_url: str | None = None,
    timeout: float | None = None,
    document_profile: DocumentProfile | None = None,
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
    profile = (
        document_profile or profile_pdf_document(file_bytes)
        if content_type == "application/pdf"
        else None
    )
    return _post_to_parse(
        file_bytes,
        filename=filename,
        content_type=content_type,
        base_url=base_url,
        timeout=timeout,
        document_profile=profile,
    )

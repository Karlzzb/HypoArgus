"""外部 PDF→Markdown 解析服务客户端。

parser 流水线只吃 markdown/text bytes（``partition_sections`` 按 ``#`` 标题切节段），
PDF 需先转成 markdown。本模块封装外部解析服务（``POST /api/parse``），在 ingestion
时把 PDF bytes 转成 markdown 文本。

- **外网地址**经 ``DOC_PARSE_BASE_URL`` 环境变量配置（``.env``），默认占位值；
  endpoint 固定 ``/api/parse``（multipart 上传 PDF，返回 markdown）。
- **响应格式自适应**：JSON 取 ``markdown``/``content``/``text``/``data.markdown`` 字段，
  否则按纯文本 ``response.text``。若实际返回字段不同，在 :func:`_extract_markdown` 调整。
- 失败抛异常（由调用方兜底/提示）。
"""

from __future__ import annotations

import os

import requests

__all__ = ["parse_pdf_to_markdown", "DEFAULT_DOC_PARSE_BASE_URL"]

DEFAULT_DOC_PARSE_BASE_URL = "https://shx1.dc.huixingyun.com:55243"
DOC_PARSE_TIMEOUT = float(os.environ.get("DOC_PARSE_TIMEOUT", "300"))


def _extract_markdown(resp: requests.Response) -> str:
    """从 /api/parse 响应里取 markdown 文本（自适应 JSON / 纯文本）。"""

    ctype = resp.headers.get("content-type", "").lower()
    if "json" in ctype:
        data = resp.json()
        # 顶层常见字段
        for key in ("markdown", "content", "text", "md"):
            if isinstance(data, dict) and data.get(key):
                return str(data[key])
        # 嵌套 data.{markdown,content,text}
        if isinstance(data, dict) and isinstance(data.get("data"), dict):
            for key in ("markdown", "content", "text", "md"):
                if data["data"].get(key):
                    return str(data["data"][key])
        # JSON 但无已知字段 → 兜底用整个响应文本
        return resp.text
    # 非 JSON → 纯文本 markdown
    return resp.text


def parse_pdf_to_markdown(
    pdf_bytes: bytes,
    *,
    filename: str = "doc.pdf",
    base_url: str | None = None,
    timeout: float | None = None,
) -> str:
    """调外部 ``POST /api/parse`` 把 PDF bytes 转 markdown 文本。

    :param pdf_bytes: PDF 文件原始 bytes。
    :param filename: 上传文件名（仅用于 multipart，不影响解析）。
    :param base_url: 服务根地址；默认读 ``DOC_PARSE_BASE_URL`` 环境变量、再缺省
        :data:`DEFAULT_DOC_PARSE_BASE_URL`。
    :param timeout: 单次请求超时秒；默认 :data:`DOC_PARSE_TIMEOUT`（300s，大 PDF 解析慢）。
    :return: markdown 文本（供 ``partition_sections`` 切节段）。
    :raises requests.RequestException: 网络/HTTP 错误。
    """

    base = (base_url or os.environ.get("DOC_PARSE_BASE_URL") or DEFAULT_DOC_PARSE_BASE_URL).rstrip("/")
    url = f"{base}/api/parse"
    resp = requests.post(
        url,
        files={"file": (filename, pdf_bytes, "application/pdf")},
        timeout=timeout or DOC_PARSE_TIMEOUT,
    )
    resp.raise_for_status()
    return _extract_markdown(resp)

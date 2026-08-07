"""MinerU 图片文字块剥离：去掉 ``<details><summary>text_image</summary>…</details>``。

MinerU 解析 PDF 时，对含文字的图片会把 OCR 出的文字包进一个
``<details><summary>text_image</summary>\\n\\n…\\n</details>`` 块，跟在图片引用
``![](images/xxx.jpg)`` 后面。这些是**图片内文字的 OCR 副本**，不是正文，混进
``partition_sections`` 后会变成某段的一部分、最终渗入终稿，造成图片文字与正文重复展示。

本模块在 PDF→md 边界（``infra.doc_parse._post_to_parse`` 提取 markdown 之后、
``promote_chapter_headings`` 之前）把这些块整段删掉——OCR 文本根本不进段落表、
不进终稿。图片引用 ``![](images/...)`` 本身保留（图片照常展示）。

命中规则（保守、只删图片文字块）：

- 仅匹配 ``<summary>text_image</summary>`` 的 ``<details>`` 块——即 MinerU 标注的
  「图片内文字」OCR 块。
- ``natural_image`` 块是图片描述（caption），不是图片内文字 OCR，**不删**——保留作上下文。
- 删除后把留下的连续空行（3+ 换行）压成一个空行（2 换行），避免段落间出现多余空行。

与 :mod:`heading_normalize` 一样，本剥离发生在 partition 之前，故
``partition_sections`` 的字节级还原不变式针对的是「剥离后的文本」——不变式不破。
"""

from __future__ import annotations

import re

__all__ = ["strip_image_text_details"]

# 匹配 MinerU 的图片文字 OCR 块：<details>…<summary>text_image</summary>…</details>
# - <details>/</details> 可能带属性（<details open>），允许；
# - summary 标签允许属性、前后空白；
# - 块内任意内容（含换行）用 DOTALL 跨行匹配到最近的 </details>。
# 非贪婪 ``.*?</details>``：一个 <details> 只吃到它配对的 </details>，不会吞掉相邻块。
_DETAILS_TEXT_IMAGE_RE = re.compile(
    r"<details\b[^>]*>\s*<summary\b[^>]*>\s*text_image\s*</summary>.*?</details>",
    re.DOTALL | re.IGNORECASE,
)

# 连续 3+ 换行（含其间纯空白行）压成 2 换行（一个空行）。单空行（2 换行）不动。
# 形如 ``\n[ \t]*\n`` 再跟 1+ 个 ``[ \t]*\n`` ——即 ≥3 个换行——整体替换为 ``\n\n``。
_MULTI_BLANK_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")


def strip_image_text_details(text: str) -> str:
    """删掉 MinerU 的 ``text_image`` 图片文字 OCR 块。

    :param text: MinerU 解析出的 markdown 文本。
    :return: ``<details><summary>text_image</summary>…</details>`` 块整段删除后的
        markdown；图片引用 ``![](images/...)`` 与其余正文逐字保留。
    :raises TypeError: ``text`` 非 str。
    """

    if not isinstance(text, str):
        raise TypeError(
            f"strip_image_text_details 要求 str 输入，收到 {type(text).__name__}"
        )

    stripped = _DETAILS_TEXT_IMAGE_RE.sub("", text)
    # 去掉删除后留下的连续空行（块前后各有空行，删块后多出一行空白）。
    stripped = _MULTI_BLANK_RE.sub("\n\n", stripped)
    return stripped

"""MinerU 图片附属信息块剥离：删掉所有 ``<details>…</details>`` 块。

MinerU 解析 PDF 时，对图片会发一个 ``<details><summary>…</summary>\\n\\n…\\n</details>``
块跟在图片引用 ``![](images/xxx.jpg)`` 后面，里面是图片附属信息：

- ``text_image``：图片内文字的 OCR 副本（如扫描件里图章 / 截图里的字）；
- ``natural_image``：图片描述（caption，LLM 生成的图意说明）；
- 偶发其它 ``*_image`` 变体。

这些都不是正文，混进 ``partition_sections`` 后会变成某段的一部分、最终渗入终稿，
造成图片附属文字与正文重复展示。本模块在 PDF→md 边界
（``infra.doc_parse._post_to_parse`` 提取 markdown 之后、``promote_chapter_headings``
之前）把**所有** ``<details>…</details>`` 块整段删掉——附属信息根本不进段落表、不进终稿。
图片引用 ``![](images/...)`` 本身保留（图片照常展示）。

为什么全删而非只删 ``text_image``：MinerU 是 PDF→md 里 ``<details>`` HTML 的唯一发射源，
所有 ``<details>`` 都是图片附属信息；枚举 summary 名（text_image / natural_image / …）
会漏掉未来新增的变体。若日后文档自身含合法 ``<details>``（极罕见，PDF 不产 HTML 折叠块），
再收紧到按 summary 名匹配。

与 :mod:`heading_normalize` 一样，本剥离发生在 partition 之前，故
``partition_sections`` 的字节级还原不变式针对的是「剥离后的文本」——不变式不破。
"""

from __future__ import annotations

import re

__all__ = ["strip_image_details"]

# 匹配任意 <details>…</details> 块（MinerU 图片附属信息）。
# - <details>/</details> 可能带属性（<details open>），允许；
# - 块内任意内容（含换行）用 DOTALL 跨行匹配到最近的 </details>；
# - 非贪婪 ``.*?</details>``：一个 <details> 只吃到它配对的 </details>，不会吞掉相邻块。
_DETAILS_BLOCK_RE = re.compile(
    r"<details\b[^>]*>.*?</details>",
    re.DOTALL | re.IGNORECASE,
)

# 连续 3+ 换行（含其间纯空白行）压成 2 换行（一个空行）。单空行（2 换行）不动。
_MULTI_BLANK_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")


def strip_image_details(text: str) -> str:
    """删掉 MinerU 的所有 ``<details>…</details>`` 图片附属信息块。

    :param text: MinerU 解析出的 markdown 文本。
    :return: 所有 ``<details>…</details>`` 块整段删除后的 markdown；图片引用
        ``![](images/...)`` 与其余正文逐字保留。
    :raises TypeError: ``text`` 非 str。
    """

    if not isinstance(text, str):
        raise TypeError(
            f"strip_image_details 要求 str 输入，收到 {type(text).__name__}"
        )

    stripped = _DETAILS_BLOCK_RE.sub("", text)
    # 去掉删除后留下的连续空行（块前后各有空行，删块后多出一行空白）。
    stripped = _MULTI_BLANK_RE.sub("\n\n", stripped)
    return stripped

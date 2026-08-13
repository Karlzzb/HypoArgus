"""确定性 applier（issue #37：write 节点去 LLM 化）。

改写管线中 plan LLM 产出 ``RewriteMap``，每条 entry 声明「把原文中的
``original_span`` 逐字替换为 ``new_phrasing``」。散文生成发生在 plan，本模块
是 write 节点的确定性替代者——只做机械区间替换 + 内联断言，不生成任何文本。

设计要点：

- **区间拼接而非顺序 ``str.replace``**：先在原文上定位每条 entry 的区间
  ``[start, end)``，按 start 排序后拼接未覆盖切片与 ``new_phrasing``。这样
  「未覆盖区域与原文逐字节一致」是构造性保证（``str.replace`` 会受替换串中
  意外再出现的 span 文本污染，区间拼接天然免疫）。
- **前置防御校验**（上游 plan-gate 已校验，这里是纵深防御）：span 非空、
  在原文中恰好命中一次、任意两条 entry 区间不重叠；违反即抛
  ``ApplierAssertionError``，调用方据此降 KEEP（终稿逐字节回退原文）。
- **替换后内联断言**：未覆盖区域 char 级 diff 为空（构造性保证的显式断言，
  防未来重构回归）、HTML 表格标记计数平衡（诊断依据：生产 trace 中 write
  LLM 曾删掉 5 处 ``</td><td>`` 打烂表格）、ATX 标题标记计数平衡、
  ``**`` 加粗标记奇偶守恒（双向）。
"""

from __future__ import annotations

import re

from agents.rewrite_loop.contract import RewriteMap

__all__ = ["ApplierAssertionError", "apply_rewrite_map"]


class ApplierAssertionError(Exception):
    """applier 内联断言失败（调用方据此降 KEEP，终稿逐字节回退原文）。"""


# 表格标记计数白名单（issue #37：write LLM 删 ``</td><td>`` 事故的诊断面）
_TABLE_TOKENS = ("<table", "</table>", "<tr", "</tr>", "<td", "</td>")
# ATX 标题行（行首一个或多个 # 后接空白/行尾；########## 超长级也算标题行）
_HEADING_MARKER_RE = re.compile(r"(?m)^#+(?=\s|$)")


def _count_token(token: str, text: str) -> int:
    """大小写不敏感计数（token 均为 ASCII 字面量，正则无需转义）。"""

    return len(re.findall(re.escape(token), text, re.IGNORECASE))


def apply_rewrite_map(original_content: str, rewrite_map: RewriteMap) -> str:
    """按 entry 逐条把 ``original_span`` 替换为 ``new_phrasing``，返回终稿文本。

    ``entries`` 为空或 ``honest_empty=True`` 时直接返回原文（诚实空逃逸阀，
    保持全函数）。任何前置校验或内联断言失败抛 ``ApplierAssertionError``。
    """

    if rewrite_map.honest_empty or not rewrite_map.entries:
        return original_content

    # ------------------------------------------------------------------ #
    # 前置防御校验 + 区间定位（issue #37）
    # ------------------------------------------------------------------ #
    spans: list[tuple[int, int, int]] = []  # (start, end, entry 序号)
    for idx, entry in enumerate(rewrite_map.entries):
        span = entry.original_span
        if not span:
            raise ApplierAssertionError(
                f"第 {idx + 1} 条 entry 的 original_span 为空"
            )
        hit_count = original_content.count(span)
        if hit_count == 0:
            raise ApplierAssertionError(
                f"第 {idx + 1} 条 entry 的 original_span 在原文中未命中"
            )
        if hit_count > 1:
            raise ApplierAssertionError(
                f"第 {idx + 1} 条 entry 的 original_span 在原文中多义"
                f"（命中 {hit_count} 次）"
            )
        start = original_content.find(span)
        spans.append((start, start + len(span), idx))

    spans.sort(key=lambda item: item[0])
    for prev, cur in zip(spans, spans[1:], strict=False):
        if cur[0] < prev[1]:
            raise ApplierAssertionError(
                f"第 {prev[2] + 1} 条与第 {cur[2] + 1} 条 entry 的区间重叠"
            )

    # ------------------------------------------------------------------ #
    # 区间拼接：未覆盖区域逐字节拷贝原文是构造性保证（issue #37）
    # ------------------------------------------------------------------ #
    parts: list[str] = []
    cursor = 0
    for start, end, idx in spans:
        parts.append(original_content[cursor:start])
        parts.append(rewrite_map.entries[idx].new_phrasing)
        cursor = end
    parts.append(original_content[cursor:])
    result = "".join(parts)

    # ------------------------------------------------------------------ #
    # 替换后内联断言（issue #37）：违反即抛，调用方降 KEEP
    # ------------------------------------------------------------------ #

    # 断言一：未覆盖区域 char 级 diff 为空——把结果按覆盖区间切回，
    # 逐段比对未覆盖切片与原文对应切片逐字节相等（构造性保证的显式断言，
    # 防未来重构破坏不变量）
    result_cursor = 0
    original_cursor = 0
    for start, end, idx in spans:
        uncovered_len = start - original_cursor
        if result[result_cursor : result_cursor + uncovered_len] != original_content[
            original_cursor:start
        ]:
            raise ApplierAssertionError(
                f"第 {idx + 1} 条 entry 之前的未覆盖区域与原文不一致"
            )
        result_cursor += uncovered_len + len(rewrite_map.entries[idx].new_phrasing)
        original_cursor = end
    if result[result_cursor:] != original_content[original_cursor:]:
        raise ApplierAssertionError("尾部未覆盖区域与原文不一致")

    # 断言二：HTML 表格标记计数平衡（生产 trace：write LLM 曾删掉 5 处
    # ``</td><td>`` 打烂表格——逐类计数相等是回归锁）
    for token in _TABLE_TOKENS:
        original_count = _count_token(token, original_content)
        result_count = _count_token(token, result)
        if original_count != result_count:
            raise ApplierAssertionError(
                f"表格标记 {token!r} 计数不平衡：原文 {original_count} 处，"
                f"结果 {result_count} 处"
            )

    # 断言三：ATX 标题标记计数平衡（issue #37 spec「表格/标题标记平衡」；
    # 整段改写的新文本丢掉标题行即打烂文档结构）
    original_headings = len(_HEADING_MARKER_RE.findall(original_content))
    result_headings = len(_HEADING_MARKER_RE.findall(result))
    if original_headings != result_headings:
        raise ApplierAssertionError(
            f"标题标记计数不平衡：原文 {original_headings} 处，"
            f"结果 {result_headings} 处"
        )

    # 断言四：加粗标记 ``**`` 奇偶守恒（双向）——奇偶变化本身即未声明的
    # 标记改动；成对删改（偶→偶，如生产事故的 36→34）由断言一兜捕。
    if original_content.count("**") % 2 != result.count("**") % 2:
        raise ApplierAssertionError(
            f"加粗标记 ** 奇偶不守恒：原文 {original_content.count('**')} 处，"
            f"结果 {result.count('**')} 处"
        )

    return result

"""prototype_001 共享小工具。"""

from __future__ import annotations


def normalize(text: str) -> str:
    """去所有空白字符、统一大小写——用于子串/子集比对的规范化基线。

    三处（plan_map / six_angle / trace_loader）原本各自重复实现，收敛于此。
    """
    return "".join(text.split()).casefold()

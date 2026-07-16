"""解构 Agent：论证树解析（在前）+ Bisheng 切分（在后），合并为有界 loop。

数据流（ADR-0014）：
  parse_tree → segment → align → evaluate ──(decide)─→ segment（loop）or post_process → END

出口交付 {逻辑段, 论证树(带 chunk_id)} 给双线路。
"""

from .graph import build_graph

__all__ = ["build_graph"]

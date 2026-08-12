"""单段落论据提取节点（evidence_extraction）的数据契约。

与 argument_tree 并存的独立论据池：按段落广撒网提取真实论据，供 retrieval 检索、
judgment 裁决。不进 argument_tree、不影响 impact/consistency 的层级逻辑——argument_tree
给层级裁决用（要精、有结构），本池给检索用（要广、覆盖全段）。

设计为「节点的 API」：``extract_paragraph_evidence(paragraph_id, paragraph_text)``
每次调用分析一个段落、提取该段**所有**真实论据（0..N 条），每条产一个
:class:`EvidenceItem`（带稳定 ``evidence_id``，供 retrieval 映射查询↔论据）。
批量走 ``extract_evidence_batch``（并发）。
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from domain import ArgumentStatus

__all__ = ["EvidenceItem", "EvidenceExtraction", "ParagraphEvidenceResult"]


class EvidenceItem(BaseModel):
    """单条论据（per-evidence，evidence_extraction 池的一项）。

    一个段落可产 0..N 条；每条独立带 id + status，下游 retrieval/judgment 按
    ``evidence_id`` 引用、按 ``paragraph_id`` 回原文（``paragraph_list`` 查 original_content）。

    - ``evidence_id``：代码派生 ``e_{paragraph_id}_{idx}``，稳定（LLM 无权填，与
      argument_id / hypothesis_id 的"代码控 id"一致）。retrieval 映射查询↔论据用它。
    - ``status``：复用 :class:`domain.ArgumentStatus`。提取即 ``UNVERIFIED`` 起点，下游推进。
    - ``content``：论据主张（一句）。
    - ``source_anchor``：原文逐字切片（anchor_repair 修），供下游溯源到段内哪句。
    """

    evidence_id: str
    paragraph_id: str
    status: ArgumentStatus = ArgumentStatus.UNVERIFIED
    content: str
    source_anchor: str | None = None


class EvidenceExtraction(BaseModel):
    """LLM 提取的单条论据（content + text_anchor 提示，id 由代码派生）。"""

    content: str = Field(description="论据主张，一句、≤50 字")
    text_anchor: str = Field(
        description="该论据在本段原文里的出处片段，≤60 字、尽量照抄原文"
        "（代码会经 anchor_repair 修成逐字）"
    )


class ParagraphEvidenceResult(BaseModel):
    """LLM 结构化输出：一个段落提取的所有真实论据（0..N 条）。"""

    items: list[EvidenceExtraction] = Field(
        default_factory=list,
        description="该段提取的所有真实论据；无真实论据则空列表",
    )

"""单段落论据提取节点（evidence_extraction）的数据契约。

与 argument_tree 并存的独立论据池：按段落广撒网提取真实论据，供 retrieval 检索、
judgment 裁决。不进 argument_tree、不影响 impact/consistency 的层级逻辑——argument_tree
给层级裁决用（要精、有结构），本池给检索用（要广、覆盖全段）。

设计为「节点的 API」：``extract_paragraph_evidence(paragraph_id, paragraph_text)``
每次调用分析一个段落、判有无真实论据、提取。批量走 ``extract_evidence_batch``（并发）。
"""
from __future__ import annotations

from domain import ArgumentStatus
from pydantic import BaseModel, Field

__all__ = ["EvidenceItem", "ParagraphEvidenceDecision"]


class EvidenceItem(BaseModel):
    """单段落论据提取结果（per-paragraph 输出，即「status + paragraph_id + 论据」三参数）。

    - ``status``：复用 :class:`domain.ArgumentStatus`。提取即置 ``UNVERIFIED`` 起点，
      下游 verify/judge 推进至 credible/doubtful 等。
    - ``content``：提取的论据主张。``None`` = 该段无真实论据（调用方按
      ``content is not None`` 过滤出论据池）。
    - ``source_anchor``：原文逐字切片（anchor_repair 修），供下游溯源。
    """

    paragraph_id: str
    status: ArgumentStatus = ArgumentStatus.UNVERIFIED
    content: str | None = None
    source_anchor: str | None = None

    @property
    def has_evidence(self) -> bool:
        """该段是否提取出了真实论据（content 非空）。"""

        return bool(self.content)


class ParagraphEvidenceDecision(BaseModel):
    """LLM 结构化输出：单段落是否含真实论据 + 提取。"""

    has_evidence: bool = Field(
        description="该段是否含真实论据（具体数据/权威引源/具体事实/原文下位表述）"
    )
    content: str | None = Field(
        default=None,
        description="论据主张，一句、≤50 字。has_evidence=true 时必填",
    )
    text_anchor: str | None = Field(
        default=None,
        description="论据在本段原文里的出处片段，≤60 字、尽量照抄原文"
        "（代码会经 anchor_repair 修成逐字）。has_evidence=true 时必填",
    )

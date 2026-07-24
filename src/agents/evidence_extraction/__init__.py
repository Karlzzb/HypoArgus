"""单段落论据提取节点（evidence_extraction）。

与 argument_tree 并存的独立论据池：按段落广撒网提取真实论据，供 retrieval 检索、
judgment 裁决。详见 :mod:`agents.evidence_extraction.agent`。
"""

from .agent import dedup_evidence, extract_evidence_batch, extract_paragraph_evidence
from .contract import EvidenceExtraction, EvidenceItem, ParagraphEvidenceResult

__all__ = [
    "extract_paragraph_evidence",
    "extract_evidence_batch",
    "dedup_evidence",
    "EvidenceItem",
    "EvidenceExtraction",
    "ParagraphEvidenceResult",
]

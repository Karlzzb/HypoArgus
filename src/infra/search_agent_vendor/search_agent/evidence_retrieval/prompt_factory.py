"""Task-aware prompt templates for the shared ReAct Planner.

The four templates are semantic task templates, not four independent LLMs.
One Planner model receives the rendered task prompts and decides which
registered Function Tools to call for each task.
"""

from __future__ import annotations

from enum import StrEnum
from importlib.resources import files
from typing import Any

from .schemas import RetrievalTask


class PromptKind(StrEnum):
    OPPOSE = "oppose_prompt"
    ADVANCE = "advance_prompt"
    EXPAND = "expand_prompt"
    EVIDENCE = "evidence_prompt"


_PROMPT_FILES = {
    PromptKind.OPPOSE: "oppose_prompt_zh.txt",
    PromptKind.ADVANCE: "advance_prompt_zh.txt",
    PromptKind.EXPAND: "expand_prompt_zh.txt",
    PromptKind.EVIDENCE: "evidence_prompt_zh.txt",
}


class PromptFactory:
    """Select and render one of the four semantic task templates."""

    @classmethod
    def kind_for_task(cls, task: Any) -> PromptKind:
        relation = str(getattr(task, "relation_to_original", "") or "").lower()
        if relation == "oppose":
            return PromptKind.OPPOSE
        if relation == "advance":
            return PromptKind.ADVANCE
        if relation == "expand":
            return PromptKind.EXPAND
        return PromptKind.EVIDENCE

    @classmethod
    def template(cls, kind: PromptKind) -> str:
        filename = _PROMPT_FILES[kind]
        return (
            files("search_agent.evidence_retrieval")
            .joinpath("prompts", filename)
            .read_text(encoding="utf-8")
            .strip()
        )

    @classmethod
    def render(cls, task: RetrievalTask | Any) -> str:
        kind = cls.kind_for_task(task)
        judgment_mode = str(
            getattr(
                getattr(task, "judgment_mode", ""),
                "value",
                getattr(task, "judgment_mode", ""),
            )
            or ""
        )
        mode_instruction = (
            "本任务是建议论证：不要检索建议句的逐字复述；请围绕核心建议寻找能够证明"
            "必要性、行业趋势、课程/能力缺口或预期价值的可靠正文。政策归因、年份、地域"
            "和目的修饰语不是默认必填事实；只有核心建议明确依赖这些限定时才核验。"
            if judgment_mode == "RECOMMENDATION_RATIONALE"
            else "本任务是事实核验：主体、时间、地域、指标、单位和政策原文必须严格一致。"
        )
        return (
            f"{cls.template(kind)}\n\n"
            f"判断模式：{judgment_mode or 'FACT_VERIFICATION'}\n"
            f"模式要求：{mode_instruction}\n"
            f"核验项类型：{getattr(task, 'item_type', '')}\n"
            f"核验项关系：{getattr(task, 'relation_to_original', None) or '原文论据'}\n"
            f"裁决命题：{getattr(task, 'target_text', '')}\n"
            f"检索问题：{getattr(task, 'retrieval_query', None) or getattr(task, 'neutral_retrieval_query', None) or getattr(task, 'target_text', '')}\n"
            "契约：检索问题仅用于生成工具调用；Evidence Judge 必须判断裁决命题是否被证据支持或反驳。\n"
            f"必需槽位：{list(getattr(task, 'required_slots', []) or [])}\n"
            f"必须工具：{list(getattr(task, 'required_tools', []) or [])}"
        )

    @classmethod
    def render_for_planner(cls, tasks: list[Any]) -> list[dict[str, str]]:
        return [
            {
                "task_id": str(task.task_id),
                "prompt_kind": cls.kind_for_task(task).value,
                "prompt": cls.render(task),
            }
            for task in tasks
        ]


__all__ = ["PromptFactory", "PromptKind"]

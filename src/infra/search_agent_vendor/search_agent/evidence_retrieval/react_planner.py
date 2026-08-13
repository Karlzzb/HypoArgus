"""Shared ReAct Planner for WEB, KB and structured Function Tools.

The Planner is deliberately the only tool-selection LLM in the retrieval
kernel.  Structured scenarios are ordinary registered Function Tools; this
module never delegates scenario selection to a second LLM.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, ValidationError

from .prompt_factory import PromptFactory
from .structured.registry import StructuredToolDefinition

ToolFamily = Literal["WEB", "KB", "SQ"]


class WebSearchPlanArgs(BaseModel):
    query: str = Field(min_length=1)
    target_task_ids: list[str] = Field(min_length=1)


class KnowledgeSearchPlanArgs(BaseModel):
    query: str = Field(min_length=1)
    target_task_ids: list[str] = Field(min_length=1)
    knowledge_ids: list[str] = Field(default_factory=list)


@dataclass(slots=True)
class PlannerToolCall:
    tool_call_id: str
    tool_name: str
    tool_family: ToolFamily
    arguments: dict[str, Any]


@dataclass(slots=True)
class PlannerDecision:
    calls: list[PlannerToolCall] = field(default_factory=list)
    families_by_task: dict[str, set[ToolFamily]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    llm_called: bool = False
    # Provider usage is optional because not every OpenAI-compatible adapter
    # exposes usage metadata.  The flow uses it only for Langfuse diagnostics.
    usage: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    # These are repairs, not failures: the Planner response omitted a hard
    # required family and the deterministic repair added the missing call.
    required_tool_repairs: list[str] = field(default_factory=list)

    def add_call(self, call: PlannerToolCall) -> None:
        self.calls.append(call)
        targets = call.arguments.get("target_task_ids") or []
        for task_id in targets:
            self.families_by_task.setdefault(str(task_id), set()).add(call.tool_family)


def _family_for_tool(name: str, structured_names: set[str]) -> ToolFamily | None:
    if name in structured_names:
        return "SQ"
    if name == "react_web_search":
        return "WEB"
    if name == "react_kb_search":
        return "KB"
    return None


def _planning_tools(
    structured_registry: dict[str, StructuredToolDefinition],
) -> list[BaseTool]:
    async def _web_plan(**_: Any) -> dict[str, Any]:
        return {"status": "PLANNED"}

    async def _kb_plan(**_: Any) -> dict[str, Any]:
        return {"status": "PLANNED"}

    tools: list[BaseTool] = [
        StructuredTool.from_function(
            coroutine=_web_plan,
            name="react_web_search",
            description=(
                "规划网页检索。只负责生成 query 和 target_task_ids，"
                "实际网页检索由 Executor 执行。"
            ),
            args_schema=WebSearchPlanArgs,
        ),
        StructuredTool.from_function(
            coroutine=_kb_plan,
            name="react_kb_search",
            description=(
                "规划知识库检索。只负责生成 query、knowledge_ids 和 target_task_ids，"
                "实际知识库检索由 Executor 执行。"
            ),
            args_schema=KnowledgeSearchPlanArgs,
        ),
    ]
    tools.extend(
        definition.tool
        for definition in structured_registry.values()
        if definition.scenario_key != "no_structured_query"
    )
    return tools


class ReActPlanner:
    """Plan one ReAct iteration across all registered source families."""

    def __init__(
        self,
        model: Any | None,
        structured_registry: dict[str, StructuredToolDefinition],
        config: Any,
    ) -> None:
        self.model = model
        self.registry = structured_registry
        self.config = config
        self.structured_names = {
            definition.tool.name
            for definition in structured_registry.values()
            if definition.scenario_key != "no_structured_query"
        }
        self.tools = _planning_tools(structured_registry)
        self.by_name = {tool.name: tool for tool in self.tools}

    @staticmethod
    def _task_payload(tasks: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "task_id": task.task_id,
                "line_type": getattr(task.line_type, "value", task.line_type),
                "target_text": task.target_text,
                "required_slots": list(task.required_slots),
                "required_tools": list(getattr(task, "required_tools", []) or []),
                "judgment_mode": getattr(
                    getattr(task, "judgment_mode", None),
                    "value",
                    getattr(task, "judgment_mode", "FACT_VERIFICATION"),
                ),
                "prompt_kind": PromptFactory.kind_for_task(task).value,
            }
            for task in tasks
        ]

    def build_prompt(
        self,
        paragraph_text: str,
        tasks: list[Any],
        *,
        observations: list[dict[str, Any]] | None = None,
    ) -> str:
        task_prompts = PromptFactory.render_for_planner(tasks)
        incremental = any(
            str(row.get("status") or "") == "EVIDENCE_GAP"
            for row in (observations or [])
            if isinstance(row, dict)
        )
        return (
            "你是 react_search_agent 的唯一 Planner LLM。"
            "你必须直接选择已注册的 WEB、KB 或具体 SQ 场景 Function Tool，"
            "不得调用另一个结构化意图大模型。"
            "required_tools 是任务硬性要求，不是工具白名单；工具可用性只由已注册工具决定。"
            "如果 required_tools 包含 SQ，必须规划真实 SQ 场景。"
            "可以在同一轮并行调用多个工具；不要生成 SQL、表名、API 地址或未定义参数。"
            "WEB 查询必须围绕裁决命题的核心实体、关系和数值生成短查询，"
            "优先命中政府、高校、标准发布机构或原始报告；涉及政策、标准、专业代码等"
            "权威事实时，应加入发布机构名称或准确的 site: 官方域名限定，"
            "不得只复述整段命题，也不得优先检索文库、聚合站或个人博客。"
            "当任务核验职业名称、职业编码、职业分类或职业面向关系且任务中存在最小职业实体时，"
            "应同时规划 WEB 与已注册的 query_gb_esco_occupation_mapping 场景：WEB 用于核验"
            "中国官方职业信息，结构化结果用于补充国标职业定义及 ESCO 映射；不得宣称二者完全等同，"
            "也不得把整段表格作为 occupation_query。"
            f"本轮最多调用 {self.config.max_tool_calls_per_iteration} 个工具。"
            + (
                "这是增量补查轮：只围绕 Observation 中的 evidence_gap 和 missing_slots "
                "生成新的工具调用；不得重复相同 tool_name 与 arguments；不得重跑已充分任务。"
                if incremental
                else ""
            )
            + f"\n段落：{paragraph_text}"
            f"\n任务：{json.dumps(self._task_payload(tasks), ensure_ascii=False, separators=(',', ':'))}"
            f"\n任务 Prompt：{json.dumps(task_prompts, ensure_ascii=False, separators=(',', ':'))}"
            f"\n已有 Observation：{json.dumps(observations or [], ensure_ascii=False, separators=(',', ':'))}"
        )

    def _fallback(self, tasks: list[Any]) -> PlannerDecision:
        decision = PlannerDecision(warnings=["PLANNER_LLM_UNAVAILABLE"])
        task_ids = [str(task.task_id) for task in tasks]
        if not task_ids:
            return decision
        required = {
            family
            for task in tasks
            for family in (getattr(task, "required_tools", []) or [])
        }
        # Degraded mode keeps the legacy broad-source coverage for tasks that
        # have no explicit hard requirement.
        families: set[ToolFamily] = required or {"WEB", "KB"}
        if "WEB" in families:
            web_query = str(
                getattr(tasks[0], "retrieval_query", None)
                or getattr(tasks[0], "neutral_retrieval_query", None)
                or tasks[0].target_text
            ).strip()
            decision.add_call(
                PlannerToolCall(
                    tool_call_id=f"planner-fallback-{uuid.uuid4().hex}",
                    tool_name="react_web_search",
                    tool_family="WEB",
                    arguments={
                        "query": f"{web_query} 官方 原始来源",
                        "target_task_ids": task_ids,
                    },
                )
            )
        if "KB" in families:
            decision.add_call(
                PlannerToolCall(
                    tool_call_id=f"planner-fallback-{uuid.uuid4().hex}",
                    tool_name="react_kb_search",
                    tool_family="KB",
                    arguments={"query": str(tasks[0].target_text), "target_task_ids": task_ids},
                )
            )
        if "SQ" in families and self.registry:
            definitions = [
                definition
                for definition in self.registry.values()
                if definition.scenario_key != "no_structured_query"
            ]
            safe = next((definition for definition in definitions if definition.fallback_safe), None)
            if safe is not None:
                try:
                    arguments = safe.args_schema.model_validate(
                        {"target_task_ids": task_ids}
                    ).model_dump(exclude_none=True)
                    decision.add_call(
                        PlannerToolCall(
                            tool_call_id=f"planner-fallback-{uuid.uuid4().hex}",
                            tool_name=safe.tool.name,
                            tool_family="SQ",
                            arguments=arguments,
                        )
                    )
                except ValidationError:
                    decision.warnings.append("PLANNER_SQ_FALLBACK_INVALID")
        return decision

    @staticmethod
    def _required_by_task(tasks: list[Any]) -> dict[str, set[ToolFamily]]:
        """Return hard tool requirements keyed by task id.

        ``required_tools`` is an internal task contract, not a caller-facing
        allow-list.  A missing family must be repaired before the plan is
        executed; otherwise a Planner model can silently turn a required
        WEB/KB/SQ route into an optional one.
        """

        result: dict[str, set[ToolFamily]] = {}
        for task in tasks:
            task_id = str(getattr(task, "task_id", "") or "")
            families = {
                str(value).upper()
                for value in (getattr(task, "required_tools", []) or [])
                if str(value).upper() in {"WEB", "KB", "SQ"}
            }
            if task_id:
                result[task_id] = families
        return result

    def _fallback_for_family(
        self,
        family: ToolFamily,
        tasks: list[Any],
    ) -> PlannerToolCall | None:
        """Build one deterministic call for a missing required family."""

        fallback = self._fallback(tasks)
        for call in fallback.calls:
            if call.tool_family != family:
                continue
            target_ids = [str(getattr(task, "task_id", "")) for task in tasks]
            arguments = dict(call.arguments)
            arguments["target_task_ids"] = [value for value in target_ids if value]
            return PlannerToolCall(
                tool_call_id=f"planner-required-{family.lower()}-{uuid.uuid4().hex}",
                tool_name=call.tool_name,
                tool_family=call.tool_family,
                arguments=arguments,
            )
        return None

    def _repair_required_tools(
        self,
        decision: PlannerDecision,
        tasks: list[Any],
    ) -> PlannerDecision:
        """Guarantee hard-required tool families before execution.

        The model's call budget remains the default soft budget for optional
        calls.  Required calls take precedence: duplicate optional calls are
        removed first, and the budget is exceeded only when distinct required
        task coverage cannot fit in the configured limit.
        """

        required_by_task = self._required_by_task(tasks)
        if not required_by_task:
            return decision

        def call_targets(call: PlannerToolCall) -> set[str]:
            return {
                str(value)
                for value in (call.arguments.get("target_task_ids") or [])
                if str(value) in required_by_task
            }

        # Greedily retain only calls that add required coverage.  This removes
        # the common failure mode where four duplicate WEB calls consume the
        # entire Planner budget before KB/SQ can be repaired.
        covered: dict[ToolFamily, set[str]] = defaultdict(set)
        required_calls: list[PlannerToolCall] = []
        optional_calls: list[PlannerToolCall] = []
        for call in decision.calls:
            targets = call_targets(call)
            required_targets = {
                task_id
                for task_id in targets
                if call.tool_family in required_by_task.get(task_id, set())
            }
            new_targets = required_targets - covered[call.tool_family]
            if new_targets:
                required_calls.append(call)
                covered[call.tool_family].update(new_targets)
            else:
                optional_calls.append(call)

        required_families = {
            family
            for families in required_by_task.values()
            for family in families
        }
        missing_by_family: dict[ToolFamily, set[str]] = {
            family: {
                task_id
                for task_id, families in required_by_task.items()
                if family in families and task_id not in covered[family]
            }
            for family in required_families
        }

        for family, missing_task_ids in sorted(missing_by_family.items()):
            if not missing_task_ids:
                continue
            missing_tasks = [
                task for task in tasks if str(getattr(task, "task_id", "")) in missing_task_ids
            ]
            fallback = self._fallback_for_family(family, missing_tasks)
            if fallback is None:
                # This is a genuine unavailable-tool failure (for example no
                # healthy SQ scenario was registered), not a model omission.
                decision.warnings.append(
                    f"PLANNER_REQUIRED_TOOL_UNAVAILABLE:{family}"
                )
                continue
            required_calls.append(fallback)
            covered[family].update(missing_task_ids)
            decision.required_tool_repairs.append(
                f"{family}:{len(missing_task_ids)}"
            )

        # Required calls are never dropped.  Fill remaining capacity with the
        # original optional calls, preserving their order.
        max_calls = int(getattr(self.config, "max_tool_calls_per_iteration", 4))
        selected_calls = list(required_calls)
        selected_calls.extend(optional_calls[: max(0, max_calls - len(selected_calls))])
        decision.calls = selected_calls

        # Rebuild the task-family projection after pruning/repair.
        decision.families_by_task = {}
        for call in decision.calls:
            for task_id in call.arguments.get("target_task_ids") or []:
                decision.families_by_task.setdefault(str(task_id), set()).add(
                    call.tool_family
                )
        return decision

    async def plan(
        self,
        paragraph_text: str,
        tasks: list[Any],
        *,
        observations: list[dict[str, Any]] | None = None,
    ) -> PlannerDecision:
        if self.model is None or not hasattr(self.model, "bind_tools"):
            return self._fallback(tasks)
        bound = self.model.bind_tools(
            self.tools,
            parallel_tool_calls=True,
            tool_choice="auto",
        )
        response = await bound.ainvoke(
            self.build_prompt(paragraph_text, tasks, observations=observations)
        )
        decision = PlannerDecision(llm_called=True)
        response_metadata = getattr(response, "response_metadata", {}) or {}
        usage = getattr(response, "usage_metadata", None) or {}
        if not isinstance(usage, dict):
            usage = {}
        if not usage and isinstance(response_metadata, dict):
            candidate_usage = (
                response_metadata.get("token_usage")
                or response_metadata.get("usage")
                or {}
            )
            if isinstance(candidate_usage, dict):
                usage = dict(candidate_usage)
        decision.usage = dict(usage)
        if isinstance(response_metadata, dict):
            model_name = (
                response_metadata.get("model_name")
                or response_metadata.get("model")
            )
            if model_name:
                decision.model = str(model_name)
        raw_calls = list(getattr(response, "tool_calls", []) or [])
        task_ids = {str(task.task_id) for task in tasks}
        for index, raw in enumerate(raw_calls):
            name = str(raw.get("name") or "")
            family = _family_for_tool(name, self.structured_names)
            if family is None:
                decision.warnings.append(f"PLANNER_UNKNOWN_TOOL:{name}")
                continue
            arguments = dict(raw.get("args") or {})
            arguments.pop("tool_call_id", None)
            targets = [str(value) for value in arguments.get("target_task_ids") or []]
            if not targets:
                targets = sorted(task_ids)
                arguments["target_task_ids"] = targets
            if any(target not in task_ids for target in targets):
                decision.warnings.append(f"PLANNER_UNKNOWN_TASK:{name}")
                continue
            if family == "SQ":
                definition = self.by_name.get(name)
                if definition is None:
                    continue
                try:
                    arguments = definition.args_schema.model_validate(arguments).model_dump(
                        exclude_none=True
                    )
                except ValidationError:
                    decision.warnings.append(f"PLANNER_INVALID_ARGUMENT:{name}")
                    continue
            else:
                try:
                    schema = (
                        WebSearchPlanArgs
                        if family == "WEB"
                        else KnowledgeSearchPlanArgs
                    )
                    arguments = schema.model_validate(arguments).model_dump(exclude_none=True)
                except ValidationError:
                    decision.warnings.append(f"PLANNER_INVALID_ARGUMENT:{name}")
                    continue
            decision.add_call(
                PlannerToolCall(
                    tool_call_id=str(raw.get("id") or f"planner-call-{index + 1}"),
                    tool_name=name,
                    tool_family=family,
                    arguments=arguments,
                )
            )
            if len(decision.calls) >= self.config.max_tool_calls_per_iteration:
                decision.warnings.append("PLANNER_TOOL_CALL_CAP")
                break

        if not decision.calls:
            fallback = self._fallback(tasks)
            fallback.warnings.insert(0, "PLANNER_EMPTY_TOOL_PLAN")
            # Preserve the fact that the LLM was called even when it returned
            # no usable tool calls; the trace should not misclassify this as
            # an unavailable model.
            fallback.llm_called = decision.llm_called
            fallback.usage = decision.usage
            fallback.model = decision.model
            decision = fallback
        return self._repair_required_tools(decision, tasks)


__all__ = [
    "KnowledgeSearchPlanArgs",
    "PlannerDecision",
    "PlannerToolCall",
    "ReActPlanner",
    "ToolFamily",
    "WebSearchPlanArgs",
]

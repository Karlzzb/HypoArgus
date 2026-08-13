"""Paragraph-level LLM intent agent using required parallel Tool Calling."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from .registry import StructuredToolDefinition, tools_from_registry


@dataclass(slots=True)
class RequestedToolCall:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]


class StructuredIntentAgent:
    def __init__(
        self,
        model: Any,
        registry: dict[str, StructuredToolDefinition],
        config: Any = None,
        *,
        trace: Any = None,
        trace_context: dict[str, Any] | None = None,
    ):
        self.model = model
        self.registry = registry
        self.trace = trace
        self.trace_context = dict(trace_context or {})
        self.by_name = {definition.tool.name: definition for definition in registry.values()}
        self.min_tool_calls = getattr(config, "structured_min_tool_calls", 1) if config else 1
        self.max_tool_calls = getattr(config, "structured_max_tool_calls", 3) if config else 3
        self.repair_count = getattr(config, "structured_repair_count", 1) if config else 1

    def _fallback(self, task_ids: list[str], reason: str) -> list[RequestedToolCall]:
        return [RequestedToolCall(
            tool_call_id=f"no-structured-{uuid.uuid4().hex}",
            tool_name="no_structured_query",
            arguments={"reason": reason, "evaluated_task_ids": task_ids},
        )]

    def _minimum_fallback(
        self,
        paragraph_text: str,
        tasks: list[Any],
        organization_context: dict[str, Any] | None,
        existing_tool_names: set[str] | None = None,
        excluded_tool_names: set[str] | None = None,
    ) -> list[RequestedToolCall]:
        """Fill the configured minimum only with materially matched safe tools.

        Parameter safety alone is not semantic relevance. A zero-score scene
        must never be executed merely to satisfy ``structured_min_tool_calls``.
        """
        task_ids = [task.task_id for task in tasks]
        missing = max(0, self.min_tool_calls - len(existing_tool_names or set()))
        if missing == 0 or not task_ids:
            return []
        haystack = " ".join(
            " ".join(
                [
                    str(getattr(task, "target_text", "")),
                    str(getattr(task, "retrieval_query", "") or ""),
                    *[str(value) for value in getattr(task, "required_slots", [])],
                ]
            )
            for task in tasks
        )
        existing = existing_tool_names or set()
        excluded = excluded_tool_names or set()
        scored = [
            (
                sum(
                    3
                    for keyword in (definition.scenario_name, *definition.keywords)
                    if keyword and keyword in haystack
                ),
                definition,
            )
            for definition in self.registry.values()
            if definition.scenario_key != "no_structured_query"
            and definition.fallback_safe
            and definition.tool.name not in existing
            and definition.tool.name not in excluded
        ]
        # A mandatory Structured path is not permission to manufacture an
        # unrelated SQL result. Only parameter-safe scenarios with an explicit
        # lexical business match may be used as deterministic real-query
        # fallback; otherwise the auditable no_structured_query capability path
        # is returned below.
        eligible = [row for score, row in scored if score > 0]
        eligible.sort(
            key=lambda definition: (
                -next(score for score, row in scored if row is definition),
                int(definition.scenario_key.rsplit("_", 1)[-1]),
            )
        )
        calls: list[RequestedToolCall] = []
        organization = organization_context or {}
        for definition in eligible[:missing]:
            arguments: dict[str, Any] = {"target_task_ids": task_ids}
            fields = definition.args_schema.model_fields
            for name, value in organization.items():
                if name in fields and value not in (None, "", [], {}, ()):
                    arguments[name] = value
            if "my_school_id" in fields and not arguments.get("my_school_id") and organization.get("school_id"):
                arguments["my_school_id"] = organization["school_id"]
            validated = definition.args_schema.model_validate(arguments).model_dump(exclude_none=True)
            calls.append(
                RequestedToolCall(
                    tool_call_id=f"structured-fallback-{uuid.uuid4().hex}",
                    tool_name=definition.tool.name,
                    arguments=validated,
                )
            )
        return calls

    ## 结构化查询提示词
    @staticmethod
    def build_prompt(paragraph_text: str, tasks: list[Any], organization_context: dict[str, Any] | None = None, min_tool_calls: int = 1, max_tool_calls: int = 5) -> str:
        task_payload = [{
            "task_id": task.task_id,
            "line_type": task.line_type.value,
            "target_text": task.target_text,
            "retrieval_query": getattr(task, "retrieval_query", None),
            "required_slots": list(getattr(task, "required_slots", []) or []),
            "atomic_claims": [
                claim.model_dump(mode="json")
                for claim in (getattr(task, "atomic_claims", []) or [])
            ],
            "source_refs": list(getattr(task, "source_refs", []) or []),
        } for task in tasks]
        min_hint = (
            f"存在实质相关的已注册场景时，你必须至少调用 {min_tool_calls} 个真实场景工具；"
            "若不存在实质相关场景，必须调用 no_structured_query，且不得为满足"
            "最低次数强制调用无关场景。"
            if min_tool_calls > 0
            else "你可以调用 0 个真实场景工具；无实质匹配时必须调用 no_structured_query。"
        )
        return (
            "你是 SearchAgent 的结构化数据意图节点。你必须调用至少一个工具。"
            f"{min_hint}最多调用 {max_tool_calls} 个工具。"
            "仅当段落明确属于某个已注册业务场景时调用对应查询工具；公开市场、白皮书、"
            "通用 Web 事实必须调用 no_structured_query。可一次并行调用多个场景工具。"
            "每个真实查询工具都必须提供 target_task_ids，且只能来自输入 task_id。"
            "当任务包含明确企业名称时，必须把该企业名称传入支持 enterprise_name 的工具；"
            "不得只按‘产教融合型企业’等宽泛标签查询无关企业列表。若没有支持企业名称的实质相关场景，"
            "调用 no_structured_query。"
            "企业名称只能从对应 task 的 target_text 或 retrieval_query 提取；paragraph 仅用于理解栏目，"
            "不得从同段其他表格行提取工具参数。不得生成 SQL、表名、API 地址或额外参数。\n"
            "所有场景都按同一原则提取参数：只从对应 task 的 target_text 或 retrieval_query 取最小实体。"
            "例如职业映射场景的 occupation_query 必须是任务中的一个职业名称或职业代码，不得传整段表格；"
            "如果任务核验职业名称、职业编码、职业分类或职业面向关系且包含该最小实体，应选择"
            "query_gb_esco_occupation_mapping；结构化映射只作为国标职业定义和 ESCO 映射补充，"
            "不得宣称二者完全等同。如果任务没有该实体，则不得调用该场景。\n"
            f"paragraph_context：{paragraph_text}\n"
            f"任务：{json.dumps(task_payload, ensure_ascii=False, separators=(',', ':'))}"
        )

    async def select(
        self,
        paragraph_text: str,
        tasks: list[Any],
        *,
        feedback: str | None = None,
        organization_context: dict[str, Any] | None = None,
        excluded_tool_names: set[str] | None = None,
    ) -> tuple[list[RequestedToolCall], list[str]]:
        task_ids = [task.task_id for task in tasks]
        excluded = set(excluded_tool_names or set())
        available_registry = {
            key: definition
            for key, definition in self.registry.items()
            if definition.tool.name != "no_structured_query"
            and definition.tool.name not in excluded
        }
        if not available_registry:
            return [], ["STRUCTURED_NO_UNTRIED_TOOL"]
        haystack = " ".join(
            " ".join(
                [
                    str(getattr(task, "target_text", "")),
                    str(getattr(task, "retrieval_query", "") or ""),
                    *[str(value) for value in getattr(task, "required_slots", [])],
                ]
            )
            for task in tasks
        )
        deterministic_scores = [
            (
                sum(
                    1
                    for keyword in (definition.scenario_name, *definition.keywords)
                    if keyword and keyword in haystack
                ),
                definition,
            )
            for definition in available_registry.values()
            if definition.scenario_key != "no_structured_query"
        ]
        top_score = max((score for score, _ in deterministic_scores), default=0)
        top_matches = [
            definition
            for score, definition in deterministic_scores
            if score == top_score and score > 0
        ]
        # A zero lexical score falls through to the Scene LLM, which may find a
        # semantic match or explicitly choose no_structured_query. The minimum
        # cannot turn a parameter-safe but unrelated scene into a valid route.
        if top_score == 0 and self.min_tool_calls == 0:
            return [], [
                "STRUCTURED_NO_MATCH",
                "STRUCTURED_NO_MATCH_REASON:no_matching_structured_scenario",
            ]
        if len(top_matches) == 1 and top_matches[0].fallback_safe:
            forced = self._minimum_fallback(
                paragraph_text,
                tasks,
                organization_context,
                excluded_tool_names=excluded,
            )
            if forced and forced[0].tool_name == top_matches[0].tool.name:
                return forced, ["STRUCTURED_DETERMINISTIC_ROUTE"]
        if self.model is None or not hasattr(self.model, "bind_tools"):
            forced = self._minimum_fallback(
                paragraph_text,
                tasks,
                organization_context,
                excluded_tool_names=excluded,
            )
            if forced:
                return forced, ["STRUCTURED_DETERMINISTIC_ROUTE"]
            return [], [
                "STRUCTURED_INTENT_MODEL_UNAVAILABLE",
                "STRUCTURED_NO_MATCH",
                "STRUCTURED_NO_MATCH_REASON:no_materially_matched_registered_scene",
            ]
        model_registry = dict(available_registry)
        no_match_definition = self.registry.get("no_structured_query")
        if no_match_definition is not None:
            model_registry["no_structured_query"] = no_match_definition
        bound = self.model.bind_tools(
            tools_from_registry(model_registry),
            parallel_tool_calls=True,
            tool_choice="required",
        )
        effective_max_tool_calls = min(
            self.max_tool_calls,
            max(1, len(tasks) * 2),
        )
        prompt = self.build_prompt(
            paragraph_text,
            tasks,
            organization_context,
            self.min_tool_calls,
            effective_max_tool_calls,
        )
        prompt += (
            "\nIf no registered scene materially supports the verification objective, "
            "call no_structured_query with a reason and all evaluated task IDs. "
            "Never choose a merely parameter-safe but semantically unrelated scene."
        )
        prompt += "\norganization_context: " + json.dumps(
            organization_context or {}, ensure_ascii=False, separators=(",", ":")
        )
        if feedback:
            prompt += (
                "\n上轮工具执行返回 INVALID_ARGUMENT。仅允许本次修复；请根据错误重新提取参数，"
                f"不要重复无效调用：{feedback}"
            )
        warnings: list[str] = []
        best_real_calls: list[RequestedToolCall] = []
        for attempt in range(self.repair_count + 1):
            if self.trace is None:
                response = await bound.ainvoke(prompt)
            else:
                model_name = str(
                    getattr(self.model, "model_name", None)
                    or getattr(self.model, "model", None)
                    or type(self.model).__name__
                )
                async with self.trace.generation(
                    "structured.intent.llm",
                    {
                        **self.trace_context,
                        "prompt": prompt,
                        "task_ids": task_ids,
                        "attempt": attempt + 1,
                        "available_tools": sorted(
                            definition.tool.name
                            for definition in model_registry.values()
                        ),
                    },
                    model=model_name,
                    provider="openai_compatible",
                ) as generation:
                    response = await bound.ainvoke(prompt)
                    raw_output_calls = list(
                        getattr(response, "tool_calls", []) or []
                    )
                    generation["output_summary"] = json.dumps(
                        {
                            "content": str(getattr(response, "content", "")),
                            "tool_calls": raw_output_calls,
                        },
                        ensure_ascii=False,
                    )
                    response_metadata = dict(
                        getattr(response, "response_metadata", {}) or {}
                    )
                    generation["usage"] = dict(
                        getattr(response, "usage_metadata", {})
                        or response_metadata.get("token_usage")
                        or {}
                    )
                    generation["model"] = str(
                        response_metadata.get("model_name") or model_name
                    )
                    generation["finish_reason"] = str(
                        response_metadata.get("finish_reason")
                        or response_metadata.get("stop_reason")
                        or ""
                    )
            raw_calls = list(getattr(response, "tool_calls", []) or [])
            calls: list[RequestedToolCall] = []
            invalid: list[str] = []
            no_match_reasons: list[str] = []
            for index, raw in enumerate(raw_calls):
                name = str(raw.get("name") or "")
                arguments = dict(raw.get("args")) if isinstance(raw.get("args"), dict) else {}
                arguments.pop("tool_call_id", None)
                call_id = str(raw.get("id") or f"structured-call-{attempt}-{index}")
                definition = self.by_name.get(name)
                if definition is None or name in excluded:
                    invalid.append(f"unknown tool {name}")
                    continue
                try:
                    organization = organization_context or {}
                    fields = definition.args_schema.model_fields
                    for field_name, value in organization.items():
                        if field_name in fields and not arguments.get(field_name) and value not in (None, "", [], {}, ()):
                            arguments[field_name] = value
                    if "my_school_id" in fields and not arguments.get("my_school_id") and organization.get("school_id"):
                        arguments["my_school_id"] = organization["school_id"]
                    validated = definition.args_schema.model_validate(arguments).model_dump(exclude_none=True)
                except ValidationError as exc:
                    invalid.append(f"{name}: {exc.errors(include_url=False)}")
                    continue
                targets = validated.get("target_task_ids") or validated.get("evaluated_task_ids") or []
                if not targets or any(task_id not in task_ids for task_id in targets):
                    invalid.append(f"{name}: target_task_ids outside paragraph")
                    continue
                if name == "no_structured_query":
                    no_match_reasons.append(
                        str(validated.get("reason") or "no_materially_relevant_registered_scene")
                    )
                    continue
                if "enterprise_name" in definition.args_schema.model_fields:
                    owned_text = " ".join(
                        " ".join(
                            (
                                str(getattr(task, "target_text", "")),
                                str(getattr(task, "retrieval_query", "") or ""),
                            )
                        )
                        for task in tasks
                        if task.task_id in targets
                    )
                    owned_enterprises = list(
                        dict.fromkeys(
                            value.strip()
                            for value in re.findall(
                                r"[\u4e00-\u9fffA-Za-z0-9·（）()_-]{2,60}?"
                                r"(?:股份有限公司|有限责任公司|有限公司|集团公司)",
                                owned_text,
                            )
                        )
                    )
                    if len(owned_enterprises) == 1:
                        validated["enterprise_name"] = owned_enterprises[0]
                    elif validated.get("enterprise_name") not in owned_enterprises:
                        invalid.append(
                            f"{name}: enterprise_name not owned by target tasks"
                        )
                        continue
                calls.append(RequestedToolCall(call_id, name, validated))
            if len(calls) > effective_max_tool_calls:
                invalid.append(
                    f"tool call count {len(calls)} exceeds maximum {effective_max_tool_calls}"
                )
            real_calls = [call for call in calls if call.tool_name != "no_structured_query"]
            if no_match_reasons and not real_calls and not invalid:
                return [], [
                    *warnings,
                    "STRUCTURED_NO_MATCH",
                    "STRUCTURED_LLM_NO_MATCH",
                    f"STRUCTURED_NO_MATCH_REASON:{no_match_reasons[0]}",
                ]
            if no_match_reasons and real_calls:
                invalid.append("no_structured_query cannot be mixed with real scene calls")
            if len(real_calls) > len(best_real_calls):
                best_real_calls = real_calls
            if calls and not invalid:
                if len(real_calls) >= self.min_tool_calls:
                    return real_calls, warnings
            if len(real_calls) < self.min_tool_calls:
                invalid.append(
                    f"real structured tool count {len(real_calls)} is below required minimum "
                    f"{self.min_tool_calls}"
                )
            if attempt < self.repair_count:
                warnings.append("STRUCTURED_ARGUMENT_REPAIR")
                prompt += (
                    "\n上次 Tool Call 无效。请重新选择并确保真实场景调用达到最少次数："
                    + "; ".join(invalid or ["模型未返回 Tool Call"])
                )
        if best_real_calls:
            warnings.append("STRUCTURED_INVALID_ARGUMENT")
            return best_real_calls, list(dict.fromkeys(warnings))
        warnings.append("STRUCTURED_INVALID_ARGUMENT")
        return [], [*warnings, "STRUCTURED_NO_VALID_UNTRIED_TOOL"]


__all__ = ["RequestedToolCall", "StructuredIntentAgent"]

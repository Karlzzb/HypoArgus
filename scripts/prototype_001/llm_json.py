"""LLM JSON 应答解析（移植自 HypoArgus-Writer ``src/llm/llm_json.py``）。

把「只输出 JSON」的解析与顶层类型校验收敛到一处，应答不合法时把原始应答与解析
错误作为纠错反馈追加进对话并有界重试（共 ``_MAX_ATTEMPTS`` 次）。这里适配
langchain ``BaseChatModel``：``chat.invoke([SystemMessage, HumanMessage])`` 返回
``AIMessage``，取 ``.content`` 文本再解析。

thinking 旋钮：调用方传一个已 ``bind(extra_body=...)`` 过的 chat（或未 bind 的裸
chat），本模块不关心；由此 thinking-off / thinking-on 两档共用同一条调用路径。
"""

from __future__ import annotations

import json
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

JSON_ONLY_RULE = "严格约束：只输出 JSON，不要输出任何多余文字、解释或代码围栏。"

# 应答不合法时的有界重试上限（含首次尝试的总次数）。
_MAX_ATTEMPTS = 3


def parse_json(raw: str, step: str) -> Any:
    """剥掉围栏等噪音，从首个 JSON 起始符解析；失败抛含步骤名的 ValueError。

    LLM 常在长文本字段里输出未转义的换行、制表等控制字符，严格模式会整体拒收，
    故用 ``strict=False`` 容忍字符串值内的控制字符（与参考实现一致）。
    """
    for index, char in enumerate(raw):
        if char in "[{":
            try:
                value, _ = json.JSONDecoder(strict=False).raw_decode(raw[index:])
            except json.JSONDecodeError as exc:
                raise ValueError(f"步骤「{step}」的 LLM 应答不是合法 JSON：{exc}") from None
            return value
    raise ValueError(f"步骤「{step}」的 LLM 应答中找不到 JSON：{raw[:200]!r}")


def normalize_payload_array(payload: Any, item_key: str, step: str) -> list[Any]:
    """把 LLM 应答归一化为条目列表。

    要求顶层数组；模型偶发把数组包进对象（如 ``{"results": [...]}``）或直接返回
    单个条目对象，兼容这两种偏差：顶层是数组原样返回；顶层是含判别键 ``item_key``
    的单条目对象包成单元素列表；顶层对象恰含一个数组值取该数组；其余抛错。
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if isinstance(payload.get(item_key), str):
            return [payload]
        list_values = [value for value in payload.values() if isinstance(value, list)]
        if len(list_values) == 1:
            return list_values[0]
    raise ValueError(
        f"步骤「{step}」的 LLM 应答无法归一化为条目数组："
        f"{json.dumps(payload, ensure_ascii=False)[:200]}"
    )


def _content(message: Any) -> str:
    """从 langchain 消息对象取文本 content（兼容 str / list block）。"""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content)


def invoke_json(
    chat: BaseChatModel,
    step: str,
    system: str,
    user: str,
    expect: type | tuple[type, ...],
    *,
    item_key: str = "text",
    max_attempts: int = _MAX_ATTEMPTS,
    timeout_log: bool = False,
) -> Any:
    """执行一次 LLM 调用并解析 JSON，同时校验顶层类型。

    应答不合法时把原始应答与解析错误作为纠错反馈追加进对话并有界重试
    （共 ``max_attempts`` 次尝试），仍失败才抛错——避免长链路因单次应答瑕疵整体失败。
    """
    messages: list[Any] = [
        SystemMessage(content=system),
        HumanMessage(content=user),
    ]
    last_error: ValueError | None = None
    for attempt in range(1, max_attempts + 1):
        if timeout_log:
            t0 = time.perf_counter()
        response = chat.invoke(messages)
        raw = _content(response)
        if timeout_log:
            print(
                f"[prototype_001] step={step} attempt={attempt}"
                f" dur={time.perf_counter() - t0:.1f}s out_chars={len(raw)}",
                flush=True,
            )
        try:
            payload = parse_json(raw, step)
            normalized = (
                payload
                if isinstance(payload, expect)
                else None
            )
            if normalized is None and expect is list:
                # 容错：顶层不是数组但可归一化（如对象包数组）。
                try:
                    normalized = normalize_payload_array(payload, item_key, step)
                except ValueError as exc:
                    raise ValueError(
                        f"步骤「{step}」的 LLM 应答顶层必须是 JSON 数组，实际应答：{raw[:200]!r}"
                    ) from exc
            if normalized is None and expect is dict:
                raise ValueError(
                    f"步骤「{step}」的 LLM 应答顶层必须是 JSON 对象，实际应答：{raw[:200]!r}"
                )
            return normalized
        except ValueError as exc:
            last_error = exc
            messages = messages[:2] + [
                AIMessage(content=raw),
                HumanMessage(
                    content=(
                        f"你上一次的应答不合法：{exc}\n"
                        f"请修正后重新输出完整应答。{JSON_ONLY_RULE}"
                    )
                ),
            ]
    assert last_error is not None
    raise last_error

"""E2E 确定性 LLM fake（T-07）——一个可流式的 ``BaseChatModel``。

真实 Qwen（``ChatOpenAI``）经 ``with_structured_output(...).invoke()`` 调用；本 fake 在
``with_structured_output`` 里把传入 schema 的**默认 JSON** 按 ``chunk_size`` 字符分块
``_stream``/``_astream``，使 ``astream_events(version="v2")`` 产 ``on_chat_model_stream``
→ 翻译层产 ``llm_thinking``（前端实时 CoT 数据源），同时 ``with_structured_output`` 末尾
把整段 JSON 解析回 schema 实例，故语义结果与离线 ``Fake*``（空 proposals → 全段 background
影子 → 终稿逐字节原文）一致——完整 HITL 流程 + 流式 token，但无网络 / 无 token 消耗、确定性。

分块而非逐字符：真实 LLM 以 token（数字符）为单位流式，逐字符是 N× 的事件放大，
令 E2E 在等量语义下被 WS/reducer 事件量拖慢（无 sleep，纯 ``astream_events`` 开销）。
``chunk_size`` 足够大以省事件、仍足够小以令每个 LLM 调用产出 ≥1 个 ``on_chat_model_stream``
事件（流式路径被覆盖、``.cot-raw-text`` 在运行中变非空）。可经
``HYPOARGUS_E2E_FAKE_CHUNK`` 覆盖（0 或 1 = 逐字符，回归旧行为）。

设计为「一实例多用」：``with_structured_output(schema)`` 内按 schema 默认 JSON 派生子实例，
故同一 ``StreamingFakeChat`` 可注入四条 Qwen*LlmClient seam。
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

__all__ = [
    "StreamingFakeChat",
    "set_canned_override",
]


# S7 E2E 夹具：按 schema 类型注册 canned JSON 覆盖默认实例。
# 让确定性后端对个别 seam（如 rewrite 的 RewriteDraftEnvelope）吐非空 payload，
# 令前端从 node_end.output 派生出非空子节点（citation/argument/paragraph）。
# 仅 E2E 用、不改真实后端事件契约；子节点仍由前端纯派生。
_CANNED_OVERRIDES: dict[type[BaseModel], str] = {}


def set_canned_override(schema: type[BaseModel], json_str: str) -> None:
    """注册某 schema 的 canned JSON（覆盖其默认实例）。"""

    _CANNED_OVERRIDES[schema] = json_str


def _chunk_size_from_env() -> int:
    """读 ``HYPOARGUS_E2E_FAKE_CHUNK``；0/1 = 逐字符（旧行为），默认 32。"""

    raw = os.environ.get("HYPOARGUS_E2E_FAKE_CHUNK", "")
    if not raw:
        return 32
    try:
        v = int(raw)
    except ValueError:
        return 32
    return v if v >= 1 else 1


class StreamingFakeChat(BaseChatModel):
    """按 ``chunk_size`` 字符分块流式吐出 ``canned`` JSON 的确定性 chat 模型。"""

    canned: str = ""
    # 0/1 = 逐字符（旧行为）；>1 = 每块 N 字符（默认 32，经 env 覆盖）。
    chunk_size: int = 32

    def _llm_type(self) -> str:
        return "streaming-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.canned))])

    def _iter_chunks(self) -> Iterator[ChatGenerationChunk]:
        # 0/1 退化为逐字符，保留旧行为用于回归对照（HYPOARGUS_E2E_FAKE_CHUNK=1）。
        step = self.chunk_size if self.chunk_size >= 1 else 1
        for i in range(0, len(self.canned), step):
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=self.canned[i : i + step])
            )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        yield from self._iter_chunks()

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        for chunk in self._iter_chunks():
            yield chunk

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> Any:
        """返回 ``子模型 | 解析``：子模型流式吐该 schema 的默认 JSON，末尾解析回实例。

        S7：若该 schema 已注册 canned 覆盖（``set_canned_override``），流式吐覆盖 JSON，
        令个别 seam 产出非空 payload 供前端派生子节点；否则吐 schema 默认实例（原行为）。
        """

        del kwargs
        canned = _CANNED_OVERRIDES.get(schema, schema().model_dump_json())
        sub = StreamingFakeChat(canned=canned, chunk_size=_chunk_size_from_env())

        def _parse(msg: Any) -> BaseModel:
            content = msg.content if isinstance(msg, BaseMessage) else str(msg)
            return schema.model_validate_json(content)

        return sub | RunnableLambda(_parse)

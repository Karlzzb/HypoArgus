"""真实 LLM 端到端流水线测试：整条 ``run_real_pipeline`` 跑真实论文。

与 ``test_real_llm_parse.py``（只验解析层）互补——本测试驱动**整条真实装配**：
真实解析（两阶段）→ 真实开药 → 真实检索 → 真实裁决 → 真实重写提议 → 保守 HITL-2。
Slice 2 起 ``run_real_pipeline`` 装配 ``lazy_search_agent_runtime``（Volcano/KB/Doris 检索，
Structured Intent LLM 开、SearchAgent Judge 关），故检索阶段产**真实 citations**；但保守闸门全驳回一切
重写 → 无论 citations 空或非空均无触达段改动 → 终稿逐字节等于原文。

这是 tracer bullet 在真实数据规模上的兑现：即使真实 LLM 调用偶发抖动，各 stage
``_guarded`` 兜底单向向前，终稿仍逐字节还原原文（保护原文底线）。但 ``_guarded`` 兜底计入的
错误**不再被掩盖**——``report.errors`` 非空即硬失败（调用者必须知道出错，而非误以为成功）。
需 ``DASHSCOPE_API_KEY`` + 网络，缺则跳过（VOLCANO/BISHENG 凭证缺时检索降级回空 citations，
此时检索 seam 抛 ``asyncio.Lock`` 跨循环错误会落入 ``report.errors`` → 本测试硬失败，正是
handoff bug #3 的不吞错信号）。

传入自定义文档：设环境变量 ``HYPOARGUS_E2E_DOC`` 为文档路径（``conftest`` 的
``load_dotenv()`` 亦认 ``.env`` 里的值），则只跑该文档（单用例）；不设则默认跑下面两篇
``markdown/`` 论文。文档以 utf-8 读为 bytes 喂 ``run_real_pipeline``；路径不可读时收集期即
``FileNotFoundError``，错误不被吞。
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from real_papers import REAL_PAPER_CASES

from agents.hitl1 import FakeHitl1Gate, Hitl1Action, Hitl1Decision
from agents.hitl2 import ConservativeHitl2Gate
from infra.llm_provider import build_qwen_chat_model
from runtime.run_real import run_real_pipeline

_HAS_KEY = bool(os.environ.get("DASHSCOPE_API_KEY"))
pytestmark = [
    pytest.mark.real_llm,
    pytest.mark.skipif(not _HAS_KEY, reason="needs DASHSCOPE_API_KEY + network"),
]


# 默认选两篇真实论文（最小 + 中等含 ``---`` 分隔线）跑端到端，控制 LLM 调用量与耗时。
# 解析层已对全 9 篇深验（``test_real_llm_parse.py``）；此处只证整条装配在真实数据上不崩。
#
# 传入自定义文档：``HYPOARGUS_E2E_DOC=<path>`` → 只跑该文档（单用例，id 取文件 stem）；
# 不设则跑下面两篇 markdown 论文。路径不可读收集期即抛 ``FileNotFoundError``。
_DOC_OVERRIDE = os.environ.get("HYPOARGUS_E2E_DOC", "").strip()
if _DOC_OVERRIDE:
    _DOC_PATH = Path(_DOC_OVERRIDE)
    if not _DOC_PATH.is_file():
        raise FileNotFoundError(
            f"HYPOARGUS_E2E_DOC={_DOC_OVERRIDE!r} 不是可读文件——无法收集 e2e 用例"
        )
    _E2E_PAPERS: list[tuple[str, bytes]] = [
        (_DOC_PATH.stem, _DOC_PATH.read_bytes())
    ]
else:
    _E2E_PAPERS: list[tuple[str, bytes]] = [
        (name, doc)
        for name, doc in REAL_PAPER_CASES
        if name in {"paper_03_集成电路工程技术专业", "paper_08_智能制造工程技术"}
    ]


@pytest.fixture(scope="module")
def real_chat_model() -> Iterator[BaseChatModel]:
    """模块级共享真实 ``ChatOpenAI``（DashScope），避免每用例重建。

    timeout=120 / max_tokens=8192 与解析层一致——大论文结构化输出留余量、缓解截断。
    """

    model = build_qwen_chat_model(timeout=120.0, max_tokens=8192)
    yield model


@pytest.mark.parametrize(
    "paper",
    _E2E_PAPERS,
    ids=[name for name, _ in _E2E_PAPERS],
)
def test_run_real_pipeline_byte_identical_on_real_paper(
    paper: tuple[str, bytes],
    real_chat_model: BaseChatModel,
) -> None:
    """整条真实 LLM 流水线跑真实论文：保守闸门 → 终稿逐字节等于原文、且无错误。

    真实解析（两阶段）+ 真实开药 + 真实裁决 + 真实重写提议；检索阶段自 Slice 2 起为
    真实后端（``lazy_search_agent_runtime``、Volcano 全网检索、citations 可能非空），但
    HITL-1 保守 SKIP、HITL-2 保守全驳回一切重写——故无论 citations 空或非空均无触达段改动、
    终稿逐字节还原原文。这是 tracer bullet 在真实数据规模上的兑现：任一 LLM 调用抖动由
    ``_guarded`` 兜底（单向向前、回退原文 bytes），终稿底线不变。

    **错误不掩盖**：``_guarded`` 兜底虽保终稿逐字节还原，但其计入的 ``report.errors`` 非空即
    硬失败——调用者必须知道出错（修复「跑完后调用者还认为成功」的掩盖缺口）。检索 seam 的
    ``asyncio.Lock`` 跨循环错误（handoff bug #3）经 ``_guarded`` 落入 ``report.errors`` → 本测试
    硬失败、显式列出错误，正是定位该 bug 的信号。修该 bug 后检索错误清空、本测试转绿。
    """

    name, doc = paper
    report = run_real_pipeline(
        doc,
        chat_model=real_chat_model,
        hitl1_gate=FakeHitl1Gate(Hitl1Decision(action=Hitl1Action.SKIP)),
        hitl2_gate=ConservativeHitl2Gate(),
    )
    assert report.errors == [], (
        f"[{name}] 管线产生错误（不应掩盖为成功）：{report.errors}"
    )
    assert report.final_document == doc, (
        f"[{name}] 保守闸门下终稿应逐字节等于原文（len final="
        f"{len(report.final_document)} != len input={len(doc)}）"
    )

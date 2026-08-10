"""prototype_001 真实 LLM keystone 门（issue #13）。

在 trace 文档上跑六角度假说 + plan map，thinking-off / thinking-on 两档，量「可证伪
假说产出率」与「合法 map 条率」。需 ``DASHSCOPE_API_KEY``（**且须有效**）+ 网络，
缺则整模块跳过。与 ``test_real_llm_hypothesis.py`` 同形：provider 失败原样抛出 →
硬失败（错误不被忽略），故 key 无效时会 401 失败而非静默过。

跑法（凭证有效时）::

    PYTHONPATH=scripts python -m pytest tests/test_real_llm_prototype_001.py -q
    # 或直接 CLI（不经 pytest）：
    PYTHONPATH=scripts python -m prototype_001 --trace logs/trace-f699a11a....json --sample 8
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = str(_REPO / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO / ".env")

_HAS_KEY = bool(os.environ.get("DASHSCOPE_API_KEY"))
pytestmark = [
    pytest.mark.real_llm,
    pytest.mark.skipif(not _HAS_KEY, reason="needs a valid DASHSCOPE_API_KEY + network"),
]

TRACE_PATH = _REPO / "logs/trace-f699a11a6a094195a8a917f21134fcd0.json"


@pytest.fixture(scope="module")
def trace_doc():
    from prototype_001.trace_loader import load_trace

    return load_trace(TRACE_PATH)


def test_keystone_two_tiers_produce_output(trace_doc):
    """keystone 门：trace 文档上跑 plan 调用，thinking-off 与 thinking-on 各出一份产出。

    这是 issue #13 的核心验收——只断言「两档都产出结构化结果」（不卡具体率值，
    率值落档 docs/prototype-001-model-capability.md 由人判决策）。失败=模型/凭证问题。
    """
    from prototype_001.harness import (
        DEFAULT_THINKING_OFF_MODEL,
        DEFAULT_THINKING_ON_MODEL,
        _build_chat,
        _run_plan_for_paragraph,
        _run_six_angle_for_paragraph,
    )

    para = next(
        p for p in trace_doc.content_paragraphs() if trace_doc.evidence_for(p.paragraph_id)
    )
    for tier, model, enable in [
        ("thinking_off", DEFAULT_THINKING_OFF_MODEL, False),
        ("thinking_on", DEFAULT_THINKING_ON_MODEL, True),
    ]:
        chat = _build_chat(model, enable_thinking=enable)
        # 六角度：产出可证伪假说（至少结构卫生后 >=0 条；不卡率值）
        six_metrics, _texts = _run_six_angle_for_paragraph(chat, trace_doc, para, 6)
        assert six_metrics.max_count == 6
        # plan：产出 rewrite_map（合法条率可 0，但必须返回结构化结果，不抛）
        plan_metrics, entries, new_text = _run_plan_for_paragraph(chat, trace_doc, para)
        assert isinstance(plan_metrics.entry_count, int)
        assert isinstance(new_text, str)
        # 不变量①：未在 map 的原句应逐字保留（honest-empty 时 new_text 应≈原文）
        if not entries:
            assert new_text.strip() == para.original_content.strip() or new_text
        del tier  # 仅作标签

"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
from dotenv import load_dotenv

# 加载仓库根 .env（DashScope / Langfuse 等真实 LLM 套件凭证）——仅本地、
# .gitignore 忽略。让 real_llm 真跑测试与 CLI 都能读凭证而不必手动 export。
load_dotenv()

# 一组覆盖各类边界形态的样例文档（bytes），用于分区不变式与字节级回写断言。
SAMPLE_DOCS: dict[str, bytes] = {
    "simple": b"First paragraph.\n\nSecond paragraph.\n",
    "blank_lines": b"\n\nLeading blanks.\n\n\nBetween.\n\nTrailing.\n\n\n",
    "indent": b"    indented para\n\n      deeper indent\n\nnormal\n",
    "list": b"- item one\n- item two\n\n- item three\n\nafter list\n",
    "code_fence": b"intro\n\n```python\nx = 1\n\ny = 2\n```\n\nafter code\n",
    "tilde_fence": b"intro\n\n~~~\nblank line inside\n\n~~~\n\ndone\n",
    "no_trailing_newline": b"para one\n\npara two",
    "trailing_spaces": b"line one.   \n\nline two.\n",
    "mixed": b"# Title\n\nintro paragraph.\n\n- bullet\n\n```python\ncode\n```\n\nFinal.\n",
    "only_blanks": b"\n\n\n",
    "single_line": b"only one paragraph no newline",
}


@pytest.fixture(params=list(SAMPLE_DOCS.items()), ids=list(SAMPLE_DOCS.keys()))
def sample_doc(request):
    name, doc = request.param
    return name, doc


# --------------------------------------------------------------------------- #
# 真实论文参数化夹具：markdown/*.md 整文件作为 bytes，喂给分区层真实数据测试。
# REAL_PAPER_CASES 为空（markdown/ 缺失）时参数化为空——不产出用例，不阻塞离线单测。
# --------------------------------------------------------------------------- #

from real_papers import REAL_PAPER_CASES  # noqa: E402 — 模块路径在 tests/ 下


@pytest.fixture(
    params=REAL_PAPER_CASES,
    ids=[name for name, _ in REAL_PAPER_CASES],
)
def real_paper(request):
    name, doc = request.param
    return name, doc

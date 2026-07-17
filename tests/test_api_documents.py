"""``GET /api/agent/documents`` 与 ``GET /api/agent/documents/{id}`` 只读端点单测（S1·PRD §4.9）。

验列表/详情行为：列 ``*.md``（过滤 ``.pytest_cache`` / ``_content_list.json`` 等非 md 杂质）、
按文件名稳定排序、``id`` 形如 ``paper_NN_<slug>``、``size`` / 首行 ``preview``；按 id 取内容、
未知 id → ``404 NOT_FOUND``。用 ``tmp_path`` 驱动，不依赖本机 ``markdown/`` 夹具目录。
"""

from __future__ import annotations

from pathlib import Path

import httpx

from api_layer.app import create_app
from api_layer.run import RunService, RunServiceConfig
from api_layer.session_cache import InMemorySessionCache
from runtime.orchestrator import Orchestrator

_DOC_A = "第一篇首行\n第二行\n"
_DOC_B = "第二篇正文\n"


def _service() -> RunService:
    return RunService(
        Orchestrator(),
        InMemorySessionCache(),
        config=RunServiceConfig(),
    )


def _client(doc_dir: Path) -> httpx.AsyncClient:
    app = create_app(_service(), documents_dir=doc_dir)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_list_documents(tmp_path: Path) -> None:
    # 真文档（两个 *.md）。
    (tmp_path / "a_first.md").write_text(_DOC_A, encoding="utf-8")
    (tmp_path / "b_second.md").write_text(_DOC_B, encoding="utf-8")
    # 杂质：非 *.md 顶层文件、pytest 缓存目录、夹具元数据——均不得出现在列表。
    (tmp_path / "_content_list.json").write_text("[]", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    (tmp_path / ".pytest_cache").mkdir()

    async with _client(tmp_path) as c:
        r = await c.get("/api/agent/documents")

    assert r.status_code == 200
    docs = r.json()
    assert [d["name"] for d in docs] == ["a_first.md", "b_second.md"]
    assert docs[0]["id"].startswith("paper_01_")
    assert docs[1]["id"].startswith("paper_02_")
    assert docs[0]["preview"] == "第一篇首行"
    assert docs[0]["size"] == len(_DOC_A.encode("utf-8"))
    assert docs[1]["preview"] == "第二篇正文"


async def test_list_documents_missing_dir(tmp_path: Path) -> None:
    # 目录不存在 → 空列表（不抛）。
    missing = tmp_path / "nope"
    async with _client(missing) as c:
        r = await c.get("/api/agent/documents")
    assert r.status_code == 200
    assert r.json() == []


async def test_get_document_returns_content(tmp_path: Path) -> None:
    (tmp_path / "a_first.md").write_text(_DOC_A, encoding="utf-8")

    async with _client(tmp_path) as c:
        listing = (await c.get("/api/agent/documents")).json()
        doc_id = listing[0]["id"]
        r = await c.get(f"/api/agent/documents/{doc_id}")

    assert r.status_code == 200
    body = r.json()
    assert body["id"] == doc_id
    assert body["name"] == "a_first.md"
    assert body["content"] == _DOC_A


async def test_get_document_unknown_id_404(tmp_path: Path) -> None:
    (tmp_path / "a_first.md").write_text(_DOC_A, encoding="utf-8")
    async with _client(tmp_path) as c:
        r = await c.get("/api/agent/documents/paper_99_nonexistent")
    assert r.status_code == 404
    assert r.json()["error"] == "NOT_FOUND"


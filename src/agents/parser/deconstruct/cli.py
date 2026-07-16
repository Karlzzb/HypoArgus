"""解构 Agent CLI：读 doc 路径 → 跑图 → 打印 论证树 / 逻辑段 / status。

用法：
  python -m agentkit.deconstruct.cli <doc_path>
 （或安装后：hypoargus-deconstruct <doc_path>）

需先配置 .env（见 .env.example）：BISHENG_* / LLM_*。
"""
from __future__ import annotations

import json
import sys


def _print_tree(state: dict) -> None:
    tree = state.get("argument_tree")
    if not tree:
        print("(无论证树)")
        return
    print("\n" + "=" * 60)
    print("🌳 论证树（节点带 text_anchor；chunk_id 为最终对齐结果）")
    print("=" * 60)
    alignment = state.get("alignment", {}) or {}
    for n in tree.nodes:
        indent = "  " * (n.depth - 1)
        cid = alignment.get(n.node_id, "—")
        print(f"{indent}[{n.node_type}] {n.node_id} (depth={n.depth}, status={n.status.value}, chunk={cid}, parent={n.parent_id})")
        print(f"{indent}    content: {n.content[:80]!r}")
        print(f"{indent}    anchor:  {n.text_anchor[:60]!r}")


def _print_segments(state: dict) -> None:
    segs = state.get("original_paragraphs", []) or []
    print("\n" + "=" * 60)
    print(f"📄 逻辑段（post_process 后，{len(segs)} 段）· status={state.get('status','?')}")
    print("=" * 60)
    for i, s in enumerate(segs):
        print(f"\n【段 {s.get('chunk_id', i)}】 {s.get('text','')[:120]}{'...' if len(s.get('text',''))>120 else ''}")


def _print_summaries(state: dict) -> None:
    summaries = state.get("paragraph_summaries", {}) or {}
    if not summaries:
        print("\n📝 段落总结：（无）")
        return
    print("\n" + "=" * 60)
    print(f"📝 段落总结（{len(summaries)} 段）")
    print("=" * 60)
    for cid, summary in list(summaries.items())[:10]:
        print(f"  [{cid}] {summary[:80]}")
    if len(summaries) > 10:
        print(f"  ... 共 {len(summaries)} 段")


def _ensure_clean_file(path: str) -> str:
    """所有输入 → markdown 层级 .md（中文标记转 #/##/### 头）。

    文本 PDF → PyMuPDF 提取 → to_markdown → .md（本地，快）
    扫描 PDF → PyMuPDF 提取不到文字 → Bisheng OCR → 拿回文字 → to_markdown → .md
    docx/txt/md → read_doc_text → to_markdown → .md
    """
    import tempfile

    from .nodes import read_doc_text, to_markdown
    text = read_doc_text(path)

    # 扫描 PDF 检测：PyMuPDF 提取不到文字（< 50 字）→ 提示用户用 MinerU
    if len(text.strip()) < 50 and path.lower().endswith(".pdf"):
        print("⚠️ PyMuPDF 提取不到文字，疑似扫描 PDF。", flush=True)
        print("   第一期不支持扫描 PDF。请用 MinerU OCR 转文本后重试。", flush=True)
        raise RuntimeError("扫描 PDF 不支持，请用 MinerU 转文本后重试")

    md_text = to_markdown(text)
    out = tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w", encoding="utf-8")
    out.write(md_text)
    out.close()
    n_headers = md_text.count("\n# ") + md_text.count("\n## ") + md_text.count("\n### ")
    print(f"🔄 → markdown 层级 .md（{len(md_text)} 字，{n_headers} 个 # 头）→ {out.name}", flush=True)
    return out.name


def _bisheng_ocr_extract(pdf_path: str) -> str:
    """扫描 PDF → Bisheng OCR → 拼接回纯文本。

    上传原始 PDF，force_ocr=True，separator=\\n\\n（只要文字，不要切分），
    拿回 chunks 后拼接成纯文本。
    """
    from .. import config
    from .bisheng import BishengClient

    client = BishengClient(
        config.BISHENG_BASE_URL, config.BISHENG_AUTH_COOKIE, config.BISHENG_MODEL_ID
    )
    if not config.BISHENG_KB_ID:
        raise RuntimeError("BISHENG_KB_ID 未设置（扫描 PDF OCR 需要 Bisheng）")
    presigned = client.upload_file(config.BISHENG_KB_ID, pdf_path)
    # force_ocr=True（preview_file 已硬编码），\n\n separator（只要文字不切 #）
    chunks = client.preview_and_fetch(config.BISHENG_KB_ID, presigned, {
        "separator": ["\n\n", "\n"],
        "separator_rule": ["after", "after"],
        "chunk_size": 2000,  # 大段，少切，拼接后更完整
        "chunk_overlap": 0,
    }, retain_images=False)  # OCR 只要文字，不要图片引用
    text = "\n\n".join(c.get("text", "") for c in chunks)
    print(f"   Bisheng OCR 完成：{len(chunks)} 段，{len(text)} 字", flush=True)
    return text


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 1:
        print("用法: python -m agentkit.deconstruct.cli <doc_path>", file=sys.stderr)
        return 2

    from .graph import build_graph
    from .. import config as app_config

    doc_path = _ensure_clean_file(argv[0])  # PDF→干净.txt（Bisheng 标题切分不崩）
    graph = build_graph()
    handler = app_config.make_langfuse_handler()
    run_config: dict = {
        "configurable": {"thread_id": "deconstruct-1"},
        "run_name": "parse+partition",  # Langfuse trace 名（替代默认 LangGraph）
    }
    if handler:
        run_config["callbacks"] = [handler]
        run_config["metadata"] = {
            "langfuse_session_id": f"deconstruct-{__import__('os').path.basename(doc_path)}",
        }
        print(f"📡 Langfuse 追踪已开启: {app_config.LANGFUSE_BASE_URL}", flush=True)
    result = graph.invoke({"doc_path": doc_path}, config=run_config)

    _print_tree(result)
    _print_segments(result)
    _print_summaries(result)

    # 评分摘要
    best = result.get("best", {}) or {}
    score = best.get("score", {}) or {}
    print("\n" + "-" * 60)
    print(f"best 评分: violations={score.get('violations')} depth_avg={score.get('depth_avg',0):.1f}"
          f" overlap_avg={score.get('overlap_avg',0):.1f}  iter={result.get('iter')}")
    print(f"最终 status: {result.get('status','?')}")
    print(f"query_time_range: {result.get('query_time_range','—')}")
    print(f"paragraph_summaries: {len(result.get('paragraph_summaries', {}))} 段")
    return 0


if __name__ == "__main__":
    sys.exit(main())

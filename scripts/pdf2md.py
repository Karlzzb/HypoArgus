#!/usr/bin/env python3
"""把一个 PDF 转成 markdown 落进 markdown/，供前端选择器列出。

复用 infra.doc_parse.parse_pdf_to_markdown（调外部 MinerU POST /api/parse）。
用法：python scripts/pdf2md.py <xxx.pdf> [-o markdown/yyy.md]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description="PDF → markdown 落进 markdown/ 目录")
    ap.add_argument("pdf", help="PDF 文件路径")
    ap.add_argument("-o", "--out", default=None, help="输出 .md 路径（默认 markdown/<stem>.md）")
    args = ap.parse_args()

    pdf = Path(args.pdf).expanduser()
    if not pdf.is_file():
        print(f"✗ 找不到 PDF：{pdf}", file=sys.stderr)
        return 1
    if pdf.suffix.lower() != ".pdf":
        print(f"✗ 不是 PDF：{pdf}", file=sys.stderr)
        return 1

    # 加载 .env（DASHSCOPE_API_KEY / HYPOARGUS_PG_DSN / DOC_PARSE_* 等）
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except Exception:
        pass
    # .env 里写的是 MINERU_BASE_URL，但 doc_parse 读 DOC_PARSE_BASE_URL —— 桥接一下
    if not os.environ.get("DOC_PARSE_BASE_URL") and os.environ.get("MINERU_BASE_URL"):
        os.environ["DOC_PARSE_BASE_URL"] = os.environ["MINERU_BASE_URL"]
    if not os.environ.get("DOC_PARSE_TIMEOUT") and os.environ.get("MINERU_TIMEOUT"):
        os.environ["DOC_PARSE_TIMEOUT"] = os.environ["MINERU_TIMEOUT"]

    from infra.doc_parse import parse_pdf_to_markdown

    raw = pdf.read_bytes()
    print(f"📥 解析中：{pdf.name}（{len(raw)} 字节）→ MinerU /api/parse，可能 10–60s…", file=sys.stderr)
    try:
        md = parse_pdf_to_markdown(raw, filename=pdf.name)
    except Exception as e:
        print(f"✗ 解析失败：{e}", file=sys.stderr)
        return 1

    # 落盘 markdown/<stem>.md，唯一化
    out_dir = REPO / "markdown"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else out_dir / f"{pdf.stem}.md"
    out = out.expanduser()
    if out.is_dir():
        out = out / f"{pdf.stem}.md"
    n, candidate = 1, out
    while candidate.exists():
        candidate = out.with_name(f"{out.stem} ({n}){out.suffix}")
        n += 1
    out = candidate
    out.write_text(md, encoding="utf-8")
    print(f"✓ 写入：{out}（{len(md)} 字符）")

    # 打印标题结构 + paragraph 层级 id（看 MinerU 有没有保住嵌套）
    from partition import partition_sections
    paras = partition_sections(md.encode("utf-8"))
    print(f"→ partition_sections：{len(paras)} 段")
    for p in paras:
        first = p.content.splitlines()[0].decode(errors="replace")[:50] if p.content.strip() else "(空)"
        print(f"  id={p.paragraph_id:<10} {first}")
    print(f"\n刷新前端，选择器里选 {out.name} 即可。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

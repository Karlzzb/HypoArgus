"""段落论据提取服务的最小独立 server（仅 evidence 路由，不依赖 PG / 全流水线）。

用法：
  conda run -n HypoArgus python scripts/serve_evidence.py            # 默认 0.0.0.0:8001
  conda run -n HypoArgus python scripts/serve_evidence.py --port 8001 --host 127.0.0.1

起后访问：
  POST http://127.0.0.1:8001/api/v1/talent-program/evidence-extraction
  OpenAPI 文档：http://127.0.0.1:8001/docs

依赖：仅需 .env 的 DASHSCOPE_API_KEY（build_node_chat_model("EVIDENCE_EXTRACTION") 读），
      不需要 PG、不需要 vite。LLM 模型可用 EVIDENCE_EXTRACTION_LLM_MODEL 覆盖（缺省回退 DASHSCOPE_MODEL）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env")

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from api_layer.evidence_api import register_evidence_routes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="段落论据提取服务（evidence_extraction only）")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()

    app = FastAPI(title="HypoArgus evidence_extraction service")
    register_evidence_routes(app)

    print(
        f"✓ evidence_extraction service\n"
        f"  POST http://{args.host}:{args.port}/api/v1/talent-program/evidence-extraction\n"
        f"  OpenAPI: http://{args.host}:{args.port}/docs\n",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

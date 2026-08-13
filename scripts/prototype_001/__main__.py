"""CLI 入口：``python -m prototype_001 --trace logs/trace-...json``。

把 scripts/ 与 src/ 加进 sys.path（与 scripts/pdf2md.py 同形），再 dispatch 到 harness。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _extra in (_REPO / "src", _REPO / "scripts"):
    _p = str(_extra)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prototype_001.harness import (  # noqa: E402
    DEFAULT_THINKING_OFF_MODEL,
    DEFAULT_THINKING_ON_MODEL,
    print_summary,
    run_prototype,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="prototype_001 keystone 风险门（issue #13）")
    ap.add_argument(
        "--trace",
        default="logs/trace-f699a11a6a094195a8a917f21134fcd0.json",
        help="trace JSON 路径（默认 f699a11a）",
    )
    ap.add_argument("--sample", type=int, default=8, help="抽样段数（0=全量）")
    ap.add_argument("--all", action="store_true", help="跑全量实质段（覆盖 --sample）")
    ap.add_argument(
        "--thinking-off-model",
        default=DEFAULT_THINKING_OFF_MODEL,
        help="thinking-off 档模型（默认 DASHSCOPE_MODEL）",
    )
    ap.add_argument(
        "--thinking-on-model",
        default=DEFAULT_THINKING_ON_MODEL,
        help="thinking-on 档模型（默认 qwen3-235b-a22b-instruct-2502）",
    )
    ap.add_argument("--six-angle-max", type=int, default=6, help="六角度假说配额上限")
    ap.add_argument(
        "--skip-llm",
        action="store_true",
        help="只跑确定性侧量（错域 + 算术），跳过六角度 + plan LLM 调用",
    )
    ap.add_argument(
        "-o",
        "--out",
        default="logs/prototype_001_results.json",
        help="results JSON 落盘路径",
    )
    args = ap.parse_args()

    sample_size = None if args.all else args.sample
    results = run_prototype(
        args.trace,
        sample_size=sample_size,
        thinking_off_model=args.thinking_off_model,
        thinking_on_model=args.thinking_on_model,
        six_angle_max=args.six_angle_max,
        skip_llm=args.skip_llm,
        output_path=args.out,
    )
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

// S6 >50 性能降级阈值纯函数 seam（PRD §4.8 / §5.2.3）——Vitest 单测。
// 降级开关由节点总数（pipeline 节点 + S3 派生子节点，与 S5 nodeCount 同口径）派生：
//   - 节点数 ≤ 阈值 → 完整渲染（预览/动画/展开），降级开关 = false
//   - 节点数 > 阈值 → 轻量降级（子节点仅标题+状态、折叠已完成、关闭动画），降级开关 = true
// 阈值单测：49 vs 51 开关翻转（PRD §5.2.3）。

import { describe, it, expect } from "vitest";
import { deriveDegraded, DEGRADATION_THRESHOLD } from "./degradation";
import type { ChildNode, GraphView } from "../types";

function gv(...ids: string[]): GraphView {
  return {
    nodes: ids.map((id) => ({
      id,
      label: id,
      type: id.startsWith("__") ? "system" : "llm",
      color: null,
      visible: true,
      interrupt: false,
    })),
    edges: [],
    warnings: [],
  };
}

/** 造 n 个 citation 子节点（均挂在 retrieval 下），detail 形状不参与降级判定。 */
function kids(n: number): ChildNode[] {
  return Array.from({ length: n }, (_, i) => ({
    id: `c${i}`,
    parentId: "retrieval",
    kind: "citation" as const,
    label: `src-${i}`,
    detail: {} as never,
  }));
}

const ARGS = [
  "parse+partition",
  "hitl1",
  "hypothesis_propose",
  "retrieval",
  "judgment",
  "rewrite_loop",
  "hitl2",
];

function state(opts: { graph?: GraphView | null; children?: ChildNode[] } = {}) {
  return {
    graph: opts.graph ?? null,
    nodes: {},
    children: opts.children ?? [],
    phase: "idle" as const,
  };
}

describe("DEGRADATION_THRESHOLD", () => {
  it("阈值为 50（PRD §4.8：节点数 > 50 触发轻量降级）", () => {
    expect(DEGRADATION_THRESHOLD).toBe(50);
  });
});

describe("deriveDegraded: 节点数 ≤ 阈值 → 不降级（完整渲染）", () => {
  it("空态 → 不降级", () => {
    expect(deriveDegraded(state())).toBe(false);
  });

  it("仅 7 个 pipeline 节点 → 不降级", () => {
    expect(deriveDegraded(state({ graph: gv(...ARGS) }))).toBe(false);
  });

  it("节点数恰 = 阈值（7 + 43 = 50）→ 不降级（≤ 阈值完整渲染）", () => {
    expect(deriveDegraded(state({ graph: gv(...ARGS), children: kids(43) }))).toBe(
      false,
    );
  });
});

describe("deriveDegraded: 节点数 > 阈值 → 降级（轻量渲染）", () => {
  it("节点数 = 阈值 + 1（7 + 44 = 51）→ 降级", () => {
    expect(deriveDegraded(state({ graph: gv(...ARGS), children: kids(44) }))).toBe(
      true,
    );
  });

  it("远超阈值（7 + 200 = 207）→ 降级", () => {
    expect(deriveDegraded(state({ graph: gv(...ARGS), children: kids(200) }))).toBe(
      true,
    );
  });
});

describe("deriveDegraded: 阈值边界 49 vs 51 开关翻转（PRD §5.2.3）", () => {
  // 节点总数 = pipeline(7) + 子节点数；49 = 7+42、50 = 7+43、51 = 7+44。
  it("49 → 不降级", () => {
    expect(deriveDegraded(state({ graph: gv(...ARGS), children: kids(42) }))).toBe(
      false,
    );
  });

  it("50 → 不降级（边界含上，≤ 阈值完整）", () => {
    expect(deriveDegraded(state({ graph: gv(...ARGS), children: kids(43) }))).toBe(
      false,
    );
  });

  it("51 → 降级（边界不含下，> 阈值轻量）", () => {
    expect(deriveDegraded(state({ graph: gv(...ARGS), children: kids(44) }))).toBe(
      true,
    );
  });

  it("49 与 51 开关翻转（false ↔ true）", () => {
    const at49 = deriveDegraded(state({ graph: gv(...ARGS), children: kids(42) }));
    const at51 = deriveDegraded(state({ graph: gv(...ARGS), children: kids(44) }));
    expect(at49).toBe(false);
    expect(at51).toBe(true);
    expect(at49).not.toBe(at51);
  });
});

describe("deriveDegraded: 系统节点不计入总数（与 nodeCount 同口径）", () => {
  it("__start__/__end__ 不计入，仅 1 个 pipeline + 50 子节点 = 51 → 降级", () => {
    // 1 pipeline 节点 + 50 子节点 = 51 > 50 → 降级。
    expect(
      deriveDegraded(
        state({ graph: gv("__start__", "__end__", "parse+partition"), children: kids(50) }),
      ),
    ).toBe(true);
  });
});

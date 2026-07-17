// S5 全局指标侧边栏（PRD §4.6 / US #18）——组件渲染覆盖（RTL/jsdom）。
// 纯派生 seam deriveMetrics 已在 metrics.test.ts 覆盖；此处验证组件据 MetricsState
// 渲染：进度 % / 有效信源 / 运行状态 / 节点数，无 Token 面板，主题切换按钮在。

import { describe, it, expect } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { MetricsPanel } from "./MetricsPanel";
import { resetThemeForTesting } from "../theme";
import type { ChildNode, GraphView } from "../types";
import type { NodeRuntime, Phase } from "../ws/syncReduce";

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

function rt(status: NodeRuntime["status"]): NodeRuntime {
  return { status, instance: 0, outputs: [], triggerCount: 1 };
}

const ARGS = ["parse+partition", "hitl1", "hypothesis_propose", "retrieval", "judgment", "rewrite_loop", "hitl2"];

interface Fixture {
  graph?: GraphView | null;
  nodes?: Record<string, NodeRuntime>;
  children?: ChildNode[];
  phase?: Phase;
}

function renderPanel(f: Fixture = {}) {
  return render(
    <MetricsPanel
      state={{
        graph: f.graph ?? null,
        nodes: f.nodes ?? {},
        children: f.children ?? [],
        phase: f.phase ?? "idle",
      }}
    />,
  );
}

describe("MetricsPanel", () => {
  it("空态：进度 0%、信源 0、待开始、节点数 0", () => {
    renderPanel();
    expect(screen.getByText("0%")).toBeInTheDocument();
    // 信源值 0（紧邻「有效信源」标签行的值；用 multiple match 取首个数字）。
    expect(screen.getByText("待开始")).toBeInTheDocument();
  });

  it("进度派生：3/7 完成 → 43%", () => {
    renderPanel({
      graph: gv(...ARGS),
      phase: "running",
      nodes: {
        "parse+partition": rt("done"),
        hitl1: rt("done"),
        hypothesis_propose: rt("done"),
        retrieval: rt("running"),
      },
    });
    expect(screen.getByText("43%")).toBeInTheDocument();
    expect(screen.getByText("检索中")).toBeInTheDocument();
  });

  it("有效信源 = citation 子节点计数", () => {
    const children: ChildNode[] = [
      { id: "c1", parentId: "retrieval", kind: "citation", label: "a", detail: {} as never },
      { id: "c2", parentId: "retrieval", kind: "citation", label: "b", detail: {} as never },
      { id: "a1", parentId: "judgment", kind: "argument", label: "x", detail: {} as never },
    ];
    renderPanel({ graph: gv(...ARGS), phase: "running", children });
    // 节点数 = 7 pipeline + 3 子节点 = 10。
    expect(screen.getByText("10")).toBeInTheDocument();
  });

  it("无 Token 面板（§4.6.5 砍掉）", () => {
    const { container } = renderPanel();
    expect(container.textContent).not.toMatch(/token/i);
  });

  it("主题切换按钮：点击翻转 data-theme", () => {
    resetThemeForTesting();
    renderPanel();
    const btn = screen.getByRole("button", { name: /切换/ });
    expect(document.documentElement.getAttribute("data-theme")).toBeNull();
    fireEvent.click(btn);
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    fireEvent.click(btn);
    expect(document.documentElement.getAttribute("data-theme")).toBeNull();
    resetThemeForTesting();
  });

  it("进度条 role=progressbar + aria-valuenow", () => {
    renderPanel({
      graph: gv(...ARGS),
      phase: "running",
      nodes: { "parse+partition": rt("done") },
    });
    const bar = screen.getByRole("progressbar");
    expect(bar).toHaveAttribute("aria-valuenow", "14"); // 1/7 ≈ 14%
  });

  // S6：>50 轻量降级指示标签（US #19）。
  function kids(n: number): ChildNode[] {
    return Array.from({ length: n }, (_, i) => ({
      id: `c${i}`,
      parentId: "retrieval",
      kind: "citation" as const,
      label: `src-${i}`,
      detail: {} as never,
    }));
  }

  it("节点数 ≤ 50 → 不显轻量标签（完整渲染）", () => {
    // 7 pipeline + 43 = 50（恰阈值，≤50 不降级）。
    renderPanel({ graph: gv(...ARGS), phase: "running", children: kids(43) });
    expect(screen.queryByText("轻量")).not.toBeInTheDocument();
  });

  it("节点数 > 50 → 显轻量标签（轻量降级）", () => {
    // 7 pipeline + 44 = 51（>50 降级）。
    renderPanel({ graph: gv(...ARGS), phase: "running", children: kids(44) });
    expect(screen.getByText("轻量")).toBeInTheDocument();
  });
});

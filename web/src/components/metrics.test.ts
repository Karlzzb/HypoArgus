// S5 全局指标侧边栏纯派生 seam（PRD §4.6 / §5.2）——Vitest 单测。
// 覆盖 deriveMetrics：进度 % / 有效信源数 / 运行状态标签 / 当前节点数，
// 全部由显示态纯派生（pipeline 节点状态 + 派生子节点 + phase）。

import { describe, it, expect } from "vitest";
import { deriveMetrics } from "./metrics";
import type { ChildNode, GraphView, NodeStatus } from "../types";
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

function rt(status: NodeStatus): NodeRuntime {
  return { status, instance: 0, outputs: [], triggerCount: 1 };
}

interface Fixture {
  graph?: GraphView | null;
  nodes?: Record<string, NodeRuntime>;
  children?: ChildNode[];
  phase?: Phase;
}

function state(f: Fixture = {}) {
  return {
    graph: f.graph ?? null,
    nodes: f.nodes ?? {},
    children: f.children ?? [],
    phase: f.phase ?? "idle",
  };
}

const ARGS = ["parse+partition", "hitl1", "hypothesis_propose", "retrieval", "judgment", "rewrite_loop", "hitl2"];

describe("deriveMetrics: 进度 % = 已完成 pipeline 节点 / 总 pipeline 节点", () => {
  it("空图 → 0% / 总节点 0", () => {
    const m = deriveMetrics(state());
    expect(m.progressPct).toBe(0);
    expect(m.totalNodes).toBe(0);
    expect(m.doneNodes).toBe(0);
  });

  it("无节点完成 → 0%", () => {
    const m = deriveMetrics(state({ graph: gv(...ARGS), phase: "running" }));
    expect(m.progressPct).toBe(0);
    expect(m.totalNodes).toBe(7);
  });

  it("3/7 完成 → 43%（Math.round(3/7*100)）", () => {
    const nodes: Record<string, NodeRuntime> = {
      "parse+partition": rt("done"),
      hitl1: rt("done"),
      hypothesis_propose: rt("done"),
      retrieval: rt("running"),
    };
    const m = deriveMetrics(state({ graph: gv(...ARGS), nodes, phase: "running" }));
    expect(m.doneNodes).toBe(3);
    expect(m.totalNodes).toBe(7);
    expect(m.progressPct).toBe(43);
  });

  it("全部完成 → 100%", () => {
    const nodes: Record<string, NodeRuntime> = Object.fromEntries(
      ARGS.map((id) => [id, rt("done")]),
    );
    const m = deriveMetrics(state({ graph: gv(...ARGS), nodes, phase: "done" }));
    expect(m.progressPct).toBe(100);
  });

  it("系统节点 __start__/__end__ 不计入总数", () => {
    const m = deriveMetrics(
      state({ graph: gv("__start__", "__end__", "parse+partition") }),
    );
    expect(m.totalNodes).toBe(1);
  });
});

describe("deriveMetrics: 有效信源数 = citation 子节点计数", () => {
  it("无子节点 → 0", () => {
    expect(deriveMetrics(state()).citationCount).toBe(0);
  });

  it("计数 citation 子节点（忽略 argument / paragraph）", () => {
    const children: ChildNode[] = [
      { id: "c1", parentId: "retrieval", kind: "citation", label: "a", detail: {} as never },
      { id: "c2", parentId: "retrieval", kind: "citation", label: "b", detail: {} as never },
      { id: "a1", parentId: "judgment", kind: "argument", label: "x", detail: {} as never },
      { id: "p1", parentId: "rewrite_loop", kind: "paragraph", label: "p0", detail: {} as never },
    ];
    const m = deriveMetrics(state({ children }));
    expect(m.citationCount).toBe(2);
  });
});

describe("deriveMetrics: 运行状态标签（由当前 running 节点类型派生）", () => {
  it("retrieval 运行中 → 检索中", () => {
    const nodes = { retrieval: rt("running") };
    const m = deriveMetrics(state({ graph: gv(...ARGS), nodes, phase: "running" }));
    expect(m.runningLabel).toBe("检索中");
    expect(m.runningTone).toBe("running");
  });

  it("非 retrieval 节点运行中 → 思考中", () => {
    const nodes = { judgment: rt("running") };
    const m = deriveMetrics(state({ graph: gv(...ARGS), nodes, phase: "running" }));
    expect(m.runningLabel).toBe("思考中");
    expect(m.runningTone).toBe("running");
  });

  it("phase=running 但无 running 节点（节点间隙）→ 思考中", () => {
    const m = deriveMetrics(state({ graph: gv(...ARGS), phase: "running" }));
    expect(m.runningLabel).toBe("思考中");
  });

  it("phase=done → 已完成（tone done）", () => {
    const m = deriveMetrics(state({ graph: gv(...ARGS), phase: "done" }));
    expect(m.runningLabel).toBe("已完成");
    expect(m.runningTone).toBe("done");
  });

  it("phase=awaiting_input → 待输入", () => {
    const m = deriveMetrics(state({ phase: "awaiting_input" }));
    expect(m.runningLabel).toBe("待输入");
    expect(m.runningTone).toBe("awaiting");
  });

  it("phase=aborted → 已中断", () => {
    const m = deriveMetrics(state({ phase: "aborted" }));
    expect(m.runningLabel).toBe("已中断");
    expect(m.runningTone).toBe("aborted");
  });

  it("phase=idle → 待开始", () => {
    const m = deriveMetrics(state());
    expect(m.runningLabel).toBe("待开始");
    expect(m.runningTone).toBe("idle");
  });

  it("HITL 暂停（phase=awaiting_input）即便 hitl 节点 status 仍为 running → 待输入（phase 终态优先）", () => {
    // 真实流：node_start 置 hitl1 running，human_pause 置 phase=awaiting_input 但不改 status。
    // 侧边栏须显「待输入」而非「思考中」。
    const nodes = { hitl1: rt("running") };
    const m = deriveMetrics(state({ graph: gv(...ARGS), nodes, phase: "awaiting_input" }));
    expect(m.runningLabel).toBe("待输入");
    expect(m.runningTone).toBe("awaiting");
  });
});

describe("deriveMetrics: 当前节点数 = pipeline 节点 + 派生子节点（S6 >50 阈值同口径）", () => {
  it("仅 pipeline 节点", () => {
    const m = deriveMetrics(state({ graph: gv(...ARGS) }));
    expect(m.nodeCount).toBe(7);
  });

  it("pipeline + 子节点合计", () => {
    const children: ChildNode[] = [
      { id: "c1", parentId: "retrieval", kind: "citation", label: "a", detail: {} as never },
      { id: "a1", parentId: "judgment", kind: "argument", label: "x", detail: {} as never },
    ];
    const m = deriveMetrics(state({ graph: gv(...ARGS), children }));
    expect(m.nodeCount).toBe(9);
  });

  it("空态 → 0", () => {
    expect(deriveMetrics(state()).nodeCount).toBe(0);
  });
});

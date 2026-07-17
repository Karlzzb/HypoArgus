// S5 全局指标侧边栏纯派生 seam（PRD §4.6 / §5.2）——纯函数、无 React/IO。
//
// 承载「显示态 → 全局指标」派生（单一编码点），供 MetricsPanel 消费、Vitest 覆盖：
//   - 进度 % = 已完成 pipeline 节点数 / 总 pipeline 节点数（§4.6.1，显示态节点状态派生）
//   - 有效信源数 = citation 子节点计数（§4.6.2，retrieval 输出派生）
//   - 运行状态标签 = 思考中 / 检索中 / 已完成 / 待输入 / 已中断 / 待开始
//     （由当前 running 节点类型 + phase 派生，§4.6.3）
//   - 当前节点数 = pipeline 节点 + 派生子节点（§4.6.4；与 S6 >50 降级阈值同口径）
// Token 面板砍掉（§4.6.5：事件流无 LLM usage 统计，留 v1.1）。

import type { ChildNode, GraphView } from "../types";
import type { NodeRuntime, Phase } from "../ws/syncReduce";

/** deriveMetrics 所需的显示态子集（WorkbenchState 结构满足，避免与 store 循环依赖）。 */
export interface MetricsState {
  graph: GraphView | null;
  nodes: Record<string, NodeRuntime>;
  children: ChildNode[];
  phase: Phase;
}

export interface Metrics {
  /** 0..100，Math.round(doneNodes/totalNodes*100)；空图 0。 */
  progressPct: number;
  /** 已完成 pipeline 节点数。 */
  doneNodes: number;
  /** pipeline 节点总数（非 system、可见）。 */
  totalNodes: number;
  /** 有效信源数（citation 子节点计数）。 */
  citationCount: number;
  /** 运行状态标签。 */
  runningLabel: string;
  /** 运行状态色调（对应 CSS .metrics-running.tone-*；色盲文字标签由 runningLabel 承载）。 */
  runningTone: RunningTone;
  /** 当前节点数（pipeline + 派生子节点，S6 >50 阈值同口径）。 */
  nodeCount: number;
}

/** 运行状态色调（绿/蓝/橙/灰/中性，对齐状态徽章语义）。 */
export type RunningTone =
  | "running"
  | "done"
  | "awaiting"
  | "aborted"
  | "idle";

/** 运行节点 → 运行状态标签特例（retrieval 检索中；余思考中）。 */
const RUNNING_LABEL_BY_NODE: Record<string, string> = {
  retrieval: "检索中",
};

/** phase → 运行状态标签 + 色调（phase 终态优先于 running 节点：HITL 暂停时 hitl 节点 status 仍为 running，但语义是「待输入」）。 */
const PHASE_RUNNING_DISPLAY: Record<
  "awaiting_input" | "aborted" | "done",
  { label: string; tone: RunningTone }
> = {
  awaiting_input: { label: "待输入", tone: "awaiting" },
  aborted: { label: "已中断", tone: "aborted" },
  done: { label: "已完成", tone: "done" },
};

function deriveRunningDisplay(
  phase: Phase,
  runningNodeId: string | null,
): { label: string; tone: RunningTone } {
  // phase 终态优先（HITL 暂停 / 中断 / 完成），避免被 status 仍为 running 的 hitl 节点误导。
  const terminal = PHASE_RUNNING_DISPLAY[phase as keyof typeof PHASE_RUNNING_DISPLAY];
  if (terminal) return terminal;
  if (runningNodeId) {
    return {
      label: RUNNING_LABEL_BY_NODE[runningNodeId] ?? "思考中",
      tone: "running",
    };
  }
  // running 但无 running 节点（节点间隙）仍视为思考中。
  if (phase === "running") return { label: "思考中", tone: "running" };
  return { label: "待开始", tone: "idle" };
}

/** 是否为计入进度的 pipeline 节点（非 system、可见）。 */
function isPipelineNode(n: { type: string; visible: boolean }): boolean {
  return n.type !== "system" && n.visible;
}

/**
 * 显示态 → 全局指标（纯派生）。进度按 pipeline 节点状态；信源按 citation 子节点计数；
 * 运行标签按当前 running 节点类型 + phase；节点数 = pipeline + 子节点（S6 同口径）。
 */
export function deriveMetrics(state: MetricsState): Metrics {
  const pipeline = state.graph?.nodes.filter(isPipelineNode) ?? [];
  const totalNodes = pipeline.length;
  let doneNodes = 0;
  let runningNodeId: string | null = null;
  for (const n of pipeline) {
    const st = state.nodes[n.id]?.status ?? "idle";
    if (st === "done") doneNodes++;
    else if (st === "running" && runningNodeId === null) runningNodeId = n.id;
  }
  const progressPct =
    totalNodes > 0 ? Math.round((doneNodes / totalNodes) * 100) : 0;
  const citationCount = state.children.filter(
    (c) => c.kind === "citation",
  ).length;
  const { label: runningLabel, tone: runningTone } = deriveRunningDisplay(
    state.phase,
    runningNodeId,
  );
  const nodeCount = totalNodes + state.children.length;
  return {
    progressPct,
    doneNodes,
    totalNodes,
    citationCount,
    runningLabel,
    runningTone,
    nodeCount,
  };
}

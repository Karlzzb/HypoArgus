// S5 状态徽章纯函数 seam（PRD §4.5 / §5.2.2）——纯函数、无 React/IO。
//
// 承载两类「状态→视觉」映射，便于 Vitest 逐规则覆盖：
//   1. 节点运行状态 → 徽章（CSS class + 中文标签，色盲无障碍文字标签），四态：
//      running蓝 / done绿 / error·aborted灰 / awaiting橙（PRD §4.5.2 表）。
//      awaiting 标志（HITL 暂停）优先于 status——即便节点 status 仍为 running/done，
//      停在中断面即显「待输入」橙。
//   2. argument.status → 紫色「待完善」判定（doubtful/refuted → 紫，PRD §4.5.3）。
//      不映射任何「自动补搜」控制流（HypoArgus 无 judgment→retrieval 条件边）。

import type { NodeStatus } from "../types";

/** 徽章色调（对应 CSS .node-badge--{tone}；null=idle 无徽章）。 */
export type BadgeTone = "running" | "done" | "aborted" | "awaiting";

export interface NodeBadge {
  /** CSS class 片段（追加到节点容器，如 "node-badge--running"）。 */
  className: string;
  /** 中文文字标签（色盲无障碍）。 */
  label: string;
  tone: BadgeTone;
}

/** 节点运行状态 → 徽章色调 + 标签（status 本身映射；awaiting 标志优先）。 */
const NODE_BADGE_BY_STATUS: Partial<Record<NodeStatus, { label: string; tone: BadgeTone }>> = {
  running: { label: "运行中", tone: "running" },
  done: { label: "已完成", tone: "done" },
  aborted: { label: "已中断", tone: "aborted" },
  awaiting_input: { label: "待输入", tone: "awaiting" },
};

/**
 * 节点运行状态 → 状态徽章（边框色 + 文字标签）。
 * awaiting 标志（phase=awaiting_input 且本节点为 HITL 中断点）恒优先映射「待输入」橙，
 * 覆盖 status——因 HITL 节点停在中断面时 status 可能仍为 running/done。
 * idle → null（不显徽章）。
 */
export function nodeBadge(status: NodeStatus, awaiting: boolean): NodeBadge | null {
  if (awaiting) {
    return { className: "node-badge--awaiting", label: "待输入", tone: "awaiting" };
  }
  const m = NODE_BADGE_BY_STATUS[status];
  if (!m) return null;
  return { className: `node-badge--${m.tone}`, label: m.label, tone: m.tone };
}

/** argument.status ∈ {doubtful, refuted} → 紫色「待完善」（PRD §4.5.3）。 */
export function isArgumentIncomplete(status: string): boolean {
  return status === "doubtful" || status === "refuted";
}

/** argument.status 语义色调（credible 绿 / doubtful·refuted 紫 / error 灰 / 余 neutral）。 */
export type ArgTone = "credible" | "incomplete" | "error" | "neutral";

export function argumentTone(status: string): ArgTone {
  if (status === "credible") return "credible";
  if (status === "doubtful" || status === "refuted") return "incomplete";
  if (status === "error") return "error";
  return "neutral";
}

const ARG_LABEL: Record<string, string> = {
  credible: "可信",
  doubtful: "存疑",
  refuted: "反驳",
  error: "出错",
  unverified: "未验证",
};

/** argument.status → 中文标签（空串占位 —；未知值原样回显，不吞字）。 */
export function argumentStatusLabel(status: string): string {
  if (!status) return "—";
  return ARG_LABEL[status] ?? status;
}

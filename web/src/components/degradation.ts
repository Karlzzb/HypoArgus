// S6 >50 性能降级阈值纯函数 seam（PRD §4.8 / §5.2.3）——纯函数、无 React/IO。
//
// 节点总数 > 阈值时自动触发轻量降级（子节点仅标题+状态、自动折叠已完成分支、关闭淡入动画）；
// 节点数 ≤ 阈值时完整渲染（预览/动画/展开）。阈值由节点总数（pipeline 节点 + S3 派生子节点）派生，
// 与 deriveMetrics.nodeCount 同口径（§4.6.4 注），纯前端逻辑、后端零改动。
//
// 单一编码点：阈值常量 + deriveDegraded；FlowGraph 消费 boolean、Vitest 覆盖 49 vs 51 翻转。

import { deriveMetrics, type MetricsState } from "./metrics";

/** 降级阈值：节点总数 > 50 触发轻量降级（PRD §4.8）。 */
export const DEGRADATION_THRESHOLD = 50;

/**
 * 显示态 → 是否轻量降级（纯派生）。
 * 节点总数 = pipeline 节点 + 派生子节点（与 deriveMetrics.nodeCount 同口径）。
 */
export function deriveDegraded(state: MetricsState): boolean {
  return deriveMetrics(state).nodeCount > DEGRADATION_THRESHOLD;
}

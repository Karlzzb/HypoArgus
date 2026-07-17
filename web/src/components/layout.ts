import type { ChildNode, GraphView } from "../types";

const ROOT = "__start__";
const RADIUS_STEP = 200;

export function layout(graph: GraphView): Map<string, { x: number; y: number }> {
  const pos = new Map<string, { x: number; y: number }>();
  // (1) forward adjacency, skip cond==="replay", dedup + sort for determinism
  const children = new Map<string, string[]>();
  for (const n of graph.nodes) children.set(n.id, []);
  for (const e of graph.edges) {
    if (e.cond === "replay") continue;
    if (!children.has(e.source)) children.set(e.source, []);
    children.get(e.source)!.push(e.target);
  }
  for (const [k, v] of children) children.set(k, [...new Set(v)].sort());
  // (2) BFS depth from ROOT
  const depth = new Map<string, number>();
  if (graph.nodes.some((n) => n.id === ROOT)) depth.set(ROOT, 0);
  const q = [ROOT];
  while (q.length) {
    const cur = q.shift()!;
    const d = depth.get(cur) ?? 0;
    for (const nxt of children.get(cur) ?? []) {
      if (!depth.has(nxt)) {
        depth.set(nxt, d + 1);
        q.push(nxt);
      }
    }
  }
  // (3) orphans → depth beyond max, become roots
  let maxDepth = 0;
  for (const d of depth.values()) maxDepth = Math.max(maxDepth, d);
  for (const n of graph.nodes) if (!depth.has(n.id)) depth.set(n.id, (maxDepth += 1));
  // (4) tree parent via BFS from roots (nodes with no incoming forward edge)
  const parent = new Map<string, string | null>();
  for (const n of graph.nodes) parent.set(n.id, null);
  const targeted = new Set<string>();
  for (const e of graph.edges) if (e.cond !== "replay") targeted.add(e.target);
  const roots: string[] = [];
  if (graph.nodes.some((n) => n.id === ROOT)) roots.push(ROOT);
  for (const n of graph.nodes) if (n.id !== ROOT && !targeted.has(n.id)) roots.push(n.id);
  roots.sort();
  const seen = new Set(roots);
  const bq = [...roots];
  while (bq.length) {
    const cur = bq.shift()!;
    for (const c of children.get(cur) ?? []) {
      if (!seen.has(c)) {
        seen.add(c);
        parent.set(c, cur);
        bq.push(c);
      }
    }
  }
  const treeChildren = new Map<string, string[]>();
  for (const n of graph.nodes) treeChildren.set(n.id, []);
  for (const n of graph.nodes) {
    const p = parent.get(n.id);
    if (p) treeChildren.get(p)!.push(n.id);
  }
  for (const [k, v] of treeChildren) treeChildren.set(k, v.sort());
  // (5) leaf count post-order
  const leafCount = new Map<string, number>();
  const countLeaves = (id: string): number => {
    if (leafCount.has(id)) return leafCount.get(id)!;
    const kids = treeChildren.get(id) ?? [];
    const c = kids.length === 0 ? 1 : kids.reduce((s, k) => s + countLeaves(k), 0);
    leafCount.set(id, c);
    return c;
  };
  for (const r of roots) countLeaves(r);
  for (const n of graph.nodes) if (!leafCount.has(n.id)) countLeaves(n.id);
  // (6) angular sector allocation + position; root sector [-π, π] (midpoint 0 → +x spoke)
  const TWO_PI = Math.PI * 2;
  const totalLeaves = roots.reduce((s, r) => s + (leafCount.get(r) ?? 1), 0) || 1;
  let cursor = -Math.PI;
  const assignSector = (id: string, a0: number, a1: number) => {
    const d = depth.get(id) ?? 0;
    const angle = (a0 + a1) / 2;
    const r = d * RADIUS_STEP;
    pos.set(id, { x: r * Math.cos(angle), y: r * Math.sin(angle) });
    const kids = treeChildren.get(id) ?? [];
    const span = a1 - a0;
    const lc = leafCount.get(id) ?? 1;
    let c = a0;
    for (const k of kids) {
      const kl = leafCount.get(k) ?? 1;
      const sub = span * (kl / lc);
      assignSector(k, c, c + sub);
      c += sub;
    }
  };
  for (const r of roots) {
    const rl = leafCount.get(r) ?? 1;
    const span = TWO_PI * (rl / totalLeaves);
    assignSector(r, cursor, cursor + span);
    cursor += span;
  }
  for (const n of graph.nodes) if (!pos.has(n.id)) pos.set(n.id, { x: 0, y: 0 });
  return pos;
}

// --------------------------------------------------------------------------- //
// S3：派生子节点定位——纯函数，与 layout 同居此模块（S2 既立「定位在 layout.ts」之约）。
// 子节点按父聚合成列、落在父右侧、纵向居中展开；父隐藏则子亦隐藏。
// --------------------------------------------------------------------------- //

/** 子节点列相对父节点的偏移（避开 +x 主干下一节点）。 */
const CHILD_DX = 150;
const CHILD_GAP = 56;

export interface ChildPlacement {
  /** 子节点合成 id（与 ChildNode.id 同源）。 */
  id: string;
  parentId: string;
  position: { x: number; y: number };
  hidden: boolean;
}

/**
 * 给定派生子节点 + 父节点定位 + 隐藏父集合，算每个子节点的定位与可见性。
 * 确定性：按 children 顺序、父内索引居中展开（i-(n-1)/2）。
 */
export function positionChildren(
  children: ChildNode[],
  parentPos: Map<string, { x: number; y: number }>,
  hiddenParentIds: Set<string>,
): ChildPlacement[] {
  const byParent = new Map<string, ChildNode[]>();
  for (const c of children) {
    const arr = byParent.get(c.parentId);
    if (arr) arr.push(c);
    else byParent.set(c.parentId, [c]);
  }
  const out: ChildPlacement[] = [];
  for (const [parentId, kids] of byParent) {
    const pp = parentPos.get(parentId) ?? { x: 0, y: 0 };
    const hidden = hiddenParentIds.has(parentId);
    const n = kids.length;
    kids.forEach((c, i) => {
      out.push({
        id: c.id,
        parentId,
        position: { x: pp.x + CHILD_DX, y: pp.y + (i - (n - 1) / 2) * CHILD_GAP },
        hidden,
      });
    });
  }
  return out;
}

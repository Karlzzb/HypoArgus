import { describe, it, expect } from "vitest";
import { layout, positionChildren } from "./layout";
import type { ChildNode, GraphEdge, GraphNode, GraphView } from "../types";

/** 构造 GraphView 的小工具：只给 nodes/edges，warnings 默认空。 */
function gv(
  nodes: GraphNode[],
  edges: GraphEdge[],
  warnings: string[] = [],
): GraphView {
  return { nodes, edges, warnings };
}

/** 最小节点构造器：只关心 id，其余字段填默认值。 */
function node(id: string): GraphNode {
  return { id, label: id, type: "llm", color: null, visible: true, interrupt: false };
}

/** 无条件边。 */
function edge(source: string, target: string, cond: string | null = null, max: number | null = null): GraphEdge {
  return { source, target, cond, max };
}

describe("layout: slice 1 — empty graph", () => {
  it("returns an empty map for an empty graph", () => {
    const pos = layout(gv([], []));
    expect(pos.size).toBe(0);
  });
});

describe("layout: slice 2 — root at origin", () => {
  it("places __start__ at {0,0}", () => {
    const pos = layout(gv([node("__start__")], []));
    expect(pos.get("__start__")).toEqual({ x: 0, y: 0 });
  });
});

describe("layout: slice 3 — linear chain is a single spoke along +x", () => {
  it("places a at {200,0} and b at {400,0} for __start__→a→b", () => {
    const pos = layout(
      gv(
        [node("__start__"), node("a"), node("b")],
        [edge("__start__", "a"), edge("a", "b")],
      ),
    );
    expect(pos.get("__start__")).toEqual({ x: 0, y: 0 });
    expect(pos.get("a")).toEqual({ x: 200, y: 0 });
    expect(pos.get("b")).toEqual({ x: 400, y: 0 });
  });
});

describe("layout: slice 4 — replay edge does not re-parent ancestors", () => {
  it("keeps parse+partition at depth 1 (x===200) despite a replay back-edge", () => {
    // __start__ → parse+partition → hitl1
    // hitl1 → parse+partition (cond="replay", max=3)  ← back-edge to ancestor
    const pos = layout(
      gv(
        [node("__start__"), node("parse+partition"), node("hitl1")],
        [
          edge("__start__", "parse+partition"),
          edge("parse+partition", "hitl1"),
          edge("hitl1", "parse+partition", "replay", 3),
        ],
      ),
    );
    // parse+partition must stay at depth 1 → r=200 along the +x spoke.
    expect(pos.get("parse+partition")).toEqual({ x: 200, y: 0 });
    // hitl1 at depth 2 → r=400 along +x.
    expect(pos.get("hitl1")!.x).toBe(400);
    expect(pos.get("hitl1")!.y).toBe(0);
  });
});

describe("layout: slice 5 — branching gives children distinct, symmetric angles", () => {
  it("two leaf children of __start__ sit on opposite sides of the x-axis", () => {
    // __start__ → leafA, __start__ → leafB (both leaves)
    const pos = layout(
      gv(
        [node("__start__"), node("leafA"), node("leafB")],
        [edge("__start__", "leafA"), edge("__start__", "leafB")],
      ),
    );
    expect(pos.get("__start__")).toEqual({ x: 0, y: 0 });
    const a = pos.get("leafA")!;
    const b = pos.get("leafB")!;
    // Same radius (depth 1 → 200), opposite y signs, equal magnitude.
    expect(a.x).toBeCloseTo(b.x, 10);
    expect(a.y).toBeCloseTo(-b.y, 10);
    expect(a.y).not.toBe(0);
    expect(b.y).not.toBe(0);
    // radius sanity: depth 1 → 200
    const rA = Math.hypot(a.x, a.y);
    expect(rA).toBeCloseTo(200, 6);
  });
});

describe("layout: slice 6 — sector span is proportional to leaf count", () => {
  it("a subtree with 2 leaves gets ~2× the angular span of a 1-leaf sibling", () => {
    // root __start__ has two children: A (with 2 leaves) and B (1 leaf).
    // Root partitions the full 2π between A and B by leaf count (2:1),
    // so A_span ≈ 4π/3 and B_span ≈ 2π/3.
    const pos = layout(
      gv(
        [
          node("__start__"),
          node("A"),
          node("a1"),
          node("a2"),
          node("B"),
        ],
        [
          edge("__start__", "A"),
          edge("__start__", "B"),
          edge("A", "a1"),
          edge("A", "a2"),
        ],
      ),
    );
    // Derive angles of A's two leaf children (depth 2 → r=400).
    const a1 = pos.get("a1")!;
    const a2 = pos.get("a2")!;
    const ang1 = Math.atan2(a1.y, a1.x);
    const ang2 = Math.atan2(a2.y, a2.x);
    // For 2 equal sub-sectors, the gap between consecutive leaf midpoints
    // equals the sub-span, so the parent sector span = 2 × gap.
    const gap = Math.abs(ang2 - ang1);
    const spanA = 2 * gap;
    // Root has only A and B as children → they partition the full circle.
    const spanB = 2 * Math.PI - spanA;
    // A's span should be ~2× B's span (leaf-count ratio 2:1).
    expect(spanA).toBeCloseTo(2 * spanB, 5);
    // Absolute sanity: A ≈ 4π/3, B ≈ 2π/3.
    expect(spanA).toBeCloseTo((4 * Math.PI) / 3, 4);
    expect(spanB).toBeCloseTo((2 * Math.PI) / 3, 4);
  });
});

describe("layout: slice 7 — a subtree's angles stay within its parent sector", () => {
  it("A's descendants all lie in A's sector and do not overflow into B", () => {
    // root → A → {a1, a2}; root → B (leaf).
    // A's sector is [−π, π/3]; B's sector is [π/3, π].
    const pos = layout(
      gv(
        [node("__start__"), node("A"), node("a1"), node("a2"), node("B")],
        [
          edge("__start__", "A"),
          edge("__start__", "B"),
          edge("A", "a1"),
          edge("A", "a2"),
        ],
      ),
    );
    const ang = (id: string) => {
      const p = pos.get(id)!;
      return Math.atan2(p.y, p.x);
    };
    const a1 = ang("a1");
    const a2 = ang("a2");
    const bAng = ang("B");
    // A's sector spans from −π to π/3 (boundary = π/3).
    const boundary = Math.PI / 3;
    expect(a1).toBeGreaterThanOrEqual(-Math.PI);
    expect(a1).toBeLessThanOrEqual(boundary);
    expect(a2).toBeGreaterThanOrEqual(-Math.PI);
    expect(a2).toBeLessThanOrEqual(boundary);
    // B sits strictly beyond the boundary.
    expect(bAng).toBeGreaterThan(boundary);
  });
});

describe("layout: slice 8 — determinism", () => {
  it("two calls over the same graph yield identical positions", () => {
    const g = gv(
      [node("__start__"), node("A"), node("a1"), node("a2"), node("B")],
      [
        edge("__start__", "A"),
        edge("__start__", "B"),
        edge("A", "a1"),
        edge("A", "a2"),
      ],
    );
    const first = layout(g);
    const second = layout(g);
    expect([...second.entries()]).toEqual([...first.entries()]);
  });
});

describe("layout: slice 9 — orphan node still gets a position", () => {
  it("places a disconnected orphan with a positive radius", () => {
    // __start__ → a, plus a disconnected orphan node.
    const pos = layout(
      gv(
        [node("__start__"), node("a"), node("orphan")],
        [edge("__start__", "a")],
      ),
    );
    expect(pos.has("orphan")).toBe(true);
    const o = pos.get("orphan")!;
    const r = Math.hypot(o.x, o.y);
    // Orphan becomes its own root at depth beyond the chain → radius > 0.
    expect(r).toBeGreaterThan(0);
  });
});

/** The real HypoArgus pipeline graph: linear chain + a replay back-edge (9 nodes). */
const GRAPH_REAL: GraphView = gv(
  [
    node("__start__"),
    node("parse+partition"),
    node("hitl1"),
    node("hypothesis_propose"),
    node("retrieval"),
    node("judgment"),
    node("rewrite_loop"),
    node("hitl2"),
    node("__end__"),
  ],
  [
    edge("__start__", "parse+partition"),
    edge("parse+partition", "hitl1"),
    edge("hitl1", "hypothesis_propose"),
    edge("hypothesis_propose", "retrieval"),
    edge("retrieval", "judgment"),
    edge("judgment", "rewrite_loop"),
    edge("rewrite_loop", "hitl2"),
    edge("hitl2", "__end__"),
    // replay back-edge to ancestor
    edge("hitl1", "parse+partition", "replay", 3),
  ],
);

describe("layout: slice 10 — real 9-node graph smoke", () => {
  it("lays out 9 nodes with __start__ at origin and the chain along +x", () => {
    const pos = layout(GRAPH_REAL);
    expect(pos.size).toBe(9);
    expect(pos.get("__start__")).toEqual({ x: 0, y: 0 });
    // parse+partition at depth 1 → r=200 on the +x spoke.
    const pp = pos.get("parse+partition")!;
    expect(pp.x).toBeCloseTo(200, 6);
    expect(pp.y).toBeCloseTo(0, 6);
    // __end__ positioned (depth 8 → r=1600).
    const end = pos.get("__end__")!;
    expect(Math.hypot(end.x, end.y)).toBeCloseTo(1600, 5);
  });

  it("the replay back-edge does not move parse+partition off depth 1", () => {
    const pos = layout(GRAPH_REAL);
    const pp = pos.get("parse+partition")!;
    // Regression: replay must not re-parent parse+partition deeper.
    expect(pp.x).toBe(200);
    expect(pp.y).toBe(0);
  });
});

// --------------------------------------------------------------------------- //
// S3：派生子节点定位（positionChildren）——纯函数，父右侧成列、纵向居中。
// --------------------------------------------------------------------------- //

const CHILD_DX = 150;
const CHILD_GAP = 56;

/** 最小 ChildNode（定位只读 id/parentId，detail 形状无关紧要）。 */
function child(id: string, parentId: string): ChildNode {
  return { id, parentId, kind: "citation", label: id, detail: { sourceId: id, kind: "network", origin: "", title: null, snippet: "", locator: null } };
}

describe("positionChildren", () => {
  it("empty children → no placements", () => {
    expect(positionChildren([], new Map(), new Set())).toEqual([]);
  });

  it("clusters children in a column to the right of the parent, vertically centered", () => {
    const parentPos = new Map([["retrieval", { x: 200, y: 0 }]]);
    const kids = [child("retrieval#citation#0", "retrieval"), child("retrieval#citation#1", "retrieval"), child("retrieval#citation#2", "retrieval")];
    const out = positionChildren(kids, parentPos, new Set());
    expect(out).toHaveLength(3);
    // 父右侧成列、纵向居中：x = px+DX，y = py + (i-1)*GAP。
    expect(out.map((p) => p.position.x)).toEqual([350, 350, 350]);
    expect(out.map((p) => p.position.y)).toEqual([0 - CHILD_GAP, 0, 0 + CHILD_GAP]);
    expect(out.every((p) => p.hidden === false)).toBe(true);
    expect(out.map((p) => p.id)).toEqual(["retrieval#citation#0", "retrieval#citation#1", "retrieval#citation#2"]);
  });

  it("a single child sits exactly at parent y (centered)", () => {
    const parentPos = new Map([["judgment", { x: 400, y: 120 }]]);
    const out = positionChildren([child("judgment#argument#0", "judgment")], parentPos, new Set());
    expect(out[0].position).toEqual({ x: 400 + CHILD_DX, y: 120 });
  });

  it("hides all children of a hidden parent", () => {
    const parentPos = new Map([["retrieval", { x: 200, y: 0 }]]);
    const out = positionChildren([child("c0", "retrieval")], parentPos, new Set(["retrieval"]));
    expect(out[0].hidden).toBe(true);
  });

  it("parents without a recorded position fall back to origin (0,0)", () => {
    const out = positionChildren([child("c0", "rewrite_loop")], new Map(), new Set());
    expect(out[0].position).toEqual({ x: CHILD_DX, y: 0 });
  });

  it("multiple parents each center independently on their own parent position", () => {
    const parentPos = new Map([
      ["retrieval", { x: 200, y: -100 }],
      ["judgment", { x: 600, y: 100 }],
    ]);
    const kids = [
      child("r0", "retrieval"), child("r1", "retrieval"),
      child("j0", "judgment"),
    ];
    const out = positionChildren(kids, parentPos, new Set());
    const r0 = out.find((p) => p.id === "r0")!;
    const r1 = out.find((p) => p.id === "r1")!;
    const j0 = out.find((p) => p.id === "j0")!;
    // retrieval 两子居中于 y=-100：r0=-128、r1=-72。
    expect(r0.position).toEqual({ x: 200 + CHILD_DX, y: -100 - CHILD_GAP / 2 });
    expect(r1.position).toEqual({ x: 200 + CHILD_DX, y: -100 + CHILD_GAP / 2 });
    // judgment 单子居中于 y=100。
    expect(j0.position).toEqual({ x: 600 + CHILD_DX, y: 100 });
  });
});

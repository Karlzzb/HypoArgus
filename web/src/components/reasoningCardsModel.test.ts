import { describe, expect, it } from "vitest";
import type { ChildNode } from "../types";
import { cardsForGroup, type ReasoningCardCtx } from "./reasoningCardsModel";
import type { CotGroup } from "../ws/syncReduce";

function group(over: Partial<CotGroup> = {}): CotGroup {
  return {
    key: "judgment#0",
    nodeId: "judgment",
    instance: 0,
    tokens: [],
    fullThought: "",
    outputs: [],
    toolCalls: [],
    done: false,
    ...over,
  };
}

function argChild(id: string): ChildNode {
  return {
    id: `judgment#argument#${id}`,
    parentId: "judgment",
    kind: "argument",
    label: id,
    detail: {
      argumentId: id,
      content: "",
      argumentType: "main_claim",
      status: "credible",
      mergeAction: null,
      mergeActivatedHypothesisIds: [],
      hypotheses: [],
    },
  };
}

const ctx = (over: Partial<ReasoningCardCtx> = {}): ReasoningCardCtx => ({
  finalOutput: undefined,
  children: [],
  ...over,
});

describe("cardsForGroup", () => {
  it("未完成时不展示派生子节点（避免对流式产出下结论）", () => {
    const c = cardsForGroup(
      group({ nodeId: "judgment", done: false }),
      ctx({ children: [argChild("node_001")] }),
    );
    expect(c).toEqual([]);
  });

  it("完成时复用 state.children 中 parentId 命中的派生子节点（零重复派生）", () => {
    const c = cardsForGroup(
      group({ nodeId: "judgment", done: true }),
      ctx({
        children: [
          argChild("node_001"),
          argChild("node_002"),
          { ...argChild("x"), parentId: "retrieval" },
        ],
      }),
    );
    expect(c).toHaveLength(2);
    expect((c[0] as ChildNode).label).toBe("node_001");
    expect((c[1] as ChildNode).label).toBe("node_002");
  });

  it("从中间产出识别 ChunkScores 评分点卡片（depth/overlap 并行数组）", () => {
    const c = cardsForGroup(
      group({
        nodeId: "parse+partition",
        done: true,
        outputs: [{ depth: [9, 8, 7], overlap: [6, 5, 4] }],
      }),
      ctx(),
    );
    expect(c).toHaveLength(1);
    expect(c[0]).toEqual({
      kind: "scores",
      rows: [
        { chunk: 1, depth: 9, overlap: 6 },
        { chunk: 2, depth: 8, overlap: 5 },
        { chunk: 3, depth: 7, overlap: 4 },
      ],
    });
  });

  it("ChunkScores 可包在 chunk_scores 键下", () => {
    const c = cardsForGroup(
      group({
        nodeId: "parse+partition",
        done: true,
        outputs: [{ chunk_scores: { depth: [3], overlap: [2] } }],
      }),
      ctx(),
    );
    expect(c).toHaveLength(1);
    expect((c[0] as { kind: string; rows: unknown[] }).rows).toEqual([
      { chunk: 1, depth: 3, overlap: 2 },
    ]);
  });

  it("depth / overlap 长度不一致时按较长者配对、缺位补 0", () => {
    const c = cardsForGroup(
      group({ nodeId: "parse+partition", done: true, outputs: [{ depth: [1, 2] }] }),
      ctx(),
    );
    expect((c[0] as { rows: unknown[] }).rows).toEqual([
      { chunk: 1, depth: 1, overlap: 0 },
      { chunk: 2, depth: 2, overlap: 0 },
    ]);
  });

  it("同一形状的评分产出重复出现时去重", () => {
    const sc = { depth: [1], overlap: [1] };
    const c = cardsForGroup(
      group({ nodeId: "parse+partition", done: true, outputs: [sc, sc] }),
      ctx(),
    );
    expect(c).toHaveLength(1);
  });

  it("非评分、非派生父的产出不产卡片", () => {
    const c = cardsForGroup(
      group({ nodeId: "hitl1", done: true, outputs: [{ unrelated: "x" }] }),
      ctx(),
    );
    expect(c).toEqual([]);
  });

  it("ChunkScores 仅作为流式 fullThought 存在时，完成后解析为评分卡", () => {
    const c = cardsForGroup(
      group({
        nodeId: "parse+partition",
        done: true,
        fullThought: '{"depth": [9, 8], "overlap": [6, 5]}',
      }),
      ctx(),
    );
    expect(c).toHaveLength(1);
    expect((c[0] as { rows: unknown[] }).rows).toEqual([
      { chunk: 1, depth: 9, overlap: 6 },
      { chunk: 2, depth: 8, overlap: 5 },
    ]);
  });

  it("fullThought 为散文（带 thinking 的真实调用）时不产评分卡、不抛", () => {
    const c = cardsForGroup(
      group({
        nodeId: "parse+partition",
        done: true,
        fullThought: "这是一段思考散文，不是 JSON。",
      }),
      ctx(),
    );
    expect(c).toEqual([]);
  });
});

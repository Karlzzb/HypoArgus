import { describe, it, expect } from "vitest";
import { resolveModalContent, type ModalState } from "./nodeDetail";
import type { ChildNode } from "../types";
import type { CotGroup, NodeRuntime } from "../ws/syncReduce";

// S4 类型适配详情弹窗——纯选择 seam resolveModalContent 的行为覆盖。
// 该 seam 是弹窗「类型适配」的唯一真相：给定选中目标 + 显示态 → 规范化 ModalContent。
// 后端零改动；全部数据来自既有显示态（NodeRuntime / CotGroup / ChildNode / hitl）。

function mkState(p: Partial<ModalState> = {}): ModalState {
  return {
    graph: null,
    nodes: {},
    cotGroups: [],
    hitl: null,
    children: [],
    ...p,
  };
}

const citationChild: ChildNode = {
  id: "retrieval#citation#0",
  parentId: "retrieval",
  kind: "citation",
  label: "pubmed.example",
  detail: {
    sourceId: "src-A",
    kind: "network",
    origin: "pubmed.example",
    title: "tA",
    snippet: "snip",
    locator: "https://a.example/0",
  },
};

const argumentChild: ChildNode = {
  id: "judgment#argument#0",
  parentId: "judgment",
  kind: "argument",
  label: "n-p0-0",
  detail: {
    argumentId: "n-p0-0",
    content: "论点内容",
    argumentType: "main_claim",
    status: "credible",
    mergeAction: "replace",
    mergeActivatedHypothesisIds: ["h1"],
    hypotheses: [
      { hypothesisId: "h1", text: "X", relation: "oppose", status: "supported", confidence: 0.82 },
    ],
  },
};

const paragraphChild: ChildNode = {
  id: "rewrite_loop#paragraph#0",
  parentId: "rewrite_loop",
  kind: "paragraph",
  label: "p0",
  detail: {
    paragraphId: "p0",
    originalText: "orig0",
    proposedText: "revised0",
    citationIds: [],
    citations: [],
  },
};

describe("resolveModalContent: 空与未知", () => {
  it("null 选中 → null", () => {
    expect(resolveModalContent(null, mkState())).toBeNull();
  });
  it("未知 child id → null", () => {
    expect(resolveModalContent({ kind: "child", id: "nope" }, mkState())).toBeNull();
  });
  it("未知 node id → 回退空 pipeline 视图（不抛）", () => {
    const r = resolveModalContent({ kind: "node", id: "ghost" }, mkState());
    expect(r?.kind).toBe("pipeline");
  });
});

describe("resolveModalContent: 子节点（citation/argument/paragraph）", () => {
  it("citation 子节点 → citation 内容（label + detail）", () => {
    const r = resolveModalContent(
      { kind: "child", id: "retrieval#citation#0" },
      mkState({ children: [citationChild] }),
    );
    expect(r).toEqual({
      kind: "citation",
      label: "pubmed.example",
      detail: citationChild.detail,
    });
  });
  it("argument 子节点 → argument 内容（hypotheses + merge + status）", () => {
    const r = resolveModalContent(
      { kind: "child", id: "judgment#argument#0" },
      mkState({ children: [argumentChild] }),
    );
    expect(r).toEqual({
      kind: "argument",
      label: "n-p0-0",
      detail: argumentChild.detail,
    });
  });
  it("paragraph 子节点 → paragraph 内容（原文 × 提议）", () => {
    const r = resolveModalContent(
      { kind: "child", id: "rewrite_loop#paragraph#0" },
      mkState({ children: [paragraphChild] }),
    );
    expect(r).toEqual({
      kind: "paragraph",
      label: "p0",
      detail: paragraphChild.detail,
    });
  });
});

describe("resolveModalContent: 顶层流水线节点", () => {
  const rt: NodeRuntime = {
    status: "done",
    instance: 0,
    label: "Judgment",
    type: "llm",
    outputs: [],
    finalOutput: { verdict: "credible" },
    triggerCount: 1,
  };
  const grp: CotGroup = {
    key: "judgment#0",
    nodeId: "judgment",
    instance: 0,
    tokens: ["He", "llo"],
    fullThought: "Hello",
    outputs: [],
    toolCalls: [],
    done: true,
  };

  it("judgment → thought + finalOutput，无工具调用", () => {
    const r = resolveModalContent(
      { kind: "node", id: "judgment" },
      mkState({ nodes: { judgment: rt }, cotGroups: [grp] }),
    );
    expect(r?.kind).toBe("pipeline");
    if (r?.kind !== "pipeline") throw new Error("expected pipeline");
    expect(r.label).toBe("Judgment");
    expect(r.nodeType).toBe("llm");
    expect(r.status).toBe("done");
    expect(r.thought).toBe("Hello");
    expect(r.hasToolCalls).toBe(false);
    expect(r.finalOutput).toEqual({ verdict: "credible" });
    expect(r.citations).toEqual([]);
  });

  it("fullThought 空时回退 tokens 拼接", () => {
    const g: CotGroup = { ...grp, fullThought: "", tokens: ["A", "B"] };
    const r = resolveModalContent(
      { kind: "node", id: "judgment" },
      mkState({ nodes: { judgment: rt }, cotGroups: [g] }),
    );
    if (r?.kind !== "pipeline") throw new Error("expected pipeline");
    expect(r.thought).toBe("AB");
  });

  it("无 CoT 数据的节点 → 空思考 / 无工具（不抛）", () => {
    const r = resolveModalContent(
      { kind: "node", id: "parse+partition" },
      mkState({
        nodes: {
          "parse+partition": {
            status: "running",
            instance: 0,
            label: "Parse",
            type: "llm",
            outputs: [],
            triggerCount: 1,
          },
        },
      }),
    );
    if (r?.kind !== "pipeline") throw new Error("expected pipeline");
    expect(r.thought).toBe("");
    expect(r.hasToolCalls).toBe(false);
    expect(r.finalOutput).toBeUndefined();
  });

  it("retrieval → 工具调用 + 信源取派生 citation 子节点", () => {
    const rRT: NodeRuntime = {
      status: "done",
      instance: 0,
      label: "Retrieval",
      type: "llm",
      outputs: [],
      finalOutput: { citations: {} },
      triggerCount: 1,
    };
    const rGrp: CotGroup = {
      key: "retrieval#0",
      nodeId: "retrieval",
      instance: 0,
      tokens: [],
      fullThought: "",
      outputs: [],
      toolCalls: [{ name: "search", args: { q: "x" } }],
      done: true,
    };
    const r = resolveModalContent(
      { kind: "node", id: "retrieval" },
      mkState({ nodes: { retrieval: rRT }, cotGroups: [rGrp], children: [citationChild] }),
    );
    if (r?.kind !== "pipeline") throw new Error("expected pipeline");
    expect(r.hasToolCalls).toBe(true);
    expect(r.toolCalls).toEqual([{ name: "search", args: { q: "x" } }]);
    expect(r.citations).toEqual([citationChild.detail]);
  });

  it("非 retrieval 节点 → 信源为空（不取他父子节点）", () => {
    const r = resolveModalContent(
      { kind: "node", id: "judgment" },
      mkState({ nodes: { judgment: rt }, cotGroups: [grp], children: [citationChild] }),
    );
    if (r?.kind !== "pipeline") throw new Error("expected pipeline");
    expect(r.citations).toEqual([]);
  });
});

describe("resolveModalContent: HITL 节点（复用 human_pause.detail）", () => {
  it("hitl2 有人工干预面 → hitl 内容 + paragraphs（US §4.4.6）", () => {
    const s = mkState({
      hitl: {
        nodeId: "hitl2",
        question: "是否采纳重写？",
        hint: "pass/decide",
        detail: {
          review: {
            paragraphs: [
              { paragraph_id: "p0", original_text: "o", proposed_text: "p" },
            ],
            has_pending: true,
          },
        },
      },
    });
    const r = resolveModalContent({ kind: "node", id: "hitl2" }, s);
    expect(r?.kind).toBe("hitl");
    if (r?.kind !== "hitl") throw new Error("expected hitl");
    expect(r.isHitl2).toBe(true);
    expect(r.question).toBe("是否采纳重写？");
    // 段落归一为 camelCase（与 ParagraphDetail 同形），不外泄 snake_case。
    expect(r.paragraphs).toEqual([
      { paragraphId: "p0", originalText: "o", proposedText: "p" },
    ]);
    expect(r.argumentTree).toEqual([]);
  });

  it("hitl1 有人工干预面 → hitl 内容 + argument_tree", () => {
    const s = mkState({
      hitl: {
        nodeId: "hitl1",
        question: "段落切分是否合理？",
        hint: "skip/accept/edit/replay",
        detail: { argument_tree: [{ argument_id: "a-0" }] },
      },
    });
    const r = resolveModalContent({ kind: "node", id: "hitl1" }, s);
    if (r?.kind !== "hitl") throw new Error("expected hitl");
    expect(r.isHitl2).toBe(false);
    expect(r.argumentTree).toEqual([{ argument_id: "a-0" }]);
    expect(r.paragraphs).toEqual([]);
  });

  it("按 payload 形状判别（非 nodeId）：review.paragraphs 在即 hitl2 视图", () => {
    // nodeId 标记为 hitl1，但 payload 形状是 hitl2（review.paragraphs）→ 按 形状 路由为 hitl2。
    const s = mkState({
      hitl: {
        nodeId: "hitl1",
        question: "q",
        hint: "h",
        detail: { review: { paragraphs: [{ paragraph_id: "px", original_text: "a", proposed_text: "b" }], has_pending: true } },
      },
    });
    const r = resolveModalContent({ kind: "node", id: "hitl1" }, s);
    if (r?.kind !== "hitl") throw new Error("expected hitl");
    expect(r.isHitl2).toBe(true);
    expect(r.paragraphs).toHaveLength(1);
    expect(r.argumentTree).toEqual([]);
  });

  it("点击 hitl2 但人工干预面在 hitl1 → 回退 pipeline 视图", () => {
    const rt2: NodeRuntime = {
      status: "done",
      instance: 0,
      label: "HITL2",
      type: "human",
      outputs: [],
      finalOutput: "final",
      triggerCount: 1,
    };
    const s = mkState({
      nodes: { hitl2: rt2 },
      hitl: { nodeId: "hitl1", question: "q", hint: "h", detail: {} },
    });
    const r = resolveModalContent({ kind: "node", id: "hitl2" }, s);
    expect(r?.kind).toBe("pipeline");
  });

  it("hitl detail 缺字段时安全降级（不抛）", () => {
    const s2 = mkState({ hitl: { nodeId: "hitl2", question: "q", hint: "h", detail: {} } });
    const r2 = resolveModalContent({ kind: "node", id: "hitl2" }, s2);
    if (r2?.kind !== "hitl") throw new Error("expected hitl");
    expect(r2.paragraphs).toEqual([]);
    const s1 = mkState({ hitl: { nodeId: "hitl1", question: "q", hint: "h", detail: {} } });
    const r1 = resolveModalContent({ kind: "node", id: "hitl1" }, s1);
    if (r1?.kind !== "hitl") throw new Error("expected hitl");
    expect(r1.argumentTree).toEqual([]);
  });
});

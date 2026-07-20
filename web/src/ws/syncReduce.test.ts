import { describe, it, expect } from "vitest";
import { initialDisplayState, syncReduce, type DisplayState } from "./syncReduce";
import type { GraphStaticPayload, WsMessage } from "../types";

function msg(
  event_type: WsMessage["event_type"],
  payload: Record<string, unknown>,
  overrides: Partial<WsMessage> = {},
): WsMessage {
  return {
    session_id: "s1",
    trace_id: "t1",
    event_seq: 0,
    event_type,
    payload,
    ...overrides,
  };
}

const GRAPH_STATIC: GraphStaticPayload = {
  nodes: [
    { id: "__start__", label: "Start", type: "system", color: null, visible: true, interrupt: false },
    { id: "hitl1", label: "HITL1", type: "human", color: "#f59e0b", visible: true, interrupt: true },
    { id: "hitl2", label: "HITL2", type: "human", color: "#ef4444", visible: true, interrupt: true },
    { id: "__end__", label: "End", type: "system", color: null, visible: true, interrupt: false },
  ],
  edges: [
    { source: "__start__", target: "hitl1", cond: null, max: null },
    { source: "hitl1", target: "hitl2", cond: null, max: null },
    { source: "hitl1", target: "parse+partition", cond: "replay", max: 3 },
    { source: "hitl2", target: "__end__", cond: null, max: null },
  ],
  warnings: [],
};

describe("syncReduce: graph_static", () => {
  it("renders the static skeleton from graph_static (visible nodes + edges + warnings)", () => {
    const next = syncReduce(
      initialDisplayState(),
      msg("graph_static", GRAPH_STATIC as unknown as Record<string, unknown>, {
        trace_id: "",
        event_seq: -1,
      }),
    );
    expect(next.graph).not.toBeNull();
    expect(next.graph!.nodes).toHaveLength(4);
    expect(next.graph!.nodes.map((n) => n.id)).toEqual([
      "__start__",
      "hitl1",
      "hitl2",
      "__end__",
    ]);
    expect(next.graph!.edges).toHaveLength(4);
    expect(next.graph!.edges[2]).toMatchObject({
      source: "hitl1",
      target: "parse+partition",
      cond: "replay",
      max: 3,
    });
    expect(next.graph!.warnings).toEqual([]);
    // graph_static 不改变运行态 / phase。
    expect(next.phase).toBe("idle");
    expect(next.currentTraceId).toBeNull();
  });
});

describe("syncReduce: trace_start", () => {
  it("clears dynamic data, sets current trace, and resets max event_seq", () => {
    const prior = syncReduce(
      initialDisplayState(),
      msg("graph_static", GRAPH_STATIC as unknown as Record<string, unknown>, {
        trace_id: "",
        event_seq: -1,
      }),
    );
    // 预置一些动态态，验证 trace_start 会清空。
    const withDynamics: typeof prior = {
      ...prior,
      phase: "running",
      currentTraceId: "t0",
      maxEventSeq: 5,
      nodes: { hitl1: { status: "done", instance: 0, outputs: [], triggerCount: 1 } },
      cotGroups: [
        { key: "hitl1#0", nodeId: "hitl1", instance: 0, tokens: ["x"], fullThought: "x", outputs: [], toolCalls: [], done: true },
      ],
      hitl: { nodeId: "hitl1", question: "q", hint: "h", detail: {} },
      abortReason: "GRAPH_TIMEOUT",
    };

    const next = syncReduce(withDynamics, msg("trace_start", {}));
    expect(next.phase).toBe("running");
    expect(next.currentTraceId).toBe("t1");
    // trace_start 是当前 trace 的第一条（event_seq=0），故 maxEventSeq 推进到 0。
    expect(next.maxEventSeq).toBe(0);
    // 动态态被清空。
    expect(next.nodes).toEqual({});
    expect(next.cotGroups).toEqual([]);
    expect(next.hitl).toBeNull();
    expect(next.abortReason).toBeNull();
    // 静态骨架保留。
    expect(next.graph).not.toBeNull();
  });
});

/** 已进入 trace（trace_start 后）的初始态，便于后续规则测试。 */
function inTrace() {
  return syncReduce(initialDisplayState(), msg("trace_start", {}, { trace_id: "t1", event_seq: 0 }));
}
// 上面 inTrace 返回态的 currentTraceId/maxEventSeq，供构造消息对齐。
const T1 = { trace_id: "t1" };

describe("syncReduce: node_start / node_output / node_end", () => {
  it("node_start marks the node running with instance + label + input", () => {
    const next = syncReduce(
      inTrace(),
      msg("node_start", {
        node_id: "hitl1",
        node_instance: 0,
        label: "HITL1",
        type: "human",
        color: "#f59e0b",
        input: { doc: "x" },
      }, { ...T1, event_seq: 1 }),
    );
    expect(next.nodes["hitl1"]).toMatchObject({
      status: "running",
      instance: 0,
      label: "HITL1",
      type: "human",
      color: "#f59e0b",
      triggerCount: 1,
    });
    expect(next.nodes["hitl1"].input).toEqual({ doc: "x" });
    expect(next.maxEventSeq).toBe(1);
  });

  it("node_output appends intermediate output to the node + CoT group", () => {
    const started = syncReduce(
      inTrace(),
      msg("node_start", {
        node_id: "judgment", node_instance: 0, label: "Judgment", type: "llm", color: null, input: null,
      }, { ...T1, event_seq: 1 }),
    );
    const next = syncReduce(
      started,
      msg("node_output", { node_id: "judgment", node_instance: 0, output: { verdict: "credible" } }, { ...T1, event_seq: 2 }),
    );
    expect(next.nodes["judgment"].outputs).toEqual([{ verdict: "credible" }]);
    const grp = next.cotGroups.find((g) => g.key === "judgment#0");
    expect(grp).toBeDefined();
    expect(grp!.outputs).toEqual([{ verdict: "credible" }]);
  });

  it("node_end marks the node done, stores final output, closes the CoT group", () => {
    const started = syncReduce(
      inTrace(),
      msg("node_start", {
        node_id: "hitl2", node_instance: 0, label: "HITL2", type: "human", color: null, input: null,
      }, { ...T1, event_seq: 1 }),
    );
    const next = syncReduce(
      started,
      msg("node_end", { node_id: "hitl2", node_instance: 0, output: "final" }, { ...T1, event_seq: 2 }),
    );
    expect(next.nodes["hitl2"].status).toBe("done");
    expect(next.nodes["hitl2"].finalOutput).toBe("final");
    expect(next.cotGroups.find((g) => g.key === "hitl2#0")!.done).toBe(true);
  });

  it("replay loop: a second node_start for the same node increments triggerCount + opens a new CoT group", () => {
    const started = syncReduce(
      inTrace(),
      msg("node_start", {
        node_id: "hitl1", node_instance: 0, label: "HITL1", type: "human", color: null, input: null,
      }, { ...T1, event_seq: 1 }),
    );
    const next = syncReduce(
      started,
      msg("node_start", {
        node_id: "hitl1", node_instance: 1, label: "HITL1", type: "human", color: null, input: null,
      }, { ...T1, event_seq: 2 }),
    );
    expect(next.nodes["hitl1"].instance).toBe(1);
    expect(next.nodes["hitl1"].triggerCount).toBe(2);
    expect(next.cotGroups.filter((g) => g.nodeId === "hitl1")).toHaveLength(2);
    expect(next.cotGroups.map((g) => g.instance)).toEqual([0, 1]);
  });
});

describe("syncReduce: laggard / out-of-order discard", () => {
  it("discards a same-trace message whose event_seq < current max", () => {
    const started = syncReduce(
      inTrace(),
      msg("node_start", {
        node_id: "hitl1", node_instance: 0, label: "HITL1", type: "human", color: null, input: null,
      }, { ...T1, event_seq: 5 }),
    );
    expect(started.maxEventSeq).toBe(5);
    // 滞后消息（seq=3 < 5）：丢弃，状态不变。
    const next = syncReduce(
      started,
      msg("node_output", { node_id: "hitl1", node_instance: 0, output: "stale" }, { ...T1, event_seq: 3 }),
    );
    expect(next).toBe(started);
    expect(next.maxEventSeq).toBe(5);
  });

  it("discards messages whose trace_id != current trace", () => {
    const started = syncReduce(
      inTrace(),
      msg("node_start", {
        node_id: "hitl1", node_instance: 0, label: "HITL1", type: "human", color: null, input: null,
      }, { ...T1, event_seq: 1 }),
    );
    const next = syncReduce(
      started,
      msg("node_output", { node_id: "hitl1", node_instance: 0, output: "other-trace" }, { trace_id: "t-other", event_seq: 2 }),
    );
    expect(next).toBe(started);
  });
});

describe("syncReduce: llm_thinking", () => {
  it("appends tokens to the CoT group of the node's current instance (typewriter)", () => {
    const started = syncReduce(
      inTrace(),
      msg("node_start", {
        node_id: "judgment", node_instance: 0, label: "Judgment", type: "llm", color: null, input: null,
      }, { ...T1, event_seq: 1 }),
    );
    const a = syncReduce(started, msg("llm_thinking", { node_id: "judgment", token: "Hel", full_thought: "Hel" }, { ...T1, event_seq: 2 }));
    const b = syncReduce(a, msg("llm_thinking", { node_id: "judgment", token: "lo", full_thought: "Hello" }, { ...T1, event_seq: 3 }));
    const grp = b.cotGroups.find((g) => g.key === "judgment#0")!;
    expect(grp.tokens).toEqual(["Hel", "lo"]);
    expect(grp.fullThought).toBe("Hello");
  });

  it("groups replay-loop tokens under the new instance after a second node_start", () => {
    let s = syncReduce(inTrace(), msg("node_start", {
      node_id: "judgment", node_instance: 0, label: "J", type: "llm", color: null, input: null,
    }, { ...T1, event_seq: 1 }));
    s = syncReduce(s, msg("llm_thinking", { node_id: "judgment", token: "first", full_thought: "first" }, { ...T1, event_seq: 2 }));
    s = syncReduce(s, msg("node_start", {
      node_id: "judgment", node_instance: 1, label: "J", type: "llm", color: null, input: null,
    }, { ...T1, event_seq: 3 }));
    s = syncReduce(s, msg("llm_thinking", { node_id: "judgment", token: "second", full_thought: "second" }, { ...T1, event_seq: 4 }));
    const g0 = s.cotGroups.find((g) => g.key === "judgment#0")!;
    const g1 = s.cotGroups.find((g) => g.key === "judgment#1")!;
    expect(g0.tokens).toEqual(["first"]);
    expect(g1.tokens).toEqual(["second"]);
  });
});

describe("syncReduce: human_pause / stream_finish / stream_abort / heartbeat", () => {
  it("human_pause sets the embedded HITL card + phase awaiting_input", () => {
    const next = syncReduce(
      inTrace(),
      msg("human_pause", {
        node_id: "hitl1",
        question: "请确认段落切分是否合理。",
        hint: "skip/accept/edit/replay",
        detail: { argument_tree: [] },
      }, { ...T1, event_seq: 2 }),
    );
    expect(next.phase).toBe("awaiting_input");
    expect(next.hitl).toEqual({
      nodeId: "hitl1",
      question: "请确认段落切分是否合理。",
      hint: "skip/accept/edit/replay",
      detail: { argument_tree: [] },
    });
  });

  it("human_pause(hitl1) 解析 detail.paragraph_list 为 paragraphOriginals（real 模式原文来源）", () => {
    // real 模式 parse+partition 被 visibility 隐藏、其 node_end 不达前端 → hitl1 detail
    // 是段落原文唯一来源（interrupt 强制可见）。
    const next = syncReduce(
      inTrace(),
      msg("human_pause", {
        node_id: "hitl1",
        question: "请确认段落切分是否合理。",
        hint: "skip/accept/edit/replay",
        detail: {
          argument_tree: [{ argument_id: "a-0", argument_type: "main_claim", parent_id: null, argument_weight: 70, status: "unverified" }],
          paragraph_list: [
            { paragraph_id: "p0", summary: "", original_content: "orig0", argument_tree_ids: ["a-0"] },
            { paragraph_id: "p1", summary: "", original_content: "orig1", argument_tree_ids: [] },
          ],
        },
      }, { ...T1, event_seq: 2 }),
    );
    expect(next.paragraphOriginals.get("p0")).toBe("orig0");
    expect(next.paragraphOriginals.get("p1")).toBe("orig1");
    expect(next.hitl?.nodeId).toBe("hitl1");
  });

  it("stream_finish ends the run (phase done, card cleared)", () => {
    const paused = syncReduce(inTrace(), msg("human_pause", {
      node_id: "hitl1", question: "q", hint: "h", detail: {},
    }, { ...T1, event_seq: 2 }));
    const next = syncReduce(paused, msg("stream_finish", {}, { ...T1, event_seq: 9 }));
    expect(next.phase).toBe("done");
    expect(next.hitl).toBeNull();
  });

  it("stream_abort stops waiting (phase aborted, reason stored)", () => {
    const next = syncReduce(inTrace(), msg("stream_abort", { abort_reason: "GRAPH_TIMEOUT" }, { ...T1, event_seq: 9 }));
    expect(next.phase).toBe("aborted");
    expect(next.abortReason).toBe("GRAPH_TIMEOUT");
  });

  it("heartbeat is ignored (state unchanged, no maxEventSeq effect)", () => {
    const started = syncReduce(inTrace(), msg("node_start", {
      node_id: "hitl1", node_instance: 0, label: "HITL1", type: "human", color: null, input: null,
    }, { ...T1, event_seq: 1 }));
    const next = syncReduce(started, msg("heartbeat", {}, { trace_id: "", event_seq: -1 }));
    expect(next).toBe(started);
  });
});

describe("syncReduce: reconnect replay (refresh / switch session)", () => {
  it("a second trace_start clears dynamic data so replayed events rebuild from scratch", () => {
    // 第一段：建一些动态态。
    let s = syncReduce(initialDisplayState(), msg("graph_static", GRAPH_STATIC as unknown as Record<string, unknown>, { trace_id: "", event_seq: -1 }));
    s = syncReduce(s, msg("trace_start", {}, { trace_id: "t1", event_seq: 0 }));
    s = syncReduce(s, msg("node_start", {
      node_id: "hitl1", node_instance: 0, label: "HITL1", type: "human", color: null, input: null,
    }, { trace_id: "t1", event_seq: 1 }));
    s = syncReduce(s, msg("llm_thinking", { node_id: "hitl1", token: "x", full_thought: "x" }, { trace_id: "t1", event_seq: 2 }));
    expect(s.cotGroups).toHaveLength(1);

    // 重连：后端先发 graph_static（骨架保留），再重放 trace_start + 全量事件。
    s = syncReduce(s, msg("graph_static", GRAPH_STATIC as unknown as Record<string, unknown>, { trace_id: "", event_seq: -1 }));
    const cleared = syncReduce(s, msg("trace_start", {}, { trace_id: "t1", event_seq: 0 }));
    expect(cleared.phase).toBe("running");
    expect(cleared.cotGroups).toEqual([]);
    expect(cleared.nodes).toEqual({});
    expect(cleared.maxEventSeq).toBe(0);

    // 重放事件按 event_seq 复现（复用同一 reducer 路径）。
    const rebuilt = syncReduce(cleared, msg("node_start", {
      node_id: "hitl1", node_instance: 0, label: "HITL1", type: "human", color: null, input: null,
    }, { trace_id: "t1", event_seq: 1 }));
    expect(rebuilt.cotGroups).toHaveLength(1);
    expect(rebuilt.nodes["hitl1"].status).toBe("running");
  });
});

// --------------------------------------------------------------------------- //
// S3：子节点派生（reducer 唯一 seam）——父节点 node_end.output 纯派生子节点。
// 不新增 EventType；子节点在父节点完成时一次性出现（非逐个渐进，§4.3 取舍）。
// --------------------------------------------------------------------------- //

/** 已进入 trace 并（可选）预置 parse+partition 终态的初始态。 */
function inTraceSeq(seq: number) {
  return syncReduce(initialDisplayState(), msg("trace_start", {}, { trace_id: "t1", event_seq: seq }));
}

/** 发一条 node_end，把 output 落为该节点 finalOutput 并触发派生。 */
function nodeEnd(state: DisplayState, nodeId: string, output: unknown, seq: number): DisplayState {
  return syncReduce(state, msg("node_end", { node_id: nodeId, node_instance: 0, output }, { trace_id: "t1", event_seq: seq }));
}

describe("syncReduce: 子节点派生 retrieval→citation", () => {
  const retrievalOutput = {
    citations: {
      "arg-001": [
        { source_id: "src-A", kind: "network", origin: "pubmed.ncbi.nlm.nih.gov", title: "tA", snippet: "snipA", locator: "https://a.example/0" },
        { source_id: "src-B", kind: "knowledge_base", origin: "internal-kb", title: "tB", snippet: "snipB", locator: "kb://x" },
      ],
      "hyp-0042": [
        // src-A 跨 item 共享 → 去重，仅一份子节点。
        { source_id: "src-A", kind: "network", origin: "pubmed.ncbi.nlm.nih.gov", title: "tA", snippet: "snipA", locator: "https://a.example/0" },
        { source_id: "src-C", kind: "structured", origin: "data.gov", title: null, snippet: "snipC", locator: null },
      ],
    },
  };

  it("retrieval node_end 派生 citation 子节点（跨 item 扁平、按 source_id 去重）", () => {
    const next = nodeEnd(inTraceSeq(0), "retrieval", retrievalOutput, 1);
    // src-A 去重 → 3 个唯一信源子节点。
    expect(next.children).toHaveLength(3);
    expect(next.children.every((c) => c.parentId === "retrieval" && c.kind === "citation")).toBe(true);
    // 确定性 id 按排序+出现序：src-A(0)、src-B(1)、src-C(2)。
    expect(next.children.map((c) => c.id)).toEqual([
      "retrieval#citation#0",
      "retrieval#citation#1",
      "retrieval#citation#2",
    ]);
  });

  it("citation 子节点详情承载来源/域名/摘要/链接（US #8）", () => {
    const next = nodeEnd(inTraceSeq(0), "retrieval", retrievalOutput, 1);
    const a = next.children[0];
    // label 取 origin（域名）。
    expect(a.label).toBe("pubmed.ncbi.nlm.nih.gov");
    expect(a.detail).toMatchObject({
      sourceId: "src-A",
      kind: "network",
      origin: "pubmed.ncbi.nlm.nih.gov",
      title: "tA",
      snippet: "snipA",
      locator: "https://a.example/0",
    });
    // 无 origin 的回退 title；title 亦 null 时回退 sourceId。
    const c = next.children[2];
    expect(c.label).toBe("data.gov");
    expect(c.detail).toMatchObject({ locator: null, title: null });
  });

  it("node_output（中间产出）不派生子节点——仅 node_end 一次性出现", () => {
    let s = inTraceSeq(0);
    s = syncReduce(s, msg("node_output", { node_id: "retrieval", node_instance: 0, output: retrievalOutput }, { trace_id: "t1", event_seq: 1 }));
    expect(s.children).toEqual([]);
    s = nodeEnd(s, "retrieval", retrievalOutput, 2);
    expect(s.children).toHaveLength(3);
  });
});

describe("syncReduce: 子节点派生 judgment→argument", () => {
  const judgmentOutput = {
    argument_tree: [
      {
        argument_id: "n-p0-0",
        argument_type: "main_claim",
        parent_id: null,
        children_ids: ["n-p1-0"],
        argument_weight: 72,
        status: "credible",
        issue_tags: [],
        // 节点内嵌候选假设 status=pending（propose 期）；hypotheses channel 为终态 supported。
        candidate_hypotheses: [{ hypothesis_id: "h1", text: "X", relation: "oppose", status: "pending", confidence: 0.5 }],
        merge_decision: { action: "replace", activated_hypothesis_ids: ["h1"] },
        adopted_hypothesis_id: null,
      },
      {
        argument_id: "n-p1-0",
        argument_type: "evidence",
        status: "doubtful",
        candidate_hypotheses: [],
        merge_decision: null,
      },
    ],
    hypotheses: {
      "n-p0-0": [{ hypothesis_id: "h1", text: "X", relation: "oppose", status: "supported", confidence: 0.82 }],
    },
  };

  it("judgment node_end 派生 argument 子节点（数量/类型）", () => {
    const next = nodeEnd(inTraceSeq(0), "judgment", judgmentOutput, 1);
    expect(next.children).toHaveLength(2);
    expect(next.children.every((c) => c.parentId === "judgment" && c.kind === "argument")).toBe(true);
    expect(next.children.map((c) => c.id)).toEqual(["judgment#argument#0", "judgment#argument#1"]);
  });

  it("argument 子节点承载 hypotheses（终态优先）+ merge 裁决 + status（US #9）", () => {
    const next = nodeEnd(inTraceSeq(0), "judgment", judgmentOutput, 1);
    const first = next.children[0];
    expect(first.label).toBe("n-p0-0");
    expect(first.detail).toMatchObject({
      argumentId: "n-p0-0",
      argumentType: "main_claim",
      status: "credible",
      mergeAction: "replace",
      mergeActivatedHypothesisIds: ["h1"],
    });
    // 假设取 hypotheses channel 的终态 status=supported（非节点内嵌 pending）。
    expect((first.detail as { hypotheses: unknown[] }).hypotheses).toEqual([
      { hypothesisId: "h1", text: "X", relation: "oppose", status: "supported", confidence: 0.82 },
    ]);
    // 第二个论点无 merge、无假设、status=doubtful。
    const second = next.children[1];
    expect(second.detail).toMatchObject({
      argumentId: "n-p1-0",
      status: "doubtful",
      mergeAction: null,
      mergeActivatedHypothesisIds: [],
    });
    expect((second.detail as { hypotheses: unknown[] }).hypotheses).toEqual([]);
  });

  it("judgment fallback（无 hypotheses channel）回退节点内嵌 candidate_hypotheses", () => {
    const fallbackOutput = {
      errors: ["[judgment] boom"],
      argument_tree: [
        {
          argument_id: "x-0",
          argument_type: "sub_claim",
          status: "error",
          candidate_hypotheses: [{ hypothesis_id: "h9", text: "Y", relation: "advance", status: "doubtful", confidence: 0.1 }],
          merge_decision: null,
        },
      ],
    };
    const next = nodeEnd(inTraceSeq(0), "judgment", fallbackOutput, 1);
    expect(next.children).toHaveLength(1);
    expect((next.children[0].detail as { hypotheses: unknown[] }).hypotheses).toEqual([
      { hypothesisId: "h9", text: "Y", relation: "advance", status: "doubtful", confidence: 0.1 },
    ]);
  });
});

describe("syncReduce: 子节点派生 rewrite_loop→paragraph", () => {
  const parseOutput = {
    argument_tree: [],
    query_time_range: { start: null, end: null, rationale: "" },
    paragraph_list: [
      { paragraph_id: "p0", summary: "", original_content: "orig0", argument_tree_ids: [] },
      { paragraph_id: "p1", summary: "", original_content: "orig1", argument_tree_ids: [] },
    ],
  };
  const rewriteOutput = { proposed_rewrites: { p1: "revised1", p0: "revised0" } };

  it("rewrite_loop node_end 派生 paragraph 子节点（原文×提议，US #12）", () => {
    let s = inTraceSeq(0);
    // 先落 parse+partition 终态（段落原文来源）。
    s = nodeEnd(s, "parse+partition", parseOutput, 1);
    s = nodeEnd(s, "rewrite_loop", rewriteOutput, 2);
    // 按 paragraph_id 排序定序：p0(0)、p1(1)。
    expect(s.children.map((c) => c.id)).toEqual(["rewrite_loop#paragraph#0", "rewrite_loop#paragraph#1"]);
    const p0 = s.children[0];
    expect(p0.detail).toMatchObject({ paragraphId: "p0", originalText: "orig0", proposedText: "revised0" });
    const p1 = s.children[1];
    expect(p1.detail).toMatchObject({ paragraphId: "p1", originalText: "orig1", proposedText: "revised1" });
  });

  it("段落原文未就绪（parse+partition 未完成）时 originalText 回退空串", () => {
    const next = nodeEnd(inTraceSeq(0), "rewrite_loop", rewriteOutput, 1);
    expect(next.children).toHaveLength(2);
    expect(next.children.every((c) => c.detail && typeof (c.detail as { originalText: string }).originalText === "string" && (c.detail as { originalText: string }).originalText === "")).toBe(true);
  });

  it("real 模式：parse 被隐藏（无 parse node_end）时，原文改走 hitl1 detail → rewrite 子节点带原文", () => {
    // 复刻 real 模式：parse+partition 被 config/visibility.yaml 隐藏、translator 丢其 node_end，
    // 仅 hitl1 human_pause detail 携 paragraph_list。rewrite 子节点 originalText 应自此解析。
    let s = inTraceSeq(0);
    s = syncReduce(s, msg("human_pause", {
      node_id: "hitl1",
      question: "请确认段落切分是否合理。",
      hint: "skip/accept/edit/replay",
      detail: {
        argument_tree: [],
        paragraph_list: [
          { paragraph_id: "p0", summary: "", original_content: "orig0", argument_tree_ids: [] },
          { paragraph_id: "p1", summary: "", original_content: "orig1", argument_tree_ids: [] },
        ],
      },
    }, { trace_id: "t1", event_seq: 1 }));
    // resume 段（不发 trace_start）→ paragraphOriginals 跨段保留。
    s = nodeEnd(s, "rewrite_loop", rewriteOutput, 2);
    const p0 = s.children.find((c) => c.id === "rewrite_loop#paragraph#0");
    const p1 = s.children.find((c) => c.id === "rewrite_loop#paragraph#1");
    expect(p0?.detail).toMatchObject({ paragraphId: "p0", originalText: "orig0", proposedText: "revised0" });
    expect(p1?.detail).toMatchObject({ paragraphId: "p1", originalText: "orig1", proposedText: "revised1" });
  });
});

describe("syncReduce: 子节点派生不变量", () => {
  it("hypothesis_propose node_end 派生 hypothesis 子节点（按 argument_id 聚合、排序）", () => {
    const next = nodeEnd(inTraceSeq(0), "hypothesis_propose", {
      hypotheses: {
        "a-1": [{ hypothesis_id: "h1", text: "假说1", relation: "oppose", status: "pending", confidence: 0.5 }],
        "a-0": [{ hypothesis_id: "h0", text: "假说0", relation: "advance", status: "pending", confidence: 0.4 }],
      },
    }, 1);
    expect(next.children.map((c) => c.id)).toEqual([
      "hypothesis_propose#hypothesis#0",
      "hypothesis_propose#hypothesis#1",
    ]);
    expect(next.children[0].detail).toMatchObject({
      argumentId: "a-0",
      hypotheses: [{ hypothesisId: "h0" }],
    });
    expect(next.children[1].detail).toMatchObject({
      argumentId: "a-1",
      hypotheses: [{ hypothesisId: "h1" }],
    });
  });

  it("hypothesis 子节点携带论点内容（issue #2：hitl1 argument_tree → argumentContent）", () => {
    let s = inTraceSeq(0);
    // hitl1 human_pause detail 携 argument_tree（含 content），跨节点缓存到 argumentContents。
    s = syncReduce(s, msg("human_pause", {
      node_id: "hitl1",
      question: "请确认论证树。",
      hint: "accept",
      detail: {
        argument_tree: [
          { argument_id: "a-0", argument_type: "main_claim", content: "论点 A 的推理内容", status: "credible" },
        ],
        paragraph_list: [],
      },
    }, { trace_id: "t1", event_seq: 1 }));
    // resume 段：hypothesis_propose 派生假说子节点，应回填该论点内容。
    s = nodeEnd(s, "hypothesis_propose", {
      hypotheses: {
        "a-0": [{ hypothesis_id: "h0", text: "假说0", relation: "advance", status: "pending", confidence: 0.4 }],
      },
    }, 2);
    expect(s.children[0].detail).toMatchObject({
      argumentId: "a-0",
      argumentContent: "论点 A 的推理内容",
    });
  });

  it("rewrite_loop 内联 [[cit-<source_id>]] 引用被提取并按 source_id 解析自 retrieval citation", () => {
    let s = inTraceSeq(0);
    // retrieval 先落 citation 子节点（source_id = cit-abc）。
    s = nodeEnd(s, "retrieval", {
      citations: {
        "a-0": [{ source_id: "cit-abc", kind: "network", origin: "ex.com", title: "T", snippet: "S", locator: "https://ex.com/a" }],
      },
    }, 1);
    s = nodeEnd(s, "rewrite_loop", { proposed_rewrites: { p0: "重写文本[[cit-abc]]尾[[cit-xyz]]" } }, 2);
    const p0 = s.children.find((c) => c.id === "rewrite_loop#paragraph#0");
    const det = p0?.detail as { citationIds: string[]; citations: { sourceId: string }[] };
    // 两个内联标记都被提取（去重保序）。
    expect(det.citationIds).toEqual(["cit-abc", "cit-xyz"]);
    // cit-abc 命中 retrieval 已派生 citation；cit-xyz 未匹配 → 不进 citations、留 citationIds。
    expect(det.citations.map((c) => c.sourceId)).toEqual(["cit-abc"]);
  });

  it("trace_start 清空已派生子节点", () => {
    let s = nodeEnd(inTraceSeq(0), "retrieval", { citations: { "a-0": [{ source_id: "s1", kind: "network", origin: "o", title: null, snippet: "", locator: null }] } }, 1);
    expect(s.children).toHaveLength(1);
    s = syncReduce(s, msg("trace_start", {}, { trace_id: "t1", event_seq: 2 }));
    expect(s.children).toEqual([]);
  });

  it("同父再次 node_end（重放）替换该父子节点，不影响他父", () => {
    let s = inTraceSeq(0);
    s = nodeEnd(s, "retrieval", { citations: { "a-0": [{ source_id: "s1", kind: "network", origin: "o1", title: null, snippet: "", locator: null }] } }, 1);
    s = nodeEnd(s, "judgment", { argument_tree: [{ argument_id: "j-0", argument_type: "main_claim", status: "credible", candidate_hypotheses: [], merge_decision: null }], hypotheses: {} }, 2);
    // retrieval 1 + judgment 1。
    expect(s.children).toHaveLength(2);
    // retrieval 重放：替换为不同信源。
    s = nodeEnd(s, "retrieval", { citations: { "a-0": [{ source_id: "s2", kind: "network", origin: "o2", title: null, snippet: "", locator: null }] } }, 3);
    const retrievalKids = s.children.filter((c) => c.parentId === "retrieval");
    const judgmentKids = s.children.filter((c) => c.parentId === "judgment");
    expect(retrievalKids).toHaveLength(1);
    expect(retrievalKids[0].detail).toMatchObject({ sourceId: "s2" });
    expect(judgmentKids).toHaveLength(1);
  });

  it("畸形 output（非对象 / 缺字段）安全降级为空子节点，不抛", () => {
    expect(nodeEnd(inTraceSeq(0), "retrieval", null, 1).children).toEqual([]);
    expect(nodeEnd(inTraceSeq(0), "retrieval", "not-an-object", 1).children).toEqual([]);
    expect(nodeEnd(inTraceSeq(0), "retrieval", { citations: "wrong" }, 1).children).toEqual([]);
    expect(nodeEnd(inTraceSeq(0), "judgment", { argument_tree: "nope" }, 1).children).toEqual([]);
    expect(nodeEnd(inTraceSeq(0), "rewrite_loop", { proposed_rewrites: 42 }, 1).children).toEqual([]);
  });
});


// T-07 WS 强制同步逻辑（PRD §6.5）——纯函数，行为真相的唯一载体。
//
// 设计为「深模块」：接口极小（ingest 一条 WS 消息 → 产出一个显示态），
// 实现内部承载全部强制同步规则。纯函数、无 IO、无 React 依赖，便于 Vitest 逐规则覆盖。
//
// 规则（PRD §6.5）：
//   - graph_static：渲染静态骨架（仅可见节点）。
//   - trace_start：清空动态数据、只处理当前 trace；记录当前最大 event_seq。
//   - 丢弃 event_seq 小于当前最大值的滞后消息（同 trace 乱序）。
//   - node_start/node_output/node_end：更新节点状态 + CoT 分组。
//   - llm_thinking：按 node_id+node_instance 分组增量 token（打字机）。
//   - human_pause：置嵌入式交互卡片、phase=awaiting_input。
//   - stream_finish：phase=done。
//   - stream_abort：停止等待、phase=aborted、展示「执行中断」。
//   - heartbeat：忽略。
//   - 切换会话 / 刷新：由 store 层断连重连后，重连回放仍走本 reducer（trace_start 重置）。

import type {
  ChildNode,
  GraphView,
  GraphStaticPayload,
  HumanPausePayload,
  HypothesisView,
  LlmThinkingPayload,
  NodeEndPayload,
  NodeOutputPayload,
  NodeStartPayload,
  NodeStatus,
  StreamAbortPayload,
  ToolCallPayload,
  WsMessage,
} from "../types";

// --------------------------------------------------------------------------- //
// 显示态
// --------------------------------------------------------------------------- //

export interface NodeRuntime {
  status: NodeStatus;
  /** 该节点当前显示的 node_instance（最新一次触发）。 */
  instance: number;
  label?: string;
  type?: string;
  color?: string | null;
  input?: unknown;
  /** 中间产出（node_output，按到达顺序）。 */
  outputs: unknown[];
  /** 节点终态产出（node_end）。 */
  finalOutput?: unknown;
  /** 该节点的触发次数（≥ node_instance+1），用于回放环角标「×N」。 */
  triggerCount: number;
}

export interface CotGroup {
  /** `${node_id}#${node_instance}`。 */
  key: string;
  nodeId: string;
  instance: number;
  /** 增量 token（llm_thinking，按到达顺序）。 */
  tokens: string[];
  /** 累积思考全文（与后端 full_thought 对齐）。 */
  fullThought: string;
  /** 该 node_instance 的中间产出。 */
  outputs: unknown[];
  /** 该 node_instance 的工具调用。 */
  toolCalls: { name: string | null; args: unknown }[];
  done: boolean;
}

export interface HitlCard {
  nodeId: string;
  question: string;
  hint: string;
  /** interrupt payload model_dump（hitl1=Hitl1Question、hitl2=Hitl2Question）。 */
  detail: Record<string, unknown>;
}

export type Phase =
  | "idle"
  | "running"
  | "awaiting_input"
  | "aborted"
  | "done";

export interface DisplayState {
  phase: Phase;
  /** 静态骨架（graph_static）。 */
  graph: GraphView | null;
  /** 当前 trace；trace_start 切换；非当前 trace 的滞后消息丢弃。 */
  currentTraceId: string | null;
  /** 当前 trace 已处理的最大 event_seq；小于此值的同 trace 消息丢弃。 */
  maxEventSeq: number;
  /** 节点运行态（按 node_id）。 */
  nodes: Record<string, NodeRuntime>;
  /** CoT 分组（按到达顺序）。 */
  cotGroups: CotGroup[];
  /** 当前嵌入式 HITL 卡片（无则 null）。 */
  hitl: HitlCard | null;
  /** 从父节点 node_end.output 纯派生的子节点（retrieval→citation / judgment→argument / rewrite_loop→paragraph）。 */
  children: ChildNode[];
  /** stream_abort 原因（无则 null）。 */
  abortReason: string | null;
  /** 终稿文本（SUCCESS 时由 HTTP RunResponse 落，reducer 不写）。 */
  finalDocument: string | null;
  /** 失败原因列表（FAILED 时由 HTTP RunResponse 落，reducer 不写）。 */
  errors: string[];
}

export function initialDisplayState(): DisplayState {
  return {
    phase: "idle",
    graph: null,
    currentTraceId: null,
    maxEventSeq: -1,
    nodes: {},
    cotGroups: [],
    hitl: null,
    children: [],
    abortReason: null,
    finalDocument: null,
    errors: [],
  };
}

// --------------------------------------------------------------------------- //
// reducer（逐规则实现，见 syncReduce.test.ts 的 TDD 增量）
// --------------------------------------------------------------------------- //

// --------------------------------------------------------------------------- //
// 内部辅助
// --------------------------------------------------------------------------- //

function cotKey(nodeId: string, instance: number): string {
  return `${nodeId}#${instance}`;
}

/** 确保 CoT 分组存在（按 key），返回新数组与命中分组；不修改原数组。 */
function ensureGroup(
  cotGroups: CotGroup[],
  nodeId: string,
  instance: number,
): { cotGroups: CotGroup[]; group: CotGroup } {
  const key = cotKey(nodeId, instance);
  const found = cotGroups.find((g) => g.key === key);
  if (found) return { cotGroups, group: found };
  const created: CotGroup = {
    key,
    nodeId,
    instance,
    tokens: [],
    fullThought: "",
    outputs: [],
    toolCalls: [],
    done: false,
  };
  return { cotGroups: [...cotGroups, created], group: created };
}

function emptyNode(instance: number, triggerCount: number): NodeRuntime {
  return { status: "running", instance, outputs: [], triggerCount };
}

// --------------------------------------------------------------------------- //
// 子节点派生（PRD §4.3 / S3）——纯函数，最高 seam：给定父节点 node_end.output
// （即 reducer 的 finalOutput）一次性派生子节点。不新增 EventType、不改后端。
//   retrieval  → citations（dict[item_id, Source[]]）→ citation 子节点（去重 by source_id）
//   judgment   → argument_tree（Argument[]）+ hypotheses → argument 子节点
//   rewrite_loop → proposed_rewrites（dict[paragraph_id, str]）→ paragraph 子节点
// 段落原文不在 rewrite_loop 输出内（ADR-0025：原文只在 ParagraphRecord.original_content），
// 由 parse+partition 的 paragraph_list 跨节点解析（reducer 持有全部节点输出，同态可读）。
// --------------------------------------------------------------------------- //

/** 派生父节点 → 派生纯函数表（单一编码点：新增派生父只在此加一行）。 */
const DERIVATORS: Record<
  string,
  (output: unknown, originals: Map<string, string>) => ChildNode[]
> = {
  retrieval: (o) => deriveCitations(o),
  judgment: (o) => deriveArguments(o),
  rewrite_loop: (_o, originals) => deriveParagraphs(_o, originals),
};

const EMPTY_ORIGINALS = new Map<string, string>();

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** 从 parse+partition 的 finalOutput.paragraph_list 解析 paragraph_id→original_content 映射。 */
function resolveParagraphOriginals(
  nodes: Record<string, NodeRuntime>,
): Map<string, string> {
  const out = new Map<string, string>();
  const parseOut = nodes["parse+partition"]?.finalOutput;
  if (!isRecord(parseOut)) return out;
  const list = parseOut["paragraph_list"];
  if (!Array.isArray(list)) return out;
  for (const rec of list) {
    if (!isRecord(rec)) continue;
    const pid = rec["paragraph_id"];
    const content = rec["original_content"];
    if (typeof pid === "string" && typeof content === "string") out.set(pid, content);
  }
  return out;
}

function readHypotheses(v: unknown): HypothesisView[] {
  if (!Array.isArray(v)) return [];
  const out: HypothesisView[] = [];
  for (const h of v) {
    if (!isRecord(h)) continue;
    const hypothesisId = h["hypothesis_id"];
    const text = h["text"];
    const relation = h["relation"];
    const status = h["status"];
    const confidence = h["confidence"];
    if (typeof hypothesisId !== "string") continue;
    out.push({
      hypothesisId,
      text: typeof text === "string" ? text : "",
      relation: typeof relation === "string" ? relation : "",
      status: typeof status === "string" ? status : "",
      confidence: typeof confidence === "number" ? confidence : 0,
    });
  }
  return out;
}

/** retrieval 输出 citations → citation 子节点（跨 item_id 扁平、按 source_id 去重）。 */
function deriveCitations(output: unknown): ChildNode[] {
  if (!isRecord(output)) return [];
  const citations = output["citations"];
  if (!isRecord(citations)) return [];
  const children: ChildNode[] = [];
  const seen = new Set<string>();
  let idx = 0;
  for (const key of Object.keys(citations).sort()) {
    const sources = (citations as Record<string, unknown>)[key];
    if (!Array.isArray(sources)) continue;
    for (const s of sources) {
      if (!isRecord(s)) continue;
      const sourceId = typeof s["source_id"] === "string" ? s["source_id"] : "";
      if (!sourceId || seen.has(sourceId)) continue;
      seen.add(sourceId);
      const origin = typeof s["origin"] === "string" ? s["origin"] : "";
      const title = typeof s["title"] === "string" ? s["title"] : null;
      children.push({
        id: `retrieval#citation#${idx++}`,
        parentId: "retrieval",
        kind: "citation",
        label: origin || title || sourceId,
        detail: {
          sourceId,
          kind: typeof s["kind"] === "string" ? s["kind"] : "",
          origin,
          title,
          snippet: typeof s["snippet"] === "string" ? s["snippet"] : "",
          locator: typeof s["locator"] === "string" ? s["locator"] : null,
        },
      });
    }
  }
  return children;
}

/** judgment 输出 argument_tree + hypotheses → argument 子节点。 */
function deriveArguments(output: unknown): ChildNode[] {
  if (!isRecord(output)) return [];
  const tree = output["argument_tree"];
  if (!Array.isArray(tree)) return [];
  const hypMap = isRecord(output["hypotheses"])
    ? (output["hypotheses"] as Record<string, unknown>)
    : {};
  const children: ChildNode[] = [];
  tree.forEach((arg, idx) => {
    if (!isRecord(arg)) return;
    const argumentId = typeof arg["argument_id"] === "string" ? arg["argument_id"] : `arg-${idx}`;
    // 假设优先取 judgment 终态化后的 hypotheses channel（按 argument_id），回退节点内嵌候选。
    const fromChannel = readHypotheses(hypMap[argumentId]);
    const hypotheses = fromChannel.length ? fromChannel : readHypotheses(arg["candidate_hypotheses"]);
    const md = arg["merge_decision"];
    let mergeAction: string | null = null;
    let mergeActivatedHypothesisIds: string[] = [];
    if (isRecord(md)) {
      mergeAction = typeof md["action"] === "string" ? md["action"] : null;
      const act = md["activated_hypothesis_ids"];
      mergeActivatedHypothesisIds = Array.isArray(act)
        ? act.filter((x): x is string => typeof x === "string")
        : [];
    }
    children.push({
      id: `judgment#argument#${idx}`,
      parentId: "judgment",
      kind: "argument",
      label: argumentId,
      detail: {
        argumentId,
        argumentType: typeof arg["argument_type"] === "string" ? arg["argument_type"] : "",
        status: typeof arg["status"] === "string" ? arg["status"] : "",
        mergeAction,
        mergeActivatedHypothesisIds,
        hypotheses,
      },
    });
  });
  return children;
}

/** rewrite_loop 输出 proposed_rewrites → paragraph 子节点（原文跨节点解析自 parse+partition）。 */
function deriveParagraphs(
  output: unknown,
  originals: Map<string, string>,
): ChildNode[] {
  if (!isRecord(output)) return [];
  const pr = output["proposed_rewrites"];
  if (!isRecord(pr)) return [];
  const children: ChildNode[] = [];
  Object.keys(pr)
    .sort()
    .forEach((pid, idx) => {
      const proposed = (pr as Record<string, unknown>)[pid];
      if (typeof proposed !== "string") return;
      children.push({
        id: `rewrite_loop#paragraph#${idx}`,
        parentId: "rewrite_loop",
        kind: "paragraph",
        label: pid,
        detail: {
          paragraphId: pid,
          originalText: originals.get(pid) ?? "",
          proposedText: proposed,
        },
      });
    });
  return children;
}

/**
 * 纯派生入口（reducer 内部由 DERIVATORS 直接驱动；外部行为经 syncReduce(node_end) 覆盖，
 * PRD §5.1「只测外部行为」）。保留为命名 seam 供 S4/S5 直接派生复用。
 */
export function deriveChildren(
  nodeId: string,
  finalOutput: unknown,
  originals: Map<string, string>,
): ChildNode[] {
  const derive = DERIVATORS[nodeId];
  return derive ? derive(finalOutput, originals) : [];
}

// --------------------------------------------------------------------------- //
// reducer
// --------------------------------------------------------------------------- //

export function syncReduce(state: DisplayState, msg: WsMessage): DisplayState {
  // graph_static / heartbeat 不属任何 trace（trace_id=""、event_seq=-1），直接处理。
  switch (msg.event_type) {
    case "graph_static": {
      const p = msg.payload as unknown as GraphStaticPayload;
      return { ...state, graph: { nodes: p.nodes, edges: p.edges, warnings: p.warnings } };
    }
    case "heartbeat":
      // 忽略心跳。
      return state;
    case "trace_start": {
      // 清空动态数据、只处理当前 trace；记录当前最大 event_seq。
      return {
        ...state,
        phase: "running",
        currentTraceId: msg.trace_id,
        maxEventSeq: msg.event_seq,
        nodes: {},
        cotGroups: [],
        hitl: null,
        children: [],
        abortReason: null,
        finalDocument: null,
        errors: [],
      };
    }
  }

  // 其余为 trace-scoped 事件：只处理当前 trace；丢弃序号小于当前最大值的滞后消息。
  if (msg.trace_id !== state.currentTraceId) return state;
  if (msg.event_seq < state.maxEventSeq) return state;
  const s: DisplayState = {
    ...state,
    maxEventSeq: Math.max(state.maxEventSeq, msg.event_seq),
  };

  switch (msg.event_type) {
    case "node_start": {
      const p = msg.payload as unknown as NodeStartPayload;
      const prev = s.nodes[p.node_id];
      const triggerCount = (prev?.triggerCount ?? 0) + 1;
      const nodes: Record<string, NodeRuntime> = {
        ...s.nodes,
        [p.node_id]: {
          status: "running",
          instance: p.node_instance,
          label: p.label,
          type: p.type,
          color: p.color,
          input: p.input,
          outputs: [],
          finalOutput: undefined,
          triggerCount,
        },
      };
      const { cotGroups } = ensureGroup(s.cotGroups, p.node_id, p.node_instance);
      return { ...s, nodes, cotGroups };
    }
    case "node_output": {
      const p = msg.payload as unknown as NodeOutputPayload;
      const { cotGroups, group } = ensureGroup(s.cotGroups, p.node_id, p.node_instance);
      const cotGroupsNext = cotGroups.map((g) =>
        g.key === group.key ? { ...g, outputs: [...g.outputs, p.output] } : g,
      );
      const prev = s.nodes[p.node_id];
      const nodes: Record<string, NodeRuntime> = prev
        ? { ...s.nodes, [p.node_id]: { ...prev, outputs: [...prev.outputs, p.output] } }
        : { ...s.nodes, [p.node_id]: { ...emptyNode(p.node_instance, 1), outputs: [p.output] } };
      return { ...s, nodes, cotGroups: cotGroupsNext };
    }
    case "node_end": {
      const p = msg.payload as unknown as NodeEndPayload;
      const { cotGroups, group } = ensureGroup(s.cotGroups, p.node_id, p.node_instance);
      const cotGroupsNext = cotGroups.map((g) =>
        g.key === group.key ? { ...g, done: true } : g,
      );
      const prev = s.nodes[p.node_id];
      const nodes: Record<string, NodeRuntime> = prev
        ? { ...s.nodes, [p.node_id]: { ...prev, status: "done", finalOutput: p.output } }
        : { ...s.nodes, [p.node_id]: { ...emptyNode(p.node_instance, 1), status: "done", finalOutput: p.output } };
      // S3：父节点完成时一次性派生子节点（§4.3，非逐个渐进）。仅替换该父的子节点，
      // 其他父的子节点保留。段落原文跨节点解析自 parse+partition（rewrite_loop 输出无原文）。
      const derive = DERIVATORS[p.node_id];
      if (derive) {
        const originals =
          p.node_id === "rewrite_loop" ? resolveParagraphOriginals(s.nodes) : EMPTY_ORIGINALS;
        const derived = derive(p.output, originals);
        const children = [
          ...s.children.filter((c) => c.parentId !== p.node_id),
          ...derived,
        ];
        return { ...s, nodes, cotGroups: cotGroupsNext, children };
      }
      return { ...s, nodes, cotGroups: cotGroupsNext };
    }
    case "llm_thinking": {
      // llm_thinking payload 仅含 node_id（无 node_instance）——按该节点最新 node_start
      // 的 instance 归组（token 总落在该节点 node_start..node_end 之间）。
      const p = msg.payload as unknown as LlmThinkingPayload;
      const instance = s.nodes[p.node_id]?.instance ?? 0;
      const { cotGroups, group } = ensureGroup(s.cotGroups, p.node_id, instance);
      const cotGroupsNext = cotGroups.map((g) =>
        g.key === group.key
          ? { ...g, tokens: [...g.tokens, p.token], fullThought: p.full_thought }
          : g,
      );
      return { ...s, cotGroups: cotGroupsNext };
    }
    case "tool_call": {
      const p = msg.payload as unknown as ToolCallPayload;
      const instance = s.nodes[p.node_id]?.instance ?? 0;
      const { cotGroups, group } = ensureGroup(s.cotGroups, p.node_id, instance);
      const cotGroupsNext = cotGroups.map((g) =>
        g.key === group.key
          ? { ...g, toolCalls: [...g.toolCalls, { name: p.name, args: p.args }] }
          : g,
      );
      return { ...s, cotGroups: cotGroupsNext };
    }
    case "human_pause": {
      const p = msg.payload as unknown as HumanPausePayload;
      return {
        ...s,
        phase: "awaiting_input",
        hitl: { nodeId: p.node_id, question: p.question, hint: p.hint, detail: p.detail },
      };
    }
    case "stream_finish": {
      return { ...s, phase: "done", hitl: null };
    }
    case "stream_abort": {
      const p = msg.payload as unknown as StreamAbortPayload;
      return { ...s, phase: "aborted", abortReason: p.abort_reason, hitl: null };
    }
    default:
      return s;
  }
}

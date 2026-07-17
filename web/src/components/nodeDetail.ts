// S4 类型适配详情弹窗——纯选择 seam（PRD §4.4 / §5.2）。
//
// 设计为「深模块」：接口极小（给定 ModalSelection + 显示态 → 产出 ModalContent），
// 实现内部承载全部「类型适配」规则——顶层流水线节点 / 派生子节点 / HITL 节点三态归一。
// 纯函数、无 React、无 IO，便于 Vitest 逐类型覆盖。弹窗组件据此渲染，零业务判断外泄。
//
// 数据全部来自既有显示态（NodeRuntime / CotGroup / ChildNode / hitl），后端零改动：
//   - 顶层节点 Thought ← CotGroup.fullThought / tokens（llm_thinking 流式）
//   - 顶层节点工具调用 ← CotGroup.toolCalls（tool_call；retrieval 期间 V12 内部调用，ADR-0026）
//   - 顶层节点输出 patch ← NodeRuntime.finalOutput（node_end.output）
//   - 顶层节点信源 ← retrieval 派生的 citation 子节点详情（复用 S3 派生产物，零重复派生）
//   - HITL 节点 ← state.hitl.detail（human_pause.payload.detail：hitl2=review.paragraphs、hitl1=argument_tree）
//   - 子节点 ← ChildNode.detail（retrieval→citation / judgment→argument / rewrite_loop→paragraph）

import type {
  ArgumentDetail,
  CitationDetail,
  ChildNode,
  GraphView,
  HypothesisDetail,
  NodeStatus,
  ParagraphDetail,
} from "../types";
import type { CotGroup, HitlCard, NodeRuntime } from "../ws/syncReduce";

/** resolveModalContent 所需的显示态子集（WorkbenchState 结构满足，避免与 store 循环依赖）。 */
export interface ModalState {
  graph: GraphView | null;
  nodes: Record<string, NodeRuntime>;
  cotGroups: CotGroup[];
  hitl: HitlCard | null;
  children: ChildNode[];
}

/** 子节点弹窗内容（citation/argument/paragraph；detail 即派生详情，US #8/#9/#12）。 */
export type ChildModalContent =
  | { kind: "citation"; label: string; detail: CitationDetail }
  | { kind: "argument"; label: string; detail: ArgumentDetail }
  | { kind: "paragraph"; label: string; detail: ParagraphDetail }
  | { kind: "hypothesis"; label: string; detail: HypothesisDetail };

/** 顶层流水线节点弹窗内容：Thought + 工具调用 + 输出 patch + 信源（US #13）。 */
export interface PipelineModalContent {
  kind: "pipeline";
  nodeId: string;
  label: string;
  nodeType: string;
  status: NodeStatus;
  /** 累积思考全文（优先 full_thought，回退 tokens 拼接）。 */
  thought: string;
  toolCalls: { name: string | null; args: unknown }[];
  hasToolCalls: boolean;
  /** node_end.output（输出状态 patch）。 */
  finalOutput: unknown;
  /** 信源（仅 retrieval 有；取派生 citation 子节点详情）。 */
  citations: CitationDetail[];
  /** 该节点派生的全部子节点（retrieval→citation / judgment→argument /
   * rewrite_loop→paragraph / hypothesis_propose→hypothesis），弹窗据此铺人类可读产出。 */
  children: ChildNode[];
}

/** HITL 节点弹窗内容（复用 human_pause.detail；hitl2=paragraphs、hitl1=argument_tree）。
 * 段落归一为 camelCase（与 ParagraphDetail 同形），不外泄后端 snake_case。 */
export interface HitlModalContent {
  kind: "hitl";
  nodeId: string;
  question: string;
  hint: string;
  /** 按 payload 形状判别：detail.review.paragraphs 在 → hitl2（段落审阅）。 */
  isHitl2: boolean;
  paragraphs: {
    paragraphId: string;
    originalText: string;
    proposedText: string;
  }[];
  argumentTree: unknown[];
}

export type ModalContent =
  | PipelineModalContent
  | HitlModalContent
  | ChildModalContent;

const EMPTY_TOOLCALLS: { name: string | null; args: unknown }[] = [];

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** 解析 HITL 卡片 → HITL 弹窗内容。按 payload *形状* 判别（非 nodeId 字符串）：
 * detail.review.paragraphs 在 → hitl2 段落审阅；否则按 argument_tree → hitl1。缺字段安全降级。
 * 段落归一为 camelCase（与 ParagraphDetail 同形），不外泄后端 snake_case。 */
function resolveHitlContent(hitl: HitlCard): HitlModalContent {
  const d = hitl.detail;
  const review = isRecord(d) && isRecord(d["review"]) ? d["review"] : null;
  const rawParas =
    review && Array.isArray(review["paragraphs"]) ? (review["paragraphs"] as unknown[]) : null;
  if (rawParas) {
    const paragraphs = rawParas
      .map(
        (p): { paragraphId: string; originalText: string; proposedText: string } | null =>
          isRecord(p)
            ? {
                paragraphId: typeof p["paragraph_id"] === "string" ? p["paragraph_id"] : "",
                originalText: typeof p["original_text"] === "string" ? p["original_text"] : "",
                proposedText: typeof p["proposed_text"] === "string" ? p["proposed_text"] : "",
              }
            : null,
      )
      .filter(
        (p): p is { paragraphId: string; originalText: string; proposedText: string } => p !== null,
      );
    return {
      kind: "hitl",
      nodeId: hitl.nodeId,
      question: hitl.question,
      hint: hitl.hint,
      isHitl2: true,
      paragraphs,
      argumentTree: [],
    };
  }
  const argumentTree =
    isRecord(d) && Array.isArray(d["argument_tree"]) ? (d["argument_tree"] as unknown[]) : [];
  return {
    kind: "hitl",
    nodeId: hitl.nodeId,
    question: hitl.question,
    hint: hitl.hint,
    isHitl2: false,
    paragraphs: [],
    argumentTree,
  };
}

/**
 * 纯选择 seam：给定选中目标 + 显示态 → 弹窗内容（或 null）。
 *
 * - child：直接取派生子节点 detail（citation/argument/paragraph）。
 * - node：
 *   - HITL 节点且当前有人工干预面（state.hitl.nodeId 命中）→ 复用 human_pause.detail。
 *   - 否则取 NodeRuntime + CotGroup 组装 pipeline 视图（Thought/工具/输出/信源）。
 *     retrieval 的「信源」复用其派生 citation 子节点详情，零重复派生。
 * - 未知目标安全降级（child→null；node→空 pipeline 视图），不抛。
 */
export function resolveModalContent(
  sel: { kind: "node" | "child"; id: string } | null,
  state: ModalState,
): ModalContent | null {
  if (!sel) return null;

  if (sel.kind === "child") {
    const child = state.children.find((c) => c.id === sel.id);
    if (!child) return null;
    switch (child.kind) {
      case "citation":
        return { kind: "citation", label: child.label, detail: child.detail as CitationDetail };
      case "argument":
        return { kind: "argument", label: child.label, detail: child.detail as ArgumentDetail };
      case "paragraph":
        return { kind: "paragraph", label: child.label, detail: child.detail as ParagraphDetail };
      case "hypothesis":
        return { kind: "hypothesis", label: child.label, detail: child.detail as HypothesisDetail };
    }
  }

  const nodeId = sel.id;
  // HITL 节点有人工干预面 → 复用 human_pause.detail（PRD §4.4.6）。
  if (state.hitl && state.hitl.nodeId === nodeId) {
    return resolveHitlContent(state.hitl);
  }

  const rt = state.nodes[nodeId];
  const graphNode = state.graph?.nodes.find((n) => n.id === nodeId);
  const instance = rt?.instance ?? 0;
  const group = state.cotGroups.find((g) => g.nodeId === nodeId && g.instance === instance);
  const toolCalls = group?.toolCalls ?? EMPTY_TOOLCALLS;
  const citations =
    nodeId === "retrieval"
      ? state.children
          .filter((c) => c.parentId === "retrieval" && c.kind === "citation")
          .map((c) => c.detail as CitationDetail)
      : [];
  return {
    kind: "pipeline",
    nodeId,
    label: graphNode?.label ?? rt?.label ?? nodeId,
    nodeType: graphNode?.type ?? rt?.type ?? "",
    status: rt?.status ?? "idle",
    thought: group?.fullThought || (group?.tokens.join("") ?? ""),
    toolCalls,
    hasToolCalls: toolCalls.length > 0,
    finalOutput: rt?.finalOutput,
    citations,
    children: state.children.filter((c) => c.parentId === nodeId),
  };
}

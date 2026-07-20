// T-07 前端契约类型——与后端（src/api_layer）代码现状对齐，单一真相见代码：
//   - HTTP:  src/api_layer/run.py (RunRequest/RunResponse/HumanResponse)
//   - HTTP:  src/api_layer/app.py  (GraphResponse/GraphNodeOut/GraphEdgeOut)
//   - WS:    src/api_layer/ws.py (_message 信封) + trace_store.py (EventType)
//   - 图:    src/api_layer/graph_view.py (GraphNode/GraphEdge/GraphView)
//   - HITL:  src/agents/hitl1/contract.py、src/agents/hitl2/contract.py（detail 形状）
//
// 前端只感知 session_id（localStorage 生成）；trace_id / 轮次由 Python 判。

// --------------------------------------------------------------------------- //
// 图结构（graph_static / GET /api/agent/graph 同形）
// --------------------------------------------------------------------------- //

export interface GraphNode {
  /** 节点 id（不透明，可含 '+'，如 "parse+partition"，禁止拆分）。 */
  id: string;
  label: string;
  type: string;
  color: string | null;
  visible: boolean;
  /** 是否为 HITL 中断节点（hitl1 / hitl2）。 */
  interrupt: boolean;
}

export interface GraphEdge {
  source: string;
  target: string;
  /** 条件边名（如 "replay"），无条件边为 null。 */
  cond: string | null;
  /** 回放边上限（如 hitl1→parse+partition 的 max=3），普通边为 null。 */
  max: number | null;
}

export interface GraphView {
  nodes: GraphNode[];
  edges: GraphEdge[];
  warnings: string[];
}

// --------------------------------------------------------------------------- //
// WS 消息（信封 + event_type + payload）
// --------------------------------------------------------------------------- //

export type EventType =
  | "graph_static"
  | "trace_start"
  | "node_start"
  | "node_output"
  | "node_end"
  | "llm_thinking"
  | "tool_call"
  | "human_pause"
  | "stream_finish"
  | "stream_abort"
  | "heartbeat";

/** WS 信封（ws.py:_message）。graph_static 与 heartbeat 的 trace_id=""、event_seq=-1。 */
export interface WsMessage {
  session_id: string;
  trace_id: string;
  event_seq: number;
  event_type: EventType;
  payload: Record<string, unknown>;
}

// --- payload 形状（按 trace_store / translator 代码现状） --- //

export interface GraphStaticPayload {
  nodes: GraphNode[];
  edges: GraphEdge[];
  warnings: string[];
}

export interface NodeStartPayload {
  node_id: string;
  node_instance: number;
  label: string;
  type: string;
  color: string | null;
  input: unknown;
}

export interface NodeOutputPayload {
  node_id: string;
  node_instance: number;
  output: unknown;
}

export interface NodeEndPayload {
  node_id: string;
  node_instance: number;
  output: unknown;
}

export interface LlmThinkingPayload {
  node_id: string;
  token: string;
  full_thought: string;
}

export interface ToolCallPayload {
  node_id: string;
  name: string | null;
  args: unknown;
}

export interface HumanPausePayload {
  node_id: string;
  question: string;
  hint: string;
  /** interrupt payload model_dump：hitl1=Hitl1Question、hitl2=Hitl2Question。 */
  detail: Record<string, unknown>;
}

export interface StreamAbortPayload {
  abort_reason: string;
}

// --------------------------------------------------------------------------- //
// HITL detail 形状（human_pause.payload.detail / RunResponse.detail）
// --------------------------------------------------------------------------- //

/** hitl1 中断 payload（Hitl1Question）的展示子集。 */
export interface Hitl1ArgumentView {
  argument_id: string;
  /** main_claim | sub_claim | evidence | qualification | background | evaluation。 */
  argument_type: string;
  parent_id: string | null;
  argument_weight: number;
  /** ArgumentStatus：unverified/credible/doubtful/error/…。 */
  status: string;
  /** 节点推理内容（解析器抽取的论点/论据文本；T-04 移除后于检索改造重新回归）。 */
  content: string | null;
}

/** hitl1 中断 payload 中 ParagraphRecord 的展示子集。 */
export interface Hitl1ParagraphView {
  paragraph_id: string;
  original_content: string;
  summary: string;
  argument_tree_ids: string[];
}

/** hitl1 中断 payload（Hitl1Question）。 */
export interface Hitl1QuestionDetail {
  argument_tree: Hitl1ArgumentView[];
  paragraph_list: Hitl1ParagraphView[];
}

/** hitl2 中断 payload（Hitl2Question）。 */
export interface Hitl2QuestionDetail {
  review: {
    paragraphs: Array<{
      paragraph_id: string;
      original_text: string;
      proposed_text: string;
    }>;
    has_pending: boolean;
  };
}

// --------------------------------------------------------------------------- //
// HTTP（/api/agent/run）
// --------------------------------------------------------------------------- //

export type RunStatus = "NEED_HUMAN_INPUT" | "SUCCESS" | "FAILED";

/** hitl1 合法 action：skip/accept/edit/replay；hitl2：pass/decide。 */
export interface HumanResponse {
  action: string;
  text?: string;
}

export interface RunRequest {
  session_id: string;
  query?: string | null;
  human_response?: HumanResponse | null;
  document?: string | null;
  biz_trace_id?: string | null;
}

export interface RunResponse {
  status: RunStatus;
  session_id: string;
  trace_id: string;
  /** NEED_HUMAN_INPUT 时的中断节点名（hitl1/hitl2）。 */
  node_id: string | null;
  human_question: string | null;
  hint: string | null;
  /** interrupt payload model_dump（与 human_pause.payload.detail 同源）。 */
  detail: Record<string, unknown> | null;
  final_document: string | null;
  errors: string[];
  biz_trace_id: string | null;
}

/** 统一错误响应体（app.py:_api_error_handler）。 */
export interface ApiErrorBody {
  error: string;
  message: string;
}

/** 文档列表项（GET /api/agent/documents）。 */
export interface DocumentSummary {
  id: string;
  name: string;
  size: number;
  preview: string;
}

/** 文档详情（GET /api/agent/documents/{id}）。 */
export interface DocumentContent {
  id: string;
  name: string;
  content: string;
}

// --------------------------------------------------------------------------- //
// 前端派生：子节点（从父节点 node_end.output 纯派生，PRD §4.3 / S3）
//
// 子节点在父节点 node_end.output 到达时由前端 reducer 一次性派生（非逐个渐进，
// §4.3 取舍）；不新增 EventType、不改 translator/drainer/WS/重放。
// 三类父节点各自派生：retrieval→citation / judgment→argument / rewrite_loop→paragraph。
// 字段镜像后端 model_dump(mode="json")（见 src/api_layer/translator._json_safe）：
//   - retrieval.output.citations: dict[item_id, Source[]]（src/infra/retrieval.Source）
//   - judgment.output.argument_tree: Argument[] + hypotheses: dict[argument_id, Hypothesis[]]
//   - rewrite_loop.output.proposed_rewrites: dict[paragraph_id, str]
// --------------------------------------------------------------------------- //

export type ChildKind = "citation" | "argument" | "paragraph" | "hypothesis";

/** retrieval 节点 citations 派生的信源子节点详情（US #8：域名/摘要/可跳转链接）。 */
export interface CitationDetail {
  sourceId: string;
  /** network | knowledge_base | structured（Source.kind）。 */
  kind: string;
  /** 来源域名（Source.origin）。 */
  origin: string;
  title: string | null;
  snippet: string;
  /** 来源链接（Source.locator，url）；null 时不可跳转。 */
  locator: string | null;
}

/** argument 子节点承载的假设视图（domain.Hypothesis 的展示子集）。 */
export interface HypothesisView {
  hypothesisId: string;
  text: string;
  /** oppose | advance | expand。 */
  relation: string;
  /** pending | supported | doubtful | refuted。 */
  status: string;
  confidence: number;
}

/** judgment 节点 argument_tree 派生的论点子节点详情（US #9：hypotheses+merge+status）。 */
export interface ArgumentDetail {
  argumentId: string;
  /** 节点推理内容（Argument.content；解析器抽取的论点/论据文本，可能为空串）。 */
  content: string;
  argumentType: string;
  /** ArgumentStatus：credible/doubtful/error/…。 */
  status: string;
  /** MergeAction | null（keep/replace/rewrite/…；未裁决 null）。 */
  mergeAction: string | null;
  mergeActivatedHypothesisIds: string[];
  hypotheses: HypothesisView[];
}

/** rewrite_loop 节点 proposed_rewrites 派生的段落重写子节点详情（US #12：原文×提议）。 */
export interface ParagraphDetail {
  paragraphId: string;
  /** 段落原文（取自 parse+partition 的 paragraph_list.original_content；未就绪则空串）。 */
  originalText: string;
  proposedText: string;
  /** 提议文本内联 `[[cit-<source_id>]]` 标记提取出的 source_id（去重、保序）。 */
  citationIds: string[];
  /** 按 citationIds 解析到的信源（与 retrieval 派生的 CitationDetail 同源；未匹配省略）。 */
  citations: CitationDetail[];
}

/** hypothesis_propose 节点 hypotheses 派生的假说子节点详情（按 argument_id 聚合）。 */
export interface HypothesisDetail {
  argumentId: string;
  /** 该假说所针对论点的推理内容（跨节点解析自 hitl1 detail / judgment 输出；未就绪则空串）。 */
  argumentContent: string;
  hypotheses: HypothesisView[];
}

/** 父节点 node_end.output 纯派生的子节点（reducer seam 的派生产物，S3）。 */
export interface ChildNode {
  /** 合成 id：`${parentId}#${kind}#${index}`（确定性，reducer 派生时定序）。 */
  id: string;
  /** 父流水线节点 id（retrieval / judgment / rewrite_loop / hypothesis_propose）。 */
  parentId: string;
  kind: ChildKind;
  label: string;
  detail: CitationDetail | ArgumentDetail | ParagraphDetail | HypothesisDetail;
}

/** S4 弹窗选中目标：顶层流水线节点 或 派生子节点（store 持有，UI 读写，事件流不感知）。 */
export type ModalSelection =
  | { kind: "node"; id: string }
  | { kind: "child"; id: string };

// --------------------------------------------------------------------------- //
// 前端派生：节点显示状态机
// --------------------------------------------------------------------------- //

export type NodeStatus =
  | "idle" // 未执行
  | "running" // 运行中
  | "done" // 已完成
  | "awaiting_input" // 待人工输入
  | "aborted"; // 执行中断

/** §14.2 提示文案 key（前端据状态 / 错误码渲染）。 */
export type PromptKey =
  | "unsaved_input_closed" // 执行中关闭未保存输入
  | "hitl_timeout" // HITL 超时（PAUSE_EXPIRED 410）
  | "duplicate_submit" // 重复提交（LOCK_EXIST 409）
  | "session_limit" // 会话数达上限（SESSION_LIMIT 429）
  | "permission_denied" // 权限拒绝（FORBIDDEN 403）
  | "live_thinking_unavailable" // 实时思考暂不可用（背压极端）
  | "stream_aborted" // 执行中断（stream_abort）
  | "param_error" // 参数错误（PARAM_ERROR 400）
  | "document_not_found"; // 文档不存在（NOT_FOUND 404，选择器本地处理）

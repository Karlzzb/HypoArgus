import { useMemo, useState } from "react";
import {
  Background,
  Controls,
  Handle,
  MiniMap,
  Panel,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { ArgumentDetail, ChildKind, ChildNode, GraphView, NodeStatus } from "../types";
import type { NodeRuntime, Phase } from "../ws/syncReduce";
import { layout, positionChildren } from "./layout";
import { deriveDegraded } from "./degradation";
import { isArgumentIncomplete, nodeBadge } from "./statusBadge";

interface FlowGraphProps {
  graph: GraphView | null;
  nodes: Record<string, NodeRuntime>;
  phase: Phase;
  hitlNodeId: string | null;
  /** S1：根节点（__start__）承载的「文档名 +（若有）提示词」；null 时回退 graph 静态 label。 */
  documentTitle: string | null;
  /** S3：从父节点 node_end.output 纯派生的子节点（citation/argument/paragraph）。 */
  children: ChildNode[];
  /** S4：点击顶层流水线节点 → 打开类型适配详情弹窗。 */
  onSelectNode?: (nodeId: string) => void;
  /** S4：点击派生子节点 → 打开类型适配详情弹窗。 */
  onSelectChild?: (childId: string) => void;
}

interface GraphNodeData {
  label: string;
  nodeType: string;
  status: NodeStatus;
  triggerCount: number;
  awaiting: boolean;
}

interface ChildGraphNodeData {
  kind: ChildKind;
  label: string;
  /** argument 子节点状态（ArgumentStatus），用于紫色「待完善」判定（doubtful/refuted）；他类 undefined。 */
  argStatus?: string;
  /** S6：>50 轻量降级——子节点仅留标题 + 状态，隐藏类型 chip。 */
  degraded: boolean;
}

const KIND_LABEL: Record<ChildKind, string> = {
  citation: "信源",
  argument: "论点",
  paragraph: "段落",
  hypothesis: "假说",
};

function GraphNode({ data }: NodeProps) {
  const d = data as unknown as GraphNodeData;
  const badge = nodeBadge(d.status, d.awaiting);
  const typeClass = d.nodeType;
  // 边框着色 = 徽章色调（running/done/aborted/awaiting；idle 无）；awaiting 标志优先。
  const borderClass = badge ? badge.tone : "";
  return (
    <div className={`flow-node ${typeClass} ${borderClass}`}>
      <Handle type="target" position={Position.Left} />
      <span className="flow-node-label">{d.label}</span>
      {badge && (
        <span className={`node-badge ${badge.className}`}>
          {badge.label}
        </span>
      )}
      {d.triggerCount > 1 && (
        <span className="badge">×{d.triggerCount}</span>
      )}
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

function ChildGraphNode({ data }: NodeProps) {
  const d = data as unknown as ChildGraphNodeData;
  const incomplete =
    d.kind === "argument" && !!d.argStatus && isArgumentIncomplete(d.argStatus);
  // S6：降级态子节点仅留标题 + 状态（隐藏类型 chip，关闭淡入由 CSS .degraded 接管）。
  return (
    <div
      className={`flow-child ${d.kind} ${incomplete ? "incomplete" : ""} ${d.degraded ? "degraded" : ""}`}
      title={d.label}
    >
      <Handle type="target" position={Position.Left} />
      {!d.degraded && <span className="flow-child-kind">{KIND_LABEL[d.kind]}</span>}
      <span className="flow-child-label">{d.label}</span>
      {incomplete && <span className="flow-child-flag">待完善</span>}
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

const NODE_TYPES = { custom: GraphNode, child: ChildGraphNode };

export function FlowGraph({ graph, nodes, phase, hitlNodeId, documentTitle, children, onSelectNode, onSelectChild }: FlowGraphProps) {
  const [collapseDone, setCollapseDone] = useState(false);
  // S6：节点总数 > 50 → 轻量降级（折叠已完成、子节点仅标题+状态、关闭动画），纯派生、无新状态。
  const degraded = deriveDegraded({ graph, nodes, children, phase });
  const { rfNodes, rfEdges } = useMemo(() => {
    if (!graph) return { rfNodes: [] as Node[], rfEdges: [] as Edge[] };
    const pos = layout(graph);
    const staticNodes: Node[] = graph.nodes.map((n) => {
      const rt = nodes[n.id];
      const status = rt?.status ?? "idle";
      const awaiting =
        phase === "awaiting_input" && hitlNodeId === n.id;
      const data: GraphNodeData = {
        label: n.id === "__start__" && documentTitle ? documentTitle : n.label,
        nodeType: n.type,
        status,
        triggerCount: rt?.triggerCount ?? 1,
        awaiting,
      };
      return {
        id: n.id,
        type: "custom",
        position: pos.get(n.id) ?? { x: 0, y: 0 },
        data: data as unknown as Record<string, unknown>,
        // S6：降级态自动折叠已完成分支（与手动 collapseDone 叠加；父隐藏→子亦隐藏由 positionChildren 接管）。
        hidden: (collapseDone || degraded) && status === "done",
      };
    });
    const hiddenIds = new Set(
      staticNodes.filter((n) => n.hidden).map((n) => n.id),
    );
    const staticEdges: Edge[] = graph.edges.map((e, i) => ({
      id: `e${i}-${e.source}-${e.target}`,
      source: e.source,
      target: e.target,
      label: e.cond ?? undefined,
      animated: e.cond === "replay",
      hidden: hiddenIds.has(e.source) || hiddenIds.has(e.target),
    }));

    // S3：派生子节点定位由 layout.positionChildren 纯函数算（父右侧成列、父隐藏则子亦隐藏）。
    const childrenById = new Map(children.map((c) => [c.id, c]));
    const placements = positionChildren(children, pos, hiddenIds);
    const childNodes: Node[] = placements.map((p) => {
      const c = childrenById.get(p.id)!;
      const data: ChildGraphNodeData = { kind: c.kind, label: c.label, degraded };
      // argument 子节点携带 status 供紫色「待完善」边框判定（doubtful/refuted）。
      if (c.kind === "argument") {
        data.argStatus = (c.detail as ArgumentDetail).status;
      }
      return {
        id: p.id,
        type: "child",
        position: p.position,
        data: data as unknown as Record<string, unknown>,
        hidden: p.hidden,
      };
    });
    const childEdges: Edge[] = placements.map((p) => ({
      id: `ec-${p.id}`,
      source: p.parentId,
      target: p.id,
      hidden: p.hidden,
    }));

    return {
      rfNodes: [...staticNodes, ...childNodes],
      rfEdges: [...staticEdges, ...childEdges],
    };
  }, [graph, nodes, phase, hitlNodeId, documentTitle, children, collapseDone, degraded]);

  if (!graph) {
    return (
      <div className="graph-empty">等待图骨架（graph_static）…</div>
    );
  }
  return (
    <div className={`graph-wrap${degraded ? " flow-degraded" : ""}`} style={{ height: "100%" }}>
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        nodeTypes={NODE_TYPES}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        minZoom={0.5}
        maxZoom={2}
        fitView
        proOptions={{ hideAttribution: true }}
        onNodeClick={(_event, node) => {
          // S4：子节点 → 子详情；顶层流水线节点（非 system）→ 节点详情；start/end 不下钻。
          if (node.type === "child") {
            onSelectChild?.(node.id);
            return;
          }
          const d = node.data as unknown as GraphNodeData | undefined;
          if (d && d.nodeType !== "system") onSelectNode?.(node.id);
        }}
      >
        <Background />
        <Controls showInteractive={false} />
        <MiniMap position="bottom-right" pannable zoomable />
        <Panel position="top-left">
          <button
            type="button"
            className="collapse-toggle"
            onClick={() => setCollapseDone((v) => !v)}
            aria-pressed={collapseDone}
            disabled={degraded}
            title={degraded ? "轻量降级中：已完成分支已自动折叠" : undefined}
          >
            {degraded ? "轻量模式" : collapseDone ? "展开已完成" : "折叠已完成"}
          </button>
        </Panel>
      </ReactFlow>
    </div>
  );
}

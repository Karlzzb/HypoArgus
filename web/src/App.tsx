import { useEffect } from "react";
import { SessionBar } from "./components/SessionBar";
import { FlowGraph } from "./components/FlowGraph";
import { ReasoningPanel } from "./components/ReasoningPanel";
import { InputBar } from "./components/InputBar";
import { Toasts } from "./components/Toasts";
import { NodeDetailModal } from "./components/NodeDetailModal";
import { MetricsPanel } from "./components/MetricsPanel";
import { resolveModalContent } from "./components/nodeDetail";
import { useWorkbench } from "./ws/workbenchStore";

export default function App() {
  const { state, actions } = useWorkbench();
  const { ensureSession } = actions;
  // 入口可达性：挂载即确保存在会话，令「选文档 → 发送」首次即生效，无需用户先点
  // 「新建对话」。currentSessionId 初始为 null 且此前无自动建会话路径，submit() 守
  // null 静默 return，导致首次点「发送」无反应。ensureSession 读控制器 live 字段、
  // 幂等，StrictMode 双调用与既有会话恢复时均安全。
  useEffect(() => {
    ensureSession();
  }, [ensureSession]);
  const modalContent = resolveModalContent(state.modalSelection, state);
  // 选中目标变化时重置弹窗内部态（展开全部 / 长文本折叠），故以选中键作组件 key。
  const modalKey = state.modalSelection
    ? `${state.modalSelection.kind}:${state.modalSelection.id}`
    : "none";
  return (
    <>
      <SessionBar />
      <section className="app-metrics">
        <MetricsPanel state={state} />
      </section>
      <section className="app-graph">
        <FlowGraph
          graph={state.graph}
          nodes={state.nodes}
          phase={state.phase}
          hitlNodeId={state.hitl?.nodeId ?? null}
          documentTitle={state.documentTitle}
          children={state.children}
          onSelectNode={(id) => actions.openModal({ kind: "node", id })}
          onSelectChild={(id) => actions.openModal({ kind: "child", id })}
        />
      </section>
      <ReasoningPanel />
      <InputBar />
      <Toasts />
      <NodeDetailModal key={modalKey} content={modalContent} onClose={actions.closeModal} />
    </>
  );
}

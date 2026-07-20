import { useWorkbench, promptText } from "../ws/workbenchStore";
import { CotView } from "./CotView";
import { HitlCard } from "./HitlCard";
import { cardsForGroup, type ReasoningCard } from "./reasoningCardsModel";
import type { CotGroup } from "../ws/syncReduce";

/** 从显示态构建分组→卡片 / 分组→节点名 选择器（Live/Replay 共用）。 */
function useGroupSelectors() {
  const { state } = useWorkbench();
  const labelFor = (nodeId: string) =>
    state.graph?.nodes.find((n) => n.id === nodeId)?.label ?? nodeId;
  const cardsFor = (group: CotGroup): ReasoningCard[] =>
    cardsForGroup(group, {
      finalOutput: state.nodes[group.nodeId]?.finalOutput,
      children: state.children,
    });
  return { cardsFor, labelFor };
}

function LiveTab() {
  const { state, actions } = useWorkbench();
  const { cardsFor, labelFor } = useGroupSelectors();
  return (
    <>
      <CotView groups={state.cotGroups} live cardsFor={cardsFor} labelFor={labelFor} />
      {state.hitl && (
        <HitlCard
          hitl={state.hitl}
          submitting={state.submitting}
          onSubmit={actions.submitHumanResponse}
        />
      )}
      {state.phase === "done" && state.finalDocument != null && (
        <div className="final-doc">
          <div className="reasoning-empty" style={{ marginBottom: 8 }}>
            终稿
          </div>
          {state.finalDocument}
        </div>
      )}
      {state.phase === "done" && state.errors.length > 0 && (
        <div className="final-doc" style={{ borderColor: "var(--aborted)" }}>
          {state.errors.map((e, i) => (
            <div key={i}>{e}</div>
          ))}
        </div>
      )}
      {state.phase === "aborted" && (
        <div className="final-doc" style={{ borderColor: "var(--aborted)" }}>
          {promptText("stream_aborted")}
          {state.abortReason ? `（${state.abortReason}）` : ""}
        </div>
      )}
    </>
  );
}

function ReplayTab() {
  const { state, actions } = useWorkbench();
  const { cardsFor, labelFor } = useGroupSelectors();
  return (
    <>
      <div className="reasoning-empty" style={{ marginBottom: 8 }}>
        历史回放——按 event_seq 复现，复用同一渲染组件。点击下方按钮可对当前 trace 重新回放。
      </div>
      <button
        className="btn"
        style={{ marginBottom: 12 }}
        onClick={actions.replay}
        disabled={!state.currentSessionId}
      >
        重新回放当前 trace
      </button>
      <CotView groups={state.cotGroups} live={false} cardsFor={cardsFor} labelFor={labelFor} />
    </>
  );
}

export function ReasoningPanel() {
  const { state, actions } = useWorkbench();
  return (
    <section className="app-reasoning">
      <div className="reasoning-tabs">
        <button
          className={`reasoning-tab ${state.tab === "live" ? "active" : ""}`}
          onClick={() => actions.switchTab("live")}
        >
          实时推理
        </button>
        <button
          className={`reasoning-tab ${state.tab === "replay" ? "active" : ""}`}
          onClick={() => actions.switchTab("replay")}
        >
          历史回放
        </button>
      </div>
      <div className="reasoning-body">
        {state.tab === "live" ? <LiveTab /> : <ReplayTab />}
      </div>
    </section>
  );
}

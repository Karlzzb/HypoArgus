import { useState } from "react";
import { useWorkbench, promptText } from "../ws/workbenchStore";
import { DocumentSelector } from "./DocumentSelector";
import { buildFreshRunRequest, type SelectedDocument } from "./documentSelectorModel";

/** 底部对话输入区——空闲可发、执行中置灰、HITL 暂停锁定（仅上方卡片提交）。
 * S1：文档由选择器选（必选、禁自由粘贴），提示词选填（留空跑纯分析）。 */
export function InputBar() {
  const { state, actions } = useWorkbench();
  const [query, setQuery] = useState("");
  const [doc, setDoc] = useState<SelectedDocument | null>(null);
  const locked = state.phase === "running" || state.phase === "awaiting_input";

  const submit = () => {
    if (locked || !state.currentSessionId) return;
    const payload = buildFreshRunRequest(state.currentSessionId, doc, query);
    if (!payload.ok) return; // document 必选——未选则不提交
    void actions.submitQuery(
      payload.request.query ?? "",
      payload.request.document ?? "",
      payload.documentTitle,
    );
    setQuery("");
  };

  return (
    <footer className="inputbar app-input">
      <DocumentSelector selected={doc} onSelect={setDoc} disabled={locked} />
      <textarea
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        disabled={locked}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            submit();
          }
        }}
        placeholder={
          locked
            ? promptText("unsaved_input_closed")
            : "修订意图（可选，留空跑纯分析）… Ctrl+Enter 发送"
        }
      />
      <button
        className="btn primary"
        disabled={locked || !doc || state.submitting}
        onClick={submit}
      >
        发送
      </button>
    </footer>
  );
}

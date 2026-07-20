import { useEffect, useState } from "react";
import { ApiError, getDocument, getDocuments } from "../api/http";
import type { DocumentSummary } from "../types";
import type { SelectedDocument } from "./documentSelectorModel";

interface DocumentSelectorProps {
  selected: SelectedDocument | null;
  onSelect: (doc: SelectedDocument | null) => void;
  disabled: boolean;
}

/** 文档选择器（S1·PRD §4.9）：列 `markdown/*.md` → 选一个 → 拉全文内容。
 * V1 仅选择器、禁自由粘贴（无自由文本输入路径）。 */
export function DocumentSelector({ selected, onSelect, disabled }: DocumentSelectorProps) {
  const [list, setList] = useState<DocumentSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    let cancelled = false;
    setLoading(true);
    setError(null);
    getDocuments(ctrl.signal)
      .then((docs) => {
        if (!cancelled) setList(docs);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof ApiError ? e.message : "文档列表加载失败");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, []);

  const choose = async (id: string): Promise<void> => {
    if (!id || disabled) return;
    try {
      const doc = await getDocument(id);
      onSelect({ id: doc.id, name: doc.name, content: doc.content });
    } catch (e) {
      onSelect(null);
      setError(e instanceof ApiError ? e.message : "文档加载失败");
    }
  };

  if (loading) {
    return <div className="doc-selector doc-selector--loading">文档加载中…</div>;
  }
  if (error) {
    return <div className="doc-selector doc-selector--error">{error}</div>;
  }
  if (list.length === 0) {
    return <div className="doc-selector doc-selector--empty">暂无可选文档（markdown/ 为空）</div>;
  }
  return (
    <select
      className="doc-selector"
      value={selected?.id ?? ""}
      disabled={disabled}
      onChange={(e) => void choose(e.target.value)}
    >
      <option value="">— 选择待修订文档 —</option>
      {list.map((d) => (
        <option key={d.id} value={d.id}>
          {d.name}（{d.preview || "空文档"}）
        </option>
      ))}
    </select>
  );
}

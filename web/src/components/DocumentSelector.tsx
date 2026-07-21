import { useEffect, useRef, useState } from "react";
import { ApiError, getDocument, getDocuments, uploadDocument } from "../api/http";
import type { DocumentSummary } from "../types";
import type { SelectedDocument } from "./documentSelectorModel";

interface DocumentSelectorProps {
  selected: SelectedDocument | null;
  onSelect: (doc: SelectedDocument | null) => void;
  disabled: boolean;
}

/** 文档选择器 + 上传（PDF 自动转 MD）。列 `markdown/*.md` → 选一个 → 拉全文。
 * 上传按钮支持 .pdf / .md / .txt，PDF 经后端 `/api/agent/upload` 转 Markdown 后存入 markdown/。 */
export function DocumentSelector({ selected, onSelect, disabled }: DocumentSelectorProps) {
  const [list, setList] = useState<DocumentSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const refreshList = async (): Promise<void> => {
    setLoading(true);
    setError(null);
    try {
      const docs = await getDocuments();
      setList(docs);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "文档列表加载失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refreshList();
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

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>): Promise<void> => {
    const file = e.target.files?.[0];
    if (!file || disabled) return;
    setUploading(true);
    setError(null);
    try {
      await uploadDocument(file);
      await refreshList();
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "上传失败");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  if (loading) {
    return <div className="doc-selector doc-selector--loading">文档加载中…</div>;
  }
  return (
    <div className="doc-selector-wrapper" style={{ display: "flex", gap: "8px", alignItems: "center" }}>
      <select
        className="doc-selector"
        value={selected?.id ?? ""}
        disabled={disabled || uploading}
        onChange={(e) => void choose(e.target.value)}
        style={{ flex: 1 }}
      >
        <option value="">— 选择待修订文档 —</option>
        {list.map((d) => (
          <option key={d.id} value={d.id}>
            {d.name}（{d.preview || "空文档"}）
          </option>
        ))}
      </select>
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.md,.txt"
        style={{ display: "none" }}
        onChange={(e) => void handleUpload(e)}
      />
      <button
        type="button"
        className="btn primary"
        disabled={disabled || uploading}
        onClick={() => fileInputRef.current?.click()}
        style={{ whiteSpace: "nowrap" }}
      >
        {uploading ? "上传中…" : "上传文档"}
      </button>
      {error && <span className="doc-selector--error" style={{ fontSize: "0.85em" }}>{error}</span>}
    </div>
  );
}

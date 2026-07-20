import type { RunRequest } from "../types";

/** 选择器选中的文档（id + 文件名 + 全文内容——内容而非路径，天然禁粘贴路径）。 */
export interface SelectedDocument {
  id: string;
  name: string;
  content: string;
}

/** 装配结果：成功带 RunRequest 与根节点标题（文件名 + 可选提示词）；失败给出原因。 */
export type FreshPayload =
  | { ok: true; request: RunRequest; documentTitle: string }
  | { ok: false; reason: "no_document" };

/**
 * 纯函数装配 fresh-run 请求载荷 + 根节点标题（S1 唯一前端单测 seam）。
 *
 * - document 必选：未选 / 空内容 → `{ ok:false, reason:"no_document" }`。
 * - query 选填：trim 后为空则发 `null`（流水线容忍 `user_prompt` 为空）；非空透传。
 * - 根节点标题 = 文件名（有提示词则 `文件名 — 提示词`）。
 * - 签名只收 `content: string`（非路径），V1 仅选择器、禁自由粘贴由此天然满足。
 */
export function buildFreshRunRequest(
  sessionId: string,
  doc: SelectedDocument | null,
  query: string,
): FreshPayload {
  if (!doc || !doc.content) {
    return { ok: false, reason: "no_document" };
  }
  const q = query.trim();
  return {
    ok: true,
    documentTitle: q ? `${doc.name} — ${q}` : doc.name,
    request: {
      session_id: sessionId,
      query: q || null,
      document: doc.content,
    },
  };
}

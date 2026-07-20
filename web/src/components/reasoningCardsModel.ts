// 推理面板「人类可读卡片」纯选择 seam（diagnosing-bugs §B 修复）。
//
// 问题：``CotView`` 原本把 ``fullThought``（逐字符流式的原始 JSON 信封）与
// ``JSON.stringify`` 的 ``node_output`` 当主文渲染，令推理面板满是
// ``{"argument_tree":…}`` / ``{"hypotheses":…}`` / ``{"citations":…}`` / ``{"depth":…}``
// 等技术 JSON。用户需要的是论点 / 假说 / 信源 / 评分点的人类可读卡片。
//
// 本模块不改后端、不重复派生：论点 / 信源 / 段落卡片直接复用 reducer 已在
// ``state.children`` 派生好的 ``ChildNode``（``deriveCitations`` / ``deriveArguments`` /
// ``deriveParagraphs`` 的产物，零重复解析）。仅补一个「评分点」卡片：从解析节点的
// ``ChunkScores``（depth / overlap 并行数组）派生逐段评分行——这是 ``DERIVATORS`` 未覆盖、
// 用户原样看到为 JSON 的「评分点」。
//
// 纯函数、无 React / IO，便于 Vitest 逐形状覆盖。``CotView`` 据此渲染卡片为正文，
// 原始流式信封折进折叠 ``<details>原始推理</details>``。

import type { ChildNode } from "../types";
import type { CotGroup } from "../ws/syncReduce";

/** 评分点卡片：解析 ``ChunkScores`` 的逐段 depth / overlap。 */
export interface ScoreCard {
  kind: "scores";
  rows: { chunk: number; depth: number; overlap: number }[];
}

/** 推理面板单组可渲染卡片：复用的派生子节点，或评分点卡片。 */
export type ReasoningCard = ChildNode | ScoreCard;

/** 选择所需：``state.nodes[id].finalOutput`` 与 ``state.children``。 */
export interface ReasoningCardCtx {
  /** 该节点 ``node_end.output``（``NodeRuntime.finalOutput``）。 */
  finalOutput: unknown;
  /** reducer 已派生的全部子节点（按 parentId 过滤即得本组卡片）。 */
  children: ChildNode[];
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isNumberArray(v: unknown): v is number[] {
  return Array.isArray(v) && v.every((x) => typeof x === "number");
}

/** 尝试从一段文本里解出首个 JSON 对象（``fullThought`` 流式信封），失败返回 null。
 * 用于 deconstruct 评分等「仅作为流式 LLM 信封存在、未独立发 node_output」的产出——
 * 真实 function-calling 结构化输出与确定性 fake 均把信封 JSON 逐字符流式为
 * ``fullThought``，故完成后可解析。带 thinking 的真实调用可能为散文，此时安全返回 null。 */
function parseJsonObject(text: string): Record<string, unknown> | null {
  const s = text.trim();
  if (!s.startsWith("{")) return null;
  try {
    const v = JSON.parse(s);
    return isRecord(v) ? v : null;
  } catch {
    return null;
  }
}

/** 从一个值里取 ``ChunkScores`` 形状（``{depth, overlap}``，可能裸在顶层或包在
 * ``chunk_scores`` 键下）。非该形状返回 null。 */
function readChunkScores(v: unknown): ScoreCard | null {
  const base = isRecord(v) && isRecord(v["chunk_scores"]) ? v["chunk_scores"] : v;
  if (!isRecord(base)) return null;
  const depth = base["depth"];
  const overlap = base["overlap"];
  if (!isNumberArray(depth) && !isNumberArray(overlap)) return null;
  const d = isNumberArray(depth) ? depth : [];
  const o = isNumberArray(overlap) ? overlap : [];
  const n = Math.max(d.length, o.length);
  if (n === 0) return null;
  const rows: ScoreCard["rows"] = [];
  for (let i = 0; i < n; i++) {
    rows.push({
      chunk: i + 1,
      depth: typeof d[i] === "number" ? d[i]! : 0,
      overlap: typeof o[i] === "number" ? o[i]! : 0,
    });
  }
  return { kind: "scores", rows };
}

/**
 * 给定一个 CoT 分组 + 上下文，产出其人类可读卡片（论点 / 信源 / 段落 / 评分点）。
 *
 * - 派生父节点（retrieval / judgment / rewrite_loop）：复用 ``ctx.children`` 中
 *   ``parentId`` 命中者——零重复派生、与画板 / 弹窗同源。仅在分组完成（``done``）
 *   时展示，避免对未结算的流式产出下结论。
 * - 评分点：扫描分组的中间产出（``outputs``）与 ``finalOutput``，命中 ``ChunkScores``
 *   形状即产评分卡（``DERIVATORS`` 不覆盖解析节点，故在此补）。
 * - 其余分组：无卡片（原始流式信封由 ``CotView`` 折叠展示）。
 */
export function cardsForGroup(
  group: CotGroup,
  ctx: ReasoningCardCtx,
): ReasoningCard[] {
  const cards: ReasoningCard[] = [];

  if (group.done) {
    for (const c of ctx.children) {
      if (c.parentId === group.nodeId) cards.push(c);
    }
  }

  const seenScore = new Set<string>();
  for (const out of [...group.outputs, ctx.finalOutput]) {
    const sc = readChunkScores(out);
    if (!sc) continue;
    const key = sc.rows.map((r) => `${r.depth}/${r.overlap}`).join(",");
    if (seenScore.has(key)) continue;
    seenScore.add(key);
    cards.push(sc);
  }
  // deconstruct 评分（ChunkScores）常仅作为流式信封存在于 fullThought、未独立发
  // node_output；完成后尽力解析为评分卡。
  if (group.done && group.fullThought) {
    const sc = readChunkScores(parseJsonObject(group.fullThought));
    if (sc) {
      const key = sc.rows.map((r) => `${r.depth}/${r.overlap}`).join(",");
      if (!seenScore.has(key)) {
        seenScore.add(key);
        cards.push(sc);
      }
    }
  }

  return cards;
}

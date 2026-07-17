import { useState } from "react";
import type { HitlCard as HitlCardData } from "../ws/syncReduce";
import type {
  Hitl1ArgumentView,
  Hitl1ParagraphView,
  Hitl1QuestionDetail,
  Hitl2QuestionDetail,
} from "../types";

interface HitlCardProps {
  hitl: HitlCardData;
  submitting: boolean;
  onSubmit: (action: string, text: string) => void;
}

const HITL1_ACTIONS = ["skip", "accept", "edit", "replay"] as const;
const HITL2_ACTIONS = ["pass", "decide"] as const;

const ACTION_LABEL: Record<string, string> = {
  skip: "跳过",
  accept: "采纳",
  edit: "编辑",
  replay: "重切",
  pass: "通过",
  decide: "全驳回",
};

const TYPE_LABEL: Record<string, string> = {
  main_claim: "主论点",
  sub_claim: "分论点",
  evidence: "论据",
  qualification: "限定",
  background: "背景",
  evaluation: "评价",
};

const STATUS_LABEL: Record<string, string> = {
  unverified: "未验",
  pending_verification: "待验",
  credible: "可信",
  doubtful: "待完善",
  error: "错误",
  invalid: "失撑",
  adopted: "已采纳",
  corrected: "已回写",
};

/** 段落原文预览截断长度（HITL-1 切分确认卡片里每段只露前缀，整篇原文在 HITL-2 / 终稿）。 */
const ORIGINAL_PREVIEW_CHARS = 96;

function truncate(text: string, n: number): string {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length <= n ? flat : `${flat.slice(0, n)}…`;
}

/** argument_id → 所属 paragraph_id（据 paragraph_list.argument_tree_ids 反查，与 CLI
 * ``owner_paragraph_id`` 同形）。无归属返回 null（影子段 / 未对齐）。 */
function buildArgumentOwner(
  paragraphList: Hitl1ParagraphView[],
): Map<string, string> {
  const out = new Map<string, string>();
  for (const p of paragraphList) {
    for (const aid of p.argument_tree_ids) out.set(aid, p.paragraph_id);
  }
  return out;
}

/** HITL-1 切分确认视图：段落切分 + 论证结构树（数据取自 hitl1 detail，interrupt 强制可见、
 * real 模式 parse 被隐藏时仍达前端）。镜像 CLI ``runtime.run_real._render_hitl1_question``。 */
function Hitl1Review({ detail }: { detail: Hitl1QuestionDetail }) {
  const paragraphs = detail.paragraph_list ?? [];
  const tree = detail.argument_tree ?? [];
  const owner = buildArgumentOwner(paragraphs);

  if (paragraphs.length === 0 && tree.length === 0) {
    return <div className="hitl-empty">（空树——解析未产出切分/论点）</div>;
  }

  return (
    <div className="hitl-review">
      {paragraphs.length > 0 && (
        <div className="hitl-section">
          <div className="hitl-section-title">段落切分（{paragraphs.length} 段）</div>
          <ul className="hitl-paras">
            {paragraphs.map((p) => (
              <li key={p.paragraph_id} className="hitl-para">
                <span className="hitl-para-id">{p.paragraph_id}</span>
                <span className="hitl-para-nodes">
                  {p.argument_tree_ids.length > 0
                    ? `${p.argument_tree_ids.length} 节点`
                    : "影子段"}
                </span>
                <span className="hitl-para-text">
                  {truncate(p.original_content, ORIGINAL_PREVIEW_CHARS) || "（空段）"}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {tree.length > 0 && (
        <div className="hitl-section">
          <div className="hitl-section-title">论证结构树（{tree.length} 节点）</div>
          <ul className="hitl-tree">
            {tree.map((n: Hitl1ArgumentView) => (
              <li key={n.argument_id} className="hitl-node">
                <span className="hitl-node-id">{n.argument_id}</span>
                <span className="hitl-node-type">
                  {TYPE_LABEL[n.argument_type] ?? n.argument_type}
                </span>
                <span className="hitl-node-weight">w{n.argument_weight}</span>
                <span className="hitl-node-parent">
                  父:{n.parent_id ?? "—"}
                </span>
                <span className="hitl-node-para">
                  段:{owner.get(n.argument_id) ?? "?"}
                </span>
                <span className="hitl-node-status">
                  {STATUS_LABEL[n.status] ?? n.status}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/** 嵌入式 HITL 交互卡片——不遮挡流程图，提交后由 store 销毁（phase→running、hitl→null）。 */
export function HitlCard({ hitl, submitting, onSubmit }: HitlCardProps) {
  const [text, setText] = useState("");
  const isHitl1 = hitl.nodeId === "hitl1";
  const actions = isHitl1 ? HITL1_ACTIONS : HITL2_ACTIONS;
  const hitl1Detail = isHitl1
    ? (hitl.detail as unknown as Hitl1QuestionDetail | undefined)
    : undefined;
  const review = isHitl1
    ? null
    : (hitl.detail as unknown as Hitl2QuestionDetail | undefined)?.review;

  return (
    <div className="hitl-card">
      <div className="q">{hitl.question}</div>
      <div className="hint">可选动作：{hitl.hint}</div>
      {hitl1Detail && <Hitl1Review detail={hitl1Detail} />}
      {review && review.paragraphs.length > 0 && (
        <div className="cot-outputs">
          {review.paragraphs.map((p) => (
            <div className="out" key={p.paragraph_id}>
              <strong>{p.paragraph_id}</strong>
              {"\n— 原文："}
              {p.original_text}
              {"\n— 提议："}
              {p.proposed_text}
            </div>
          ))}
        </div>
      )}
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="（一期自由文本，可不填）"
        disabled={submitting}
      />
      <div className="hitl-actions">
        {actions.map((a) => (
          <button
            key={a}
            className="btn primary"
            disabled={submitting}
            onClick={() => onSubmit(a, text)}
          >
            {ACTION_LABEL[a] ?? a}
          </button>
        ))}
      </div>
    </div>
  );
}

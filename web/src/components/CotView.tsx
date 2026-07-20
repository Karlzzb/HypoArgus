import type { CotGroup } from "../ws/syncReduce";
import type { ReasoningCard } from "./reasoningCardsModel";
import { ReasoningCards } from "./ReasoningCards";

interface CotViewProps {
  groups: CotGroup[];
  /** live Tab：末组未完成时显示打字机光标；replay Tab 不显示。 */
  live: boolean;
  /** 分组 → 人类可读卡片（论点 / 信源 / 段落 / 评分点），由 ``reasoningCards.cardsForGroup``
   *  从 ``state.children`` + ``finalOutput`` 选择。 */
  cardsFor: (group: CotGroup) => ReasoningCard[];
  /** nodeId → 画板节点显示名（取自 ``state.graph``；缺则回退 nodeId）。 */
  labelFor: (nodeId: string) => string;
}

/** 节点级人类可读活动名（in-progress 占位行）。 */
const LIVE_LABEL: Record<string, string> = {
  "parse+partition": "正在解析与切分",
  hypothesis_propose: "正在生成假说",
  retrieval: "正在检索信源",
  judgment: "正在裁决论证树",
  rewrite_loop: "正在重写段落",
  hitl1: "等待切分确认",
  hitl2: "等待段落审阅",
};

function RawCoT({ group, live }: { group: CotGroup; live: boolean }) {
  const raw = group.fullThought || group.tokens.join("");
  if (!raw) return null;
  return (
    <details className="cot-raw">
      <summary>原始推理{live && !group.done ? "（流式中）" : ""}</summary>
      <pre className="cot-raw-text">{raw}</pre>
    </details>
  );
}

/**
 * CoT 流式视图——实时 Tab 与历史回放 Tab 共用（PRD §13.3「与真实执行完全匹配」）。
 *
 * 主文为人类可读卡片（论点 / 信源 / 段落 / 评分点），原始流式信封（逐字符 JSON）
 * 折进 ``<details>原始推理</details>`` 默认折叠——保留调试能力、不污染用户视野。
 * 流式中（未完成）显示一行「正在生成…」+ 打字机光标作实时反馈。
 */
export function CotView({ groups, live, cardsFor, labelFor }: CotViewProps) {
  if (groups.length === 0) {
    return <div className="reasoning-empty">暂无推理流。</div>;
  }
  return (
    <>
      {groups.map((g, i) => {
        const isLast = i === groups.length - 1;
        const showCursor = live && isLast && !g.done;
        const label = labelFor(g.nodeId);
        const cards = cardsFor(g);
        const tools = g.toolCalls.map((t) => t.name).filter(Boolean);
        return (
          <div className="cot-group" key={g.key}>
            <header>
              <span>
                {label} · 第 {g.instance + 1} 次
              </span>
              <span>{g.done ? "完成" : "进行中"}</span>
            </header>
            {tools.length > 0 && (
              <div className="cot-tools">
                {tools.map((t, j) => (
                  <span className="cot-tool-tag" key={`t-${j}`}>
                    工具 · {t}
                  </span>
                ))}
              </div>
            )}
            {showCursor ? (
              <div className="cot-live">
                {LIVE_LABEL[g.nodeId] ?? "正在生成"}
                <span className="cursor" />
              </div>
            ) : cards.length > 0 ? (
              <ReasoningCards cards={cards} />
            ) : (
              <div className="reasoning-empty">无可视化产出，见原始推理。</div>
            )}
            <RawCoT group={g} live={live} />
          </div>
        );
      })}
    </>
  );
}

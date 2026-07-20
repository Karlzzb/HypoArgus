// 推理面板人类可读卡片渲染（diagnosing-bugs §B）——把 ``reasoningCards`` 选择出的
// ``ReasoningCard``（派生子节点 / 评分点）渲染为紧凑卡片。复用既有 detail 类型与
// ``statusBadge`` 语义色调，与节点详情弹窗同源呈现，零后端改动。

import type {
  ArgumentDetail,
  CitationDetail,
  HypothesisDetail,
  HypothesisView,
  ParagraphDetail,
} from "../types";
import type { ReasoningCard } from "./reasoningCardsModel";
import { argumentStatusLabel, argumentTone, isArgumentIncomplete } from "./statusBadge";

const RELATION_LABEL: Record<string, string> = {
  oppose: "反对",
  advance: "推进",
  expand: "扩展",
};

function HypothesisLine({ h }: { h: HypothesisView }) {
  return (
    <div className="cot-card-hyp">
      <span className="cot-tag">{RELATION_LABEL[h.relation] ?? (h.relation || "—")}</span>
      <span className="cot-tag">{h.status || "—"}</span>
      <span className="cot-conf">{Math.round(h.confidence * 100)}%</span>
      <div className="cot-card-body">{h.text || "（无假设文本）"}</div>
    </div>
  );
}

function ArgumentCard({ detail }: { detail: ArgumentDetail }) {
  const incomplete = isArgumentIncomplete(detail.status);
  return (
    <div className={`cot-card cot-card--argument${incomplete ? " cot-card--incomplete" : ""}`}>
      <div className="cot-card-head">
        <span className="cot-card-title">{detail.content || detail.argumentId}</span>
        <span className={`cot-status arg-${argumentTone(detail.status)}`}>
          {argumentStatusLabel(detail.status)}
        </span>
        {detail.argumentType && <span className="cot-card-sub">{detail.argumentType}</span>}
      </div>
      {detail.content && <div className="cot-card-sub">{detail.argumentId}</div>}
      {detail.mergeAction && (
        <div className="cot-card-row">
          <span className="cot-k">合并裁决</span>
          <span>
            {detail.mergeAction}
            {detail.mergeActivatedHypothesisIds.length > 0
              ? `（激活：${detail.mergeActivatedHypothesisIds.join("、")}）`
              : ""}
          </span>
        </div>
      )}
      {detail.hypotheses.length > 0 && (
        <div className="cot-card-section">
          <div className="cot-card-section-title">假设（{detail.hypotheses.length}）</div>
          {detail.hypotheses.map((h) => (
            <HypothesisLine key={h.hypothesisId} h={h} />
          ))}
        </div>
      )}
    </div>
  );
}

function CitationCard({ detail }: { detail: CitationDetail }) {
  return (
    <div className="cot-card cot-card--citation">
      <div className="cot-card-head">
        <span className="cot-card-title">{detail.title || detail.origin || detail.sourceId}</span>
        <span className="cot-card-sub">{detail.origin || "—"}</span>
      </div>
      {detail.locator && (
        <a
          className="cot-card-link"
          href={detail.locator}
          target="_blank"
          rel="noopener noreferrer"
        >
          {detail.locator}
        </a>
      )}
      {detail.snippet && <div className="cot-card-body">{detail.snippet}</div>}
    </div>
  );
}

function ParagraphCard({ detail }: { detail: ParagraphDetail }) {
  const unresolved = detail.citationIds.filter(
    (id) => !detail.citations.some((c) => c.sourceId === id),
  );
  return (
    <div className="cot-card cot-card--paragraph">
      <div className="cot-card-head">
        <span className="cot-card-title">{detail.paragraphId}</span>
        <span className="cot-card-sub">重写提议</span>
      </div>
      {detail.originalText && (
        <div className="cot-card-section">
          <div className="cot-card-section-title">原文</div>
          <div className="cot-card-body">{detail.originalText}</div>
        </div>
      )}
      {detail.proposedText && (
        <div className="cot-card-section">
          <div className="cot-card-section-title">提议</div>
          <div className="cot-card-body">{detail.proposedText}</div>
        </div>
      )}
      {(detail.citations.length > 0 || unresolved.length > 0) && (
        <div className="cot-cit-chips">
          <span className="cot-card-section-title">引用信源</span>
          {detail.citations.map((c) =>
            c.locator ? (
              <a
                key={c.sourceId}
                className="cot-cit-chip"
                href={c.locator}
                target="_blank"
                rel="noopener noreferrer"
              >
                {c.origin || c.title || c.sourceId}
              </a>
            ) : (
              <span key={c.sourceId} className="cot-cit-chip cot-cit-chip--nolink">
                {c.origin || c.title || c.sourceId}
              </span>
            ),
          )}
          {unresolved.map((id) => (
            <span key={id} className="cot-cit-chip cot-cit-chip--unresolved">
              cit-{id}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function HypothesisCard({ detail }: { detail: HypothesisDetail }) {
  return (
    <div className="cot-card cot-card--hypothesis">
      <div className="cot-card-head">
        <span className="cot-card-title">{detail.argumentContent || detail.argumentId}</span>
        <span className="cot-card-sub">假说（{detail.hypotheses.length}）</span>
      </div>
      {detail.argumentContent && <div className="cot-card-sub">{detail.argumentId}</div>}
      {detail.hypotheses.length === 0 ? (
        <div className="cot-card-body">无</div>
      ) : (
        detail.hypotheses.map((h) => <HypothesisLine key={h.hypothesisId} h={h} />)
      )}
    </div>
  );
}

function ScoresCard({ rows }: { rows: { chunk: number; depth: number; overlap: number }[] }) {
  return (
    <div className="cot-card cot-card--scores">
      <div className="cot-card-head">
        <span className="cot-card-title">切分评分</span>
        <span className="cot-card-sub">{rows.length} 段</span>
      </div>
      <table className="cot-scores">
        <thead>
          <tr>
            <th>段</th>
            <th>深度</th>
            <th>重叠</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.chunk}>
              <td>{r.chunk}</td>
              <td>{r.depth}</td>
              <td>{r.overlap}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ReasoningCards({ cards }: { cards: ReasoningCard[] }) {
  return (
    <div className="cot-cards">
      {cards.map((c, i) => {
        if (c.kind === "scores") return <ScoresCard key={`s-${i}`} rows={c.rows} />;
        if (c.kind === "argument")
          return <ArgumentCard key={`a-${i}`} detail={c.detail as ArgumentDetail} />;
        if (c.kind === "citation")
          return <CitationCard key={`c-${i}`} detail={c.detail as CitationDetail} />;
        if (c.kind === "hypothesis")
          return <HypothesisCard key={`h-${i}`} detail={c.detail as HypothesisDetail} />;
        return <ParagraphCard key={`p-${i}`} detail={c.detail as ParagraphDetail} />;
      })}
    </div>
  );
}

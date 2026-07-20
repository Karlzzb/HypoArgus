// S4 类型适配详情弹窗（PRD §4.4）——一个弹窗组件，内容按节点类型适配；
// 顶层流水线节点与派生子节点均可点击下钻（US #8/#12/#13）。
//
// 渲染所需数据由纯 seam `resolveModalContent` 规范化为 ModalContent，组件零业务判断：
//   - pipeline：Thought + 工具调用（retrieval 有/他类显「无」）+ 输出 patch + 信源
//   - citation：来源链接 + 域名 + 摘要（新开标签页）
//   - argument：hypotheses（relation/status）+ merge 裁决 + 自身 status
//   - paragraph：原文 × 提议重写并排
//   - hitl：复用 human_pause.detail（hitl2=paragraphs、hitl1=argument_tree）
// 弹窗可滚动、长文本折叠、提供「展开全部」。后端零改动。

import { useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import type { ModalContent } from "./nodeDetail";
import { argumentStatusLabel, argumentTone } from "./statusBadge";
import type {
  ArgumentDetail,
  CitationDetail,
  HypothesisDetail,
  HypothesisView,
  ParagraphDetail,
} from "../types";

interface NodeDetailModalProps {
  content: ModalContent | null;
  onClose: () => void;
}

const STATUS_LABEL: Record<string, string> = {
  idle: "未执行",
  running: "运行中",
  done: "已完成",
  awaiting_input: "待输入",
  aborted: "已中断",
};

const RELATION_LABEL: Record<string, string> = {
  oppose: "反对",
  advance: "推进",
  expand: "扩展",
};

const LONG_THRESHOLD = 200;

function formatValue(v: unknown): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "string") return v;
  try {
    return JSON.stringify(v, null, 2);
  } catch {
    return String(v);
  }
}

/** 长文本折叠：短文直出；长文默认高度截断，「展开」本地展开，「展开全部」强制展开。 */
function LongText({
  text,
  mono,
  forceExpand,
}: {
  text: string;
  mono?: boolean;
  forceExpand: boolean;
}) {
  const [open, setOpen] = useState(false);
  if (!text) return <div className="modal-empty">无</div>;
  if (text.length <= LONG_THRESHOLD) {
    return <div className={`modal-text ${mono ? "mono" : ""}`}>{text}</div>;
  }
  const shown = forceExpand || open;
  return (
    <div className={`modal-text ${mono ? "mono" : ""} ${shown ? "" : "clamped"}`}>
      <div className="modal-text-body">{text}</div>
      {!forceExpand && (
        <button
          type="button"
          className="modal-expand"
          onClick={() => setOpen((v) => !v)}
        >
          {open ? "收起" : "展开"}
        </button>
      )}
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="modal-section">
      <div className="modal-section-title">{title}</div>
      {children}
    </div>
  );
}

function CitationBlock({
  detail,
  expandAll,
}: {
  detail: CitationDetail;
  expandAll: boolean;
}) {
  return (
    <div className="modal-item">
      <div className="modal-row">
        <span className="modal-k">来源链接</span>
        {detail.locator ? (
          <a
            className="modal-link"
            href={detail.locator}
            target="_blank"
            rel="noopener noreferrer"
          >
            {detail.locator}
          </a>
        ) : (
          <span className="modal-empty">无链接</span>
        )}
      </div>
      <div className="modal-row">
        <span className="modal-k">域名</span>
        <span>{detail.origin || "—"}</span>
      </div>
      {detail.title && (
        <div className="modal-row">
          <span className="modal-k">标题</span>
          <span>{detail.title}</span>
        </div>
      )}
      <div className="modal-row">
        <span className="modal-k">类型</span>
        <span>{detail.kind || "—"}</span>
      </div>
      <div className="modal-row">
        <span className="modal-k">摘要</span>
      </div>
      <LongText text={detail.snippet} forceExpand={expandAll} />
    </div>
  );
}

function HypothesisRow({ h, expandAll }: { h: HypothesisView; expandAll: boolean }) {
  return (
    <div className="modal-item">
      <div className="modal-row">
        <span className="modal-tag">{RELATION_LABEL[h.relation] ?? h.relation}</span>
        <span className="modal-tag">{h.status}</span>
        <span className="modal-conf">{Math.round(h.confidence * 100)}%</span>
      </div>
      <LongText text={h.text} forceExpand={expandAll} />
    </div>
  );
}

function ArgumentBlock({
  detail,
  expandAll,
}: {
  detail: ArgumentDetail;
  expandAll: boolean;
}) {
  return (
    <div className="modal-item">
      <div className="modal-row">
        <span className="modal-k">论点</span>
        <span>{detail.argumentId}</span>
      </div>
      <div className="modal-row">
        <span className="modal-k">内容</span>
      </div>
      <LongText text={detail.content} forceExpand={expandAll} />
      {detail.argumentType && (
        <div className="modal-row">
          <span className="modal-k">类型</span>
          <span>{detail.argumentType}</span>
        </div>
      )}
      <div className="modal-row">
        <span className="modal-k">状态</span>
        <span className={`modal-status arg-${argumentTone(detail.status)}`}>
          {argumentStatusLabel(detail.status)}
        </span>
      </div>
      <div className="modal-row">
        <span className="modal-k">合并裁决</span>
        {detail.mergeAction ? (
          <span>
            {detail.mergeAction}
            {detail.mergeActivatedHypothesisIds.length > 0
              ? `（激活：${detail.mergeActivatedHypothesisIds.join("、")}）`
              : ""}
          </span>
        ) : (
          <span className="modal-empty">未裁决</span>
        )}
      </div>
      <Section title={`假设（${detail.hypotheses.length}）`}>
        {detail.hypotheses.length === 0 ? (
          <div className="modal-empty">无</div>
        ) : (
          detail.hypotheses.map((h) => (
            <HypothesisRow key={h.hypothesisId} h={h} expandAll={expandAll} />
          ))
        )}
      </Section>
    </div>
  );
}

/** 原文 × 提议重写并排两列（paragraph 子节点与 hitl2 段落审阅共用此结构）。 */
function ParagraphColumns({
  leftHead,
  leftText,
  rightHead,
  rightText,
  expandAll,
}: {
  leftHead: string;
  leftText: string;
  rightHead: string;
  rightText: string;
  expandAll: boolean;
}) {
  return (
    <div className="modal-paragraph">
      <div className="modal-para-col">
        <div className="modal-para-head">{leftHead}</div>
        <LongText text={leftText} forceExpand={expandAll} />
      </div>
      <div className="modal-para-col">
        <div className="modal-para-head">{rightHead}</div>
        <LongText text={rightText} forceExpand={expandAll} />
      </div>
    </div>
  );
}

function ParagraphBlock({
  detail,
  expandAll,
}: {
  detail: ParagraphDetail;
  expandAll: boolean;
}) {
  const unresolved = detail.citationIds.filter(
    (id) => !detail.citations.some((c) => c.sourceId === id),
  );
  return (
    <div className="modal-item">
      <ParagraphColumns
        leftHead="原文"
        leftText={detail.originalText}
        rightHead="提议重写"
        rightText={detail.proposedText}
        expandAll={expandAll}
      />
      {(detail.citations.length > 0 || unresolved.length > 0) && (
        <div className="modal-cit-chips">
          <span className="modal-k">引用信源</span>
          {detail.citations.map((c) => (
            <CitationChip key={c.sourceId} detail={c} />
          ))}
          {unresolved.map((id) => (
            <span key={id} className="modal-cit-chip modal-cit-chip--unresolved">
              cit-{id}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

/** 信源 chip：有链接可跳转，否则只显 origin/title/sourceId。 */
function CitationChip({ detail }: { detail: CitationDetail }) {
  const label = detail.origin || detail.title || detail.sourceId;
  if (detail.locator) {
    return (
      <a
        className="modal-cit-chip"
        href={detail.locator}
        target="_blank"
        rel="noopener noreferrer"
      >
        {label}
      </a>
    );
  }
  return <span className="modal-cit-chip modal-cit-chip--nolink">{label}</span>;
}

/** hypothesis_propose 派生的假说子节点（按 argument_id 聚合，复用 HypothesisRow）。 */
function HypothesisBlock({
  detail,
  expandAll,
}: {
  detail: HypothesisDetail;
  expandAll: boolean;
}) {
  return (
    <div className="modal-item">
      <div className="modal-row">
        <span className="modal-k">论点</span>
        <span>{detail.argumentId}</span>
      </div>
      {detail.argumentContent && (
        <>
          <div className="modal-row">
            <span className="modal-k">论点内容</span>
          </div>
          <LongText text={detail.argumentContent} forceExpand={expandAll} />
        </>
      )}
      <Section title={`假设（${detail.hypotheses.length}）`}>
        {detail.hypotheses.length === 0 ? (
          <div className="modal-empty">无</div>
        ) : (
          detail.hypotheses.map((h) => (
            <HypothesisRow key={h.hypothesisId} h={h} expandAll={expandAll} />
          ))
        )}
      </Section>
    </div>
  );
}

function PipelineBody({
  content,
  expandAll,
}: {
  content: Extract<ModalContent, { kind: "pipeline" }>;
  expandAll: boolean;
}) {
  return (
    <>
      <Section title="思考（Thought）">
        <LongText text={content.thought} mono forceExpand={expandAll} />
      </Section>
      <Section title="工具调用">
        {content.hasToolCalls ? (
          content.toolCalls.map((t, i) => (
            <div className="modal-item" key={i}>
              <span className="modal-k">工具 {t.name ?? "?"}</span>
              <LongText text={formatValue(t.args)} mono forceExpand={expandAll} />
            </div>
          ))
        ) : (
          <div className="modal-empty">无</div>
        )}
      </Section>
      <Section title="输出（node_end）">
        <LongText text={formatValue(content.finalOutput)} mono forceExpand={expandAll} />
      </Section>
      <Section title="信源">
        {content.citations.length > 0 ? (
          content.citations.map((c, i) => (
            <CitationBlock key={i} detail={c} expandAll={expandAll} />
          ))
        ) : (
          <div className="modal-empty">无信源</div>
        )}
      </Section>
      {(() => {
        // 派生产出：retrieval 的 citation 子节点已在「信源」铺，此处只铺其余三类
        // （argument / paragraph / hypothesis），避免重复。
        const kids = content.children.filter((c) => c.kind !== "citation");
        if (kids.length === 0) return null;
        return (
          <Section title={`派生产出（${kids.length}）`}>
            {kids.map((c, i) => {
              if (c.kind === "argument")
                return (
                  <ArgumentBlock
                    key={i}
                    detail={c.detail as ArgumentDetail}
                    expandAll={expandAll}
                  />
                );
              if (c.kind === "hypothesis")
                return (
                  <HypothesisBlock
                    key={i}
                    detail={c.detail as HypothesisDetail}
                    expandAll={expandAll}
                  />
                );
              return (
                <ParagraphBlock
                  key={i}
                  detail={c.detail as ParagraphDetail}
                  expandAll={expandAll}
                />
              );
            })}
          </Section>
        );
      })()}
    </>
  );
}

function HitlBody({
  content,
  expandAll,
}: {
  content: Extract<ModalContent, { kind: "hitl" }>;
  expandAll: boolean;
}) {
  return (
    <div className="modal-item">
      <div className="modal-q">{content.question}</div>
      <div className="modal-hint">{content.hint}</div>
      {content.isHitl2 ? (
        content.paragraphs.length === 0 ? (
          <div className="modal-empty">无待审段落</div>
        ) : (
          content.paragraphs.map((p) => (
            <ParagraphColumns
              key={p.paragraphId}
              leftHead={`${p.paragraphId} · 原文`}
              leftText={p.originalText}
              rightHead="提议"
              rightText={p.proposedText}
              expandAll={expandAll}
            />
          ))
        )
      ) : (
        <Section title="argument_tree">
          <LongText text={formatValue(content.argumentTree)} mono forceExpand={expandAll} />
        </Section>
      )}
    </div>
  );
}

function ChildBody({
  content,
  expandAll,
}: {
  content: Extract<ModalContent, { kind: "citation" | "argument" | "paragraph" | "hypothesis" }>;
  expandAll: boolean;
}) {
  if (content.kind === "citation") {
    return <CitationBlock detail={content.detail} expandAll={expandAll} />;
  }
  if (content.kind === "argument") {
    return <ArgumentBlock detail={content.detail} expandAll={expandAll} />;
  }
  if (content.kind === "hypothesis") {
    return <HypothesisBlock detail={content.detail} expandAll={expandAll} />;
  }
  return <ParagraphBlock detail={content.detail} expandAll={expandAll} />;
}

function renderTitle(content: ModalContent): ReactNode {
  switch (content.kind) {
    case "pipeline":
      return (
        <>
          {content.label}
          <span className={`modal-status node-${content.status}`}>
            {STATUS_LABEL[content.status] ?? content.status}
          </span>
        </>
      );
    case "hitl":
      return (
        <>
          {content.nodeId}
          <span className="modal-status">人工干预</span>
        </>
      );
    case "citation":
      return <>信源 · {content.label}</>;
    case "argument":
      return <>论点 · {content.label}</>;
    case "paragraph":
      return <>段落 · {content.label}</>;
  }
}

export function NodeDetailModal({ content, onClose }: NodeDetailModalProps) {
  const [expandAll, setExpandAll] = useState(false);

  useEffect(() => {
    if (!content) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [content, onClose]);

  if (!content) return null;

  return createPortal(
    <div className="modal-overlay" onClick={onClose}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-label="节点详情"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="modal-header">
          <span className="modal-title">{renderTitle(content)}</span>
          <div className="modal-header-actions">
            <button
              type="button"
              className="btn"
              onClick={() => setExpandAll((v) => !v)}
            >
              {expandAll ? "收起全部" : "展开全部"}
            </button>
            <button
              type="button"
              className="modal-close"
              aria-label="关闭"
              onClick={onClose}
            >
              ✕
            </button>
          </div>
        </header>
        <div className="modal-body">
          {content.kind === "pipeline" && (
            <PipelineBody content={content} expandAll={expandAll} />
          )}
          {content.kind === "hitl" && (
            <HitlBody content={content} expandAll={expandAll} />
          )}
          {content.kind !== "pipeline" && content.kind !== "hitl" && (
            <ChildBody content={content} expandAll={expandAll} />
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}

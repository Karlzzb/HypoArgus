import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { NodeDetailModal } from "./NodeDetailModal";
import type { ModalContent } from "./nodeDetail";

// S4 类型适配详情弹窗——组件渲染覆盖（RTL/jsdom）。
// 纯 seam resolveModalContent 已在 nodeDetail.test.ts 覆盖；此处验证组件据 ModalContent
// 的「类型适配」渲染：citation 链接 / argument 假设 / paragraph 原文×提议并排 /
// pipeline 四节 / hitl2 段落，以及「展开全部」、Escape/背景关闭。
// 后端零改动；确定性后端默认 JSON 不产子节点（S7 夹具补），故子节点渲染以合成内容验证。

function renderModal(content: ModalContent) {
  const onClose = vi.fn();
  const utils = render(
    <NodeDetailModal content={content} onClose={onClose} />,
  );
  return { onClose, ...utils };
}

const citation: ModalContent = {
  kind: "citation",
  label: "pubmed.example",
  detail: {
    sourceId: "src-A",
    kind: "network",
    origin: "pubmed.example",
    title: "A title",
    snippet: "短摘要",
    locator: "https://a.example/0",
  },
};

const argument: ModalContent = {
  kind: "argument",
  label: "n-p0-0",
  detail: {
    argumentId: "n-p0-0",
    content: "论点推理内容文本",
    argumentType: "main_claim",
    status: "credible",
    mergeAction: "replace",
    mergeActivatedHypothesisIds: ["h1"],
    hypotheses: [
      { hypothesisId: "h1", text: "一个假设", relation: "oppose", status: "supported", confidence: 0.82 },
    ],
  },
};

const paragraph: ModalContent = {
  kind: "paragraph",
  label: "p0",
  detail: {
    paragraphId: "p0",
    originalText: "原文片段",
    proposedText: "提议重写片段",
    citationIds: [],
    citations: [],
  },
};

const pipeline: ModalContent = {
  kind: "pipeline",
  nodeId: "retrieval",
  label: "检索",
  nodeType: "llm",
  status: "done",
  thought: "一段思考",
  toolCalls: [{ name: "search", args: { q: "x" } }],
  hasToolCalls: true,
  finalOutput: { citations: {} },
  citations: [citation.detail],
  children: [],
};

const hitl2: ModalContent = {
  kind: "hitl",
  nodeId: "hitl2",
  question: "是否采纳？",
  hint: "pass/decide",
  isHitl2: true,
  paragraphs: [
    { paragraphId: "p0", originalText: "原文", proposedText: "提议" },
  ],
  argumentTree: [],
};

describe("NodeDetailModal: citation 子节点", () => {
  it("渲染来源链接（新开标签页）+ 域名 + 摘要", () => {
    renderModal(citation);
    const link = screen.getByText("https://a.example/0");
    expect(link.tagName).toBe("A");
    expect(link).toHaveAttribute("href", "https://a.example/0");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(screen.getByText("pubmed.example")).toBeInTheDocument();
    expect(screen.getByText("A title")).toBeInTheDocument();
    expect(screen.getByText("短摘要")).toBeInTheDocument();
  });
});

describe("NodeDetailModal: argument 子节点", () => {
  it("渲染 hypotheses（relation/status）+ merge 裁决 + 自身 status", () => {
    renderModal(argument);
    // relation / status 标签 + 置信度。
    expect(screen.getByText("反对")).toBeInTheDocument();
    expect(screen.getByText("supported")).toBeInTheDocument();
    expect(screen.getByText("82%")).toBeInTheDocument();
    expect(screen.getByText("一个假设")).toBeInTheDocument();
    // merge 裁决 + 激活假设。
    expect(screen.getByText(/replace/)).toBeInTheDocument();
    expect(screen.getByText(/激活：h1/)).toBeInTheDocument();
    // 自身 status（S5：映射为中文标签「可信」）。
    expect(screen.getByText("可信")).toBeInTheDocument();
    // 论点推理内容（issue：论证树只显示 id 不显示内容 → 现渲染 content）。
    expect(screen.getByText("论点推理内容文本")).toBeInTheDocument();
  });
});

describe("NodeDetailModal: paragraph 子节点", () => {
  it("原文 × 提议重写并排（两列）", () => {
    renderModal(paragraph);
    expect(screen.getByText("原文片段")).toBeInTheDocument();
    expect(screen.getByText("提议重写片段")).toBeInTheDocument();
    // 弹窗经 createPortal 渲染到 document.body，故按 body 查询类。
    const cols = document.body.querySelectorAll(".modal-para-col");
    expect(cols).toHaveLength(2);
    const heads = document.body.querySelectorAll(".modal-para-head");
    expect(Array.from(heads).map((h) => h.textContent)).toEqual(["原文", "提议重写"]);
  });
});

describe("NodeDetailModal: pipeline 顶层节点", () => {
  it("渲染 Thought + 工具调用 + 输出 + 信源四节，retrieval 有信源", () => {
    renderModal(pipeline);
    expect(screen.getByText("思考（Thought）")).toBeInTheDocument();
    expect(screen.getByText("工具调用")).toBeInTheDocument();
    expect(screen.getByText("输出（node_end）")).toBeInTheDocument();
    expect(screen.getByText("信源")).toBeInTheDocument();
    // Thought 文本。
    expect(screen.getByText("一段思考")).toBeInTheDocument();
    // 工具调用。
    expect(screen.getByText(/search/)).toBeInTheDocument();
    // 信源列项：citation 的域名出现。
    expect(screen.getAllByText("pubmed.example").length).toBeGreaterThan(0);
  });

  it("无工具调用时显「无」", () => {
    const noTools: ModalContent = { ...pipeline, toolCalls: [], hasToolCalls: false };
    renderModal(noTools);
    // 工具调用节下有「无」占位（多个「无」之一，断言存在）。
    expect(screen.getAllByText("无").length).toBeGreaterThan(0);
  });
});

describe("NodeDetailModal: hitl2 节点（复用 human_pause.detail）", () => {
  it("渲染 question/hint + 段落原文×提议并排", () => {
    renderModal(hitl2);
    expect(screen.getByText("是否采纳？")).toBeInTheDocument();
    expect(screen.getByText("pass/decide")).toBeInTheDocument();
    // 「原文」「提议」可能同时出现在列头与正文，故取 all。
    expect(screen.getAllByText("原文").length).toBeGreaterThan(0);
    expect(screen.getAllByText("提议").length).toBeGreaterThan(0);
    expect(document.body.querySelectorAll(".modal-paragraph").length).toBeGreaterThan(0);
  });
});

describe("NodeDetailModal: 交互（展开全部 / Escape / 背景关闭）", () => {
  it("「展开全部」按钮存在并可切换", () => {
    const { onClose } = renderModal(citation);
    const btn = screen.getByRole("button", { name: "展开全部" });
    fireEvent.click(btn);
    // 切换为「收起全部」。
    expect(screen.getByRole("button", { name: "收起全部" })).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("Escape 关闭弹窗", () => {
    const { onClose } = renderModal(citation);
    fireEvent.keyDown(document, { key: "Escape" });
    expect(onClose).toHaveBeenCalled();
  });

  it("点击背景遮罩关闭弹窗（点击面板内不关闭）", () => {
    const { onClose } = renderModal(citation);
    const overlay = document.body.querySelector(".modal-overlay") as HTMLElement;
    fireEvent.click(overlay);
    expect(onClose).toHaveBeenCalled();
  });

  it("content 为 null 时不渲染", () => {
    const onClose = vi.fn();
    const { container } = render(<NodeDetailModal content={null} onClose={onClose} />);
    expect(container.querySelector(".modal")).toBeNull();
    expect(document.body.querySelector(".modal")).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
  });
});

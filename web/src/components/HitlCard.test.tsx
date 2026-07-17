import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { HitlCard } from "./HitlCard";
import type { HitlCard as HitlCardData } from "../ws/syncReduce";

// HITL-1 切分确认卡片渲染覆盖（RTL/jsdom）。real 模式 parse+partition 被
// config/visibility.yaml 隐藏、其 node_end 不达前端，故切分/论证树改由 hitl1 detail
// 渲染（interrupt 强制可见）。此处验证卡片据 detail.argument_tree / paragraph_list 渲染。

function renderCard(hitl: HitlCardData, submitting = false) {
  const onSubmit = vi.fn();
  const utils = render(
    <HitlCard hitl={hitl} submitting={submitting} onSubmit={onSubmit} />,
  );
  return { onSubmit, ...utils };
}

const HITL1_DETAIL: HitlCardData = {
  nodeId: "hitl1",
  question: "请确认段落切分是否合理。",
  hint: "skip/accept/edit/replay",
  detail: {
    argument_tree: [
      { argument_id: "a-0", argument_type: "main_claim", parent_id: null, argument_weight: 72, status: "unverified" },
      { argument_id: "a-1", argument_type: "evidence", parent_id: "a-0", argument_weight: 40, status: "unverified" },
    ],
    paragraph_list: [
      { paragraph_id: "p0", summary: "", original_content: "第一段原文。", argument_tree_ids: ["a-0"] },
      { paragraph_id: "p1", summary: "", original_content: "第二段原文。", argument_tree_ids: ["a-1"] },
    ],
  },
};

describe("HitlCard: HITL-1 切分确认渲染", () => {
  it("渲染段落切分 + 论证结构树（数据取自 detail）", () => {
    renderCard(HITL1_DETAIL);
    // 段落切分
    expect(screen.getByText(/段落切分（2 段）/)).toBeInTheDocument();
    expect(screen.getByText("p0")).toBeInTheDocument();
    expect(screen.getByText("p1")).toBeInTheDocument();
    expect(screen.getByText(/第一段原文。/)).toBeInTheDocument();
    expect(screen.getByText(/第二段原文。/)).toBeInTheDocument();
    // 论证结构树
    expect(screen.getByText(/论证结构树（2 节点）/)).toBeInTheDocument();
    expect(screen.getByText("a-0")).toBeInTheDocument();
    expect(screen.getByText("a-1")).toBeInTheDocument();
    expect(screen.getByText("主论点")).toBeInTheDocument();
    expect(screen.getByText("论据")).toBeInTheDocument();
  });

  it("argument 节点显示所属段落（据 paragraph_list.argument_tree_ids 反查）", () => {
    renderCard(HITL1_DETAIL);
    // a-0 属 p0、a-1 属 p1（与 CLI owner_paragraph_id 同形）。
    const a0 = screen.getByText("a-0").closest(".hitl-node");
    const a1 = screen.getByText("a-1").closest(".hitl-node");
    expect(a0?.textContent).toContain("段:p0");
    expect(a1?.textContent).toContain("段:p1");
  });

  it("空树 detail 渲染降级提示，不抛", () => {
    renderCard({
      nodeId: "hitl1",
      question: "请确认段落切分是否合理。",
      hint: "skip/accept/edit/replay",
      detail: { argument_tree: [], paragraph_list: [] },
    });
    expect(screen.getByText(/空树/)).toBeInTheDocument();
  });

  it("段落原文超长截断为预览前缀", () => {
    const longText = "很长的原文".repeat(40);
    renderCard({
      nodeId: "hitl1",
      question: "请确认段落切分是否合理。",
      hint: "skip/accept/edit/replay",
      detail: {
        argument_tree: [],
        paragraph_list: [
          { paragraph_id: "p0", summary: "", original_content: longText, argument_tree_ids: [] },
        ],
      },
    });
    // 截断后含省略号且远短于全文。
    const para = screen.getByText("p0").closest(".hitl-para");
    expect(para?.textContent).toContain("…");
    expect((para?.textContent ?? "").length).toBeLessThan(longText.length);
  });

  it("点击动作按钮调 onSubmit(action, text)", () => {
    const { onSubmit } = renderCard(HITL1_DETAIL);
    fireEvent.click(screen.getByText("采纳"));
    expect(onSubmit).toHaveBeenCalledWith("accept", "");
    fireEvent.click(screen.getByText("重切"));
    expect(onSubmit).toHaveBeenCalledWith("replay", "");
  });

  it("submitting 时动作按钮禁用", () => {
    renderCard(HITL1_DETAIL, true);
    expect(screen.getByText("跳过")).toBeDisabled();
    expect(screen.getByText("采纳")).toBeDisabled();
  });
});

describe("HitlCard: HITL-2 终稿确认渲染（回归不变）", () => {
  it("渲染 review.paragraphs 原文×提议", () => {
    renderCard({
      nodeId: "hitl2",
      question: "请逐段确认终稿重写（原文 × 提议）。",
      hint: "decide",
      detail: {
        review: {
          has_pending: true,
          paragraphs: [
            { paragraph_id: "p0", original_text: "原文0", proposed_text: "提议0" },
          ],
        },
      },
    });
    expect(screen.getByText("p0")).toBeInTheDocument();
    expect(screen.getByText(/原文：/)).toBeInTheDocument();
    const out = document.querySelector(".out");
    expect(out?.textContent).toContain("原文0");
    expect(out?.textContent).toContain("提议0");
  });
});

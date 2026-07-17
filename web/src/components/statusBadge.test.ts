// S5 状态徽章纯函数 seam（PRD §4.5 / §5.2.2）——Vitest 单测。
// 覆盖：
//   - 节点运行状态 → 徽章（CSS class + 中文标签，色盲无障碍文字标签）四态：
//     running蓝 / done绿 / error·aborted灰 / awaiting橙。
//   - awaiting 标志（HITL 暂停）优先于节点 status，恒映射「待输入」橙。
//   - argument.status → 紫色「待完善」判定（doubtful/refuted → 紫，credible → 非紫）。
//   - argument.status → 文字标签 + 语义色调（credible 绿 / doubtful·refuted 紫 / error 灰）。

import { describe, it, expect } from "vitest";
import {
  nodeBadge,
  isArgumentIncomplete,
  argumentTone,
  argumentStatusLabel,
} from "./statusBadge";

describe("nodeBadge: 节点运行状态四态徽章", () => {
  it("running → 蓝/运行中", () => {
    const b = nodeBadge("running", false)!;
    expect(b.tone).toBe("running");
    expect(b.label).toBe("运行中");
    expect(b.className).toContain("running");
  });

  it("done → 绿/已完成", () => {
    const b = nodeBadge("done", false)!;
    expect(b.tone).toBe("done");
    expect(b.label).toBe("已完成");
  });

  it("aborted → 灰/已中断", () => {
    const b = nodeBadge("aborted", false)!;
    expect(b.tone).toBe("aborted");
    expect(b.label).toBe("已中断");
  });

  it("idle → 无徽章（null）", () => {
    expect(nodeBadge("idle", false)).toBeNull();
  });
});

describe("nodeBadge: awaiting 标志优先（HITL 暂停恒橙）", () => {
  it("status=running 但 awaiting=true → 待输入/橙", () => {
    const b = nodeBadge("running", true)!;
    expect(b.tone).toBe("awaiting");
    expect(b.label).toBe("待输入");
  });

  it("status=done 但 awaiting=true → 仍待输入/橙（HITL 节点停在中断面）", () => {
    const b = nodeBadge("done", true)!;
    expect(b.tone).toBe("awaiting");
  });

  it("status=awaiting_input 且 awaiting=true → 待输入/橙", () => {
    const b = nodeBadge("awaiting_input", true)!;
    expect(b.tone).toBe("awaiting");
  });

  it("status=awaiting_input 但 awaiting=false → 仍待输入（状态本身即待输入）", () => {
    const b = nodeBadge("awaiting_input", false)!;
    expect(b.tone).toBe("awaiting");
  });
});

describe("isArgumentIncomplete: 紫色「待完善」判定（PRD §4.5.3）", () => {
  it("doubtful → true（紫）", () => {
    expect(isArgumentIncomplete("doubtful")).toBe(true);
  });

  it("refuted → true（紫）", () => {
    expect(isArgumentIncomplete("refuted")).toBe(true);
  });

  it("credible → false（非紫）", () => {
    expect(isArgumentIncomplete("credible")).toBe(false);
  });

  it("error → false", () => {
    expect(isArgumentIncomplete("error")).toBe(false);
  });

  it("空串 / 未知值 → false（安全降级，不误标紫）", () => {
    expect(isArgumentIncomplete("")).toBe(false);
    expect(isArgumentIncomplete("unknown_status")).toBe(false);
  });
});

describe("argumentTone: argument.status 语义色调", () => {
  it("credible → credible（绿）", () => {
    expect(argumentTone("credible")).toBe("credible");
  });

  it("doubtful / refuted → incomplete（紫，待完善）", () => {
    expect(argumentTone("doubtful")).toBe("incomplete");
    expect(argumentTone("refuted")).toBe("incomplete");
  });

  it("error → error（灰）", () => {
    expect(argumentTone("error")).toBe("error");
  });

  it("空串 / 未知 → neutral", () => {
    expect(argumentTone("")).toBe("neutral");
    expect(argumentTone("zzz")).toBe("neutral");
  });
});

describe("argumentStatusLabel: argument.status 中文标签", () => {
  it("credible → 可信", () => {
    expect(argumentStatusLabel("credible")).toBe("可信");
  });

  it("doubtful → 存疑", () => {
    expect(argumentStatusLabel("doubtful")).toBe("存疑");
  });

  it("refuted → 反驳", () => {
    expect(argumentStatusLabel("refuted")).toBe("反驳");
  });

  it("error → 出错", () => {
    expect(argumentStatusLabel("error")).toBe("出错");
  });

  it("空串 → 占位符；未知值 → 原样回显", () => {
    expect(argumentStatusLabel("")).toBe("—");
    expect(argumentStatusLabel("credible-ish")).toBe("credible-ish");
  });
});

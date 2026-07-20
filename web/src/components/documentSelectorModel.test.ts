import { describe, expect, it } from "vitest";
import { buildFreshRunRequest } from "./documentSelectorModel";

const DOC = { id: "paper_01_x", name: "人才培养方案.md", content: "正文段落。\n\n第二段。" };

describe("buildFreshRunRequest", () => {
  it("未选文档 → no_document（document 必选）", () => {
    expect(buildFreshRunRequest("s1", null, "改一改")).toEqual({
      ok: false,
      reason: "no_document",
    });
  });

  it("空内容文档 → no_document", () => {
    expect(buildFreshRunRequest("s1", { ...DOC, content: "" }, "改一改")).toEqual({
      ok: false,
      reason: "no_document",
    });
  });

  it("选文档 + 无 query → query 为 null（query 选填）", () => {
    const r = buildFreshRunRequest("s1", DOC, "");
    expect(r).toMatchObject({
      ok: true,
      documentTitle: "人才培养方案.md",
      request: { session_id: "s1", query: null, document: DOC.content },
    });
  });

  it("仅空白 query → 视为无 query（query:null、标题不含提示词）", () => {
    const r = buildFreshRunRequest("s1", DOC, "   ");
    expect(r).toMatchObject({
      ok: true,
      documentTitle: "人才培养方案.md",
      request: { query: null },
    });
  });

  it("选文档 + query → 透传 query，标题为「文件名 — 提示词」", () => {
    const r = buildFreshRunRequest("s1", DOC, " 强化论据 ");
    if (!r.ok) throw new Error("expected ok");
    expect(r.request.query).toBe("强化论据");
    expect(r.request.document).toBe(DOC.content);
    expect(r.documentTitle).toBe("人才培养方案.md — 强化论据");
  });
});

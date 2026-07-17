import { test, expect, type Page } from "@playwright/test";

/**
 * 推理面板回归（diagnosing-bugs §A/§B）：固化用户报告并已修复的两个症状——
 *   (A) 画板不窄于推理面板（曾为 380px graph vs 1fr reasoning，画板过小）；
 *   (B) 推理面板可见区不含技术化 JSON（曾逐字符流式原始信封 +
 *       ``JSON.stringify`` 产出，满屏 ``{"argument_tree":…}``）。
 *
 * 确定性 dev 后端驱动完整流水线至 paragraph 子节点产出。原始流式信封现折进折叠
 * ``<details>原始推理</details>``，``innerText`` 排除其内容，故只断言可见正文。
 * 论点 / 信源 / 段落 / 评分点卡片由 ``reasoningCards`` 从 ``state.children`` +
 * ``finalOutput`` + 完成的 ``fullThought`` 派生，与画板 / 弹窗同源。
 */

const SMALL_DOC_INDEX = 3; // 集成电路（9 段，≤50 不降级）

async function startSession(page: Page, docIndex: number, prompt: string) {
  await page.goto("/");
  await page.getByRole("button", { name: "新建对话" }).click();
  await expect(page.locator(".react-flow__node").first()).toBeVisible({
    timeout: 10000,
  });
  await page.locator(".doc-selector").selectOption({ index: docIndex });
  if (prompt) await page.locator("textarea").fill(prompt);
  await page.getByRole("button", { name: "发送" }).click();
}

async function skipHitl1(page: Page) {
  await expect(page.locator(".hitl-card .q")).toContainText("段落切分", {
    timeout: 40000,
  });
  await page.getByRole("button", { name: "跳过" }).click();
}

test("推理面板：画板优先 + 可见区人类可读（无技术化 JSON）", async ({ page }) => {
  await startSession(page, SMALL_DOC_INDEX, "补充信源支撑");
  await skipHitl1(page);
  // 等到 paragraph 子节点出现 = retrieval/judgment/rewrite_loop 均已产出。
  await expect(page.locator(".flow-child.paragraph").first()).toBeVisible({
    timeout: 30000,
  });
  await page.waitForTimeout(600);

  // (A) 画板不窄于推理面板。
  const graph = (await page.locator(".app-graph").boundingBox())!;
  const reasoning = (await page.locator(".app-reasoning").boundingBox())!;
  expect(graph.width).toBeGreaterThanOrEqual(reasoning.width);

  // (B) 可见推理正文不含技术化 JSON（原始信封折进折叠 details，innerText 不含）。
  const visible = await page.locator(".reasoning-body").innerText();
  expect(visible.match(/\{\s*"/), "raw JSON visible in reasoning body").toBeNull();

  // (C) 人类可读卡片已产出：论点 + 信源 + 段落三类至少各一。
  expect(await page.locator(".cot-card--argument").count()).toBeGreaterThan(0);
  expect(await page.locator(".cot-card--citation").count()).toBeGreaterThan(0);
  expect(await page.locator(".cot-card--paragraph").count()).toBeGreaterThan(0);

  // (D) 原始推理默认折叠（不污染视野，调试时可展开）。
  expect(await page.locator("details.cot-raw").count()).toBeGreaterThan(0);
  expect(await page.locator("details.cot-raw[open]").count()).toBe(0);
});

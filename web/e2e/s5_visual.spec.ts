import { test, expect } from "@playwright/test";

/**
 * S5 视觉冒烟（非 S7 回归套件）：验证状态徽章 + 全局指标侧边栏 + 浅色/深色主题。
 * S7 起确定性 dev 后端经夹具产非空子节点，但本套件只验主干节点徽章 + 侧边栏 + 主题
 * （子节点 / 紫边 / 降级视觉由 ``mindmap_visual.spec.ts`` 覆盖）。
 */
test.describe("S5 视觉冒烟", () => {
  test("徽章 + 侧边栏 + 主题切换", async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });

    await page.goto("/");
    // 清 localStorage（主题持久化跨用例污染），确保从默认深色起步。
    await page.evaluate(() => localStorage.clear());
    await page.reload();
    await page.getByRole("button", { name: "新建对话" }).click();
    await expect(page.locator(".react-flow__node").first()).toBeVisible({ timeout: 10000 });
    // 空态侧边栏（待开始 / 节点数 0）。
    await page.screenshot({ path: "test-results/s5-00-idle-dark.png", fullPage: false });

    // 选集成电路（index 3，9 段）+ 发起：S7 夹具下 27 子节点 ≤50 不降级，徽章 / 侧边栏清晰。
    await page.locator(".doc-selector").selectOption({ index: 3 });
    await page.getByRole("button", { name: "发送" }).click();

    // 主干节点生长：首个稳定徽章（parse+partition 完成 → done 绿，确定性后端流式极快，
    // running 态瞬态不可靠，故验稳定 done 徽章；running tone 由 statusBadge 单测覆盖）。
    await expect(page.locator(".node-badge--done").first()).toBeVisible({ timeout: 30000 });
    await expect(page.locator(".node-badge--done").first()).toHaveText("已完成");
    // 侧边栏进度推进（parse+partition done → ≥14%）+ 运行状态可见。
    await expect(page.getByRole("progressbar")).toHaveAttribute("aria-valuenow", /^(?!0$).+/);
    await expect(page.locator(".metrics-panel")).toBeVisible();
    await page.screenshot({ path: "test-results/s5-01-running-dark.png", fullPage: false });

    // HITL-1 卡片 → 跳过（让流水线推进）。
    await expect(page.locator(".hitl-card .q")).toContainText("段落切分", { timeout: 30000 });
    await page.getByRole("button", { name: "跳过" }).click();

    // HITL-2 → 全驳回（S7 夹具产 proposed_rewrites，一期硬闸门不可 PASS，须 decide 清场）。
    await expect(page.locator(".hitl-card .q")).toContainText("终稿", { timeout: 30000 });
    await page.screenshot({ path: "test-results/s5-02-hitl-dark.png", fullPage: false });
    await page.getByRole("button", { name: "全驳回" }).click();

    await expect(page.locator(".final-doc")).toBeVisible({ timeout: 30000 });
    // 终态：done 徽章（绿）出现，进度条填满 100%。
    const doneBadge = page.locator(".node-badge--done").first();
    await expect(doneBadge).toBeVisible();
    await expect(doneBadge).toHaveText("已完成");
    await expect(page.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "100");
    await page.screenshot({ path: "test-results/s5-03-done-dark.png", fullPage: false });

    // 主题切换：浅色（--bg 变量应从深色 #0f1115 翻为浅色 #f5f6f8）。
    const darkBg = await page.evaluate(() =>
      getComputedStyle(document.documentElement).getPropertyValue("--bg").trim(),
    );
    await page.getByRole("button", { name: /切换/ }).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    const lightBg = await page.evaluate(() =>
      getComputedStyle(document.documentElement).getPropertyValue("--bg").trim(),
    );
    expect(lightBg, `dark=${darkBg} light=${lightBg}`).not.toBe(darkBg);
    expect(lightBg).toBe("#f5f6f8");
    await page.screenshot({ path: "test-results/s5-04-done-light.png", fullPage: false });

    expect(errors, errors.join("\n")).toEqual([]);
  });
});

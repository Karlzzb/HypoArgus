import { test, expect } from "@playwright/test";

/**
 * 入口可达性回归：首次用户路径「页面加载 → 选 markdown 文档 → 填提示词 → 点发送」
 * 必须启动智能体，无需用户先点「新建对话」。
 *
 * 缺陷历史：WorkbenchController.currentSessionId 初始为 null 且无自动建会话路径，
 * InputBar.submit() / submitQuery() 均守 `!currentSessionId` 静默 return，「发送」按钮
 * 仅判 !doc 故可点但 no-op——首次用户点发送无任何反应。修复：App 挂载自动建会话。
 *
 * 回归断言（修复后绿）：发送后状态栏翻「执行中」或画布长出 .react-flow__node。
 */
test("选文档 + 发送（未先新建对话）应启动智能体", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));

  await page.goto("/");
  // 不点「新建对话」——复刻首次用户路径，靠挂载自动建会话兜底。
  await page.locator(".doc-selector").selectOption({ index: 3 });
  await page.locator("textarea").fill("修订意图");
  await page.getByRole("button", { name: "发送" }).click();

  await expect(page.locator(".status-pill.running")).toBeVisible({
    timeout: 8000,
  });
  // 仅一个会话被建（ensureSession 幂等，StrictMode 双调用不重复建）。
  await expect(page.locator(".session-chip")).toHaveCount(1);

  expect(errors).toEqual([]);
});

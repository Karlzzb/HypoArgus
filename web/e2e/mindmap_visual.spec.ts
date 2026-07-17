import { test, expect, type Page } from "@playwright/test";

/**
 * S7 E2E 截图补全——思维导图展现层视觉回归（US #25）。
 *
 * 确定性 dev 后端经 S7 夹具（``e2e/dev_server.py`` 的 _fake_retrieval / _fake_judgment /
 * rewrite canned）派生非空子节点（citation/argument/paragraph）+ doubtful 紫色「待完善」
 * + >50 节点自动降级。复用 workbench 5 阶段截图范式；UI 像素级、console/pageerror 无错。
 * 子节点仍由前端从 ``node_end.output`` 纯派生，未新增后端事件契约（PRD §4.3 / §5.3）。
 *
 * 文档选择（段落数 / 期望子节点数，见 ``e2e/dev_server.py`` 夹具：每段 1 citation + 1
 * argument + 1 paragraph）：
 *   - 集成电路（selector index 3，9 段）→ per=1，9 citations → ~36 节点 ≤ 50：不降级，弹窗清晰（紫边 3 个）。
 *   - 软件工程（selector index 1，48 段）→ per=ceil(48/10)=5，~50 citations → 总节点 > 50：降级。
 *     （dev 契约 citations 按 argument_id 键合；夹具按段落数缩放每论点信源数以触达 >50 降级。）
 */
const SMALL_DOC_INDEX = 3; // 集成电路（9 段，per=1，≤50 不降级，弹窗 + 紫边）
const BIG_DOC_INDEX = 1; // 软件工程（48 段，per=5，retrieval 后 >50 降级）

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
    timeout: 30000,
  });
  await page.getByRole("button", { name: "跳过" }).click();
}

function captureErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  return errors;
}

/**
 * 重排 ReactFlow 视口以容纳全部节点：xyflow 的 ``fitView``（控件按钮 / mount prop）在子节点
 * 后续派生时不会重算变换，仍按 9 节点骨架（scale 0.5）定位，令部分节点落到画布裁剪区外、
 * 点击坐标落空不触发 ``onNodeClick``。此处按全部 ``.react-flow__node`` 的内部 translate +
 * 渲染尺寸算 bounds，直接写 ``.react-flow__viewport`` 的 transform 把所有节点纳入可见区。
 */
async function fitAll(page: Page) {
  await page.evaluate(() => {
    const vp = document.querySelector(".react-flow__viewport") as HTMLElement | null;
    const flow = document.querySelector(".react-flow") as HTMLElement | null;
    if (!vp || !flow) return;
    const rect = flow.getBoundingClientRect();
    const cur = new DOMMatrix(getComputedStyle(vp).transform);
    const scale = cur.a || 1;
    const nodes = Array.from(
      document.querySelectorAll<HTMLElement>(".react-flow__node"),
    );
    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity,
      any = false;
    for (const n of nodes) {
      const m = (n.style.transform || "").match(
        /translate\(\s*(-?[\d.]+)px\s*,\s*(-?[\d.]+)px\s*\)/,
      );
      if (!m) continue;
      const x = parseFloat(m[1]);
      const y = parseFloat(m[2]);
      const w = n.offsetWidth / scale;
      const h = n.offsetHeight / scale;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x + w);
      maxY = Math.max(maxY, y + h);
      any = true;
    }
    if (!any) return;
    const pad = 30;
    const sx = (rect.width - pad * 2) / (maxX - minX);
    const sy = (rect.height - pad * 2) / (maxY - minY);
    const s = Math.min(sx, sy, 1);
    const tx = pad + (rect.width - pad * 2 - (maxX - minX) * s) / 2 - minX * s;
    const ty = pad + (rect.height - pad * 2 - (maxY - minY) * s) / 2 - minY * s;
    vp.style.transform = `matrix(${s}, 0, 0, ${s}, ${tx}, ${ty})`;
  });
  await page.waitForTimeout(150);
}

/**
 * 点击 ReactFlow 节点：节点经 ReactFlow 变换（translate）定位，``click({force})`` 与
 * ``dispatchEvent`` 对变换后节点均不触发 ``onNodeClick``；先 ``fitAll`` 把目标节点纳入可见区，
 * 再于其 boundingBox 中心落真实鼠标事件，由 ReactFlow pane 坐标派发可靠命中。
 */
async function clickNodeCenter(page: Page, selector: string) {
  await fitAll(page);
  const loc = page.locator(selector).first();
  // ReactFlow 视口变换异步应用；等节点 boundingBox 稳定（连续两次读数一致）再落点，
  // 避免在变换落定前点到旧坐标。画布越宽，fitAll 缩放越大，变换落定越慢。
  let box = await loc.boundingBox();
  if (!box) throw new Error(`节点未渲染：${selector}`);
  for (let i = 0; i < 20; i++) {
    await page.waitForTimeout(50);
    const next = await loc.boundingBox();
    if (!next) throw new Error(`节点未渲染：${selector}`);
    if (Math.abs(next.x - box.x) < 0.5 && Math.abs(next.y - box.y) < 0.5) {
      box = next;
      break;
    }
    box = next;
  }
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
}

test.describe("S7 思维导图视觉回归", () => {
  test("文档选择流程 + 生长中主干（US #24 / #4 / #5）", async ({ page }) => {
    const errors = captureErrors(page);

    await startSession(page, SMALL_DOC_INDEX, "补充信源支撑");
    // 生长中：首个主干节点 parse+partition 完成（done 绿徽章），主干渐进生长。
    await expect(page.locator(".node-badge--done").first()).toBeVisible({
      timeout: 30000,
    });
    await page.screenshot({ path: "test-results/s7-00-growing.png" });

    // 根节点（__start__）承载选中文档名 + 提示词（US #24）。
    const rootLabel = (await page.locator(".flow-node-label").first().textContent()) ?? "";
    expect(rootLabel).toContain("集成电路");
    expect(rootLabel).toContain("补充信源支撑");

    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("类型适配详情弹窗：顶层 + 各子节点类型（US #8 / #12 / #13）", async ({ page }) => {
    const errors = captureErrors(page);

    await startSession(page, SMALL_DOC_INDEX, "");
    await skipHitl1(page);

    // 等待 paragraph 子节点出现 = rewrite_loop 完成 = citation/argument/paragraph 三类齐。
    await expect(page.locator(".flow-child.paragraph").first()).toBeVisible({
      timeout: 30000,
    });
    await expect(page.locator(".flow-child.citation").first()).toBeVisible();
    await expect(page.locator(".flow-child.argument").first()).toBeVisible();
    // doubtful（idx%3==1）→ 紫色「待完善」边框（S5 延后到 S7 的视觉实证）。
    await expect(page.locator(".flow-child.incomplete").first()).toBeVisible();
    await fitAll(page);
    await page.screenshot({ path: "test-results/s7-01-children.png" });

    // 顶层流水线节点弹窗（Thought + 工具调用 + 输出 patch + 信源）。
    await clickNodeCenter(page, ".flow-node:not(.system)");
    await expect(page.locator(".modal")).toBeVisible();
    await page.screenshot({ path: "test-results/s7-02-modal-pipeline.png" });
    await page.keyboard.press("Escape");
    await expect(page.locator(".modal")).toBeHidden();

    // citation 子节点弹窗（来源链接 + 域名 + 摘要，新开标签页）。
    await clickNodeCenter(page, ".flow-child.citation");
    await expect(page.locator(".modal")).toBeVisible();
    await expect(page.locator(".modal-link").first()).toBeVisible();
    await page.screenshot({ path: "test-results/s7-03-modal-citation.png" });
    await page.keyboard.press("Escape");
    await expect(page.locator(".modal")).toBeHidden();

    // argument 子节点弹窗（hypotheses + merge 裁决 + status）。
    await clickNodeCenter(page, ".flow-child.argument");
    await expect(page.locator(".modal")).toBeVisible();
    await page.screenshot({ path: "test-results/s7-04-modal-argument.png" });
    await page.keyboard.press("Escape");
    await expect(page.locator(".modal")).toBeHidden();

    // paragraph 子节点弹窗（原文 × 提议重写并排）。
    await clickNodeCenter(page, ".flow-child.paragraph");
    await expect(page.locator(".modal")).toBeVisible();
    await expect(page.locator(".modal-paragraph").first()).toBeVisible();
    await page.screenshot({ path: "test-results/s7-05-modal-paragraph.png" });
    await page.keyboard.press("Escape");

    expect(errors, errors.join("\n")).toEqual([]);
  });

  test(">50 性能降级：轻量渲染态（US #19）", async ({ page }) => {
    const errors = captureErrors(page);

    await startSession(page, BIG_DOC_INDEX, "");
    await skipHitl1(page);

    // retrieval 后 48 citations → 节点总数 > 50 → 自动轻量降级。
    await expect(page.locator(".graph-wrap.flow-degraded")).toBeVisible({
      timeout: 30000,
    });
    await expect(page.locator(".metrics-tag--degraded")).toBeVisible();
    // 折叠按钮降级态禁用 + 文案「轻量模式」。
    const toggle = page.locator(".collapse-toggle");
    await expect(toggle).toBeDisabled();
    await expect(toggle).toHaveText("轻量模式");
    await fitAll(page);
    await page.screenshot({ path: "test-results/s7-06-degraded.png" });

    expect(errors, errors.join("\n")).toEqual([]);
  });
});

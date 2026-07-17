// S5 浅色/深色主题（US #23）——Vitest 单测。
// 覆盖：getTheme 默认深色、toggleTheme 翻转 data-theme 属性、setTheme 幂等。

import { describe, it, expect, beforeEach } from "vitest";
import { getTheme, resetThemeForTesting, setTheme, toggleTheme } from "./theme";

describe("theme", () => {
  beforeEach(() => {
    resetThemeForTesting();
  });

  it("默认深色：data-theme 不存在（深色为 :root 默认，不加属性）", () => {
    expect(getTheme()).toBe("dark");
    expect(document.documentElement.getAttribute("data-theme")).toBeNull();
  });

  it("toggleTheme → 浅色：documentElement 加 data-theme=light", () => {
    toggleTheme();
    expect(getTheme()).toBe("light");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
  });

  it("再 toggle → 回到深色：data-theme 移除", () => {
    toggleTheme(); // light
    toggleTheme(); // dark
    expect(getTheme()).toBe("dark");
    expect(document.documentElement.getAttribute("data-theme")).toBeNull();
  });

  it("setTheme 同值幂等：不翻转", () => {
    setTheme("dark");
    expect(getTheme()).toBe("dark");
    expect(document.documentElement.getAttribute("data-theme")).toBeNull();
  });

  it("setTheme('light') 显式切浅色", () => {
    setTheme("light");
    expect(getTheme()).toBe("light");
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
  });
});

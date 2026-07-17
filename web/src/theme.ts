// S5 浅色/深色主题（US #23）——最小外部存储：data-theme 属性切换 CSS 变量集。
// 默认深色（既有体验）；浅色覆盖见 styles.css [data-theme="light"]。
// 切换 0.2s 渐变由节点/面板 transition 规则承载；色盲无障碍由状态文字标签保证。

import { useSyncExternalStore } from "react";

export type Theme = "light" | "dark";

const STORAGE_KEY = "hypoargus.theme";

const listeners = new Set<() => void>();
let current: Theme = readInitial();

function readInitial(): Theme {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    if (v === "light" || v === "dark") return v;
  } catch {
    // localStorage 不可用时回退默认深色。
  }
  return "dark";
}

function applyTheme(t: Theme): void {
  if (t === "light") {
    document.documentElement.setAttribute("data-theme", "light");
  } else {
    document.documentElement.removeAttribute("data-theme");
  }
}

// 模块导入即落当前主题（刷新后保持）。
applyTheme(current);

function emit(): void {
  listeners.forEach((f) => f());
}

export function getTheme(): Theme {
  return current;
}

export function setTheme(t: Theme): void {
  if (t === current) return;
  current = t;
  try {
    localStorage.setItem(STORAGE_KEY, t);
  } catch {
    // 持久化失败不影响本次切换。
  }
  applyTheme(t);
  emit();
}

export function toggleTheme(): void {
  setTheme(current === "dark" ? "light" : "dark");
}

/** React hook：订阅主题，返回 { theme, toggle }。 */
export function useTheme(): { theme: Theme; toggle: () => void } {
  const theme = useSyncExternalStore(
    subscribe,
    () => current,
    () => current,
  );
  return { theme, toggle: toggleTheme };
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

/** 仅供测试：重置主题到默认深色（清 data-theme、清 localStorage，避免跨用例污染）。 */
export function resetThemeForTesting(): void {
  current = "dark";
  document.documentElement.removeAttribute("data-theme");
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // 持久化不可用时忽略。
  }
  emit();
}

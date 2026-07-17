// S5 全局指标侧边栏（PRD §4.6 / US #18 / #23）——左侧常驻面板。
// 指标由纯派生 seam deriveMetrics 产出（进度 % / 有效信源数 / 运行状态标签 / 节点数）。
// 不含 Token 面板（§4.6.5：事件流无 LLM usage 统计，留 v1.1）。
// 底部承载浅色/深色主题切换（US #23）。

import { deriveMetrics, type MetricsState } from "./metrics";
import { deriveDegraded } from "./degradation";
import { useTheme } from "../theme";

interface MetricsPanelProps {
  state: MetricsState;
}

export function MetricsPanel({ state }: MetricsPanelProps) {
  const m = deriveMetrics(state);
  // S6：>50 轻量降级指示（US #19：让用户感知画布已自动降级）。
  const degraded = deriveDegraded(state);
  const { theme, toggle } = useTheme();
  return (
    <aside className="metrics-panel">
      <div className="metrics-title">全局指标</div>

      <div className="metrics-row">
        <span className="metrics-k">进度</span>
        <span className="metrics-v">{m.progressPct}%</span>
      </div>
      <div
        className="metrics-bar"
        role="progressbar"
        aria-valuenow={m.progressPct}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label="流水线进度"
      >
        <div
          className="metrics-bar-fill"
          style={{ width: `${m.progressPct}%` }}
        />
      </div>

      <div className="metrics-row">
        <span className="metrics-k">有效信源</span>
        <span className="metrics-v">{m.citationCount}</span>
      </div>

      <div className="metrics-row">
        <span className="metrics-k">运行状态</span>
        <span className={`metrics-v metrics-running tone-${m.runningTone}`}>
          {m.runningLabel}
        </span>
      </div>

      <div className="metrics-row">
        <span className="metrics-k">节点数</span>
        <span className="metrics-v">
          {m.nodeCount}
          {degraded && <span className="metrics-tag metrics-tag--degraded">轻量</span>}
        </span>
      </div>

      <div className="metrics-foot">
        <button
          type="button"
          className="btn theme-toggle"
          onClick={toggle}
          aria-label="切换浅色/深色主题"
        >
          {theme === "dark" ? "☀ 浅色" : "🌙 深色"}
        </button>
      </div>
    </aside>
  );
}

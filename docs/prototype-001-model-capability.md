# prototype-001：模型能力 keystone 风险门结论

> 对应 GitHub issue [#13](https://github.com/Karlzzb/HypoArgus/issues/13)（parent #12）。
> 一次性 throwaway 原型，在 PRD §6 的 trace 配套文档上实测模型能否稳定产出「可证伪假说」
> 与「合法 rewrite_map 条」，分 thinking-off / thinking-on 两档，量产出率。
> 配套代码：`scripts/prototype_001/`（throwaway，不进 `src/` 生产包）；
> 确定性 checker 测试：`tests/test_prototype_001_checkers.py`（43 用例，离线绿）；
> 真实 LLM 门：`tests/test_real_llm_prototype_001.py`（`real_llm` 标记，需有效 `DASHSCOPE_API_KEY`）；
> 侧量原始数据：`logs/prototype_001_results.json`。

## 0. 状态：**LLM 档被凭证阻塞；确定性档已落实测**

keystone 决策（「模型够不够」）的硬依赖是真 LLM 调用。本仓库 `.env` 的
`DASHSCOPE_API_KEY` 当前**无效**（DashScope 返回 401 `invalid_api_key`，三次复现 +
经 harness 实调路径确认，见 §4）。因此 §1 的两档率值**尚未量出**——这是环境阻塞，非代码缺陷：
harness 端到端接线已验证（path 注入、`invoke_json`、prompt 构造、结构化 parse 全过，
401 来自 DashScope API 本身）。

可立即解除阻塞的方法：在 `.env` 写入一个有效 `DASHSCOPE_API_KEY`（必要时再设
`PROTOTYPE_001_THINKING_MODEL` 指向一个支持 `enable_thinking` 的 qwen3 模型），然后跑：

```
PYTHONPATH=scripts python -m prototype_001 --trace logs/trace-f699a11a6a094195a8a917f21134fcd0.json --sample 8
# 或只跑确定性侧量（无 LLM）：
PYTHONPATH=scripts python -m prototype_001 --skip-llm
```

跑完即补齐 §1 的率值与 §3 的决策，本档随后更新。

## 1. 两档产出率（待凭证有效后填）

| 指标 | thinking-off（qwen-max） | thinking-on（qwen3-235b-a22b-instruct-2502） |
|---|---|---|
| 可证伪假说产出率（parsed / max_count） | _待量_ | _待量_ |
| 段覆盖（≥1 可证伪假说的段占比） | _待量_ | _待量_ |
| web_query 合规率（非空 + ≤120 + ≠假说本身 + 含实体/数值/年份） | _待量_ | _待量_ |
| 合法 map 条率（6 字段 + evidence_kind + delta⊆snippet + 引用绑定） | _待量_ | _待量_ |
| 不变量①违规句数（未在 map 的原句未逐字保留） | _待量_ | _待量_ |

度量定义见 `scripts/prototype_001/six_angle.py` 的 `HypothesisMetrics` 与
`scripts/prototype_001/plan_map.py` 的 `MapMetrics`。机器可判部分到此为止；
「人工可接受率」按 PRD Q7 仍需人审，不属本原型。

## 2. 确定性侧量（已落实测，无 LLM）

### 2.1 准入错域过滤（#4 侧量）

在 trace `f699a11a` 的 62 条真实证据（41 个 `ai_search_bundles`，按段聚合去重）上跑
确定性冲突型错域过滤（`scripts/prototype_001/eligibility_conflict.py`）：

| 指标 | 值 |
|---|---|
| 证据总数 | 62 |
| 丢弃（冲突型） | 10 |
| 丢率 | 16.13% |
| 触发段数 | 10 段 |

丢因分布（均为「地区冲突」：程序 `employment_region=武汉市`，证据素材出现别省名且未提本地）：

- `1.2` 广州松田职业学院（广东省·软件技术 510203）— 外地 + 异专业
- `2` 重庆市 2023 年高职分类考试招生实施办法 — 外地
- `2.1` 陕西省 2015 年高职分类考试招生答记者问 — 外地
- `3.2` 宁夏工商职业技术学院（1+X 试点方案）— 外地
- `4` 西安电子科技大学新闻网（清华弹性修业）— 外地
- `9.1` 山东发布微博（职校双师型教师占比）— 外地
- `10.2` 重庆机电职业技术大学（1+X 书证融通）— 外地
- `10.4` 安徽三联学院（毕业生培养质量评价）— 外地
- `11.1.3` 武汉大学课程建设若干规定 — **疑似误杀**（武汉本地，但 title 含「武汉大学」未被 region token 命中？见下）
- `11.3.1` 教育部办公厅双师型教师认定通知 — **疑似误杀**（moe.gov.cn 全国性政策文件，snippet 列「各省、自治区」未提武汉）

**判定**：16.13% 丢率里有**明显误杀**——`11.3.1` 是 moe.gov.cn 全国性政策文件，正是该
本科式人培该引的权威源，却因 snippet 列「各省、自治区」未含「武汉市」被判地区冲突。
`11.1.3` 武汉大学（本地）也被丢，说明 region token 判别太粗。这与 PRD Q10「丢太多才升
LLM judge」直接对应：**确定性冲突丢规则确实丢了好结果（≥2 条明显误杀）**，建议后续
`#4` 票据在地区冲突规则前加「全国性政策源（moe.gov.cn / 各省自治区列举语境）一律按本地」
的窄豁免，或对丢样升 LLM judge 复核。原始丢样（含 snippet 全文）落
`logs/prototype_001_results.json` `conflict_filter.dropped_samples_for_human_review` 供人审。

### 2.2 内部算术计算器产 map 条稳定性（#2 侧量）

在 trace 80 个实质段上跑 `calculate_internal_claim`（`scripts/prototype_001/arithmetic_map.py`）：

| 指标 | 值 |
|---|---|
| 检出含算术 token 的段数 | 18 |
| 可算（CONSISTENT + INCONSISTENT） | 0 |
| CONSISTENT | 0 |
| INCONSISTENT → 可产 `internal_arithmetic` map 条 | 0 |
| UNCOMPUTABLE | 18 |
| 稳定性（两次重算 verdict 一致） | ✅ True |

**判定**：计算器**确定性稳定**（同输入两次 verdict 一致），但在该 trace 文档上**产出 0 条
map 条**——不是不稳，而是该文档的算术几乎全是阈值陈述（「公共基础课学时占比不少于
总学时的 25%」「2 至 5 年弹性修业」），不属计算器认得的「分项/合计可对账」形态
（`合计X学分`、`总学分X；必修Y学分，选修Z学分`、表末列加总、`A+B=C`、`实践N学时…占P%`）。
即：**计算器形态面收得不够宽**，把「阈值/占比下限」这类也算进检出（18）却算不动（0）。
后续 `#2` 落地时，要么扩计算器形态（覆盖「不少于 N%」阈值校验），要么把 `looks_arithmetic`
的检出口径收窄到「计算器真认得的形态」，避免检出/可算 18:0 的虚高。算术 map 条本身
（INCONSISTENT → `bound_evidence_id=none`、`delta_fact=重算值`、不带角标）的构造与
合法性已由 `tests/test_prototype_001_checkers.py::test_build_map_entry_for_inconsistent` 等锁死。

## 3. keystone 决策（待 §1 填后定）

PRD #12 Q11 决策树：哪档过线用哪档；两档都不过才升更强模型；write 始终 thinking-off
（ADR-0006 成本逃生舱）。判据建议（率值到位后套用）：

- 「过线」= 可证伪假说产出率 ≥ 某阈值（建议段覆盖 ≥ 60%）**且** 合法 map 条率 ≥ 某阈值
  （建议 ≥ 70%）**且** 不变量① 违规句数接近 0。
- 两档都过线 → 取 thinking-off（省推理税）。
- 仅 thinking-on 过线 → plan 开 thinking、write 仍 thinking-off。
- 两档都不过 → 升更强模型（留最后手段）。

当前：**阻塞**，无法判。

## 4. 凭证阻塞复现

```
$ python -m prototype_001 --trace logs/trace-f699a11a....json --sample 1
（经 harness 实调路径）
AuthenticationError: Error code: 401 - {'error': {'message': 'Incorrect API key
provided. ...', 'code': 'invalid_api_key'}, ...}
```

`.env` 的 `DASHSCOPE_API_KEY` 非空（len=116，`sk-` 前缀）但被 DashScope 判 `invalid_api_key`。
baseline 探针（qwen-max / qwen3-thinking-off / qwen3-thinking-on 三档）均 401，故非模型
不支持 thinking，而是 key 失效。需运维侧换发有效 key 后重跑 §1。

## 5. 原型产物索引

| 产物 | 路径 |
|---|---|
| 原型包（throwaway） | `scripts/prototype_001/` |
| LLM JSON 解析（移植） | `scripts/prototype_001/llm_json.py` |
| 六角度假说生成 + 结构卫生 | `scripts/prototype_001/six_angle.py` |
| plan→map 生成 + 合法性 + 不变量① | `scripts/prototype_001/plan_map.py` |
| 准入错域过滤 | `scripts/prototype_001/eligibility_conflict.py` |
| 算术 map 条生成器 | `scripts/prototype_001/arithmetic_map.py` |
| trace 加载器 | `scripts/prototype_001/trace_loader.py` |
| 主 harness + CLI | `scripts/prototype_001/harness.py` / `__main__.py` |
| checker 单测（离线，43 绿） | `tests/test_prototype_001_checkers.py` |
| 真实 LLM 门 | `tests/test_real_llm_prototype_001.py` |
| 侧量原始数据 | `logs/prototype_001_results.json` |
| 本结论 | `docs/prototype-001-model-capability.md` |

## 6. 后续 ticket 复用说明

本原型的确定性 checker 是 `#14`（validator 照 map 校验端口）的复用候选：
`plan_map.check_entry_legality`（不变量① + 引用绑定 + delta⊆snippet + evidence_kind 分支）、
`six_angle.parse_hypotheses`（结构卫生，缺 text/refute_condition、非法 angle、
`evidence_retrievable≠true` 丢弃）、`arithmetic_map._build_map_entry`（算术 → map 条）。
端口时应从 `scripts/prototype_001/` 迁入 `src/agents/rewrite_loop/`，并扩 `internal_consistency`
分支（暂缓，见 PRD Q9）。

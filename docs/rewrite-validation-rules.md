# 重写校验规则全表与失效分析

> 范围：HypoArgus 的 Rewrite 阶段所有限制规则（两道 gate 叠加 + eligibility 预授权层 + prompt 禁令 + 逃逸阀），
> 以及基于本地 trace（`logs/trace-f699a11a6a094195a8a917f21134fcd0.json`，run `job_f699a11a6a094195`）实测的"哪些规则真触发、哪些没触发"。
> 配套阅读：`Trace日志分析.md`（另一次 run `job_74ccebc4`，0/15 合格、13 被拒）。

## 0. 两道 gate 与三层

Rewrite 输出受三处约束，按执行顺序：

1. **eligibility 预授权层**（`src/agents/rewrite_loop/eligibility.py`、`src/domain.py`）：
   在 LLM 之前就用 `allowed_assertions` / `forbidden_assertions` / `claim_evidence_map` / `rewrite_policy` / `rewrite_execution_kind`
   把"可写边界"钉死，LLM 只能执行、不得重判、不得重搜（`llm_adapters.py:1011-1012, 1189-1190`）。
2. **gate-B `_deterministic_quality_result`**（`src/agents/rewrite/agent.py:1036-1229`）：
   结构/范围 gate，在 LLM 信封审查前先跑，发 `_ValidationResult` 码。
3. **gate-A `quality_review`**（`src/agents/rewrite_loop/quality.py:2089-2465`）：
   纯 Python 字符串/正则/词比较器，逐段发 violation token；`valid = not violations`（`quality.py:2456`）。
   LLM 自审（`_build_rewrite_audit_prompt`，`llm_adapters.py:1686`）永不阻断主链（`loop.py:135-136`）。

> 注：`Trace日志分析.md` 里出现的 `REQUIRED_EFFECT_MISSING` / `UNPLANNED_DIFF` 等名是人工释义，
> 真实机器码见下表（`INSUBSTANTIVE_REWRITE` / `ORIGINAL_*_DROPPED` 等）。

## 1. 规则全表（按类别）

冲突列：☑ = 与"新增外部事实 / 纠错 / 重构"天然打架的规则。

### A. FIDELITY 保真（保留原文，~22 条）

| 规则码 | file:line | 禁止/要求 | 冲突? |
|---|---|---|---|
| `ORIGINAL_NUMERIC_FACT_DROPPED:{n}` | quality.py:2172 | 原文数字不得丢 | ☑ |
| `ORIGINAL_TECHNICAL_TERM_DROPPED:{t}` | quality.py:2178 | 原文技术名词不得丢 | ☑ |
| `ORIGINAL_DOMAIN_TERM_DROPPED:{p}` | quality.py:1679 | 关键域词不得丢 | ☑ |
| `PROTECTED_ASSERTION_DROPPED:{id}` | quality.py:1570 | 受护断言主体/关系/数字/范围不得删弱 | ☑ |
| `PARAGRAPH_ROLE_MISMATCH:METADATA` | quality.py:2158 | metadata 不得新增论点/引用 | ☑ |
| `REWRITE_CHANGED_TABLE_STRUCTURE/_COLUMNS/_CELL_BREAKS` | quality.py:821/825/830 | 表行列 / `|` / `<br>` 数不得变 | ☑ |
| `REWRITE_BROKEN_TABLE_ROW` | quality.py:843 | 表块内不得出非 `|` 行 | ☑ |
| `REWRITE_CHANGED_COURSE_FIELD_STRUCTURE` | quality.py:763 | 课程字段标签/顺序不得变 | ☑ |
| `ORIGINAL_COURSE_ITEM_DROPPED:{x}` | quality.py:799 | 课程列表项不得丢 | ☑ |
| `NORMATIVE_STRENGTH_WEAKENED` | quality.py:2205 | 规范强度词不得弱化 | ☑ |
| `COMPLIANCE_CLAIM_STRENGTHENED` | quality.py:2216 | "对接"不得强写成"符合/满足" | ☑ |
| `CERTAINTY_ESCALATION` | quality.py:2167 | LOW/EDITORIAL 不得加绝对/权威/已达成标记 | ☑ |
| `CONFIGURATION_VALUE_CHANGED` | quality.py:2226 | 学制/学位/学分/学时/周/必选不得改 | ☑ |
| `FORM_FIELD_CHANGED` | quality.py:2236 | 表单字段标记不得丢/不得引入"待核验" | ☑ |
| `METADATA_CHANGED` | quality.py:2239 | metadata 角色不得变 | ☑ |
| `PARAGRAPH_*_CONFLICT` | quality.py:2183/2185/2187 | 模态/数字/语义不得与原文矛盾 | — |
| `REWRITE_DUPLICATED_CONTENT` | quality.py:2191 | 不得新增重复子句/列表项 | — |
| `EXCESSIVE_DELETION` | agent.py:1078 | 候选不得 < 原文 60% | ☑ |
| `CORE_CONTENT_DROPPED` | agent.py:1089 | 不得丢 ≥40% 独立子句 | ☑ |
| `TITLE_REMOVED` / `HEADING_REMOVED` / `*_LIST_ITEM_COUNT_CHANGED` / `LABELED_FIELD_REMOVED` / `TABLE_ROW/COLUMN_CHANGED` | agent.py:486-548 | 标题/列表项/字段/表行列数不得变 | ☑ |
| `STRICTER_LOCAL_REQUIREMENT_WEAKENED`(`NUMERIC_BOUND_WEAKENED`) | agent.py:1091 | 不得降低数字下限 | ☑ |
| `PRECISE_REQUIREMENT_BECAME_VAGUE` / `EXPLICIT_PROTECTED_CONSTRAINT_CHANGED` / `PROTECTED_VALUE_CHANGED` / `FACT_CLOSED_NUMERIC_VALUE_CHANGED` | agent.py:1097/1153/1166/1200 | 精确要求不得变模糊 / 受护值不得改 | ☑ |
| `OUTCOME_POLICY_APPLIED_TO_NORMATIVE_REQUIREMENT` | quality.py:1202 | 审慎-结果策略不得套到规范要求上 | ☑ |
| `NORMATIVE_SEMANTIC_STRENGTH_CHANGED` / `NORMATIVE_MARKER_REMOVED`（仅无外部证据时） | agent.py:1182/1191 | 强规范不得翻弱 / `必须·不得·严禁` 不得删 | ☑ |

### B. AUTHORIZATION 授权（只准写预授权 claim、只准引预绑定 source，~16 条）——矛盾核心

| 规则码 | file:line | 禁止/要求 | 冲突? |
|---|---|---|---|
| `allowed_assertions` / `forbidden_assertions` 边界 | eligibility.py:260-282 | 按 verdict 设可写边界；REFUTED→target 禁、INCONCLUSIVE→不得写成已证实 | ☑ |
| `claim_type→policy` 剥非权威源 | eligibility.py:521-533 | NORMATIVE/CONFIG/METADATA 类非 gov/edu 源被剥 | ☑ |
| `REWRITE_FORGED_CITATION` | quality.py:2245 | 引用的 source_id 不在池中 | ☑ |
| `CITATION_CLAIM_MISMATCH:{id}` | quality.py:2280/2352（`_citation_semantically_supports`:1485） | 引文主/客体/关系/范围/权威不支撑该断言 | ☑ |
| `CITATION_NOT_BOUND_TO_CLAIM:{id}` | quality.py:2284/2356（`_citation_allowed_for_assertion`:1994） | 引文不在该 claim 的 `allowed_citation_ids`（跨 item 取用） | ☑ |
| `UNSUPPORTED_NUMERIC_ADDITION`(`NUMERIC_ATOM_NOT_AUTHORIZED`) | agent.py:1109 | 新数字不在 evidence_text | ☑ |
| `UNSUPPORTED_EXTERNAL_FACT` / `SEMANTIC_SCOPED_FACT_NOT_AUTHORIZED` | agent.py:1133 | 加的 scoped 原子无证据支撑 | ☑ |
| `EXTERNAL_ASSERTION_MARKER_NOT_AUTHORIZED` | agent.py:1140 | 外部事实标记无证据 | ☑ |
| `FORBIDDEN_SCOPE_ATOM_ADDED` / `UNAUTHORIZED_NORMATIVE_ASSERTION` / `REGION_MISMATCH_LOCALIZED_AS_CURRENT` / `REFERENCE_CLAIM_MISSING_ATTRIBUTION` / `STRUCTURED_*` | agent.py:795/811/834/860/869-912 | 各类越界新增 | ☑ |
| `FACT_CLOSED_INTERNAL_ADDITION` / `FACT_CLOSED_EXTERNAL_MARKER_ADDED`（仅无外部证据） | agent.py:1173/1210 | 事实封闭段不得加新数/政策标记 | ☑ |
| `UNSUPPORTED_COURSE_CONTENT`(`COURSE_CONTENT_NOT_AUTHORIZED`) | agent.py:1115 | 课程标记无证据 | ☑ |
| `NOVEL_ASSERTION_WITHOUT_CITATION:{excerpt}` | quality.py:2345 | 新断言无引用（含"可考虑…"软化） | ☑ |
| `EXTERNAL_ASSERTION_WITHOUT_CITATION` | quality.py:2324 | 新外部断言无引用 | ☑ |
| `EDITORIAL_REWRITE_ASSERTION_ADDED` / `EDITORIAL_NOVEL_ASSERTION:{x}` | quality.py:2274/2319/2342 | EDITORIAL 模式不得加任何断言 | ☑ |
| `EVIDENCE_REWRITE_WITHOUT_EVIDENCE`（gate-B 预拒） | agent.py:1067 | `has_safe_allowed_claim=False` 时整类预拒 | ☑ |
| INCONCLUSIVE / RATIONALE_SUPPORT prompt 边界 | llm_adapters.py:1127-1136/1204/1298 | 不得把局部证据外推为已实施/已达成 | ☑ |

### C. COMPLETENESS 必须实质（~12 条）——与 E 类逃逸阀天然冲突

| 规则码 | file:line | 禁止/要求 |
|---|---|---|
| `REWRITE_LLM_EMPTY_OUTPUT` | quality.py:2117 | 候选空→拒 |
| `EMPTY_REWRITE_CANDIDATE` | agent.py:1708 | 候选空→拒 |
| `NO_OP_REWRITE` | quality.py:2137 | 剥离琐碎后≈原文→拒 |
| `INSUBSTANTIVE_REWRITE` | quality.py:2451 | grade==NO_OP→拒 |
| `INSUBSTANTIVE_OR_NO_OP` | agent.py:1222 | 未达实质阈值→拒 |
| `EDITORIAL_MINOR_ONLY` | quality.py:2453 | grade==EDITORIAL_MINOR→拒 |
| `LOW_VALUE_SEMANTIC_LOCKED_REWRITE` | quality.py:2404 | SEMANTIC_LOCKED 但低于价值地板→拒 |
| `ONLY_DEGREE_WORD_CHANGE` | quality.py:2406 | 仅程度词替换→拒 |
| `OUTCOME_REWRITE_ACTION_NOT_VISIBLE` | quality.py:1215 | 审慎-结果动作未在文本可见→拒 |
| `COMPLIANCE_SCOPE_LIMITATION_NOT_VISIBLE` | quality.py:1224 | 审慎-合规范围限定不可见→拒 |
| `EVIDENCE_REWRITE_WITHOUT_CITATION` | semantic_agent.py:559 | EVIDENCE_REWRITE 有证据 id 却零引用→拒（**本次 run 未触发**） |
| `EVIDENCE_REWRITE_WITHOUT_EVIDENCE_DELTA` | semantic_agent.py:596 | 引用只挂原文无新事实→拒 |

### D. STYLE/PUNCTUATION（~6 条，低危）

| 规则码 | file:line | 禁止/要求 |
|---|---|---|
| `DUPLICATE_PUNCTUATION:{p}` | quality.py:1689 | 重复标点 |
| `FORMAL_STYLE_VIOLATION:{m}` | quality.py:1692 | AI 空泛词/语体越界 |
| `BROKEN_CJK_TOKEN_SPACING` | quality.py:1694 | 中英文/数字间距错 |
| `MALFORMED_DEMONSTRATIVE` | quality.py:1699 | "这体现了了"类 |
| `GRAMMAR_PUNCTUATION_ERROR` | quality.py:2189 | 语法/标点错 |
| `SEMANTIC_INTENSITY_CHANGED:较复杂` | quality.py:1681 | "较复杂"→"复杂" |

### E. ESCAPE-VALVE 逃逸阀（~10 条"返回空 / executed=false"指令）——被 C 类反手拒

| 指令 | file:line |
|---|---|
| "若没有可执行机会，返回空文本" | llm_adapters.py:1025, 1222-1223, 1770 |
| "若素材不能提供这种证据增量，则返回空文本" | 1299-1301 |
| "当前策略不允许语义执行→executed=false" | 1549 |
| `EDITORIAL_MINOR_ONLY`→"返回 executed=false" | 1598 |
| `INSUBSTANTIVE_REWRITE`→"返回 executed=false" | 1601 |
| `LOW_VALUE_SEMANTIC_LOCKED_REWRITE`→"否则 executed=false" | 1605 |
| "无法安全执行则 executed=false" | 1453, 1652 |
| "没有允许的安全操作时 executed=false" | 1664 |

## 2. 结构性矛盾（C ⟂ B ⟂ E）

当一个段落被标 `EVIDENCE_ENHANCEMENT`、但**准入证据里没有所需增量**时，候选空间为空，任何输出都违规：

| LLM 怎么做 | 被哪条拒 |
|---|---|
| 加新事实 + 挂引用 | B 类 `CITATION_CLAIM_MISMATCH` / `CITATION_NOT_BOUND_TO_CLAIM` + `UNSUPPORTED_*_NOT_AUTHORIZED` |
| 只给原文句挂引用 | C 类 `EVIDENCE_REWRITE_WITHOUT_EVIDENCE_DELTA`（semantic_agent.py:596） |
| 返回空 | C 类 `REWRITE_LLM_EMPTY_OUTPUT`（quality.py:2117）/ `EMPTY_REWRITE_CANDIDATE`（agent.py:1708） |
| 做编辑式 no-op | C 类 `INSUBSTANTIVE_REWRITE` / `NO_OP_REWRITE`（2451/2137） |

最干净的单对矛盾：`EVIDENCE_REWRITE_WITHOUT_EVIDENCE`（agent.py:1067，`has_safe_allowed_claim=False` 时预拒）
⟂ eligibility 仍把该段标 `eligible=True`（eligibility.py:632-640）——两处独立计算会打架，
于是出现"可写却又怎么写都过不了"的段落。

**系统靠什么活着**：`ensure_zero_drop_rewrites`（agent.py:1430）用 `_deterministic_safe_fallback`
（agent.py:1243，标点/连接词替换原段）偷偷把 evidence-rewrite 降级成编辑式空改，
标 `PASSED_WITH_WARNING` / `CONSERVATIVE_FALLBACK`——这恰是 C 类本要禁止的结果。
矛盾不是"validator 崩"，而是"唯一活路是绕过 validator 的 fallback"。

## 3. 实测：本次 run 的规则触发情况

数据源：`logs/trace-f699a11a6a094195a8a917f21134fcd0.json`（Langfuse 导出，1013 obs，trace `f699a11a…`）。
**注意：这是与 `Trace日志分析.md`（`74ccebc4`）不同的一次 run。**

### 3.1 头条数字

| 指标 | 值 |
|---|---|
| proposed_rewrites | 31 |
| quality_status | 31/31 `PASSED` |
| quality_grade | 31/31 `SUBSTANTIVE` |
| fallback_used | 31/31 `False` |
| rewrite_execution_kind | `EVIDENCE_REWRITE` 20 / `SEMANTIC_LOCKED_REWRITE` 11 |
| 含 `[[source_id]]` 内联引用的候选 | **0/31** |
| `assertions_added` 非空 | **0/31** |
| quality_violations 非空 | 0/31 |

### 3.2 应触发却没触发的规则

20 个 `EVIDENCE_REWRITE` 段落都有 `source_ids`（2 条），但候选文本零内联引用、`assertions_added` 空。
按 `EVIDENCE_REWRITE_WITHOUT_CITATION`（semantic_agent.py:559："EVIDENCE_REWRITE kind, evidence ids exist,
but `used_citation_ids & evidence_ids` is empty"）这 20 段**本应全部触发**，实际 0 触发、全判 `PASSED/SUBSTANTIVE`。
结论：**该 review 路径与 doc 那次 run 走的不是同一条，或 `used_citation_ids` 被错误填充**——validator 在这条路径上
没有执行自己写好的规则。

### 3.3 抽样原文 vs 候选（4 段，全判 PASSED/SUBSTANTIVE）

| 段落 | exec / policy | 原文→候选 | 实际质量 | 应触发码 |
|---|---|---|---|---|
| 1.2 | EVIDENCE_REWRITE / EVIDENCE_ENHANCEMENT | 848→840 字，纯同义词/语序替换（"这一归属关系清晰界定了"→"这种归属清晰地界定了"），2 源未落地任何引用 | 少（零证据增量） | `EVIDENCE_REWRITE_WITHOUT_CITATION` / `EVIDENCE_REWRITE_WITHOUT_EVIDENCE_DELTA` |
| 2 | EVIDENCE_REWRITE / EVIDENCE_ENHANCEMENT | 207→304 字，点名《职业教育法》《高等教育法》《重庆市2023…实施办法》 | 可能对也可能胡说（未核实法名归属） | — |
| 5.1 | SEMANTIC_LOCKED / PRESERVE_AND_CLARIFY（EDITORIAL） | 凭空加因果断言"这种变化导致了对系统集成、运维支持等岗位需求的增加"，0 源 | 胡说（EDITORIAL 禁新增断言） | `EDITORIAL_NOVEL_ASSERTION` / `NOVEL_ASSERTION_WITHOUT_CITATION` |
| 6.2.1 | SEMANTIC_LOCKED / PRESERVE_AND_CLARIFY（EDITORIAL） | 每条 bullet 分号→句号 + 修一字 | 少（prompt 明列"仅替换分号与句号…视为无效输出"） | `EDITORIAL_MINOR_ONLY` / `INSUBSTANTIVE_REWRITE` |

> 样本说明：31-wide 统计（0 引用 / 0 断言 / 全过）确凿；"实际质量差"在 4 段抽样中验证 3 段（1.2 / 5.1 / 6.2.1），第 4 段（2）未核实。

### 3.4 Judgment 侧的靶子缺失

`judgment_decisions`（85）字段为 `reason` / `basis` / `rewrite_instruction`，**无结构化 `defect→required_fix→target_assertions`**。
`rewrite_instruction` 半数空话（1.2："优化句子结构和逻辑衔接"），少数具象（1.1 给示例句）。
rewrite 无明确靶子，validator 也无处校验"是否命中"——这是闭环的真正断点。

## 4. 结论

不是"规则卡太死"。本次 run 规则**该卡没卡**（20 个零引用 EVIDENCE_REWRITE 全过、胡编因果过、分号换句号过）；
`Trace日志分析.md` 那次 run 规则**把不该卡的也卡了**（诚实拒写被记失败）。
同一套规则，一份全拒、一份全过 → 不是阈值可调的问题，而是：

1. **validator 在这条执行路径上根本没执行自己写好的规则**（`EVIDENCE_REWRITE_WITHOUT_CITATION` 形同虚设）；
2. **它量的代理量**（字数变化 / 结构未动 / 引用绑了）**跟"这次修订是否更正确"不挂钩**——
   `_is_substantive` 把分号换句号当实质，把零证据增量的同义改写当实质。

一个既不真执行规则、又量错东西的 validator，"通过"和"拒绝"都不代表正确。
正确性这个靶子目前没有任何环节在定义或测量——Judgment 给的是模糊 `rewrite_instruction`，rewrite 无靶可依，
validator 无靶可校。闭环的断点在 Judgment→Rewrite 的契约，而非仅 rewrite 的 CoT。

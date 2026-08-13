# HypoArgus 架构文档

论证驱动型文档修订多智能体系统架构说明。
本文描述当前 MANIFEST（`src/agents/assembly.py`）落图的 17-stage 纯 DAG 主干拓扑。
字段级流向以 `docs/STATE.md` 为唯一描述点；术语见 `CONTEXT.md`；架构决策见 `docs/adr/`。

## 1. 整体流程

HypoArgus 采用**前置判断（paragraph planner）架构**：在检索之前先由 planner 逐段判断是否需要改写、是否需要检索，再按需检索、逐点判断、整段改写。
核心思路是把「是否需要改写」的判断权从检索之后（旧 hypothesis-driven 架构的 judgment）前移到检索之前，从而减少无效检索、支持一段多点的细粒度修改。

```
原始文档
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ① 解析与切分 (parse+partition)                                │
│    确定性切分 + 字节级拼接自检（零 LLM）                       │
│    输出：只读原文段落表 original_paragraphs                    │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ② 论证树解析 (parse_tree)                                    │
│    agentkit 解构子图（自建 LLM：建树 / 摘要 / 时间识别）        │
│    输出：argument_tree + paragraph_list + query_time_range    │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ③ 锚点修复 (repair_anchors)                                  │
│    确定性核验节点 ↔ 段落绑定，唯一匹配时修复                   │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ④ 人工确认切分 (hitl1)                                       │
│    人确认段落切分与论证树                                     │
│    注：打回边当前未接线，拓扑为纯 DAG（见 STATE.md §1）        │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑤ 文档摘要 (document_summarize)                              │
│    LLM 产 150-250 字摘要                                     │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑥ 结构化预取 (structured_prefetch)                           │
│    LLM 依 document_summary 从 18 个场景选 3-5 个做确定性预取  │
│    输出：structured_snapshots + valid_prefetch_ids 白名单     │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑦ 段落规划 (paragraph_planner)                               │
│    并发逐段一次 LLM 调用，每段产 1-5 个 EditPoint             │
│    EditPoint 为判别联合：KEEP / EDITORIAL / RETRIEVAL_AUGMENTED│
│    附带上报疑似算术声明（LLM 只发现，不裁决）                  │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑦b 内部算术核验 (internal_arithmetic_check)                  │
│    确定性重算裁决疑似算术声明（零 LLM）                        │
│    关键词触发探测器保留为独立信号                             │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑧ 任务批次管道 (batch_prepare → batch_validate               │
│    → repair_task_anchors)                                   │
│    检索任务表的物化 → 校验 → 锚点修复（纯代码三段管道）         │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑨ 并行检索 (parallel_retrieval)                              │
│    只对 RETRIEVAL_AUGMENTED 类 EditPoint 执行检索             │
│    真实后端：vendored SearchAgent V12                        │
│    输出：ai_search_bundles（citation 白名单由下游就地推导）   │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑩ 可信度判断 (credibility_judge)                             │
│    按 edit_class 分流：KEEP / EDITORIAL 透传，仅              │
│    RETRIEVAL_AUGMENTED 进 LLM 判 KEEP / REWRITE 信号          │
│    并评估检索证据质量（sufficient / insufficient / irrelevant）│
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑪ 段落裁决 (judgment)                                        │
│    段落级非生成式裁决：把 credibility_judge 的逐点信号        │
│    确定性聚合为段级裁决（rewrite_type / 改写指令）            │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑫ 重写 (rewrite)                                             │
│    整段一次改写，只动 original_anchor 锚定范围                │
│    每段两次 LLM 调用：plan（RewriteMap）→ write，无输出校验门 │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑬ 人工确认终稿 (hitl2)                                       │
│    逐段确认 / 编辑 / 驳回提议重写（edit_point 级细粒度展示）   │
│    拼装 final_document                                       │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑭ 后处理 (post_process)                                      │
│    汇总耗时与诊断指标后结束                                   │
└─────────────────────────────────────────────────────────────┘
    ↓
最终文档
```

### 核心设计原则

- **前置判断**：planner 在检索之前判断每段的改写类别，只有 RETRIEVAL_AUGMENTED 类 EditPoint 触发检索，避免对高质量段落的盲目检索。
- **细粒度编辑点**：一个段落可产 1-5 个 EditPoint；EditPoint 是 `edit_class` 上的判别联合——EDITORIAL / RETRIEVAL_AUGMENTED 点锚定原文一处片段（`original_anchor`）并携带改写指令/检索查询与推理字段，KEEP 点在类型层不携带任何锚点或载荷字段（整段保持），取代旧架构「全动或全不动」的段落级假说。
- **单向流动**：流程严格单向推进；hitl1 的受控打回边是设计 seam，但当前 MANIFEST 未接线，拓扑为纯 DAG、无条件边。
- **降级保护**：多数环节失败都有降级策略，确保能输出结果（最差情况保留原文）；例外是 parallel_retrieval / judgment / hitl2 的硬失败原样上抛（作业级失败或正确性硬停）。
- **人工把关**：两个人工确认关卡确保质量（hitl1 确认切分、hitl2 确认终稿）。
- **字节忠实**：未被修改的段落逐字节保留原文，不做任何改动。
- **Prompt 中文化**：planner 链路所有 LLM prompt 使用中文（枚举标签 / 占位符除外），且不包含 issue 编号、ADR 引用、commit hash 等执行任务临时信息。
- **ID 白名单防幻觉**：`valid_prefetch_ids` / citation id 白名单注入 prompt 作构造式约束（citation 白名单由 credibility_judge 渲染 bundle 时就地推导，渲染集 ≡ 白名单，原 `valid_citation_ids` channel 已随 issue #35 删除）；下游 warn-only 幻觉 ID 过滤器已随 issue #35 全部删除，无替代告警。

## 2. 各环节详细说明

### 2.1 解析与切分 (parse+partition)

**职责**：
- 将原始文档按 ATX 标题边界 + 空行切分为段落（确定性算法，零 LLM）
- 构造只读原文段落表并做字节级拼接自检，自检失败立即中止

**输入**：
- `original_doc`: bytes（原始文档）

**输出**：
- `original_paragraphs`: 只读原文段落表（字节级无损存储，构造后冻结）
- `timings_ms`: 耗时

**实现位置**：
- 落图闭包：`src/agents/assembly.py` `_parse_partition_node`

**失败降级**：
- 字节级拼接自检失败属正确性问题，立即中止（不降级）

### 2.2 论证树解析 (parse_tree)

**职责**：
- 在已确认的段落表上构建论证树（论点、论据、限定条件等）
- 产段落聚合根 `paragraph_list`（每段一条：原文、摘要、归属节点列表）
- 由 LLM 识别文档涉及的查询时间范围，失败回落 `DEFAULT_QUERY_TIME_RANGE`

**输入**：
- `original_paragraphs`: 只读原文段落表

**输出**：
- `argument_tree`: 论证树
- `paragraph_list`: 段落聚合根列表
- `query_time_range`: 查询时间范围
- `timings_ms`: 耗时

**Prompt 位置**：
- 真实路径：agentkit 解构子图自建 DashScope LLM（`src/agents/parser/deconstruct/`，建树 / 摘要 / 时间识别多次调用）
- 翻译层：`src/agents/parser/agent.py`（agentkit 内部 state → 扁平 `Argument` / `ParagraphRecord` / `TimeRange`）

**失败降级**：
- 占位实现路径：每段一个 `n-{pid}` background 影子节点

### 2.3 锚点修复 (repair_anchors)

**职责**：
- 核验每个论证节点的 canonical 段落绑定
- 绑定缺失且 `source_anchor` 唯一命中某段时修复，否则贴 `ANCHOR_UNRESOLVED:` 至 `errors`
- 锚点命中段原文的节点贴 `EXACT_ANCHOR / 1.0 / VERBATIM` 标

**输入**：
- `argument_tree`、`paragraph_list`

**输出**：
- `argument_tree`: 修复 / 贴标后的论证树
- `errors`（条件性）: 无法修复的锚点记录

**实现位置**：
- 落图闭包：`src/agents/assembly.py` `_repair_anchors_node`（纯代码，无 LLM）

### 2.4 人工确认切分 (hitl1)

**职责**：
- 让用户确认段落切分与论证树是否合理
- 支持人工结构编辑（merge / split / mark_no_op / reparent / set_type）

**输入**：
- `argument_tree`: 论证树
- `paragraph_list`: 段落列表
- `partition_retry_count`: 当前重试次数

**输出**：
- `argument_tree`: 可能经过人工编辑的论证树
- `paragraph_list`: EDIT 时同步 `argument_tree_ids` 写回
- `hitl1_route`: 路由决策（CONTINUE / REPLAY）
- `partition_retry_count`: 更新后的重试计数

**实现位置**：
- 无 LLM prompt（纯人工交互）
- Gate 实现：`src/runtime/cli_gates.py` `CliHitl1Gate`（CLI 交互）
- Gate 实现：`src/runtime/gates.py` `InterruptHitl1Gate`（异步中断）

**注意**：
- 受控打回边（`hitl1 --REPLAY--> parse+partition`）是保留的设计 seam，`_hitl1_route` 路由函数存在，但当前 MANIFEST 的 hitl1 条目未声明 `route`，打回边未接线，拓扑为纯 DAG（见 `docs/STATE.md` §1 `hitl1_route` 行）。

**失败降级**：
- 非 tty 环境自动 SKIP（保守策略）

### 2.5 文档摘要 (document_summarize)

**职责**：
- 拼接段落全文，由 LLM 生成 150-250 字中文文档摘要
- 为 structured_prefetch 的场景选择与 paragraph_planner 提供文档整体语境

**输入**：
- `paragraph_list`: 段落列表

**输出**：
- `document_summary`: 文档摘要
- `timings_ms`: 耗时

**Prompt 位置**：
- 主逻辑：`src/agents/document_summarize/agent.py`
- LLM adapter：`src/infra/llm_adapters.py` `QwenDocumentSummarizeLlmClient`

**配置**：
- `DOCUMENT_SUMMARY_LENGTH_MIN=150` / `DOCUMENT_SUMMARY_LENGTH_MAX=250`（`src/domain.py`）

**失败降级**：
- 异常降级占位文本 `[摘要生成失败]`

### 2.6 内部算术核验 (internal_arithmetic_check)

**职责**：
- 在 paragraph_planner **之后**运行（算术权责倒置：LLM 只发现、代码裁决）
- 主通道：对 planner 上报的疑似算术声明（`paragraph_arithmetic_claims`）逐条确定性重算裁决（零 LLM）
- 独立信号：关键词触发探测器逐段盲扫「合计/总计/总学分」类模式（保留）
- 仅将 INCONSISTENT 段落写入 `arithmetic_errors`，供 credibility_judge / rewrite 渲染真实错误详情

**输入**：
- `paragraph_list`: 段落列表
- `paragraph_arithmetic_claims`: planner 上报的疑似算术声明（`paragraph_id → [ArithmeticClaim, ...]`）

**输出**：
- `arithmetic_errors`: `paragraph_id → 算术错误详情`（仅含不一致段）
- `timings_ms`: 耗时

**实现位置**：
- 纯函数：`src/agents/verification/internal_arithmetic_check.py` `check_internal_arithmetic`
- 声明裁决：`src/agents/verification/internal_calculator.py` `adjudicate_suspected_claim`
- 落图闭包：`src/agents/assembly.py` `_internal_arithmetic_check_node`

**失败降级**：
- 异常降级空映射（judge / rewrite 渲染「无算术错误」）

### 2.7 结构化预取 (structured_prefetch)

**职责**：
- 在规划前从结构化数据库预取锚点信息（专业、地区、年份等确定性上下文）
- 注入 selector LLM 且 `document_summary` 非空时，由 LLM 从 18 个场景模板中选 3-5 个执行；未注入或失败降级规则式场景选择
- 产出预取结果 ID 白名单 `valid_prefetch_ids`，供 planner 防幻觉引用

**输入**：
- `session_context`（含 `program_context`）
- `query_time_range`
- `document_summary`

**输出**：
- `structured_snapshots`: 预取快照列表（供 paragraph_planner 消费；注意 parallel_retrieval 与 judgment 后续会覆盖本 channel，见 STATE.md §1）
- `valid_prefetch_ids`: 预取快照 `structured_result_id` 白名单
- `prefetch_diagnostics`: 预取诊断（`plan_count` / `executed_count` / `succeeded_count` / `plan_source` / `llm_selected_scenarios` / `attempted_scenarios` / `errors` 等；client 以 None 表面失败的逐查询错误也记录在 `errors`）
- `timings_ms`: 耗时

**Prompt 位置**：
- 场景选择器：`src/agents/prefetch/structured_prefetch.py` `StructuredPrefetchSelector`（`agents/hypothesis/` 为兼容 re-export 路径）
- LLM 场景选择：`src/agents/prefetch/scenario_selector.py`（中文 prompt）
- Doris 查询：`src/infra/search_agent_vendor/search_agent/evidence_retrieval/providers/doris_query.py`
- 18 个场景模板：`src/infra/search_agent_vendor/search_agent/evidence_retrieval/structured/scenarios/*.yaml`

**配置**：
- `PREFETCH_SCENARIO_COUNT_MIN=3` / `PREFETCH_SCENARIO_COUNT_MAX=5`（`src/domain.py`）

**失败降级**：
- 无 DB client / 查询失败 → 空快照列表 + 诊断标记，不阻塞后续流程（never-raise 契约）

### 2.8 段落规划 (paragraph_planner)

**职责**：
- 并发逐段（每段一次 LLM 调用）生成 1-5 个编辑点（EditPoint）
- EditPoint 是 `edit_class` 上的判别联合：KEEP（整段保持，仅 `paragraph_id` / `edit_class` / `scope_description` 三字段，类型层不携带锚点与推理字段）/ EDITORIAL（纯编辑性改写，无需检索；必填 `original_anchor` / `rewrite_instruction` / `advantages` / `disadvantages` / `rewrite_direction`）/ RETRIEVAL_AUGMENTED（需检索增强；必填 `original_anchor` / `retrieval_query` / `advantages` / `disadvantages` / `retrieval_direction`）
- 结构性段落（分段器据文档结构判定的纯标题/目录/空段）豁免：不产改写点、不进 judge/rewrite 链
- 附带发现义务：段落中出现分项数值与合计/占比声称且疑似不一致时，上报疑似算术声明（`ArithmeticClaim`：分项、声称合计/占比、出处原文片段）；只发现不裁决，裁决归 internal_arithmetic_check
- 输出校验：`original_anchor` 做原文包含检查、失配记 warning；预取数据 ID 白名单仅注入 prompt 作构造式约束（原 scenario-ID warn-only 过滤器已随 issue #35 删除）

**输入**：
- `paragraph_list`、`argument_tree`、`document_summary`
- `structured_snapshots`、`valid_prefetch_ids`

**输出**：
- `paragraph_edit_points`: `{paragraph_id: [EditPoint, ...]}`（判别联合成员）
- `paragraph_arithmetic_claims`: `{paragraph_id: [ArithmeticClaim, ...]}`（仅含上报了声明的段）
- `timings_ms`: 耗时

**Prompt 位置**：
- 主规划逻辑：`src/agents/paragraph_planner/agent.py`（中文 prompt，ThreadPoolExecutor 并发，默认 max_workers=8）
- LLM adapter：`src/infra/llm_adapters.py` `QwenParagraphPlannerLlmClient`
- EditPoint 契约：`src/planner_model.py`

**配置**：
- `MAX_EDIT_POINTS_PER_PARAGRAPH=5` / `MIN_EDIT_POINTS_PER_PARAGRAPH=1`（`src/agents/paragraph_planner/agent.py`）

**失败降级**：
- 节点异常降级空映射，不阻塞后续流程

### 2.9 任务批次管道 (batch_prepare → batch_validate → repair_task_anchors)

**职责**：
- 检索任务表的物化 → 校验 → 锚点修复三段纯代码管道
- 不静默丢弃任务：先修复、终拒贴 `UNREPAIRED_TASK_ANCHOR:`

**输入 / 输出**：
- batch_prepare：`hypotheses`（当前拓扑内恒空，见下）→ `internal_claims` / `external_search_tasks` / `task_validation_errors`
- batch_validate：校验任务绑定的段落 / 节点合法性，记录 `UNKNOWN_PARAGRAPH_ID:` / `UNKNOWN_ARGUMENT_ID:` / `CROSS_PARAGRAPH_ARGUMENT:`
- repair_task_anchors：唯一匹配修复失效锚点，其余终拒

**注意**：
- `hypotheses` channel 在当前拓扑内无写者、恒为 `{}`，故本管道产出的任务表恒空；检索任务实际由 `paragraph_edit_points` 直接驱动（见 `docs/STATE.md` §1 `internal_claims` 行）。

**实现位置**：
- 落图闭包：`src/agents/assembly.py` `_batch_prepare_node` / `_batch_validate_node` / `_repair_task_anchors_node`（均无 LLM）

### 2.10 并行检索 (parallel_retrieval)

**职责**：
- 只对 `edit_class=RETRIEVAL_AUGMENTED` 的 EditPoint 派生检索请求（`paragraph_edit_points` 为空时回退 legacy hypotheses 路径）
- 经 vendored SearchAgent V12 执行 WEB + Structured 检索，返回统一证据包
- web 来源仅经确定性安全黑名单过滤后直通发布（无 AI 打分 / 策展，issue #35，见 ADR-0029 附记），丢弃理由落盘 bundle `metadata["web_source_filter"]["dropped_sources"]`

**输入**：
- `paragraph_edit_points`（新架构主输入）
- `internal_claims` / `external_search_tasks`（legacy 任务表，当前拓扑内恒空）
- `query_time_range`、`session_context`、`paragraph_list`、`argument_tree`

**输出**：
- `ai_search_bundles`: 检索证据包（citation 事实源，canonical id = `AISearchSource.source_id`）
- `valid_citation_ids`（已删除，issue #35）: 原按段 citation ID 白名单 channel；现由 credibility_judge 渲染 bundle 时就地推导（渲染集 ≡ 白名单）
- `evidence_decisions`: 兼容报表 channel（图内无读者；原并列的 `citations` channel 已随 issue #35 删除）
- `structured_snapshots`: 运行期快照覆盖写（覆盖 structured_prefetch 的预取快照）
- `retrieval_diagnostics` / `timings_ms`

**实现位置**：
- 真实后端适配器：`src/agents/retrieval/agent.py` `real_retrieval`
- SearchAgent V12：`src/infra/search_agent_vendor/`（vendored 第三方子智能体）
- 落图闭包：`src/agents/assembly.py` `_parallel_retrieval_node`

**配置**：
- 生产运行时 `with_llm=False` + 候选直通（Evidence Judge 不独立注入，ADR-0027 / ADR-0029）

**失败降级**：
- 不兜底：检索失败或有任务但零证据信号 → 抛 `RetrievalFlowError`（作业级失败）
- 未注入 `retrieval_runtime` 时占位实现产空表

### 2.11 可信度判断 (credibility_judge)

**职责**：
- 质量闸门：每段至多一次 LLM 调用（仅当存在 RETRIEVAL_AUGMENTED 点且有可引用来源），对该段所有 EditPoint 逐点判 `rewrite_signal`（KEEP / REWRITE）
- 按 edit_class 分流：KEEP→KEEP、EDITORIAL→REWRITE 直接透传（judge 只裁决检索增强点），仅 RETRIEVAL_AUGMENTED 子集进 LLM（子集下标 remap 回原始 EditPoint 列表，issue #35）
- 对 RETRIEVAL_AUGMENTED 类评估检索证据质量（`citation_quality`: sufficient / insufficient / irrelevant）；段落级零可引用来源时强制 insufficient → KEEP、不调 LLM（issue #35）
- 算术核验结果（`arithmetic_errors`）为程序确定性重算结论，判定时视为确凿错误
- 可给出 `refined_rewrite_instruction`（精炼改写指令）
- 段落整体可信度评级（credible / doubtful / error）
- 引用 citation 仅许白名单内 ID（白名单由 `_render_citations` 渲染 bundle 时就地推导，渲染集 ≡ 白名单，issue #35）；prompt 构造式约束，无独立幻觉 ID 过滤器（原 warn-only 过滤器已随 issue #35 删除）

**输入**：
- `paragraph_list`、`paragraph_edit_points`、`ai_search_bundles`
- `document_summary`、`arithmetic_errors`（citation id 白名单不再经 channel，由渲染 bundle 就地推导）

**输出**：
- `credibility_judgments`: `{paragraph_id → ParagraphCredibilityJudgment}`
- `timings_ms`: 耗时

**Prompt 位置**：
- 主逻辑：`src/agents/credibility_judge/agent.py`（中文 prompt）
- LLM adapter：`src/infra/llm_adapters.py` `QwenCredibilityJudgeLlmClient`
- 契约：`src/planner_model.py` `ParagraphCredibilityJudgment` / `EditPointJudgment`

**失败降级**：
- 异常降级空映射

### 2.12 段落裁决 (judgment)

**职责**：
- 段落级非生成式裁决：把 credibility_judge 的逐 EditPoint KEEP/REWRITE 信号确定性聚合为一个段级裁决
- 任一 EditPoint 判 REWRITE 则本段改写，全部 KEEP 则保留原文
- 裁决类型映射：RETRIEVAL_AUGMENTED 且证据不足 / 无关 → `FACT_CORRECTION`；RETRIEVAL_AUGMENTED 且证据可用 → `EVIDENCE_ENHANCEMENT`；其余 → `EDITORIAL_REWRITE`（多信号并存取最强）
- 聚合逐点 `refined_rewrite_instruction` / `rewrite_reason` 为段级改写指令

**输入**：
- `paragraph_list`、`paragraph_edit_points`、`credibility_judgments`（#21 路径）
- `internal_claims` / `external_search_tasks` / `ai_search_bundles` / `structured_snapshots` / `session_context` / `query_time_range`（legacy 路径）

**输出**：
- `judgment_decisions`: `{paragraph_id → ParagraphJudgmentDecision}`
- `structured_snapshots`: 终选覆盖写
- `retrieval_diagnostics` / `timings_ms`

**实现位置**：
- 确定性裁决：`src/agents/judgment/paragraph.py` `_credibility_adjudication_decision`
- 入口：`src/agents/judgment/paragraph.py` `judge_paragraphs`
- 落图闭包：`src/agents/assembly.py` `_paragraph_judgment_node`

**双路径说明**：
- #21 拓扑（`credibility_judgments` 非空且覆盖该段）：走确定性裁决，不调 LLM。
- legacy hypothesis 路径（#21 channel 缺失）：保留旧的逐段 LLM 裁决（`QwenParagraphJudgmentLlmClient`）+ 证据归一化逻辑，服务非文档 API。
- judgment 不写 `argument_tree`（与旧五合一 judgment 的整树写回不同）。

**失败降级**：
- 不经 `_guarded`：段落级瞬时错误在 `judge_paragraphs` 内重试，耗尽后原样上抛（作业级失败，不发布空裁决）

### 2.13 重写 (rewrite)

**职责**：
- 对含至少一个 REWRITE 信号 EditPoint 的段落，一次性改写整个段落（而非逐 EditPoint 多次生成）
- 只处理 REWRITE 信号的 EditPoint；改写只动 `original_anchor` 锚定范围，其余原文严格保持
- 每段两次 LLM 调用：plan 阶段（产结构化改写计划 `RewriteMap`）→ write 阶段（吃 plan + 原文产终稿文本）
- 无任何输出边界校验门：plan-gate / write-gate 的结构校验（`_validate_rewrite_map` / `_validate_rewrite_text`）与 markdown 结构 lint 已随 issue #35 删除，约束全部前移为 plan prompt 的构造式指令
- plan prompt 按 `has_external_evidence` 构造：空 allowed set 时不产生任何「必须含 `[[source_id]]`」指令；write prompt 的 `_entry_view` 在 `bound_evidence_id` 为 None 时不序列化该 key（issue #35）
- plan 步骤接收真实 EditPoint 中文改写指令与锚点（经 `decision.metadata["edit_point_instructions"]` 注入 `build_plan_prompt`）
- 段落命中算术错误时，`decision.metadata["arithmetic_errors"]` 注入 plan prompt：涉及该处数值必须采用确定性重算后的正确值，`delta_fact` 必须等于该正确值
- 未改写段省略，hitl2 时逐字节复制原文

**输入**：
- `paragraph_edit_points`、`credibility_judgments`（edit_point 驱动路径）
- `judgment_decisions`（legacy hypothesis 驱动路径）
- `paragraph_list`、`argument_tree`、`ai_search_bundles`、`session_context`、`query_time_range`、`arithmetic_errors`

**输出**：
- `proposed_rewrites`: `{paragraph_id → 提议重写文本}`（仅被改写段）
- `rewrite_metadata` / `rewrite_diagnostics` / `timings_ms`
- `errors`（条件性）: 单段 LLM 失败记录

**Prompt 位置**：
- 主逻辑：`src/agents/rewrite/agent.py` `rewrite_paragraphs`
- Plan 阶段 prompt：`src/agents/rewrite/plan_prompt.py`（中文指令，产 `RewriteMapEnvelope`）
- Write 阶段 prompt：`src/agents/rewrite/write_prompt.py`（中文指令，机械执行 RewriteMap）
- LLM adapter：`src/infra/llm_adapters.py` `QwenParagraphRewriteLlmClient`

**RewriteMap 结构**（单条）：
- `original_span`: 被改的原句
- `defect`: 原句缺陷陈述
- `action`: 修订动作意图
- `evidence_kind`: 证据类型（external_citation / internal_arithmetic）
- `bound_evidence_id`: 绑定的引用来源 ID（internal_arithmetic 时为 "none" / null）
- `delta_fact`: 相对原文的新增事实（必须来自绑定证据的 snippet）
- `new_phrasing`: 替换该句的新措辞（external_citation 时含 `[[source_id]]` 标记）

**失败降级**：
- plan 产出空（honest_empty）/ provider 失败或空输出重试穷尽（plan / write 各有独立重试预算）→ 该段降级 KEEP（保留原文）
- 单段 LLM 异常 → 该段省略 + 记 `errors`，不杀全图
- rewrite 不写 `argument_tree`

### 2.14 人工确认终稿 (hitl2)

**职责**：
- 逐段让用户确认 / 编辑 / 驳回提议重写
- edit_point 级细粒度展示：原文锚点、改写类别、改写指令、planner 推理字段、改写后文本对比、关联 citations
- 拼装最终文档（确认 / 编辑段用新文本，驳回 / 未改写段逐字节复制原文）
- 不可跳过的人工确认关卡（有待决段落时必须人工决策）

**输入**：
- `original_paragraphs`: 只读原文段落表
- `proposed_rewrites`: 提议重写字典
- `paragraph_edit_points` / `credibility_judgments` / `ai_search_bundles`: 细粒度展示素材

**输出**：
- `final_document`: 最终文档 bytes

**实现位置**：
- 无 LLM prompt（纯人工交互）
- Gate 实现：`src/runtime/cli_gates.py` `CliHitl2Gate`（CLI 交互）
- Gate 实现：`src/runtime/gates.py` `InterruptHitl2Gate`（异步中断）
- 拼装逻辑：`src/agents/hitl2/agent.py` `assemble_final_document`（纯函数）

**失败降级**：
- `Hitl2GateError` 原样抛出（不降级，正确性问题立即中止）
- 其他异常：回退到原文 bytes 拼接（保护原文底线）

### 2.15 后处理 (post_process)

**职责**：
- hitl2 之后汇总各 stage 耗时（`timings_ms.total_ms`）与诊断指标

**输入 / 输出**：
- 读 `retrieval_diagnostics` / `timings_ms` / `rewrite_diagnostics`，写汇总后的同名 channel

**实现位置**：
- 落图闭包：`src/agents/assembly.py` `_post_process_node`（纯代码，无 LLM）

### 2.16 遗留路径（不在当前 MANIFEST 拓扑）

以下模块仍存在于代码库，但**不属于**当前 17-stage 文档流水线，仅服务两个非文档 API 路径：
- 旧五合一 judgment（`src/agents/judgment/agent.py` `judge_and_adjudicate`：LLM 裁决 + merge → impact → consistency 纯函数串联、整树写回 `argument_tree`）
- 旧 rewrite_loop（`src/agents/rewrite_loop/`）
- merge / impact / consistency 纯函数（`src/agents/merge.py` / `impact.py` / `consistency.py`）
- 旧 `retrieval` 节点及其遗留落图闭包 `_retrieval_node` / `_decision_apply_node` / `_rewrite_loop_node` 已随 issue #35 整体删除（MANIFEST 仅余 `parallel_retrieval`，其 stub 由 `_stub_retrieval` 担任）

旧 hypothesis-driven 架构的 `hypothesis_propose` 节点及其 LLM seam 已随重构整体移除；`Hypothesis` 数据结构保留为检索任务载体与遗留路径的域类型（见 `docs/STATE.md` §2.1）。

## 3. 触发章节修改的类型与条件

### 3.1 修改触发条件

一个段落会被提议修改，当且仅当同时满足：

**条件 1：planner 产出了非 KEEP 的编辑点**
- paragraph_planner 为该段产出至少一个 `edit_class` 为 EDITORIAL 或 RETRIEVAL_AUGMENTED 的 EditPoint

**条件 2：credibility_judge 给出 REWRITE 信号**
- credibility_judge 对该段至少一个 EditPoint 判 `rewrite_signal=REWRITE`
- 对 RETRIEVAL_AUGMENTED 类，REWRITE 信号伴随 `citation_quality` 评估（sufficient / insufficient / irrelevant）

**条件 3：rewrite 的 plan / write 两阶段产出有效**
- plan 阶段产出非空 RewriteMap（非 honest_empty）
- write 阶段产出非空文本（provider 失败 / 空输出重试未穷尽）
- 注：plan-gate / write-gate 的输出结构校验（漂移校验、markdown 结构 lint 等）已随 issue #35 删除，rewrite 无任何输出边界校验门，约束全部位于 plan prompt 的构造式指令层

### 3.2 修改类型分类

#### 3.2.1 基于编辑点类别

**编辑性改写（EDITORIAL → EDITORIAL_REWRITE）**
- 来源：planner 判断原文表述可改进，无需外部检索
- 触发：credibility_judge 反思后维持 REWRITE 信号
- 示例：句式理顺、层次调整、术语统一

**检索增强改写（RETRIEVAL_AUGMENTED → EVIDENCE_ENHANCEMENT / FACT_CORRECTION）**
- 来源：外部检索证据（WEB + Structured）
- 证据可用 → `EVIDENCE_ENHANCEMENT`（补充权威数据、更新过时信息）
- 证据不足 / 无关 → `FACT_CORRECTION`（纠正事实错误）
- RewriteMap 特征：`evidence_kind=external_citation`，`bound_evidence_id` 指向白名单内 citation

**内部算术改写（internal_arithmetic）**
- 来源：internal_arithmetic_check 的确定性核验结果（无需 LLM）
- 触发：planner 依据 `arithmetic_errors` 详情产出 EditPoint
- RewriteMap 特征：`evidence_kind=internal_arithmetic`，`bound_evidence_id=none`

#### 3.2.2 基于裁决类型（judgment 段级裁决）

- `FACT_CORRECTION`：事实修正（RETRIEVAL_AUGMENTED + 证据不足 / 无关）
- `EVIDENCE_ENHANCEMENT`：证据增强（RETRIEVAL_AUGMENTED + 证据可用）
- `EDITORIAL_REWRITE`：编辑性改写（其余 REWRITE 信号）
- 多个 REWRITE 信号并存时按 FACT_CORRECTION > EVIDENCE_ENHANCEMENT > EDITORIAL_REWRITE 取最强裁决

### 3.3 不触发修改的情况

以下情况段落保持原文不变：

**情况 1：planner 判 KEEP 或未产编辑点**
- 该段落所有 EditPoint 均为 KEEP 类
- 或 planner 异常降级空映射

**情况 2：credibility_judge 全部判 KEEP**
- 质量闸门否决 planner 的改写提议（如检索证据不足、planner 误判 EDITORIAL）

**情况 3：检索无结果**
- parallel_retrieval 未找到相关证据（此时 RETRIEVAL_AUGMENTED 类在 credibility_judge 处通常被判 KEEP）

**情况 4：rewrite 产出空或重试穷尽**
- plan 阶段返回 honest_empty（诚实空操作）
- provider 失败 / 空输出重试穷尽后降级 KEEP
- 单段 LLM 异常省略该段

**情况 5：hitl2 驳回**
- 用户在终稿确认时主动驳回该段的提议重写
- 该段回退到原文 bytes

### 3.4 修改流程决策树

```
段落输入
    │
    ↓
paragraph_planner（前置判断）
    │
    ├─→ 全部 EditPoint = KEEP？ ──YES──→ 保留原文
    │         │
    │        NO（含 EDITORIAL / RETRIEVAL_AUGMENTED）
    ↓
parallel_retrieval（仅 RETRIEVAL_AUGMENTED 类触发检索）
    │
    ↓
credibility_judge（逐 EditPoint 质量闸门）
    │
    ├─→ 全部 rewrite_signal = KEEP？ ──YES──→ 保留原文
    │         │
    │        NO（至少一个 REWRITE）
    ↓
judgment（确定性段级裁决：FACT_CORRECTION / EVIDENCE_ENHANCEMENT / EDITORIAL_REWRITE）
    │
    ↓
rewrite（整段一次改写，plan → write 两阶段）
    │
    ├─→ honest_empty / 重试穷尽？ ──YES──→ 保留原文
    │         │
    │        NO
    ↓
hitl2 人工确认（edit_point 级展示）
    │
    ├─→ 用户驳回？ ──YES──→ 保留原文
    ├─→ 用户编辑？ ──YES──→ 采用编辑文本
    │         │
    │        NO（用户确认）
    ↓
采用提议重写
```

## 4. 关键约束

### 4.1 数据约束

- **段落原子性**：一个论证节点不可跨段落（ADR-0001）
- **原文不可变**：`original_paragraphs` 只读，永不被 LLM 改写（ADR-0005）
- **字节忠实性**：未改写段落逐字节等于原文（端到端核心承诺）
- **锚点定位**：改写只动 `original_anchor` 锚定范围；planner 对锚点做原文包含检查（失配记 warning），rewrite 经 LLM 语义定位以容忍轻微复制差异（原 write-gate「未映射原文不得改动」校验已随 issue #35 删除，锚点约束现仅存于 prompt 指令层）

### 4.2 流程约束

- **单向流动**：当前 MANIFEST 为 17-stage 纯 DAG、无条件边；hitl1 受控打回为保留 seam、未接线（`docs/STATE.md` §1）
- **降级保护**：多数环节失败降级向前；parallel_retrieval / judgment 失败属作业级失败原样上抛，hitl2 的 `Hitl2GateError` 属正确性硬停原样上抛
- **人工把关**：hitl2 不可跳过，有待决段必须人工决策（ADR-0010）

### 4.3 质量约束

- **可操作性**：每个 EditPoint 必须带 `original_anchor` / `scope_description` 与改写或检索指令
- **证据绑定（prompt 指令层）**：每条 RewriteMap 的 `delta_fact` 必须来自 `bound_evidence_id` 的 snippet——构造式约束，无代码校验（原 plan-gate 校验已随 issue #35 删除）
- **引用一致（prompt 指令层）**：新措辞中的 `[[source_id]]` 必须等于该条的 `bound_evidence_id`——同上，构造式约束
- **ID 防幻觉**：prefetch / citation ID 白名单注入 prompt 作构造式约束（citation 白名单 = credibility_judge 渲染 bundle 就地推导的渲染集，渲染集 ≡ 白名单，issue #35）；下游 warn-only 幻觉 ID 过滤器已随 issue #35 全部删除（`id_validation.py` / credibility_judge 过滤器 / paragraph_planner scenario-ID 过滤器 / plan-gate / write-gate），无替代告警
- **Prompt 中文化**：所有 LLM prompt 使用中文（枚举标签 / 占位符除外），不包含 issue 编号、ADR 引用、commit hash 等执行任务临时信息
- **输入压缩**：各 LLM seam 只把「原文文本 + 检索 snippet + 运行背景」喂给 LLM，不回喂内部状态字段（见 `docs/STATE.md` §4）

## 5. 扩展阅读

- 术语表：`CONTEXT.md`
- 状态流向：`docs/STATE.md`
- 开发指南：`DEVELOPMENT.md`
- 架构决策：`docs/adr/`
- API 文档：`API.md`
- 测试指南：`TESTING.md`

# 状态树设计说明（STATE）

本文是**状态树**的唯一索引：把主智能体 state、子智能体局部接口约定（contract）、以及所有 LLM 可替换注入点（seam）的输入/输出，分层摊开，供各子智能体开发者横向对齐。
术语见 `CONTEXT.md`；架构决策见 `docs/adr/`；模块边界与组装见 `docs/DEVELOPMENT.md`。
本文只回答三件事：**每个字段从哪来**、**谁写谁读**、**哪些字段以什么形式进了 LLM**。

> 维护约定：字段增删或来源变更时，只改对应小节的表格，不要在多处重复描述同一字段——单一定义点、避免失同步。
> 字段名以 `src/domain.py` / `src/runtime/orchestrator.py` 为准；行号会随后续提交失同步，以代码实名为单一事实来源（SSoT）。

## 0. 来源标记图例

每个字段标注一个来源标签，全文档统一：

- `【用户】` 用户输入 / 运行入口注入（CLI / stdin / 文件，见 `src/runtime/run_real.py`）。
- `【代码】` 纯代码 stage 产出（确定性、无 LLM、无检索）。
- `【LLM】` LLM 经 `with_structured_output` 返回后，由 agent 纯函数生成写回。
- `【HITL】` 人工确认关卡（gate）产出（HITL-1 / HITL-2）。当前双路径并存：同步注入占位实现（stub）路径 + `interrupt` 中断驱动路径（`InterruptHitl1Gate` / `InterruptHitl2Gate`，`src/runtime/gates.py:46` / `src/runtime/gates.py:83`；注入 `AsyncPostgresSaver` 后图可暂停 + 跨进程续跑，`src/runtime/orchestrator.py:248`，见 ADR-0022）。
- `【依赖】` 注入依赖（`RealDeps` / `session_config`），非 state 业务字段。

## 1. 主智能体 state（`PipelineState`）

定义于 `src/runtime/orchestrator.py`，是一个 `TypedDict(total=False)`。
顶层字段是 **StateGraph channel**——带 reducer，子智能体不直接共享可变对象，而是写 channel、reducer 合并。
reducer 见 `runtime/orchestrator.py`（`merge_argument_tree` / `merge_paragraph_list` / `_merge_dict` / `_append_errors`）。

| 字段 | 类型 | reducer | 来源（创建者） | 谁读 | 证据 |
|---|---|---|---|---|---|
| `original_doc` | `bytes` | — | `【用户】` 入口注入 | partition | `runtime/orchestrator.py` invoke；`runtime/run_real.py` |
| `original_paragraphs` | `OriginalParagraphs` | — | `【代码】` partition 构造 | parse / hitl2（皆只读旁路；rewrite_loop 经 `paragraph_list.original_content` 取原文、不直读字节表） | `agents/assembly.py` parse+partition 闭包；`original_paragraphs.py` |
| `session_context` | `SessionContext`（`session_id` / `user_id` / `current_time: datetime` / `user_prompt`） | —（单写者，无冲突） | `【用户】` 入口注入（`runtime/run_real.py`，与 `original_doc` 同入 START） | retrieval / judgment / hypothesis_propose / rewrite_loop（全链只读，进 LLM 背景） | ADR-0017 |
| `query_time_range` | `TimeRange`（`start: date \| None` / `end: date \| None` / `rationale: str`） | —（单写者） | `【LLM】` parse+partition：agentkit 子图真实 LLM 识别文档时间范围（`agents/parser/deconstruct/nodes.py:135`），翻译进 `TimeRange`（`agents/parser/agent.py:106-118`）；识别失败 / 缺失回落 `DEFAULT_QUERY_TIME_RANGE`（`src/domain.py:238`） | retrieval / judgment / rewrite_loop | `agents/parser/agent.py`；`agents/parser/deconstruct/nodes.py` |
| `argument_tree` | `list[Argument]` | `merge_argument_tree`（按 `argument_id` upsert 整树） | `【代码】` partition 初始化 `[]`；`【LLM】` parse 建初始树；`【HITL】` hitl1 EDIT（merge/split/mark_no_op/reparent/set_type，检索前）；`【LLM】` judgment 整树写回（检索后唯一整树写者：读取 `citations` 判终态 + 按序调 merge/impact/consistency 纯函数） | parse→hitl1→hypothesis_propose→retrieval→judgment→rewrite_loop→hitl2 全程 | 写点见 §3 各子智能体；reducer `runtime/orchestrator.py` `merge_argument_tree` |
| `paragraph_list` | `list[ParagraphRecord]` | `merge_paragraph_list`（按 `paragraph_id` upsert、保持首见段序） | `【代码】` parse+partition 产（按 `OriginalParagraphs.paragraph_ids()` 规范段序、每段一条；`original_content` 取自该段 bytes 解码、`summary` 由 agentkit chunk 摘要按文本重叠映射、`argument_tree_ids` 由节点 anchor 重对齐归段）；`【HITL】` hitl1 EDIT 时同步 `argument_tree_ids` 写回（SKIP/ACCEPT/REPLAY 原样深拷） | hitl1 / hypothesis_propose / judgment / rewrite_loop / consistency / CLI 渲染 / checkpoint（皆经 `argument_id → ParagraphRecord` 反查取该段原文 + 摘要） | ADR-0025；写 `agents/parser/agent.py` + `agents/hitl1/agent.py`；reducer `runtime/orchestrator.py` `merge_paragraph_list` |
| `hypotheses` | `dict[str, list[Hypothesis]]` | `_merge_dict` | `【LLM】` hypothesis_propose（partial，候选假设列表，`status=pending`）；`【LLM】` judgment 依据引用判定后整写回（`pending`→终态 `supported/doubtful/refuted`） | judgment | 写 `agents/assembly.py` hypothesis_propose 闭包；judgment 闭包读后写回 |
| `grounding_snapshots` | `list[dict[str, object]]`（job-scoped `StructuredSnapshotResult` 序列化；`paragraph_id` / `redis_key` 留空——内存锚点、非逐段检索产物，故最终结果投影器不收入公开 DTO） | —（单写者，覆盖） | `【代码】` structured_prefetch（假说前确定性 program_context 预取，issue #15；复用 18 场景 Doris substrate；无 DB / 失败降级为 `[]`） | hypothesis_propose（注入六角度 prompt 锚点段 + `valid_grounding_ids` 过滤编造 id） | `agents/assembly.py` `_structured_prefetch_node`；`agents/hypothesis/structured_prefetch.py` |
| `prefetch_diagnostics` | `dict[str, Any]`（`plan_count` / `executed_count` / `succeeded_count` / `degraded` / `reason` / `errors`） | `_merge_dict` | `【代码】` structured_prefetch（同上） | `run_with_report` 出口（观测） | 同上 |
| `valid_prefetch_ids` | `frozenset[str]`（预取快照 `structured_result_id` 白名单） | —（单写者，覆盖） | `【代码】` structured_prefetch（由 `PrefetchOutcome.snapshots` 派生，issue #23） | paragraph_planner（注入 prompt 白名单防幻觉 ID） | `agents/assembly.py` `_structured_prefetch_node` |
| `structured_snapshots` | `list[dict[str, object]]`（`StructuredSnapshotResult` 序列化 dict） | —（覆盖，后写者赢） | `【代码】` structured_prefetch（预取快照，供 planner）；`【代码】` retrieval（运行期快照覆盖）；`【代码】` judgment（终选快照覆盖） | paragraph_planner（预取数据进 prompt）/ judgment（选 `structured_result_ids`） | `agents/assembly.py` `_structured_prefetch_node` / `_retrieval_node` / `_paragraph_judgment_node` |
| `document_summary` | `str`（150-250 字中文摘要，`DOCUMENT_SUMMARY_LENGTH_MIN/MAX`） | —（单写者，覆盖） | `【LLM】` document_summarize（issue #22；异常降级占位文本） | paragraph_planner / credibility_judge（文档语境进 prompt） | `agents/assembly.py` `_document_summarize_node`；`domain.py` 常量 |
| `arithmetic_errors` | `dict[str, dict[str, str]]`（`paragraph_id → 算术错误详情`，键集合 `status/expression/expected/observed/unit/reason`；仅含 INCONSISTENT 段，缺省为空即「未发现不一致」） | `_merge_dict` | `【代码】` internal_arithmetic_check（issue #29；确定性逐段核验、无 LLM，与 document_summarize 并发于 structured_prefetch 之后；异常降级空映射） | paragraph_planner（渲染真实错误详情进 prompt；缺失段渲染「无算术错误」） | `agents/assembly.py` `_internal_arithmetic_check_node`；`agents/verification/internal_arithmetic_check.py` |
| `paragraph_edit_points` | `dict[str, list[dict[str, Any]]]`（`paragraph_id → EditPoint` 列表，形状见 `planner_model.EditPoint`） | `_merge_dict` | `【LLM】` paragraph_planner（每段 1-5 个 EditPoint，KEEP/EDITORIAL/RETRIEVAL_AUGMENTED，issue #24；异常降级空映射） | parallel_retrieval（RETRIEVAL_AUGMENTED 派生检索任务）/ credibility_judge / rewrite / hitl2 | `agents/assembly.py` `_paragraph_planner_node`；`planner_model.py` |
| `valid_citation_ids` | `dict[str, frozenset[str]]`（`paragraph_id → citation ID 白名单`） | `_merge_dict` | `【代码】` retrieval（issue #25） | credibility_judge（注入 prompt 白名单防幻觉 ID） | `agents/assembly.py` `_retrieval_node` |
| `credibility_judgments` | `dict[str, dict[str, Any]]`（`paragraph_id → ParagraphCredibilityJudgment`，形状见 `planner_model`） | `_merge_dict` | `【LLM】` credibility_judge（质量闸门，逐 EditPoint 判 KEEP/REWRITE，issue #26；异常降级空映射） | rewrite（驱动 edit_point 级改写）/ hitl2（细粒度展示） | `agents/assembly.py` `_credibility_judge_node`；`planner_model.py` |
| `citations` | `dict[str, list[Source]]`（key 为 `argument_id`（真实路径 agentkit `node_001` 式、占位实现路径 `n-{pid}`）或 `hypothesis_id` 如 `h-...`，两套 id 不冲突） | `_merge_dict`（单写者无冲突） | `【代码】` retrieval（真实后端：vendored SearchAgent V12，ADR-0026；未注入 `retrieval_runtime` 时降级回占位实现、产空 citations） | judgment / rewrite_loop | ADR-0017；ADR-0026 |
| `proposed_rewrites` | `dict[str, str]`（`paragraph_id → 提议重写文本`，仅被改写段） | `_merge_dict`（单写者无冲突） | `【LLM】` rewrite_loop（逐段提议重写） | hitl2（确认 / 编辑 / 驳回后拼 `final_document`） | ADR-0017；写 `agents/assembly.py` rewrite_loop 闭包；读 `agents/hitl2/agent.py` `build_review` |
| `partition_retry_count` | `int` | —（单写者，覆盖） | `【代码】` hitl1 build 闭包（驳回重跑 +1；超限不 +1） | hitl1 自身（循环续传计数） | ADR-0017 |
| `hitl1_route` | `str`（`"continue"` / `"replay"`） | —（单写者，覆盖） | `【代码】` hitl1 build 闭包（据 `confirm_partition` 产 `Hitl1Outcome.route`） | hitl1 条件边 `_hitl1_route`（ADR-0017 受控驳回重跑边） | ADR-0017 |
| `final_document` | `bytes` | — | `【代码】` hitl2 拼装产出 | `run_with_report` 出口 | `agents/assembly.py` hitl2 闭包（降级处理时回退原文拼接）；`runtime/orchestrator.py` 出口 |
| `errors` | `list[str]` | `_append_errors` | `【代码】` `_guarded` 降级处理写入（任一被 guard 的 stage 异常）；`【代码】` hitl1 驳回重跑超限贴 `partition_retry_exhausted`（受控分支，`agents/assembly.py:537`）；`【代码】` rewrite_loop per-段 LLM 失败日志（`agents/assembly.py:740`） | `run_with_report` 出口 | `agents/assembly.py` `_log_error_patch` / `_hitl1_outcome_patch` / rewrite_loop 闭包；`runtime/orchestrator.py` 出口 |

**channel 五类**（理解路由的关键）：

- **整树 channel**（`argument_tree`）：多写者、带 `merge_argument_tree` reducer，按 `argument_id` 同 id 覆盖、新 id 追加。
  judgment（五合一节点）是检索之后的**唯一**整树写者——读取 `hypotheses` / `citations` partial 判终态、再按序调 merge/impact/consistency 纯函数后整树写回；无 `argument_credibility` partial channel（历史见 ADR-0017）。
  `argument_tree` 在 judgment 之后冻结——rewrite_loop 只读用于改写判定；hitl2 不碰 `argument_tree`（只读 `original_paragraphs` + `proposed_rewrites` 拼终稿）。
- **段落聚合根 channel**（`paragraph_list`，ADR-0025）：带 `merge_paragraph_list` reducer（按 `paragraph_id` upsert、保持首见段序）；写者=parse+partition（创建 / 驳回重跑整列表）+ hitl1（EDIT 同步 `argument_tree_ids` 写回、SKIP/ACCEPT/REPLAY 原样深拷；upsert reducer 保证多写者不重复不丢序）；多读者（hitl1 / hypothesis_propose / judgment / rewrite_loop / consistency / CLI / checkpoint，经 `argument_id → ParagraphRecord` 反查取该段 `original_content` + `summary`）。段落↔节点正向一对多关系（`argument_tree_ids`）归属于此，原句每段一份（取代 ADR-0005 决策 2 的节点级存原句）。
- **partial channel**（`hypotheses` / `citations` / `proposed_rewrites`）：单写者、读者 1-2 个。
  hypothesis_propose 产候选假设列表（`list[Hypothesis]`、`status=pending`，读者=judgment）、retrieval 产 citations（`list[Source]`，读者=judgment + rewrite_loop）、rewrite_loop 产 `proposed_rewrites`（`paragraph_id → 提议重写文本`，仅被改写段，读者=hitl2）。
  judgment 读取前两者判终态后整树写回 `argument_tree`、hitl2 读 `proposed_rewrites` 拼装 `final_document`。
  **partial 不塞整节点**——名字即内容：`hypotheses` 的 value 就是假设列表本身、`citations` 的 value 就是 `Source` 列表本身、`proposed_rewrites` 的 value 就是提议文本本身。
- **透传 channel**（`original_doc` / `original_paragraphs` / `session_context` / `query_time_range` / `final_document`）：单写者、无 reducer（`original_paragraphs` 多读者=parse / hitl2，仍无写冲突）；`errors` 单列——多写者（`_guarded` 各 stage 降级处理 + hitl1 超限受控分支 + rewrite_loop per-段失败）+ `_append_errors` 追加 reducer、读者=出口，属追加合并而非透传。
- **控制流 channel**（`partition_retry_count` / `hitl1_route`）：单写者=hitl1、覆盖式；前者循环续传计数、后者驱动条件边路由。**不进任何 LLM 输入**——为图层级驳回重跑控制态，非业务字段。

> `session_context` 以单一嵌套对象流转，**不污染顶层 channel**（不拆 `session_id` / `user_id` / ... 为顶层字段，ADR-0017）。
> `session_config`（`Orchestrator.run(..., session_config=)`）**不是 PipelineState 字段**：透传给 langgraph `RunnableConfig`（ADR-0017），当前内存态、不被业务节点消费。
> `hypotheses` channel 形状：propose 阶段写入的 `Hypothesis.status` 为 `pending`，由 judgment 依据引用判定后落终态（`supported` / `doubtful` / `refuted`）——见 ADR-0017。
> `final_document` 由 hitl2 拼装产出（历史见 ADR-0017）；终稿拼装幂等续跑入口为 `Orchestrator.resume_rewrite(resolved_rewrites, original_paragraphs)`。

### 1.1 `OriginalParagraphs`（`original_paragraphs` 字段的形状）

定义于 `src/original_paragraphs.py`，构造后冻结（`MappingProxyType` + tuple，无写方法）。
对外只暴露只读 API：`paragraph_ids()` / `get(pid)` / `has(pid)`。
`paragraph_id` 形如 `p0001`（零填充 4 位）；文本为 `bytes`。
**唯一写者是 partition**；parse / hitl2 只读旁路（rewrite_loop 经 `paragraph_list.original_content` 取原文、不直读字节表），**任何 prompt 都不整篇加载它**——段落原文每段一份存于 `paragraph_list.original_content`（ADR-0025），`Argument` 无原句 / `paragraph_id` 字段。

## 2. 论证树节点形状（`argument_tree` channel 的元素）

`Argument` 定义于 `src/domain.py`，是 `argument_tree` channel 的元素。
**字段级来源**是子智能体开发者沟通的核心——同一 argument 的不同字段由不同子智能体在不同 stage 写入，互不覆盖。
（`hypotheses` / `citations` partial channel 不以 `Argument` 为 value——见 §1，它们的 value 是 `list[Hypothesis]` / `list[Source]`。）
段落原文与段落↔节点归属**不在 `Argument` 上**——`Argument` 是纯推理结构（无 `paragraph_id` / `content`），原句每段一份存于段落聚合根 `ParagraphRecord`（见 §2.3 / ADR-0025）。

| 字段 | 类型 | 来源（写入者） | 进 LLM? | 证据 |
|---|---|---|---|---|
| `argument_id` | `str` | `【代码】` parse 生成：真实路径直接沿用 agentkit `node_id`（`node_001` 式，`agents/parser/deconstruct/state.py:47`；翻译 `agents/parser/agent.py:137`）；占位实现路径为 `n-{pid}`（`agents/assembly.py:277`）；HITL-1 合并/拆分可改 | 否 | `agents/parser/agent.py`；`agents/assembly.py` |
| `argument_type` | `ArgumentType` | `【LLM】` parse 提议；`【HITL】` hitl1 可 `SetTypeOp` | 是（parse 全量提议；judgment/hypothesis 只读 `argument_type.value` 进 prompt） | `agents/parser/contract.py`；`infra/llm_adapters.py` |
| `parent_id` | `str \| None` | `【代码】` parse 直接取 agentkit 节点 `parent_id`（`agents/parser/agent.py:139`）；`【HITL】` hitl1 `ReparentOp` | 否 | `agents/parser/agent.py` |
| `children_ids` | `list[str]` | `【代码】` `rebuild_children` 据 `parent_id` 重算（`src/tree_invariants.py:35`）；`validate_tree` 检出成环立即中止（`src/tree_invariants.py:74-89`） | 否 | `src/tree_invariants.py`；调用 `agents/parser/agent.py` |
| `argument_weight` | `int 0-100` | `【LLM】` parse 提议 → `【代码】` clamp 至 [0,100]（影子恒 0）；HITL-1 合并时按规则调 | 否 | `agents/parser/agent.py` |
| `status` | `ArgumentStatus` | `【LLM】` judgment 依据引用判定终判（`credible/doubtful/error`）；`【代码】` impact 判 `invalid` | 否（不进任何 LLM） | judgment `agents/judgment/agent.py`；impact `agents/impact.py`。**注**：当前流程（rewrite_loop + hitl2 终稿关卡）不写 `adopted`/`corrected`——hitl2 按段 / 文本工作、与 argument 状态解耦；`adopted`/`corrected`/`adopted_hypothesis_id` 等 domain 字段保留不删（minimizing domain churn，历史见 ADR-0011/0017） |
| `issue_tags` | `list[str]` | `【代码】` merge 追加 `conflict`；`【代码】` consistency 扫贴；`【代码】` impact 追加 `weakening`（三者经 judgment 串联调用） | 否 | `agents/merge.py`；`agents/consistency.py`；`agents/impact.py` |
| `candidate_hypotheses` | `list[Hypothesis]` | `【LLM】` hypothesis_propose 产 pending 假说；`【LLM】` judgment 依据引用判定落终态后经 merge 裁剪存活 | 否（propose 只把 `argument_type` + 段 `original_content` + `summary` 进 prompt；judgment 只把假说 `text` 进 prompt；rewrite_loop 只读用于改写判定、不回喂 `candidate_hypotheses` 给 LLM） | `agents/hypothesis/agent.py`；`agents/judgment/agent.py`；`agents/rewrite_loop/agent.py` |
| `merge_decision` | `MergeDecision \| None` | `【代码】` merge 12 格矩阵裁决；`【代码】` impact 复用 supported 假设激活（均经 judgment 串联调用） | 否 | `agents/merge.py`；`agents/impact.py` |
| `adopted_hypothesis_id` | `str \| None` | 当前流程无写入者（domain 字段保留不删，历史见 ADR-0011/0017） | 否 | `src/domain.py` |

### 2.1 `Hypothesis`（`candidate_hypotheses` 元素，`domain.py`）

| 字段 | 类型 | 来源 | 进 LLM? |
|---|---|---|---|
| `hypothesis_id` | `str` | `【代码】` hypothesis 派生（`blake2b(argument_id\|relation\|text\|idx)` → `h-{digest}`，幂等） | 否 |
| `text` | `str` | `【LLM】` hypothesis_propose 返回 | 是（judgment 依据引用判定阶段作为 `hypothesis.text` 进 prompt） |
| `relation` | `HypothesisRelation` | `【LLM】` hypothesis_propose 钉定（oppose/advance/expand） | 否 |
| `status` | `HypothesisStatus` | `【LLM】` hypothesis_propose 置 `pending`；`【LLM】` judgment 逐条依据引用判定落终态（supported/doubtful/refuted） | 否 |
| `confidence` | `float 0-1` | `【LLM】` hypothesis propose 返回（仅排序、不裁决） | 否 |

### 2.2 状态机（`ArgumentStatus` / `HypothesisStatus`）

`ArgumentStatus`（`domain.py`）：`unverified → pending_verification → (credible | doubtful | error) → adopted → corrected`；`invalid` 由 impact 对上层论点单独判定。
当前流程（rewrite_loop + hitl2 终稿关卡）按段落 / 文本工作、与 argument 的 `status` / `merge_decision` 解耦——`adopted` / `corrected` / `adopted_hypothesis_id` 不再被写（domain 字段保留不删，历史见 ADR-0011/0017）。
终稿拼装的幂等续跑入口为 `Orchestrator.resume_rewrite(resolved_rewrites, original_paragraphs)`（按段文本重推导，不依赖 `adopted_hypothesis_id`）。
`HypothesisStatus`（`domain.py`）：`pending → (supported | doubtful | refuted)`，与原文侧 `credible/doubtful/error` 对称。
`MergeAction`（`domain.py`）：`keep/replace/rewrite/supplement/conflict/freeze`（ADR-0006 12 格矩阵）。

### 2.3 `ParagraphRecord`（`paragraph_list` channel 的元素，`domain.py`）

`ParagraphRecord` 定义于 `src/domain.py`，是 `paragraph_list` channel 的元素——段落聚合根，正向拥有与论证节点的一对多关系（ADR-0025）。
按 `OriginalParagraphs.paragraph_ids()` 规范段序、每段一条，与字节表完全对齐。

| 字段 | 类型 | 来源（写入者） | 进 LLM? | 证据 |
|---|---|---|---|---|
| `paragraph_id` | `str` | `【代码】` parse 从 `OriginalParagraphs.paragraph_ids()` 对齐 | 否 | `agents/parser/agent.py` |
| `summary` | `str` | `【LLM】` parse：agentkit chunk 摘要按 chunk 文本↔字节级段落重叠映射（`agents/parser/agent.py:216-227`）；无映射则为空串——摘要单一定义点（无独立摘要 channel，见 ADR-0025） | 是（hypothesis / rewrite 进 prompt 的段落摘要） | `agents/parser/agent.py`；`infra/llm_adapters.py` |
| `original_content` | `str` | `【代码】` parse 取该段 `OriginalParagraphs.get(pid)` 解码文本（`surrogateescape`，每段唯一一份；**LLM 无权改写**） | 是（hypothesis / judgment / rewrite 进 prompt 的核心原文输入） | `agents/parser/agent.py`；`infra/llm_adapters.py` |
| `argument_tree_ids` | `list[str]` | `【代码】` parse 按节点 `text_anchor` 在字节级段落上重对齐归段（anchor 落空依次回落 chunk 文本 / 节点 content，仍落空归首段，`agents/parser/agent.py:179-214`）；无节点段为空列表 `[]`；HITL-1 `merge` / `split` / `mark_no_op` 同步维护 | 否 | `agents/parser/agent.py`；`agents/hitl1/agent.py` |

> **一致性自检（立即中止）**：`argument_tree` 中每个 `argument_id` 恰出现于一个段落的 `argument_tree_ids`、且 `argument_tree_ids` 中每个 id 都存在于 `argument_tree`，不符即立即中止（遵循「正确性立即中止、不降级处理」惯例，ADR-0025；`src/tree_invariants.py:116`）。
> 「同段才能合并」断言由 `argument_tree_ids` 归属判定。

## 3. 子智能体局部接口约定（按 stage）

子智能体分布在 `src/agents/<name>/`（parser / hitl1 / hypothesis / judgment / retrieval / rewrite_loop / hitl2）与 `src/agents/<name>.py`（merge / impact / consistency——均为纯函数、由 judgment 节点按序串联调用）。
每个子智能体只读 `PipelineState` 的若干字段、只写自己负责的 channel（见 §1）；**绝不跨模块直接调用**。
下表每个子智能体一节，列出输入（来自主 state 哪个字段）→ 输出（写回主 state 哪个字段）→ 是否调 LLM。

### 3.1 节点速查

| stage | 输入（主 state 字段） | 输出（写回主 state） | LLM? | 纯函数签名 / 证据 |
|---|---|---|---|---|
| parse+partition | `original_doc` | `original_paragraphs` / `argument_tree` / `query_time_range` / `paragraph_list` | **是**（agentkit 子图自建 LLM：建树 / 摘要 / 时间识别） | `parse(original_paragraphs, llm) -> ParseOutput` `agents/parser/agent.py:240` |
| hitl1 | `argument_tree` / `paragraph_list` / `partition_retry_count` | `argument_tree` / `paragraph_list` / `hitl1_route` / `partition_retry_count` | 否（人工确认关卡：同步占位实现 / `interrupt` 双路径） | `confirm_partition(argument_tree, paragraph_list, retry_count, gate) -> Hitl1Outcome` `agents/hitl1/agent.py:277` |
| hypothesis_propose | `argument_tree` / `paragraph_list` | `hypotheses` | **是** | `propose_hypotheses(argument_tree, paragraph_list, llm) -> dict[str, list[Hypothesis]]` `agents/hypothesis/agent.py:86` |
| retrieval | `argument_tree` / `hypotheses` / `query_time_range` / `session_context` / `paragraph_list` | `citations` | **是**（Structured Intent LLM 选择 Function Tool，`agents/retrieval/agent.py:150-154`；Evidence Judge 开启 + `evidence_output_mode="judged"`：三路检索+候选治理+Evidence Judge，产 citations + EvidenceDecision（v4 更新），ADR-0027/0029） | `retrieval(argument_tree, hypotheses, qtr, sc, paragraph_list) -> dict[str, list[Source]]` `agents/assembly.py`（占位实现）/ `agents/retrieval/agent.py:220` `real_retrieval`（真实） |
| judgment | `argument_tree` / `hypotheses` / `citations` / `paragraph_list` / `session_context` / `query_time_range` | `argument_tree`（整树写回） / `hypotheses`（终态化） | **是** | `judge_and_adjudicate(argument_tree, hypotheses, citations, paragraph_list, sc, qtr, llm) -> JudgmentOutcome` `agents/judgment/agent.py:113` |
| rewrite_loop | `argument_tree` / `citations` / `paragraph_list` / `session_context` / `query_time_range` | `proposed_rewrites`[, `errors`] | **是**（每个被改写段两次调用：draft + 引用自审 audit，见 §4） | `propose_rewrites(argument_tree, citations, paragraph_list, sc, qtr, llm) -> RewriteLoopOutcome` `agents/rewrite_loop/agent.py:82` |
| hitl2 | `original_paragraphs` / `proposed_rewrites` | `final_document` | 否（人工确认关卡：同步占位实现 / `interrupt` 双路径） | `confirm(original_paragraphs, proposed_rewrites, gate) -> Hitl2Confirmation` `agents/hitl2/agent.py:154` |

> **judgment 内部串联**（纯函数、逻辑不动）：`judge_and_adjudicate` 先 `llm.judge(...)` 取 per-argument / per-hypothesis 终态（按段聚合节点 + 段原文一次），构造局部 `argument_credibility` + 终态化 `hypotheses`，再按序调 `merge_with_partials` → `impact` → `consistency`（`consistency` 收 `paragraph_list`、按 `argument_tree_ids` 分组 + `original_content` 去重），整树写回 `argument_tree`（单写者，故无 `argument_credibility` partial channel）。
> merge/impact/consistency 均为确定性纯函数、无 LLM / 检索依赖，**不在拓扑中独立成 stage**——它们的串联编排统一集中于 judgment 节点（ADR-0017）。
> rewrite_loop 只读 `argument_tree`（改写判定）+ `paragraph_list`（按 `argument_tree_ids` 解析段内节点、取该段 `original_content`）用于 LLM 输入，**不写 `argument_tree`**（与 argument 状态解耦，失败信号落 `errors` channel + 段回退原文）。hitl2 只读 `original_paragraphs` + `proposed_rewrites`，拼装 `final_document`，亦不写 `argument_tree`。

### 3.2 各子智能体可改字段（一句话边界）

- **parse+partition**：partition 按 ATX 标题边界 + 空行切分产 `original_paragraphs`（只读原文表；字节级自检失败立即中止）+ 空树（纯代码）。
  parse 真实路径由 agentkit 解构子图建初始树（`parse_tree → segment → align → evaluate → post_process`，自建 DashScope LLM）：`argument_id` 沿用 agentkit `node_id`（`node_001` 式）、`parent_id` 直接取 agentkit 节点值、`children_ids` 由 `rebuild_children` 重算、`argument_weight` clamp（影子恒 0）、`status=unverified`。
  同点产 `paragraph_list`（每段一条：`original_content` 取自该段 bytes 解码；`summary` 由 agentkit chunk 摘要按文本重叠映射、无映射为空；`argument_tree_ids` 由节点 `text_anchor` 重对齐归段，无节点段为空列表）。
  `query_time_range` 由 agentkit 子图 LLM 识别、失败回落 `DEFAULT_QUERY_TIME_RANGE`。
  `is_substantive`（`agents/parser/contract.py:36`）在生产路径无调用方。
  占位实现路径：每段一个 `n-{pid}` background 影子节点（`agents/assembly.py:277`）。
- **hitl1**：人审结构编辑。可改 `argument_id` / `parent_id` / `children_ids` / `argument_type` / `argument_weight`；`merge` / `split` / `mark_no_op` 同步维护所属段 `argument_tree_ids`（ADR-0025），`reparent` / `set_type` 不动成员关系。「同段才能合并」由 `argument_tree_ids` 归属判定。
- **hypothesis_propose**：只产候选假设 `list[Hypothesis]`（`status=pending`）；覆盖范围 `evidence/sub_claim`。propose 不做依据引用判定、不读检索（ADR-0002 解法 A）。逐 argument 经 `argument_tree_ids` 反查该段 `original_content` + `summary` 喂 `propose`（不读 `Argument` 原文字段）。
- **judgment**：读取 `citations` 判 per-argument / per-hypothesis 终态。落 `status`（原文侧 `credible/doubtful/error`）+ `Hypothesis.status`（`pending`→终态）；经 merge/impact/consistency 串联写 `merge_decision` / `issue_tags` / 裁剪 `candidate_hypotheses` / 翻上层 `invalid`；覆盖范围 `main_claim/sub_claim/evidence`。不置 `adopted`。
- **retrieval citation 语义**：生产 SearchAgent 不做 Evidence Judge；Web/KB 合并、去重、排序后的非空候选直接包装为兼容型 `SUPPLEMENT` citation（该 relation 只是传输占位，不是判定），`map_citations` 丢弃内部 verdict 并映射为 `Source`。`state.citations` 的原文片段和溯源 locator 是 judgment 的证据输入；后端失败或零候选时仍允许为空（ADR-0029）。
- **rewrite_loop**：对被改写段（段内有 supported 假说 / 命中 citations）调 LLM 产提议重写文本，写 `proposed_rewrites`；未改写段省略；LLM 抛错段省略 + 记 `errors`、不杀全树。**不碰 `argument_tree`**（只读用于改写判定 + LLM 输入）。
- **hitl2**：逐段确认 / 编辑 / 驳回 `proposed_rewrites`，拼装 `final_document`（确认→提议文本、编辑→编辑文本、驳回 / 未改写→逐字节复制原文）。不可跳过的人工确认关卡，`Hitl2GateError` 原样抛出不降级处理；**不写 `argument_tree`**（按段 / 文本工作，与 argument 状态解耦）。

## 4. LLM 可替换注入点（seam）总表

LLM 调用点分布：

- **hypothesis / judgment / rewrite 三条 seam** 集中在 `src/infra/llm_adapters.py`（真实 adapter `Qwen*` + 离线 `Fake*` 双 adapter）。
- **parse** 的真实 LLM 在 agentkit 解构子图内自建（`config.make_llm` 自建 DashScope ChatOpenAI，含建树 / 摘要 / 时间识别多次调用）；注入的 `QwenParseLlmClient` 仅维持 `ParseFn` seam 形状、真实路径不参与（`agents/parser/agent.py`）。
- **retrieval** 启用 Structured Intent LLM（选择 Function Tool，`agents/retrieval/agent.py:150-154`，`structured_intent_llm_enabled=True`）；Evidence Judge 开启（`evidence_judge_llm_enabled=True` + `evidence_output_mode="judged"`，v4 更新，ADR-0027/0029）。
- **rewrite** 实际每个被改写段两次 LLM 调用：draft（结构化重写提议）+ 引用自审 audit（`src/infra/llm_adapters.py:738` 起，`QwenRewriteLlmClient` `src/infra/llm_adapters.py:758`）。
- merge / impact / consistency / hitl1 / hitl2 均**无 LLM**（纯函数 + 人工确认关卡）。

> **输入压缩硬性规则**：各 LLM seam **只把「原文文本 + 检索 snippet + 运行背景」喂给 LLM**，绝不回喂 `status` / `argument_weight` / `parent_id` / `children_ids` / `issue_tags` / `merge_decision` 等内部状态字段。
> parse 按段喂、不整篇 dump；hypothesis 注 `argument_type` + 该段 `original_content` + `summary`；judgment 注 `argument_type` + 段 `original_content`（按段聚合节点、每段原文一次）+ 假说 `text` + citation 片段 + `session_context` / `query_time_range` 背景；rewrite 注 `summary` + 段 `original_content` + 段内 `argument.argument_type` + 段内假说 `text` / `relation` + citation 片段 + 运行背景。
> hypothesis / judgment / rewrite 三 seam 的 contract schema 均为扁平 BaseModel（`_ProposalsEnvelope` / `JudgmentResult` / `RewriteDraftEnvelope`、无判别联合 `oneOf`），经 `with_structured_output` 绑定。

| # | stage | Protocol 方法（接口约定定义） | 进 LLM 的 state 字段 | 输入形式 | structured output 模型 | 写回字段 | 证据 |
|---|---|---|---|---|---|---|---|
| 1 | parse | `LlmClient.parse(paragraphs: list[ParagraphView]) -> ParseResult`（`agents/parser/contract.py:144`；注入 adapter 保留形状、真实路径不参与） | `original_paragraphs` 重建的全文（经 `to_markdown` 规整后落临时 `.md`，交 agentkit 子图切分） | agentkit 解构子图 `build_graph().invoke({"doc_path": ...})`：`parse_tree`（建树，内嵌 weight rubric）→ `segment` / `align`（切分对齐）→ `evaluate`（自适应参数 loop）→ `post_process`；另含摘要与 `query_time_range` 时间识别 LLM 调用（`agents/parser/deconstruct/nodes.py:135`） | agentkit 内部 state（`ArgumentationTree` / chunk 摘要 / `{start_time, end_time}`），由 `parse` 翻译为扁平 `Argument` / `ParagraphRecord` / `TimeRange` | `argument_tree` + `paragraph_list` + `query_time_range`（`argument_id`/`parent_id` 沿用 agentkit 值、`children_ids` 重算、weight clamp；`summary` / `argument_tree_ids` 按文本重叠 / anchor 重对齐；时间识别失败回落 `DEFAULT_QUERY_TIME_RANGE`） | `agents/parser/agent.py`；`agents/parser/deconstruct/` |
| 2 | hypothesis / propose | `HypothesisLlmClient.propose(argument, paragraph_summary, original_content) -> list[HypothesisProposal]`（`agents/hypothesis/contract.py:74`） | `argument.argument_type` + 该段 `original_content` + `summary`（经 `paragraph_list` 反查） | prompt 拼接：注入 `argument_type` + 段原文 + 段落摘要，要求 0..N 条可证伪假设，每条恰一种 relation | `_ProposalsEnvelope`（包 `list[HypothesisProposal]`：`text/relation/confidence`） | `hypotheses`（agent 生成 `Hypothesis`，写候选假设列表，`status=pending`） | `infra/llm_adapters.py` `QwenHypothesisLlmClient`；调用 `agents/hypothesis/agent.py` |
| 3 | judgment | `JudgmentLlmClient.judge(argument_tree, hypotheses, citations, paragraph_list, session_context, query_time_range) -> JudgmentResult`（`agents/judgment/contract.py`） | `argument.argument_type` + 段 `original_content`（覆盖范围内、按段聚合每段一次）+ 假说 `text` + `citations` 片段 + `session_context` / `query_time_range` 背景 | prompt 拼接：按段聚合节点 `[id \| type]` + 段原文一次 + 假说列表 + citation 片段 + 运行背景；LLM 一次产 per-argument / per-hypothesis 终态裁决 | `JudgmentResult`（扁平 envelope：`argument_verdicts` + `hypothesis_verdicts` 两 list，各 `{id, verdict}`） | `argument_tree`（agent 据返回生成 `ArgumentStatus` / `Hypothesis.status`，再调 merge/impact/consistency 整树写回） | `infra/llm_adapters.py` `QwenJudgmentLlmClient`；调用 `agents/judgment/agent.py` |
| 4 | rewrite_loop | `RewriteLlmClient.propose_rewrite(paragraph_id, paragraph_summary, original_content, arguments, citations, session_context, query_time_range, prev_paragraph_text) -> str \| None`（`agents/rewrite_loop/contract.py:84-94`） | `summary` + 段 `original_content` + 段内 `argument.argument_type` + 段内假说 `text` / `relation` + `citations` 片段 + `session_context` / `query_time_range` 背景 + 链式承接 `prev_paragraph_text`（上一段终稿真实文本，首段 `None`） | 两次 LLM 调用：① draft——prompt 拼接段落摘要 + 段原文 + 段内节点 / 假说 + citation 片段 + 运行背景 + 风格指南，产带 `[[source_id]]` 标记的重写文本；② 引用自审 audit——给重写段 + 检索素材池，产可机器判读的违规列表（`_build_rewrite_audit_prompt`，`infra/llm_adapters.py:738`），检出违规则 revise 一次 | `RewriteDraftEnvelope`（`rewritten_text: str`，空串=选择不提议，`agents/rewrite_loop/loop.py:44`）+ `AuditEnvelope`（`violations` 列表） | `proposed_rewrites`（agent 据 `paragraph_id` 入表，仅改写段） | `infra/llm_adapters.py:758` `QwenRewriteLlmClient`；编排 `agents/rewrite_loop/loop.py` `run_rewrite_full_loop`；调用 `agents/rewrite_loop/agent.py` |

## 5. 维护与扩展约定

- **新增 state 字段**：在 `PipelineState`（`runtime/orchestrator.py`）加键 + reducer（多写者必需），并在 §1 表格补一行，注明创建者 stage 与读者。
- **新增 argument 字段**：在 `Argument`（`domain.py`）加字段，在 §2 表格补一行，标注唯一写入者（**单写者优先**，避免字段级合并歧义）。
- **新增/变更 LLM seam**：在 §4 总表补一行，写清进 LLM 的 state 字段与输入形式；同步更新该子智能体接口约定的 `*LlmClient` Protocol。
- **本文不重复解释业务逻辑**：裁决矩阵、状态机迁移、回写分流等规则见对应 ADR 与 `domain.py` docstring，本文只给字段流向。

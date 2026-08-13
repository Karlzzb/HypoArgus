# 状态树设计说明（STATE）

本文是**状态树**的唯一索引：把主智能体 state、子智能体局部接口约定（contract）、以及所有 LLM 可替换注入点（seam）的输入/输出，分层摊开，供各子智能体开发者横向对齐。
术语见 `CONTEXT.md`；架构决策见 `docs/adr/`；整体架构见 `docs/ARCHITECTURE.md`。
本文只回答三件事：**每个字段从哪来**、**谁写谁读**、**哪些字段以什么形式进了 LLM**。

> 维护约定：字段增删或来源变更时，只改对应小节的表格，不要在多处重复描述同一字段——单一定义点、避免失同步。
> 字段名以 `src/domain.py` / `src/runtime/orchestrator.py` 为准；行号会随后续提交失同步，以代码实名为单一事实来源（SSoT）。

## 0. 来源标记图例

每个字段标注一个来源标签，全文档统一：

- `【用户】` 用户输入 / 运行入口注入（CLI / stdin / 文件，见 `src/runtime/run_real.py`）。
- `【代码】` 纯代码 stage 产出（确定性、无 LLM、无检索）。
- `【LLM】` LLM 经 `with_structured_output` 返回后，由 agent 纯函数生成写回。
- `【HITL】` 人工确认关卡（gate）产出（HITL-1 / HITL-2）。
  当前双路径并存：同步注入占位实现（stub）路径 + `interrupt` 中断驱动路径（`InterruptHitl1Gate` / `InterruptHitl2Gate`，`src/runtime/gates.py`；注入 `AsyncPostgresSaver` 后图可暂停 + 跨进程续跑，见 ADR-0022）。
- `【依赖】` 注入依赖（`RealDeps` / `session_config`），非 state 业务字段。

## 1. 主智能体 state（`PipelineState`）

定义于 `src/runtime/orchestrator.py`，是一个 `TypedDict(total=False)`。
顶层字段是 **StateGraph channel**——带 reducer，子智能体不直接共享可变对象，而是写 channel、reducer 合并。
reducer 见 `runtime/orchestrator.py`（`merge_argument_tree` / `merge_paragraph_list` / `_merge_dict` / `_append_errors`）。

当前拓扑（`agents/assembly.py` `MANIFEST`，17 stage 纯 DAG、无条件边）：

```
parse+partition → parse_tree → repair_anchors → hitl1
→ document_summarize → structured_prefetch → paragraph_planner
→ internal_arithmetic_check
→ batch_prepare → batch_validate → repair_task_anchors → parallel_retrieval
→ credibility_judge → judgment → rewrite → hitl2 → post_process → END
```

| 字段 | 类型 | reducer | 来源（创建者） | 谁读 | 证据 |
|---|---|---|---|---|---|
| `original_doc` | `bytes` | — | `【用户】` 入口注入 | parse+partition | `runtime/orchestrator.py` invoke；`runtime/run_real.py` |
| `original_paragraphs` | `OriginalParagraphs` | — | `【代码】` parse+partition 构造（字节级拼接自检，失败立即中止） | parse_tree / hitl2（皆只读旁路；rewrite 经 `paragraph_list.original_content` 取原文、不直读字节表） | `agents/assembly.py` `_parse_partition_node`；`original_paragraphs.py` |
| `session_context` | `SessionContext`（`session_id` / `user_id` / `current_time: datetime` / `user_prompt` / `program_context`） | —（单写者，无冲突） | `【用户】` 入口注入（`runtime/run_real.py`，与 `original_doc` 同入 START） | structured_prefetch（取 `program_context`）/ parallel_retrieval / judgment / rewrite（全链只读，进 LLM 背景） | ADR-0017 |
| `query_time_range` | `TimeRange`（`start: date \| None` / `end: date \| None` / `rationale: str`） | —（单写者） | `【LLM】` parse_tree：agentkit 子图真实 LLM 识别文档时间范围（`agents/parser/deconstruct/nodes.py`），翻译进 `TimeRange`（`agents/parser/agent.py`）；识别失败 / 缺失回落 `DEFAULT_QUERY_TIME_RANGE`（`src/domain.py`） | structured_prefetch / parallel_retrieval / judgment / rewrite | `agents/parser/agent.py`；`agents/parser/deconstruct/nodes.py` |
| `argument_tree` | `list[Argument]` | `merge_argument_tree`（按 `argument_id` upsert 整树） | `【LLM】` parse_tree 建初始树；`【代码】` repair_anchors 核验 canonical 段落绑定（唯一匹配修复 `paragraph_id`、贴 `alignment_status` / `alignment_confidence` / `claim_provenance`）；`【HITL】` hitl1 EDIT（merge/split/mark_no_op/reparent/set_type） | repair_anchors / hitl1 / paragraph_planner / batch_validate / repair_task_anchors / parallel_retrieval / rewrite | 写点见 §3 各子智能体；reducer `runtime/orchestrator.py` `merge_argument_tree` |
| `paragraph_list` | `list[ParagraphRecord]` | `merge_paragraph_list`（按 `paragraph_id` upsert、保持首见段序） | `【LLM】` parse_tree 产（按 `OriginalParagraphs.paragraph_ids()` 规范段序、每段一条；`original_content` 取自该段 bytes 解码、`summary` 由 agentkit chunk 摘要按文本重叠映射、`argument_tree_ids` 由节点 anchor 重对齐归段）；`【HITL】` hitl1 EDIT 时同步 `argument_tree_ids` 写回（SKIP/ACCEPT/REPLAY 原样深拷） | repair_anchors / hitl1 / document_summarize / internal_arithmetic_check / paragraph_planner / batch_validate / repair_task_anchors / parallel_retrieval / credibility_judge / judgment / rewrite | ADR-0025；写 `agents/parser/agent.py` + `agents/hitl1/agent.py`；reducer `runtime/orchestrator.py` `merge_paragraph_list` |
| `structured_snapshots` | `list[dict[str, object]]`（`StructuredSnapshotResult` 序列化 dict） | —（覆盖，后写者赢） | `【代码】` structured_prefetch（预取快照，供 planner）；`【代码】` parallel_retrieval（运行期快照覆盖）；`【代码】` judgment（终选快照覆盖） | paragraph_planner（预取数据进 prompt）/ judgment（选 `structured_result_ids`） | `agents/assembly.py` `_structured_prefetch_node` / `_parallel_retrieval_node` / `_paragraph_judgment_node` |
| `prefetch_diagnostics` | `dict[str, Any]`（`plan_count` / `executed_count` / `succeeded_count` / `degraded` / `reason` / `errors`） | `_merge_dict` | `【代码】` structured_prefetch | 出口观测 | 同上 |
| `valid_prefetch_ids` | `frozenset[str]`（预取快照 `structured_result_id` 白名单） | —（单写者，覆盖） | `【代码】` structured_prefetch（由 `PrefetchOutcome.snapshots` 派生，issue #23） | paragraph_planner（注入 prompt 白名单防幻觉 ID） | `agents/assembly.py` `_structured_prefetch_node` |
| `document_summary` | `str`（150-250 字中文摘要，`DOCUMENT_SUMMARY_LENGTH_MIN/MAX`） | —（单写者，覆盖） | `【LLM】` document_summarize（issue #22；异常降级占位文本） | structured_prefetch（LLM scenario 选择输入）/ paragraph_planner / credibility_judge（文档语境进 prompt） | `agents/assembly.py` `_document_summarize_node`；`domain.py` 常量 |
| `arithmetic_errors` | `dict[str, dict[str, str]]`（`paragraph_id → 算术错误详情`，键集合 `status/expression/expected/observed/unit/reason`；仅含 INCONSISTENT 段，缺省为空即「未发现不一致」） | `_merge_dict` | `【代码】` internal_arithmetic_check（issue #29 / #34；在 paragraph_planner 之后运行：主通道确定性裁决 planner 上报的疑似算术声明，关键词触发探测器保留为独立信号，均无 LLM；异常降级空映射） | credibility_judge / rewrite（渲染真实错误详情进 prompt / decision metadata；缺失段渲染「无算术错误」） | `agents/assembly.py` `_internal_arithmetic_check_node`；`agents/verification/internal_arithmetic_check.py` |
| `paragraph_edit_points` | `dict[str, list[dict[str, Any]]]`（`paragraph_id → EditPoint` 列表；EditPoint 为 `edit_class` 判别联合，KEEP 仅三字段不携带锚点，形状见 `planner_model`） | `_merge_dict` | `【LLM】` paragraph_planner（每段 1-5 个 EditPoint，KEEP/EDITORIAL/RETRIEVAL_AUGMENTED，issue #24 / #34；结构性段落豁免不产点；异常降级空映射） | parallel_retrieval（RETRIEVAL_AUGMENTED 派生检索任务）/ credibility_judge / rewrite / hitl2 | `agents/assembly.py` `_paragraph_planner_node`；`src/planner_model.py` |
| `paragraph_arithmetic_claims` | `dict[str, list[ArithmeticClaim]]`（`paragraph_id → 疑似算术声明`列表，仅含上报了声明的段；`ArithmeticClaim` 形状见 `planner_model`：分项 items、声称合计/占比、出处原文片段） | `_merge_dict` | `【LLM】` paragraph_planner（issue #34 算术权责倒置：LLM 只发现不裁决） | internal_arithmetic_check（确定性重算裁决） | `agents/assembly.py` `_paragraph_planner_node` / `_internal_arithmetic_check_node`；`src/planner_model.py` |
| `internal_claims` | `dict[str, list[Hypothesis]]`（内部断言任务表） | `_merge_dict` | `【代码】` batch_prepare 自 `hypotheses` 分流（**注意**：`hypotheses` 图内无写者、恒 `{}`，故当前拓扑内本表恒空；检索任务实际由 `paragraph_edit_points` 驱动）；`【代码】` parallel_retrieval 透传回写 | parallel_retrieval / judgment / rewrite（诊断） | `agents/assembly.py` `_batch_prepare_node` `_split_full_document_tasks` |
| `external_search_tasks` | `dict[str, list[Hypothesis]]`（外部检索任务表，`Hypothesis` 形状承载：`origin` / `paragraph_id` / `argument_id` / `source_claim` / `verification_query`） | `_merge_dict` | `【代码】` batch_prepare 分流（同上空表说明）；`【代码】` repair_task_anchors 唯一匹配修复 / 拒绝并贴 `UNREPAIRED_TASK_ANCHOR`；`【代码】` parallel_retrieval 透传回写 | batch_validate / repair_task_anchors / parallel_retrieval / judgment / rewrite（诊断） | `agents/assembly.py` `_batch_prepare_node` / `_repair_task_anchors_node` |
| `task_validation_errors` | `list[str]`（`UNKNOWN_PARAGRAPH_ID:` / `UNKNOWN_ARGUMENT_ID:` / `CROSS_PARAGRAPH_ARGUMENT:` / `UNREPAIRED_TASK_ANCHOR:` 前缀条目） | —（覆盖，后写者赢） | `【代码】` batch_prepare 置空 / batch_validate 校验贴错 / repair_task_anchors 追加终拒 | batch_validate / repair_task_anchors | `agents/assembly.py` `_batch_validate_node` / `_repair_task_anchors_node` |
| `ai_search_bundles` | `dict[str, AISearchEvidenceBundle]`（检索证据包） | `_merge_dict` | `【代码】` parallel_retrieval（真实后端：vendored SearchAgent V12，ADR-0026；未注入 `retrieval_runtime` 时降级回占位实现、产空表） | credibility_judge / judgment / rewrite / hitl2 | `agents/assembly.py` `_parallel_retrieval_node`；ADR-0029 |
| `citations`（已删除，issue #35） | — | — | 原 `【代码】` parallel_retrieval 兼容报表 channel；删除后 citation 事实源 = `ai_search_bundles` 就地推导（result_projector 经 `_direct_ai_search_sources`），见 ADR-0029 附记 | — | — |
| `evidence_decisions` | `dict[str, EvidenceDecision]` | `_merge_dict` | `【代码】` parallel_retrieval（兼容报表 channel、图内无读者；原并列的 `citations` channel 已随 issue #35 删除） | （图内无读者） | `agents/assembly.py` `_parallel_retrieval_outcome_patch` |
| `valid_citation_ids`（已删除，issue #35） | — | — | 原 `【代码】` parallel_retrieval 按段 citation id 白名单 channel（issue #25 引入）；删除后白名单由 credibility_judge 经 `_render_citations` 渲染 bundle 时就地推导（渲染集 ≡ 白名单，单一命名空间），见 ADR-0029 附记 | — | — |
| `retrieval_diagnostics` | `dict[str, Any]` | `_merge_dict` | `【代码】` batch_prepare / batch_validate / repair_task_anchors / parallel_retrieval / judgment / post_process 逐段累计 | judgment / rewrite / post_process / 出口观测 | `agents/assembly.py` 各节点 |
| `timings_ms` | `dict[str, Any]`（各 stage 耗时毫秒） | `_merge_dict` | `【代码】` 全部计时 stage（partition / parse_tree / structured_prefetch / document_summarize / internal_arithmetic_check / paragraph_planner / parallel_retrieval / credibility_judge / judgment / rewrite） | post_process（汇总 `total_ms`） | `agents/assembly.py` 各节点 |
| `credibility_judgments` | `dict[str, dict[str, Any]]`（`paragraph_id → ParagraphCredibilityJudgment`，形状见 `planner_model`） | `_merge_dict` | `【LLM】` credibility_judge（质量闸门，逐 EditPoint 判 KEEP/REWRITE，issue #26；异常降级空映射） | rewrite（驱动 edit_point 级改写）/ hitl2（细粒度展示） | `agents/assembly.py` `_credibility_judge_node`；`src/planner_model.py` |
| `judgment_decisions` | `dict[str, ParagraphJudgmentDecision]`（`paragraph_id → 段级裁决`，形状见 `domain.ParagraphJudgmentDecision`） | `_merge_dict` | `【LLM】` judgment（逐段非生成裁决：读 `internal_claims` / `external_search_tasks` / `ai_search_bundles` / `structured_snapshots` 判段终态；**不整树写回 `argument_tree`**） | rewrite（按裁决驱动改写） | `agents/assembly.py` `_paragraph_judgment_node`；`agents/judgment/paragraph.py` `judge_paragraphs` |
| `proposed_rewrites` | `dict[str, str]`（`paragraph_id → 提议重写文本`，仅被改写段） | `_merge_dict`（单写者无冲突） | `【LLM】` rewrite（逐段提议重写；issue #37 起文本由 plan LLM 的 `new_phrasing` 融合生成、确定性 applier 区间拼接） | hitl2（确认 / 编辑 / 驳回后拼 `final_document`） | 写 `agents/assembly.py` `_rewrite_node`；读 `agents/hitl2/agent.py` |
| `rewrite_metadata` | `dict[str, Any]` | `_merge_dict` | `【LLM】` rewrite（改写元数据） | `api_layer` 结果投影 / 出口观测 | `agents/assembly.py` `_rewrite_node` |
| `approved_rewrite_maps` | `dict[str, Any]`（`paragraph_id → RewriteMap.model_dump(mode="json")`，仅批准 map 的段；校验拒绝记录随 `rewrite_diagnostics` 的 `validation_rejection_samples` 落 trace） | `_merge_dict` | `【代码】` rewrite（plan 输出经契约硬校验 + span 命中校验批准后落 channel，issue #37 可观测性） | trace 回放 / `scripts/trace_report.py` 离线复核 | `agents/assembly.py` `_rewrite_node` |
| `rewrite_diagnostics` | `dict[str, Any]`（覆盖率 / 重试与降级 KEEP 计数 / LLM 调用 / 状态一致性指标） | `_merge_dict` | `【代码】` rewrite / post_process | `run_with_report` 出口（`RunResult.rewrite_diagnostics`） | `agents/assembly.py` `_rewrite_node` / `_post_process_node`；`runtime/orchestrator.py` 出口 |
| `partition_retry_count` | `int` | —（单写者，覆盖） | `【代码】` hitl1 build 闭包（驳回重跑 +1；超限不 +1） | hitl1 自身（循环续传计数） | ADR-0017 |
| `hitl1_route` | `str`（`"continue"` / `"replay"`） | —（单写者，覆盖） | `【代码】` hitl1 build 闭包（据 `confirm_partition` 产 `Hitl1Outcome.route`） | **当前拓扑无消费者**：MANIFEST 无任何 `route` 条目，`_hitl1_route` 条件路由保留未引用、打回边未接线（ADR-0017 受控打回的设计 seam，现状为纯 DAG） | `agents/assembly.py` `_hitl1_outcome_patch` / `_hitl1_route` |
| `final_document` | `bytes` | — | `【代码】` hitl2 拼装产出 | `run_with_report` 出口 | `agents/assembly.py` hitl2 闭包（降级处理时回退原文拼接）；`runtime/orchestrator.py` 出口 |
| `errors` | `list[str]` | `_append_errors` | `【代码】` `_guarded` 降级处理写入（任一被 guard 的 stage 异常）；`【代码】` hitl1 驳回重跑超限贴 `partition_retry_exhausted`（受控分支）；`【代码】` repair_anchors 贴 `ANCHOR_UNRESOLVED:`；`【代码】` rewrite per-段 LLM 失败日志 | `run_with_report` 出口 | `agents/assembly.py` `_log_error_patch` / `_hitl1_outcome_patch` / `_repair_anchors_node` / `_rewrite_node`；`runtime/orchestrator.py` 出口 |

**channel 五类**（理解路由的关键）：

- **整树 channel**（`argument_tree`）：多写者、带 `merge_argument_tree` reducer，按 `argument_id` 同 id 覆盖、新 id 追加。
  写者 = parse_tree（建树）/ repair_anchors（绑定修复）/ hitl1（人审编辑）三者；hitl1 之后冻结——下游 paragraph_planner / parallel_retrieval / rewrite 只读。
  judgment **不再整树写回**：它逐段产 `judgment_decisions`（段级裁决 channel），与 `argument_tree` 解耦；hitl2 亦不碰 `argument_tree`（只读 `original_paragraphs` + `proposed_rewrites` 拼终稿）。
- **段落聚合根 channel**（`paragraph_list`，ADR-0025）：带 `merge_paragraph_list` reducer（按 `paragraph_id` upsert、保持首见段序）；写者 = parse_tree（创建）+ hitl1（EDIT 同步 `argument_tree_ids` 写回、SKIP/ACCEPT/REPLAY 原样深拷）；多读者（repair_anchors / document_summarize / internal_arithmetic_check / paragraph_planner / credibility_judge / judgment / rewrite 等，经 `argument_id → ParagraphRecord` 反查取该段 `original_content` + `summary`）。
  段落↔节点正向一对多关系（`argument_tree_ids`）归属于此，原句每段一份（取代 ADR-0005 决策 2 的节点级存原句）。
- **partial channel**（`internal_claims` / `external_search_tasks` / `ai_search_bundles` / `evidence_decisions` / `paragraph_edit_points` / `credibility_judgments` / `judgment_decisions` / `proposed_rewrites` / `arithmetic_errors` / `rewrite_metadata` / `approved_rewrite_maps` / `rewrite_diagnostics` / `retrieval_diagnostics` / `timings_ms` / `prefetch_diagnostics`）：`_merge_dict` 按 key 并集、单写者（或互斥 key 的多写者）、读者 1-3 个。
  **partial 不塞整节点**——名字即内容：`ai_search_bundles` 的 value 就是证据包本身、`judgment_decisions` 的 value 就是段级裁决本身、`proposed_rewrites` 的 value 就是提议文本本身。
- **透传 channel**（`original_doc` / `original_paragraphs` / `session_context` / `query_time_range` / `document_summary` / `structured_snapshots` / `valid_prefetch_ids` / `task_validation_errors` / `final_document`）：单写者（或后写者赢的覆盖语义）、无 reducer；`errors` 单列——多写者（`_guarded` 各 stage 降级处理 + hitl1 超限受控分支 + repair_anchors 绑定失败 + rewrite per-段失败）+ `_append_errors` 追加 reducer、读者=出口，属追加合并而非透传。
- **控制流 channel**（`partition_retry_count` / `hitl1_route`）：单写者 = hitl1、覆盖式；前者循环续传计数、后者为 ADR-0017 条件边路由 seam 的载体。
  **不进任何 LLM 输入**——为图层级驳回重跑控制态，非业务字段。
  注意当前 MANIFEST 未接打回边（见 `hitl1_route` 行）。

> `session_context` 以单一嵌套对象流转，**不污染顶层 channel**（不拆 `session_id` / `user_id` / ... 为顶层字段，ADR-0017）；`program_context` 随 `session_context` 内嵌流转（顶层 `program_context` 声明为遗留字段，见下）。
> `session_config`（`Orchestrator.run(..., session_config=)`）**不是 PipelineState 字段**：透传给 langgraph `RunnableConfig`（ADR-0017），当前内存态、不被业务节点消费。
> `final_document` 由 hitl2 拼装产出（历史见 ADR-0017）；终稿拼装幂等续跑入口为 `Orchestrator.resume_rewrite(resolved_rewrites, original_paragraphs)`。

**遗留声明 channel**（仍在 `PipelineState` 中声明，但当前全文拓扑**无任何写者**；原读写它们的三个遗留落图闭包 `_decision_apply_node` / `_retrieval_node` / `_rewrite_loop_node` 已随 issue #35 整体删除，channel 声明保留以维持 `PipelineState` 形状与非文档 API 路径的域类型引用，非本图事实）：
`program_context`（顶层）、`hypotheses`、`search_rewrite_decisions`、`hypothesis_generation_diagnostics`、`rewrite_eligibilities`、`rewrite_eligibility_summary`、`rewrite_recovery_attempted` / `rewrite_recovery_hypothesis_ids` / `rewrite_recovery_decision_count` / `rewrite_recovery_supported_count`、`recovery_candidate_count` / `recovery_raw_citation_record_count` / `recovery_accepted_citation_count` / `recovery_supported_decision_count`。
其中 `hypotheses` 被 batch_prepare / parallel_retrieval 兜底分支**读取**——图内恒为 `{}`（见 `internal_claims` 行）。

### 1.1 `OriginalParagraphs`（`original_paragraphs` 字段的形状）

定义于 `src/original_paragraphs.py`，构造后冻结（`MappingProxyType` + tuple，无写方法）。
对外只暴露只读 API：`paragraph_ids()` / `get(pid)` / `has(pid)`。
`paragraph_id` 形如 `p0001`（零填充 4 位）；文本为 `bytes`。
**唯一写者是 parse+partition**；parse_tree / hitl2 只读旁路（rewrite 经 `paragraph_list.original_content` 取原文、不直读字节表），**任何 prompt 都不整篇加载它**——段落原文每段一份存于 `paragraph_list.original_content`（ADR-0025）。

## 2. 论证树节点形状（`argument_tree` channel 的元素）

`Argument` 定义于 `src/domain.py`，是 `argument_tree` channel 的元素。
**字段级来源**是子智能体开发者沟通的核心——同一 argument 的不同字段由不同子智能体在不同 stage 写入，互不覆盖。
段落原文与段落↔节点归属**不依赖 `Argument` 存储**——原句每段一份存于段落聚合根 `ParagraphRecord.original_content`（见 §2.3 / ADR-0025）；`Argument` 携带 canonical `paragraph_id` + 可定位的 `source_anchor`，与 `ParagraphRecord.argument_tree_ids` 反向索引保持一致（一个节点不可跨段）。

| 字段 | 类型 | 来源（写入者） | 进 LLM? | 证据 |
|---|---|---|---|---|
| `argument_id` | `str` | `【代码】` parse_tree 生成：真实路径直接沿用 agentkit `node_id`（`node_001` 式，`agents/parser/deconstruct/state.py`；翻译 `agents/parser/agent.py`）；占位实现路径为 `n-{pid}`；HITL-1 合并/拆分可改 | 否 | `agents/parser/agent.py`；`agents/assembly.py` |
| `paragraph_id` | `str` | `【代码】` parse_tree 按 anchor 重对齐归段；`【代码】` repair_anchors 唯一匹配修复缺失绑定；`【HITL】` hitl1 merge/split 维护 | 否 | `agents/parser/agent.py`；`agents/assembly.py` `_repair_anchors_node` |
| `source_anchor` / `source_text` | `str` | `【LLM】` parse_tree 提议（可在原段落定位的逐字锚点 / 锚点文本） | 否 | `agents/parser/agent.py` |
| `alignment_status` / `alignment_confidence` / `claim_provenance` | `AlignmentStatus` / `float 0-1` / `ClaimProvenance` | `【代码】` repair_anchors 核验锚点落段后贴标（锚点命中 → `EXACT_ANCHOR` / `1.0` / `VERBATIM`） | 否 | `agents/assembly.py` `_repair_anchors_node`；`src/domain.py` |
| `argument_type` | `ArgumentType` | `【LLM】` parse_tree 提议；`【HITL】` hitl1 可 `SetTypeOp` | 是（parse_tree 全量提议；paragraph_planner 经 `arguments_summary` 摘要进 prompt） | `agents/parser/contract.py`；`agents/paragraph_planner/contract.py` |
| `parent_id` | `str \| None` | `【代码】` parse_tree 直接取 agentkit 节点 `parent_id`；`【HITL】` hitl1 `ReparentOp` | 否 | `agents/parser/agent.py` |
| `children_ids` | `list[str]` | `【代码】` `rebuild_children` 据 `parent_id` 重算（`src/tree_invariants.py`）；`validate_tree` 检出成环立即中止 | 否 | `src/tree_invariants.py`；调用 `agents/parser/agent.py` |
| `argument_weight` | `int 0-100` | `【LLM】` parse_tree 提议 → `【代码】` clamp 至 [0,100]（影子恒 0）；HITL-1 合并时按规则调 | 否 | `agents/parser/agent.py` |
| `content` | `str \| None` | `【LLM】` parse_tree 提议（节点级推理文本，非整段原文） | 否（段原文经 `ParagraphRecord.original_content` 进 prompt） | `agents/parser/agent.py`；`src/domain.py` |
| `status` | `ArgumentStatus` | 当前全文拓扑**无写入者**（仅遗留五合一 judgment 路径 `agents/judgment/agent.py` 写 `credible/doubtful/error`，服务非文档 API；impact 判 `invalid` 同属该路径）；parse_tree 置 `unverified` | 否（不进任何 LLM） | `agents/judgment/agent.py`（遗留）；`src/domain.py`。**注**：`adopted`/`corrected` 无人写——hitl2 按段 / 文本工作、与 argument 状态解耦；domain 字段保留不删（minimizing domain churn，历史见 ADR-0011/0017） |
| `issue_tags` | `list[str]` | 当前全文拓扑**无写入者**（仅遗留五合一 judgment 路径的 merge/consistency/impact 纯函数贴标） | 否 | `agents/merge.py`；`agents/consistency.py`；`agents/impact.py`（均为遗留路径） |
| `candidate_hypotheses` | `list[Hypothesis]` | 当前全文拓扑**无写入者**（hypothesis_propose 节点已随 #28 移除；仅遗留五合一 judgment 路径裁剪维护） | 否 | `src/domain.py`（字段保留） |
| `merge_decision` | `MergeDecision \| None` | 当前全文拓扑**无写入者**（仅遗留五合一 judgment 路径的 merge 12 格矩阵裁决 / impact 复用激活） | 否 | `agents/merge.py`；`agents/impact.py`（均为遗留路径） |
| `adopted_hypothesis_id` | `str \| None` | 当前流程无写入者（domain 字段保留不删，历史见 ADR-0011/0017） | 否 | `src/domain.py` |

### 2.1 `Hypothesis`（检索任务 / 内部断言的载体形状，`domain.py`）

`Hypothesis` 原为 hypothesis_propose 的候选假设形状；#28 后 hypothesis_propose 节点移除，本形状**复用为检索任务载体**——`internal_claims` / `external_search_tasks` 两个 partial channel 的 value 元素（经 batch_prepare 分流、repair_task_anchors 修复），以及遗留非文档 API 路径的候选假设。

| 字段 | 类型 | 来源 | 进 LLM? |
|---|---|---|---|
| `hypothesis_id` | `str` | `【代码】` 派生（`blake2b(...)` → `h-{digest}`，幂等） | 否 |
| `argument_id` / `paragraph_id` | `str` | `【代码】` 任务绑定的节点 / 段落锚点（batch_validate 校验、repair_task_anchors 唯一匹配修复） | 否 |
| `text` | `str` | `【LLM】` 提议返回 | 是（judgment 段级裁决作为断言文本进 prompt） |
| `relation` | `HypothesisRelation` | `【LLM】` 提议钉定（oppose/advance/expand） | 否 |
| `status` | `HypothesisStatus` | 提议置 `pending`；当前全文拓扑无终态化写者（遗留五合一 judgment 路径落 `supported/doubtful/refuted`） | 否 |
| `confidence` | `float 0-1` | `【LLM】` 提议返回（仅排序、不裁决） | 否 |
| `origin` / `verification_route` / `source_claim` / `verification_query` / `web_query` 等任务字段 | 见 `domain.Hypothesis` | `【代码】` / `【LLM】` 任务生成与分流（`HypothesisOrigin.PARAGRAPH` 任务免于节点锚点校验） | 部分（检索查询经 parallel_retrieval 进检索后端） |

### 2.2 状态机（`ArgumentStatus` / `HypothesisStatus`）

`ArgumentStatus`（`domain.py`）：`unverified → pending_verification → (credible | doubtful | error) → adopted → corrected`；`invalid` 由 impact 对上层论点单独判定。
当前全文拓扑（judgment 段级裁决 + rewrite + hitl2 终稿关卡）按段落 / 文本工作，**不写 `Argument.status`**——上述迁移仅存在于遗留五合一 judgment 路径（非文档 API）；`adopted` / `corrected` / `adopted_hypothesis_id` 不被写（domain 字段保留不删，历史见 ADR-0011/0017）。
终稿拼装的幂等续跑入口为 `Orchestrator.resume_rewrite(resolved_rewrites, original_paragraphs)`（按段文本重推导，不依赖 `adopted_hypothesis_id`）。
`HypothesisStatus`（`domain.py`）：`pending → (supported | doubtful | refuted)`，全文拓扑内无终态化写者（同上，遗留路径专用）。
`MergeAction`（`domain.py`）：`keep/replace/rewrite/supplement/conflict/freeze`（ADR-0006 12 格矩阵，遗留路径专用）。

### 2.3 `ParagraphRecord`（`paragraph_list` channel 的元素，`domain.py`）

`ParagraphRecord` 定义于 `src/domain.py`，是 `paragraph_list` channel 的元素——段落聚合根，正向拥有与论证节点的一对多关系（ADR-0025）。
按 `OriginalParagraphs.paragraph_ids()` 规范段序、每段一条，与字节表完全对齐。

| 字段 | 类型 | 来源（写入者） | 进 LLM? | 证据 |
|---|---|---|---|---|
| `paragraph_id` | `str` | `【代码】` parse_tree 从 `OriginalParagraphs.paragraph_ids()` 对齐 | 否 | `agents/parser/agent.py` |
| `summary` | `str` | `【LLM】` parse_tree：agentkit chunk 摘要按 chunk 文本↔字节级段落重叠映射（`agents/parser/agent.py`）；无映射则为空串——摘要单一定义点（无独立摘要 channel，见 ADR-0025） | 是（rewrite 等进 prompt 的段落摘要） | `agents/parser/agent.py` |
| `original_content` | `str` | `【代码】` parse_tree 取该段 `OriginalParagraphs.get(pid)` 解码文本（`surrogateescape`，每段唯一一份；**LLM 无权改写**） | 是（document_summarize / paragraph_planner / credibility_judge / judgment / rewrite 进 prompt 的核心原文输入） | `agents/parser/agent.py` |
| `role` | `ParagraphRole` | `【LLM】` parse_tree 提议（缺省 `UNKNOWN`） | 否 | `agents/parser/agent.py`；`src/domain.py` |
| `argument_tree_ids` | `list[str]` | `【代码】` parse_tree 按节点 `text_anchor` 在字节级段落上重对齐归段（anchor 落空依次回落 chunk 文本 / 节点 content，仍落空归首段）；无节点段为空列表 `[]`；HITL-1 `merge` / `split` / `mark_no_op` 同步维护 | 否 | `agents/parser/agent.py`；`agents/hitl1/agent.py` |

> **一致性自检（立即中止）**：`argument_tree` 中每个 `argument_id` 恰出现于一个段落的 `argument_tree_ids`、且 `argument_tree_ids` 中每个 id 都存在于 `argument_tree`，不符即立即中止（遵循「正确性立即中止、不降级处理」惯例，ADR-0025；`src/tree_invariants.py`）。
> 「同段才能合并」断言由 `argument_tree_ids` 归属判定。

## 3. 子智能体局部接口约定（按 stage）

子智能体分布在 `src/agents/<name>/`（parser / hitl1 / prefetch / document_summarize / verification / paragraph_planner / retrieval / credibility_judge / judgment / rewrite / hitl2）与 `src/agents/<name>.py`（merge / impact / consistency——均为纯函数，**仅遗留五合一 judgment 路径调用**，不在全文拓扑中）。
每个子智能体只读 `PipelineState` 的若干字段、只写自己负责的 channel（见 §1）；**绝不跨模块直接调用**。
下表每个子智能体一节，列出输入（来自主 state 哪个字段）→ 输出（写回主 state 哪个字段）→ 是否调 LLM。
各 stage 的落图闭包（含 `_guarded` 降级兜底）集中于 `src/agents/assembly.py`。
**例外**：parallel_retrieval 与 judgment 不经 `_guarded`——检索 / 裁决失败是作业级失败，原样上抛（parallel_retrieval 包装为 `RetrievalFlowError`；judgment 失败自 `judge_paragraphs` 未包装上抛）。
hitl2 的 `Hitl2GateError` 同样原样上抛不兜底。

### 3.1 节点速查

| stage | 输入（主 state 字段） | 输出（写回主 state） | LLM? | 纯函数签名 / 证据 |
|---|---|---|---|---|
| parse+partition | `original_doc` | `original_paragraphs` / `timings_ms` | 否（纯切分 + 字节级拼接自检） | `agents/assembly.py` `_parse_partition_node` |
| parse_tree | `original_paragraphs` | `argument_tree` / `query_time_range` / `paragraph_list` / `timings_ms` | **是**（agentkit 子图自建 LLM：建树 / 摘要 / 时间识别） | `parse(original_paragraphs, llm) -> ParseOutput` `agents/parser/agent.py`；落图 `_parse_tree_node` |
| repair_anchors | `paragraph_list` / `argument_tree` | `argument_tree`[, `errors`] | 否（唯一匹配修复 + 锚点核验贴标） | `agents/assembly.py` `_repair_anchors_node` |
| hitl1 | `argument_tree` / `paragraph_list` / `partition_retry_count` | `argument_tree` / `paragraph_list` / `hitl1_route` / `partition_retry_count`[, `errors`] | 否（人工确认关卡：同步占位实现 / `interrupt` 双路径） | `confirm_partition(argument_tree, paragraph_list, retry_count, gate) -> Hitl1Outcome` `agents/hitl1/agent.py` |
| structured_prefetch | `session_context`（含 `program_context`）/ `query_time_range` / `document_summary` | `structured_snapshots` / `prefetch_diagnostics` / `valid_prefetch_ids` / `timings_ms` | **是**（注入 selector LLM 时按 `document_summary` 从 18 场景选 3-5 个；未注入/失败降级规则式 3 场景，无 client / 失败降级 `[]`） | `StructuredPrefetchSelector(client, scenario_selector_llm).select()` `agents/prefetch/structured_prefetch.py`；落图 `_structured_prefetch_node` |
| document_summarize | `paragraph_list` | `document_summary` / `timings_ms` | **是** | `summarize_document(..., llm_client)` `agents/document_summarize/agent.py`；落图 `_document_summarize_node` |
| internal_arithmetic_check | `paragraph_list` / `paragraph_arithmetic_claims` | `arithmetic_errors` / `timings_ms` | 否（确定性裁决疑似算术声明 + 关键词探测器） | `check_internal_arithmetic(...)` `agents/verification/internal_arithmetic_check.py`；落图 `_internal_arithmetic_check_node` |
| paragraph_planner | `paragraph_list` / `argument_tree` / `document_summary` / `structured_snapshots` / `valid_prefetch_ids` | `paragraph_edit_points` / `paragraph_arithmetic_claims` / `timings_ms` | **是** | `plan_paragraphs(..., llm_client)` `agents/paragraph_planner/agent.py`；落图 `_paragraph_planner_node` |
| batch_prepare | `hypotheses`（图内恒空，见 §1）/ `retrieval_diagnostics` | `internal_claims` / `external_search_tasks` / `task_validation_errors` / `retrieval_diagnostics` | 否 | `agents/assembly.py` `_batch_prepare_node` `_split_full_document_tasks` |
| batch_validate | `argument_tree` / `paragraph_list` / `external_search_tasks` / `retrieval_diagnostics` | `task_validation_errors` / `retrieval_diagnostics` | 否（记录非法绑定，不静默丢弃） | `agents/assembly.py` `_batch_validate_node` |
| repair_task_anchors | `argument_tree` / `paragraph_list` / `task_validation_errors` / `external_search_tasks` / `retrieval_diagnostics` | `external_search_tasks` / `task_validation_errors` / `retrieval_diagnostics` | 否（唯一匹配修复、其余终拒） | `agents/assembly.py` `_repair_task_anchors_node` |
| parallel_retrieval | `internal_claims` / `external_search_tasks` / `query_time_range` / `session_context` / `paragraph_list` / `paragraph_edit_points` / `argument_tree` | `internal_claims` / `external_search_tasks` / `ai_search_bundles` / `evidence_decisions` / `structured_snapshots` / `retrieval_diagnostics` / `timings_ms` | **是**（真实后端 vendored SearchAgent V12，ADR-0026；生产 `with_llm=False` + 候选直通，ADR-0029；web 来源仅经确定性安全黑名单过滤直通、无 AI 打分 / 策展，issue #35；失败不兜底、抛 `RetrievalFlowError`） | `real_retrieval` `agents/retrieval/agent.py`；落图 `_parallel_retrieval_node` |
| credibility_judge | `paragraph_list` / `paragraph_edit_points` / `ai_search_bundles` / `document_summary` / `arithmetic_errors` | `credibility_judgments` / `timings_ms` | **是**（仅 RETRIEVAL_AUGMENTED 子集进 LLM，KEEP / EDITORIAL 透传；citation id 白名单经 `_render_citations` 从 bundle 就地推导，渲染集 ≡ 白名单，issue #35） | `judge_credibility(..., llm_client)` `agents/credibility_judge/agent.py`；落图 `_credibility_judge_node` |
| judgment | `paragraph_list` / `internal_claims` / `external_search_tasks` / `ai_search_bundles` / `structured_snapshots` / `session_context` / `query_time_range` / `retrieval_diagnostics` | `judgment_decisions` / `structured_snapshots`（终选覆盖）/ `retrieval_diagnostics` / `timings_ms` | **是**（逐段非生成裁决，每段一次调用；不写 `argument_tree`） | `judge_paragraphs(..., llm)` `agents/judgment/paragraph.py`；落图 `_paragraph_judgment_node` |
| rewrite | `judgment_decisions` / `paragraph_list` / `argument_tree` / `ai_search_bundles` / `session_context` / `query_time_range` / `paragraph_edit_points` / `credibility_judgments` / `retrieval_diagnostics` / `arithmetic_errors` | `proposed_rewrites` / `rewrite_metadata` / `approved_rewrite_maps` / `rewrite_diagnostics` / `timings_ms`[, `errors`] | **是**（每个被改写段 plan 一次 LLM 调用产 `RewriteMap`，经契约硬校验 + span 命中校验后由确定性 applier 区间拼接；write LLM 已随 issue #37 下线，见 §4） | `rewrite_paragraphs(..., llm)` `agents/rewrite/agent.py`；落图 `_rewrite_node` |
| hitl2 | `original_paragraphs` / `proposed_rewrites` / `paragraph_edit_points` / `credibility_judgments` / `ai_search_bundles` | `final_document` | 否（人工确认关卡：同步占位实现 / `interrupt` 双路径；`Hitl2GateError` 原样上抛） | `confirm(original_paragraphs, proposed_rewrites, gate) -> Hitl2Confirmation` `agents/hitl2/agent.py` |
| post_process | `retrieval_diagnostics` / `timings_ms` / `rewrite_diagnostics` | `retrieval_diagnostics` / `rewrite_diagnostics` / `timings_ms`（汇总 `total_ms`） | 否 | `agents/assembly.py` `_post_process_node` |

> judgment 节点为**逐段聚合裁决**：`judge_paragraphs` 按段把 `internal_claims` / `external_search_tasks` / `ai_search_bundles` / `structured_snapshots` 聚成一次 `judge_paragraph` LLM 调用，产 `ParagraphJudgmentDecision` 写入 `judgment_decisions` channel，并终选 `structured_snapshots` 覆盖回写。
> 与遗留五合一 judgment（`agents/judgment/agent.py` `judge_and_adjudicate`：LLM 裁决 + merge → impact → consistency 纯函数串联、整树写回 `argument_tree`）不同——后者不在 MANIFEST 中，仅服务非文档 API；merge/impact/consistency 亦只经该路径触达。
> rewrite 只读 `argument_tree`（改写上下文）+ `paragraph_list`（取该段 `original_content` / `summary`）用于 LLM 输入，**不写 `argument_tree`**（与 argument 状态解耦，失败信号落 `errors` channel + 段回退原文）。
> hitl2 只读 `original_paragraphs` + `proposed_rewrites`，拼装 `final_document`，亦不写 `argument_tree`。

### 3.2 各子智能体可改字段（一句话边界）

- **parse+partition**：按 ATX 标题边界 + 空行切分产 `original_paragraphs`（字节级拼接自检失败立即中止，纯代码）。
- **parse_tree**：真实路径由 agentkit 解构子图建初始树（`parse_tree → segment → align → evaluate → post_process`，自建 DashScope LLM）：`argument_id` 沿用 agentkit `node_id`、`parent_id` 直接取 agentkit 节点值、`children_ids` 由 `rebuild_children` 重算、`argument_weight` clamp（影子恒 0）、`status=unverified`。
  同点产 `paragraph_list`（每段一条：`original_content` 取自该段 bytes 解码；`summary` 由 agentkit chunk 摘要按文本重叠映射、无映射为空；`argument_tree_ids` 由节点锚点重对齐归段，无节点段为空列表）。
  `query_time_range` 由 agentkit 子图 LLM 识别、失败回落 `DEFAULT_QUERY_TIME_RANGE`。
  占位实现路径：每段一个 `n-{pid}` background 影子节点。
- **repair_anchors**：核验每节点 canonical `paragraph_id` 绑定；缺失且 `source_anchor` 唯一命中某段时修复，否则贴 `ANCHOR_UNRESOLVED:` 至 `errors`；锚点命中段原文的节点贴 `EXACT_ANCHOR / 1.0 / VERBATIM` 标。
- **hitl1**：人审结构编辑。
  可改 `argument_id` / `parent_id` / `children_ids` / `argument_type` / `argument_weight`；`merge` / `split` / `mark_no_op` 同步维护所属段 `argument_tree_ids`（ADR-0025），`reparent` / `set_type` 不动成员关系。
  「同段才能合并」由 `argument_tree_ids` 归属判定。
- **structured_prefetch**：检索前确定性预取（复用 Doris substrate 场景），产 `structured_snapshots` + `valid_prefetch_ids` 白名单 + `prefetch_diagnostics`；无 DB client / 失败降级为空。
- **document_summarize**：拼接段全文产 150-250 字 `document_summary`；异常降级占位文本。
- **internal_arithmetic_check**：在 paragraph_planner 之后运行（算术权责倒置）：确定性裁决 planner 上报的疑似算术声明（主通道），关键词触发探测器保留为独立信号（均无 LLM）；仅 INCONSISTENT 段入 `arithmetic_errors`，供 credibility_judge / rewrite 渲染。
- **paragraph_planner**：逐段产 1-5 个 `EditPoint`（`edit_class` 判别联合：KEEP 仅三字段、EDITORIAL/RETRIEVAL_AUGMENTED 各有必填载荷/推理字段）；结构性段落豁免不产点；附带上报疑似算术声明（只发现不裁决）；`valid_prefetch_ids` 白名单注入 prompt 作构造式约束（原 scenario-ID warn-only 过滤器已随 issue #35 删除）；异常降级空映射。
- **batch_prepare / batch_validate / repair_task_anchors**：检索任务表的物化 → 校验 → 锚点修复三段纯代码管道；不静默丢弃任务（先修复、终拒贴 `UNREPAIRED_TASK_ANCHOR:`）。
- **parallel_retrieval**：对外部检索任务执行 WEB + Structured 检索（真实后端 SearchAgent V12；未注入 `retrieval_runtime` 时占位实现产空表）；web 来源仅经确定性安全黑名单过滤后直通发布（无 AI 打分 / 策展，issue #35，见 ADR-0029 附记），丢弃理由落盘 bundle `metadata["web_source_filter"]["dropped_sources"]`；写证据包 `ai_search_bundles` + 兼容报表 `evidence_decisions` + 运行期 `structured_snapshots` 覆盖（原 `citations` / `valid_citation_ids` channel 已随 issue #35 删除，citation 事实源 = bundle 就地推导）。
  检索失败 / 有任务但零证据信号 → 抛 `RetrievalFlowError`（作业级失败，不兜底）。
- **credibility_judge**：质量闸门，逐段逐 EditPoint 判 KEEP/REWRITE；仅 RETRIEVAL_AUGMENTED 子集进 LLM（KEEP→KEEP、EDITORIAL→REWRITE 透传，issue #35），`citation_id` 白名单 = `_render_citations` 渲染集（结构性恒等，prompt 构造式约束、无独立过滤器——原 warn-only 过滤器已随 issue #35 删除；段落级零可引用来源强制 insufficient→KEEP）；异常降级空映射。
- **judgment**：逐段非生成裁决（聚合任务 + 证据包 + 结构化快照一次调用），产 `judgment_decisions` + 终选 `structured_snapshots` 覆盖；**不写 `argument_tree`**。
- **rewrite**：对被裁决非 KEEP 段（或命中 edit_point 级 REWRITE 的段）经 plan LLM 产结构化 `RewriteMap`、代码硬校验后由确定性 applier 区间拼接产提议重写文本（issue #37：write LLM 已下线），写 `proposed_rewrites` + `rewrite_metadata` + `approved_rewrite_maps` + `rewrite_diagnostics`；未改写段省略；LLM 抛错段省略 + 记 `errors`、不杀全图。
  **不碰 `argument_tree`**。
- **hitl2**：逐段确认 / 编辑 / 驳回 `proposed_rewrites`，拼装 `final_document`（确认→提议文本、编辑→编辑文本、驳回 / 未改写→逐字节复制原文）；细粒度展示读 `paragraph_edit_points` / `credibility_judgments` / `ai_search_bundles`。
  不可跳过的人工确认关卡，`Hitl2GateError` 原样抛出不降级处理；**不写 `argument_tree`**。
- **post_process**：汇总 `timings_ms.total_ms` 与诊断出口。

## 4. LLM 可替换注入点（seam）总表

LLM 调用点分布：

- **planner 链路五条 seam**（document_summarize / paragraph_planner / credibility_judge / judgment / rewrite）的真实 adapter 集中在 `src/infra/llm_adapters.py`（`QwenDocumentSummarizeLlmClient` / `QwenParagraphPlannerLlmClient` / `QwenCredibilityJudgeLlmClient` / `QwenParagraphJudgmentLlmClient` / `QwenParagraphRewriteLlmClient`），各子包 `contract.py` 定义 Protocol + 离线 Fake 桩。
- **parse_tree** 的真实 LLM 在 agentkit 解构子图内自建（`config.make_llm` 自建 DashScope ChatOpenAI，含建树 / 摘要 / 时间识别多次调用）；注入的 `QwenParseLlmClient` 仅维持 `ParseFn` seam 形状、真实路径不参与（`agents/parser/agent.py`）。
- **parallel_retrieval** 的真实后端为 vendored SearchAgent V12（Structured Intent LLM 选择 Function Tool）；生产配置 `with_llm=False` + 候选直通（Evidence Judge 不独立注入，ADR-0027/0029）。
- **rewrite** 每个被改写段一次 plan LLM 调用（issue #37：write LLM 已下线）：`plan_rewrite` 产结构化改写计划 `RewriteMap` → 模型层契约硬校验（`external_citation` 必须绑定、`[[id]]` 标记==绑定）+ 代码级 span 命中校验（字面命中/唯一/不重叠），违规原因回喂 plan 重试、耗尽降 KEEP → 批准的 map 由确定性 applier（`agents/rewrite/applier.py`）区间拼接执行，内联断言（未覆盖区域 diff 为空、表格/标题标记平衡、`**` 奇偶守恒）失败降 KEEP；honest_empty→KEEP 保留。批准 map 落 `approved_rewrite_maps` channel 供 trace 回放。
- parse+partition / repair_anchors / structured_prefetch / internal_arithmetic_check / batch_* / repair_task_anchors / hitl1 / hitl2 / post_process 均**无 LLM**（纯函数 + 人工确认关卡）。
- **遗留 seam**（不在全文拓扑）：五合一 judgment 的 `JudgmentLlmClient`（`QwenJudgmentLlmClient`）与 rewrite_loop 的 `propose_rewrite` 系列（`QwenRewriteLlmClient`）仅存于非文档 API 路径；hypothesis_propose seam 已随 #28 整体移除（`agents/hypothesis/agent.py` 删除，无 `QwenHypothesisLlmClient`）。

> **输入压缩硬性规则**：各 LLM seam **只把「原文文本 + 检索 snippet + 运行背景」喂给 LLM**，绝不回喂 `status` / `argument_weight` / `parent_id` / `children_ids` / `issue_tags` / `merge_decision` 等内部状态字段。
> parse_tree 按段喂、不整篇 dump；document_summarize 喂拼接全文一次；paragraph_planner 注段 `original_content` + `arguments_summary` + `document_summary` + 预取数据呈现 + `arithmetic_errors` + `valid_prefetch_ids` 白名单；credibility_judge 注段 `original_content` + 段 RETRIEVAL_AUGMENTED EditPoint 子集 + 检索片段 + 本地推导 citation id 白名单（渲染集 ≡ 白名单，issue #35）+ `document_summary`；judgment 注段记录 + 段聚合任务（`internal_claims` / `external_search_tasks`）+ 证据包 + 结构化快照 + `session_context` / `query_time_range` 背景；rewrite 注段 `original_content` / `summary` + 段裁决 + 证据包 + 运行背景。
> 各 seam 的 structured output 均为扁平 BaseModel / TypedDict（无判别联合 `oneOf`），经 `with_structured_output` 绑定。

| # | stage | Protocol 方法（接口约定定义） | 进 LLM 的 state 字段 | 输入形式 | structured output 模型 | 写回字段 | 证据 |
|---|---|---|---|---|---|---|---|
| 1 | parse_tree | `LlmClient.parse(paragraphs: list[ParagraphView]) -> ParseResult`（`agents/parser/contract.py`；注入 adapter 保留形状、真实路径不参与） | `original_paragraphs` 重建的全文（经 `to_markdown` 规整后落临时 `.md`，交 agentkit 子图切分） | agentkit 解构子图 `build_graph().invoke({"doc_path": ...})`：`parse_tree`（建树，内嵌 weight rubric）→ `segment` / `align`（切分对齐）→ `evaluate`（自适应参数 loop）→ `post_process`；另含摘要与 `query_time_range` 时间识别 LLM 调用（`agents/parser/deconstruct/nodes.py`） | agentkit 内部 state（`ArgumentationTree` / chunk 摘要 / `{start_time, end_time}`），由 `parse` 翻译为扁平 `Argument` / `ParagraphRecord` / `TimeRange` | `argument_tree` + `paragraph_list` + `query_time_range`（`argument_id`/`parent_id` 沿用 agentkit 值、`children_ids` 重算、weight clamp；`summary` / `argument_tree_ids` 按文本重叠 / anchor 重对齐；时间识别失败回落 `DEFAULT_QUERY_TIME_RANGE`） | `agents/parser/agent.py`；`agents/parser/deconstruct/` |
| 2 | document_summarize | `DocumentSummarizeLlmClient.__call__(document_text, min_length, max_length) -> str`（`agents/document_summarize/contract.py`） | `paragraph_list` 拼接的完整文档文本 | prompt 拼接：全文 + 字数上下限（150-250 字中文） | `_DocumentSummaryEnvelope` | `document_summary` | `infra/llm_adapters.py` `QwenDocumentSummarizeLlmClient`；调用 `agents/document_summarize/agent.py` |
| 3 | paragraph_planner | `ParagraphPlannerLlmClient.__call__(paragraph_id, paragraph_text, arguments_summary, document_summary, prefetch_data, arithmetic_errors, valid_prefetch_ids, max_edit_points) -> list[EditPoint]`（`agents/paragraph_planner/contract.py`） | 段 `original_content` + 段内 argument 摘要 + `document_summary` + `structured_snapshots` 呈现 + `arithmetic_errors` 详情 + `valid_prefetch_ids` 白名单 | 逐段 prompt：段原文 + 节点摘要 + 文档摘要 + 预取数据 + 算术错误，要求 1-5 个 EditPoint（KEEP/EDITORIAL/RETRIEVAL_AUGMENTED），引用预取数据仅许白名单 id | `_ParagraphPlanEnvelope` / `_PlannerEditPointRow` → `planner_model.EditPoint` | `paragraph_edit_points` | `infra/llm_adapters.py` `QwenParagraphPlannerLlmClient`；调用 `agents/paragraph_planner/agent.py` |
| 4 | parallel_retrieval | vendored SearchAgent V12 runtime（Structured Intent LLM 选择 Function Tool；生产 `with_llm=False`，ADR-0029） | 检索查询（`external_search_tasks` / `paragraph_edit_points` 派生）+ `session_context` / `query_time_range` 背景 | Structured Intent → Function Tool 三路检索 + 确定性安全黑名单过滤 + 候选直通包装（无 AI 打分 / 策展，issue #35） | 检索 runtime 内部模型 → `AISearchEvidenceBundle` / `Source` / `EvidenceDecision` | `ai_search_bundles` + `evidence_decisions` + `structured_snapshots`（原 `citations` / `valid_citation_ids` channel 已删，issue #35） | `agents/retrieval/agent.py`；ADR-0026/0027/0029 及附记 |
| 5 | credibility_judge | `CredibilityJudgeLlmClient.__call__(paragraph_id, paragraph_text, edit_points, citations_text, valid_citation_ids, document_summary, arithmetic_errors) -> ParagraphCredibilityJudgment`（`agents/credibility_judge/contract.py`；`valid_citation_ids` 为 agent 层 `_render_citations` 从 bundle 就地推导的渲染集白名单，issue #35） | 段 `original_content` + 段 RETRIEVAL_AUGMENTED EditPoint 子集 + 检索片段呈现 + 本地推导 citation id 白名单 + `document_summary` + `arithmetic_errors` | 逐段 prompt：段原文 + EditPoint + 检索素材，逐 EditPoint 判 KEEP/REWRITE + 段整体可信度评级；引用 citation 仅许白名单 id（渲染集 ≡ 白名单） | `_CredibilityJudgmentEnvelope` / `_EditPointJudgmentRow` → `planner_model.ParagraphCredibilityJudgment` | `credibility_judgments` | `infra/llm_adapters.py` `QwenCredibilityJudgeLlmClient`；调用 `agents/credibility_judge/agent.py` |
| 6 | judgment | `ParagraphJudgmentLlmClient.judge_paragraph(paragraph, internal_claims, external_tasks, ai_search_bundles, structured_snapshots, session_context, query_time_range) -> ParagraphJudgmentDecision`（`agents/judgment/paragraph.py`） | 段记录 + 段聚合任务（`internal_claims` / `external_search_tasks`）+ `ai_search_bundles` 证据包 + `structured_snapshots` + `session_context` / `query_time_range` 背景 | 逐段一次调用：非生成式裁决（不产散文），判段终态 + 选 `structured_result_ids` | `_ParagraphJudgmentStructured` → `domain.ParagraphJudgmentDecision` | `judgment_decisions` + `structured_snapshots`（终选覆盖） | `infra/llm_adapters.py` `QwenParagraphJudgmentLlmClient`；调用 `agents/judgment/paragraph.py` `judge_paragraphs` |
| 7 | rewrite | `RewriteLlmClient.plan_rewrite(..., retry_feedback=None) -> RewriteMapEnvelope`（`agents/rewrite_loop/contract.py`；`write_rewrite` 保留做 binary 兼容、生产编排不再调用，issue #37；亦含 `propose_rewrite` 等遗留方法） | 段 `original_content` / `summary` + 段裁决（`judgment_decisions`）+ 证据包 + `paragraph_edit_points` / `credibility_judgments` + `session_context` / `query_time_range` 背景 | 一次 plan LLM 调用（含校验回喂重试）：产结构化改写计划 `RewriteMap`（prompt 按 `has_external_evidence` 构造，空 allowed set 不产生任何「必须含 `[[id]]`」指令，issue #35；`new_phrasing` 自带接缝完整替换文本 / 多 entry 统筹衔接 / 整段改写 single entry 构造式规则，issue #37）→ 契约硬校验 + span 命中校验（违规原因经 `retry_feedback` 回喂重试，耗尽降 KEEP）→ 确定性 applier 区间拼接产终稿文本（内联断言失败降 KEEP） | `RewriteMapEnvelope` → 终稿 `str`（applier 拼接） | `proposed_rewrites`（agent 据 `paragraph_id` 入表，仅改写段）+ `rewrite_metadata` + `approved_rewrite_maps` | `infra/llm_adapters.py` `QwenParagraphRewriteLlmClient`；调用 `agents/rewrite/agent.py` `rewrite_paragraphs`；applier `agents/rewrite/applier.py` |

## 5. 维护与扩展约定

- **新增 state 字段**：在 `PipelineState`（`runtime/orchestrator.py`）加键 + reducer（多写者必需），并在 §1 表格补一行，注明创建者 stage 与读者。
- **新增 argument 字段**：在 `Argument`（`domain.py`）加字段，在 §2 表格补一行，标注唯一写入者（**单写者优先**，避免字段级合并歧义）。
- **新增/变更 LLM seam**：在 §4 总表补一行，写清进 LLM 的 state 字段与输入形式；同步更新该子智能体接口约定的 `*LlmClient` Protocol。
- **本文不重复解释业务逻辑**：裁决矩阵、状态机迁移、回写分流等规则见对应 ADR 与 `domain.py` docstring，本文只给字段流向。

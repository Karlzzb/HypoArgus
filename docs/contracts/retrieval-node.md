# parallel_retrieval 节点 — State 输入/输出接口约定

> 面向外部子代理开发人员。本文档描述 `parallel_retrieval`（并行检索）节点读取与产出的 state 树字段，用于规划输入/输出、保证后续接入。
>
> 基于当前源码核对。所有断言附 `file:line` 出处（行号会随提交失同步，以代码实名为准）。
>
> 历史说明：本文前身描述旧 `retrieval` 节点（`_retrieval_node` 闭包）；该节点及其遗留闭包已随 issue #35 整体删除，MANIFEST 仅余 `parallel_retrieval`，本文已改写为 live 路径契约。

## 1. 节点身份

- **图/阶段名**：`parallel_retrieval`（MANIFEST @ `src/agents/assembly.py:2245`）
- **节点入口闭包**：`_parallel_retrieval_node(agents)` → `parallel_retrieval_node(state)`
  - 源码：`src/agents/assembly.py:1390-1471`
- **注入的可调用**：`agents.parallel_retrieval or agents.retrieval`（Protocol `RetrievalFn` @ `assembly.py:215`）
- **两个实现**（ADR-0026 / ADR-0029）：
  - 占位实现（stub）`_stub_retrieval` @ `assembly.py:599`：不联网、返回空 `RetrievalOutcome`（未注入 `retrieval_runtime` 时的默认路径）。
  - 真实检索后端：注入 `RealDeps.retrieval_runtime` 时绑定 vendored SearchAgent V12 runtime 的 `RetrievalFn`（`agents/retrieval/agent.py:real_retrieval`）。
    生产配置为 `structured_intent_llm_enabled=True` + `evidence_judge_llm_enabled=False` + `evidence_output_mode="candidate_passthrough"`（`agents/retrieval/agent.py`，ADR-0027/0029）。
  - web 来源仅经确定性安全黑名单 `filter_web_bundle_sources(bundle)` 过滤后直通发布，无 AI 打分 / 策展（issue #35，见 ADR-0029 附记）；丢弃理由逐条落盘 bundle `metadata["web_source_filter"]["dropped_sources"]`。
  - `infra.retrieval` 接口层（`RetrievalLayer`/`redact_query`）：真实后端不经 `RetrievalLayer`（ADR-0026），`redact_query` 被适配器复用作出网前 PII 脱敏。

> 检索任务主输入是 `paragraph_edit_points`（仅 `edit_class=RETRIEVAL_AUGMENTED` 的 EditPoint 派生检索请求，issue #25）；`internal_claims` / `external_search_tasks` 为 legacy 任务表，当前拓扑内恒空（见 STATE.md §1 `internal_claims` 行）。
> 检索失败属作业级失败：检索 fn 异常包装为 `RetrievalFlowError` 原样上抛，有外部任务但零证据信号同样抛 `RetrievalFlowError`，不兜底、不降级（`assembly.py:1439-1451`）。

## 2. 输入（从 state 读取）

读取全部发生在节点闭包 `assembly.py:1395-1409`。
`RetrievalFn` Protocol 形参与之一一对应（`assembly.py:215-240`）。

| 字段 | 类型 | 读取处 | 写者（上游来源） | 备注 |
|---|---|---|---|---|
| `internal_claims` / `external_search_tasks` | `dict[str, list[Hypothesis]]` | `assembly.py:1395-1397` | batch_prepare 分流 / repair_task_anchors 修复 | 两 channel 均缺失时回退 `_split_full_document_tasks(state["hypotheses"])` 兼容直接单测调用（`assembly.py:1398-1403`）；正式图恒经 batch 管道到达。 |
| `query_time_range` | `TimeRange` | `assembly.py:1405` | parse+partition | 缺省 `DEFAULT_QUERY_TIME_RANGE`。 |
| `session_context` | `SessionContext` | `assembly.py:1406` | entry 注入（`runtime/run_real.py`） | **必填键**，直接索引（非 `.get`）。全链只读。 |
| `paragraph_list` | `list[ParagraphRecord]` | `assembly.py:1407` | parse_tree / hitl1 | 缺省 `[]`。供适配器按段构造检索目标文本（`Argument` 无文本字段，ADR-0025 代价）。 |
| `paragraph_edit_points` | `dict[str, list[EditPoint]] \| None` | `assembly.py:1409` | paragraph_planner | 新架构主输入（issue #25）；为空时回退 legacy hypotheses 路径。 |
| `argument_tree` | `list[Argument]` | `assembly.py:1432`（调用时透传） | parse_tree / repair_anchors / hitl1 | 透传给检索 fn，供真实后端按节点索引证据。 |

短路规则：无外部任务且无 `paragraph_edit_points` 时直接返回空 patch（`assembly.py:1410-1428`），不调用检索 fn。

### 支撑类型定义

- `Hypothesis` — `src/domain.py`：检索任务载体形状（`hypothesis_id` / `text` / `origin` / `paragraph_id` / `verification_query` 等），见 STATE.md §2.1。
- `EditPoint` — `src/planner_model.py`：`edit_class` 判别联合（KEEP / EDITORIAL / RETRIEVAL_AUGMENTED），仅 RETRIEVAL_AUGMENTED 携带 `retrieval_query`。
- `TimeRange` / `SessionContext` / `ParagraphRecord` — `src/domain.py`，见 STATE.md §1 / §2.3。

## 3. 输出（写回 state）

写入由 `_parallel_retrieval_outcome_patch`（`assembly.py:1366-1387`）统一构造：

| 字段 | 类型 | reducer | 说明 |
|---|---|---|---|
| `ai_search_bundles` | `dict[str, AISearchEvidenceBundle]` | `_merge_dict` | **检索证据唯一事实源**（issue #35）：citation id 单一命名空间即 bundle 内 `AISearchSource.source_id`，下游（credibility_judge / judgment / rewrite / hitl2 / result_projector）一律从 bundle 就地推导可引用集合。 |
| `evidence_decisions` | `dict[str, EvidenceDecision]` | `_merge_dict` | 兼容报表 channel，图内无读者。 |
| `internal_claims` / `external_search_tasks` | 同输入 | `_merge_dict` | 透传回写。 |
| `structured_snapshots` | `list[dict]` | 覆盖（后写者赢） | 运行期快照覆盖写（覆盖 structured_prefetch 的预取快照）。 |
| `retrieval_diagnostics` / `timings_ms` | `dict[str, Any]` | `_merge_dict` | 诊断与耗时（`parallel_retrieval_ms`）。 |

已删除输出（issue #35）：`citations`（原兼容报表 channel）与 `valid_citation_ids`（原按段 citation id 白名单 channel）——二者曾因双 id 命名空间失同步而成为幻觉温床；citation 事实源收敛为 `ai_search_bundles` 单源推导（见 `RetrievalOutcome` docstring，`agents/retrieval/contract.py:185-197`）。

## 4. 证据包元素 schema — `AISearchEvidenceBundle`

`ai_search_bundles` 的值类型为 `AISearchEvidenceBundle`（`src/domain.py`，Pydantic `BaseModel`）。
关键字段：`sources: list[AISearchSource]`（`source_id` 为 canonical citation id）/ `answer` / `evidence_type` / `source_confidence` / `metadata`。
安全黑名单过滤后重推导 `evidence_type` / `source_confidence` 保证 bundle 自洽（零源且有 answer → ANSWER_ONLY，`agents/retrieval/source_quality.py`）。

## 5. 通道/合并语义

- `ai_search_bundles` / `evidence_decisions`：partial channel，`_merge_dict` reducer——**按 key 求并集**（单写者无 key 冲突）。
- `structured_snapshots`：覆盖语义，后写者赢（structured_prefetch → parallel_retrieval → judgment 终选）。
- 白名单语义：credibility_judge 的 citation id 白名单 = `_render_citations` 渲染 bundle 时的展示集（渲染集 ≡ 白名单，结构性恒等），不再有独立的跨通道白名单同步（issue #35）。

## 6. 接口约定边界（真实后端）

- 真实检索后端（ADR-0026）：vendored SearchAgent V12（`src/infra/search_agent_vendor/`）经 `agents/retrieval/agent.py:real_retrieval` 适配器实现 `RetrievalFn`。
- 候选直通（ADR-0029）：SearchAgent 合并、去重、排序 Web/KB 候选后直接发布，不调用内部 Evidence Judge、不输出判定意见；上游打分 / 策展层已随 issue #35 移除（ADR-0029 附记），仅存确定性安全黑名单。
- state 侧接口约定对两个实现一致：上述输入字段、输出 channel 集合、`AISearchEvidenceBundle` schema、`_merge_dict` 按 key 替换语义。
- 真实后端不经 `infra/retrieval.py` 的 `RetrievalLayer`（ADR-0026）；`redact_query` 被适配器复用作出网前 PII 脱敏。
- 失败语义：不兜底——检索失败或有外部任务但零证据信号 → 抛 `RetrievalFlowError`（作业级失败）。
- 未注入 `retrieval_runtime` 时退回占位实现（产空表）；真实联网全链走 `real_llm` 标记慢集成测试（默认 deselected）。

# retrieval 节点 — State 输入/输出接口约定

> 面向外部子代理开发人员。本文档描述 `retrieval`（检索）节点读取与产出的 state 树字段，用于规划输入/输出、保证后续接入。
>
> 基于 `dev` 分支当前源码核对。所有断言附 `file:line` 出处（行号会随提交失同步，以代码实名为准）。

## 1. 节点身份

- **图/阶段名**：`retrieval`（MANIFEST @ `src/agents/assembly.py:886-897`）
- **节点入口闭包**：`_retrieval_node(agents)` → `retrieval_node(state)`
  - 源码：`src/agents/assembly.py:641-674`
- **注入的可调用**：`agents.retrieval`（Protocol `RetrievalFn` @ `assembly.py:172-193`）
- **两个实现**（ADR-0026）：
  - 占位实现（stub）`_stub_retrieval` @ `assembly.py:327`：不联网、返回空 citations（tracer-bullet 默认路径）。
  - 真实检索后端：MANIFEST retrieval 条目 `real=_real_retrieval_factory` @ `assembly.py:785`（与 judgment 同形），注入 `RealDeps.retrieval_runtime` 时返回绑定 vendored SearchAgent V12 runtime 的 `RetrievalFn`（`agents/retrieval/agent.py:real_retrieval`），未注入时返回 `None` 保留占位实现。
    生产配置为 `structured_intent_llm_enabled=True` + `evidence_judge_llm_enabled=False` + `evidence_output_mode="candidate_passthrough"`（`agents/retrieval/agent.py:151-153`，ADR-0027/0029）。
  - `infra.retrieval` 接口层（`RetrievalLayer`/`redact_query`）：真实后端不经 `RetrievalLayer`（ADR-0026），`redact_query` 被适配器复用作出网前 PII 脱敏。

> 占位实现与真实适配器都读 `session_context` / `query_time_range` / `paragraph_list`：占位实现不触发联网（仅透传背景、产空 citations）；真实适配器据此构造 V12 payload 并经 daemon worker loop 联网。
> 检索 fn 异常即"本轮无 citations"：记日志、空 citations 向前，下游见无素材、终稿逐字节等于原文（PRD §13 单向向前）——真实后端异常同样降级、不杀全树。

## 2. 输入（从 state 读取）

读取全部发生在节点闭包 `assembly.py:655-659`。
`RetrievalFn` Protocol 形参与之一一对应（`assembly.py:186-193`）。

| 字段 | 类型 | 读取处 | 通道定义 | 写者（上游来源） | 备注 |
|---|---|---|---|---|---|
| `argument_tree` | `list[Argument]` | `assembly.py:655`（`state["argument_tree"]`） | `orchestrator.py:155`，reducer `merge_argument_tree` | parse+partition / judgment | 占位实现不据此搜索，但携带以便真实后端按 `argument_id` 索引 citations。 |
| `hypotheses` | `dict[str, list[Hypothesis]]` | `assembly.py:656`（`state.get("hypotheses", {})`） | `orchestrator.py:156`，reducer `_merge_dict` | hypothesis_propose（唯一写者） | 缺省 `{}`。`Hypothesis.text` 是检索的 query 输入（`RetrievalFn` docstring）。 |
| `query_time_range` | `TimeRange` | `assembly.py:657`（`state.get("query_time_range", DEFAULT_QUERY_TIME_RANGE)`） | `orchestrator.py:153`，无 reducer | parse+partition | 缺省 `DEFAULT_QUERY_TIME_RANGE`。 |
| `session_context` | `SessionContext` | `assembly.py:658`（`state["session_context"]`） | `orchestrator.py:152`，无 reducer | entry 注入（`runtime/run_real.py`） | **必填键**，直接索引（非 `.get`）。全链只读。 |
| `paragraph_list` | `list[ParagraphRecord]` | `assembly.py:659`（`state.get("paragraph_list", [])`） | `orchestrator.py:154`，reducer `merge_paragraph_list` | parse+partition / hitl1 | 缺省 `[]`。PRD §Q2 最小放宽：补回段原文通道（`Argument` 无文本字段，ADR-0025 代价）。forward `target_text` 取段 `original_content` 属适配器侧构造，本节点只读透传。与 judgment / hypothesis_propose / rewrite_loop 同 family。 |

### 支撑类型定义

- `Argument` — `src/domain.py:145`（纯推理结构，无 `paragraph_id`/`content`）。
- `Hypothesis` — `src/domain.py:128`：`hypothesis_id: str`、`text: str`、`relation: HypothesisRelation`、`status: HypothesisStatus = pending`、`confidence: float 0-1`。
- `TimeRange` — `src/domain.py:211`：`start: date | None`、`end: date | None`、`rationale: str`。
- `SessionContext` — `src/domain.py:224`：`session_id: str`、`user_id: str`、`current_time: datetime`、`user_prompt: str`。

## 3. 输出（写回 state）

| 字段 | 类型 | reducer | 写入处 | 唯一写者？ |
|---|---|---|---|---|
| `citations` | `dict[str, list[Source]]` | `_merge_dict` | `assembly.py:662-670`（正常路径：`{"citations": agents.retrieval(...)}`）；`assembly.py:671`（降级：`{"citations": {}}`） | **是**——retrieval 是 `citations` 唯一写者（STATE.md §1）。 |
| `errors`（仅降级路径） | `list[str]` | `_append_errors`（append） | `_guarded` 经 `_log_error_patch` @ `assembly.py:423` | 非 retrieval 的正式输出，仅在异常降级时 append。 |

写入经 `_guarded("retrieval", body, fallback)`（`assembly.py:660-672`）：
任何非 `Hitl2GateError` / 非 `GraphBubbleUp` 异常降级为 `{"citations": {}}` + `errors` append。

## 4. 检索结果元素 schema — `Source`

`citations` 的值类型为 `dict[str, list[Source]]`。
元素 `Source` 定义：`src/infra/retrieval.py:53-65`（Pydantic `BaseModel`）。

| 字段 | 类型 | 必填？ | 说明 |
|---|---|---|---|
| `source_id` | `str` | 必填 | 稳定、确定性派生（Mock：`blake2b(kind|origin|seed|idx)`，`retrieval.py:237-243`）。 |
| `kind` | `RetrievalKind`（StrEnum） | 必填 | `network` / `knowledge_base` / `structured`（`retrieval.py:45-51`）。 |
| `origin` | `str` | 必填 | 域名 / 知识库名 / 模板 id。 |
| `title` | `str \| None` | 可选（默认 `None`） | |
| `snippet` | `str` | 必填 | 检索到的文本片段——流入下游 LLM prompt（judgment / rewrite_loop）的"citation 片段"。 |
| `locator` | `str \| None` | 可选（默认 `None`） | 如 URL / `kb://...` / `db://...`。 |

## 5. 通道/合并语义

- `citations`：partial channel，`_merge_dict` reducer（`orchestrator.py:104`）——**按 key 求并集**（`{**left, **right}`，right 胜出；但单写者无 key 冲突）。
  语义=**按 key 替换**，非 append。
- key 空间 = `argument_id`（真实解析路径为 agentkit `node_001` 式 id、占位实现路径为 `n-{paragraph_id}` 式）**或** `hypothesis_id`（如 `h-...`）；
  两族 id 不冲突（`RetrievalFn` docstring）。
- `Source` 是被每个下游消费者复用的载体类型：
  judgment `JudgmentFn` 形参 `citations: dict[str, list[Source]]`；
  rewrite_loop `RewriteLoopFn` 形参同型。

## 6. 接口约定边界（真实后端）

- 真实检索后端（ADR-0026）：vendored SearchAgent V12（`src/infra/search_agent_vendor/`）经 `agents/retrieval/agent.py:real_retrieval` 适配器实现 `RetrievalFn`，注入路径为 `RealDeps.retrieval_runtime` → MANIFEST `real=_real_retrieval_factory`。
- state 侧接口约定对两个实现一致：上述输入 5 字段、输出 `citations` 单写者、`Source` schema、`_merge_dict` 按 key 替换语义。
- 真实后端不经 `infra/retrieval.py` 的 `RetrievalLayer`（ADR-0026）；`RetrievalLayer`/Mock 仅作接口层约定在 `tests/test_retrieval.py` 独立测，`redact_query` 被适配器复用作出网前 PII 脱敏。
- `Source` 字段从 `CitationRecord` 映射（`snippet←content`、全 ACCEPTED+DEGRADED 映射、key=`item_id`：forward→`argument_id` / reverse→`hypothesis_id`）；映射细节见 ADR-0026 §Q6。
- 默认组装未注入 `retrieval_runtime` 时退回占位实现（产空 `citations`、终稿逐字节等于原文）；真实联网全链走 `real_llm` 标记慢集成测试（`tests/test_real_llm_retrieval.py`，默认 deselected）。

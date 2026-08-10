# 开发文档（DEVELOPMENT）

HypoArgus 是论证驱动型文档修订多智能体系统：纯文本 → 段落切分 → 论证树 → 候选假说生成 → 批量检索 → 裁决（依据引用判定 + 合并 + 影响传导 + 一致性）→ 逐段重写提议 → HITL-2 终稿确认 → 终稿。
本文面向贡献者，描述模块边界、可替换注入点（seam）、组装与扩展点；术语见 `CONTEXT.md`，架构决策见 `docs/adr/`，状态树字段流向见 `docs/STATE.md`。
状态树字段流向（主/子智能体 state、字段来源、LLM 注入点输入形式）见 `docs/STATE.md`。

## 1. 架构总览

整条流水线是一张 LangGraph `StateGraph`，控制流以代码中的图边显式实现，而非 prompt 散文。
数据在 stage 间经 **state channel** 路由，**无跨模块直接调用**；流水线严格单向——唯 `hitl1` 经条件边有**有限次驳回重跑**（`hitl1 → parse+partition`，max retries 默认 3，超限向前 + 记 `partition_retry_exhausted`；ADR-0017），其余 stage 绝不回退。
流水线结构与节点职责划分见 ADR-0017。

单向图：

```
START → parse+partition
          产 argument_tree + paragraph_list + query_time_range
        → hitl1                  （partition 人工确认关卡；可驳回重跑 parse+partition，有限次·ADR-0017）
        → structured_prefetch    （假说前确定性 program_context 预取；复用 18 场景 Doris substrate 产 StructuredSnapshotResult 锚点；无 DB 优雅降级·issue #15）
        → hypothesis_propose     （逐 argument 产候选假说，status=pending；注入预取锚点段 + valid_grounding_ids·issue #15）
        → retrieval              （批量检索，统一返回 citations·真实后端可选注入·ADR-0026）
        → judgment               （LLM 依据引用判定 + 纯函数 merge/impact/consistency·ADR-0017）
        → rewrite_loop           （逐段 LLM 提议重写；未改写段逐字节复制·ADR-0017）
        → hitl2                  （人确认终稿文本的人工确认关卡）
        → final_document
END
贯穿 state：session_context(session/user/current_time/user_prompt) + query_time_range（ADR-0017）
```

当前节点清单（历史演进对照见 ADR-0017 / ADR-0026）：

| 节点 | 说明 |
|---|---|
| `parse+partition` | 单一 `AgentEntry`，`deps=()` 接 START；partition 切分 + 字节自检，parse 建树（`Argument` 不存 `content` / `paragraph_id`，原句统一存于 `paragraph_list`），并产出 `query_time_range` / `paragraph_list`（摘要折叠进 `paragraph_list.summary`）。ADR-0017 / ADR-0025 |
| `hitl1` | partition 人工确认关卡 + 有限次驳回重跑（ADR-0017）；动作集为「确认继续 / 驳回重跑」 |
| `structured_prefetch` | 假说生成前确定性 `program_context(major/region/year)` 预取（issue #15）：复用 18 场景 Doris substrate（`load_scenario_templates` + `DorisQueryClient`）产 `StructuredSnapshotResult` 锚点段写 `grounding_snapshots`；无 DB / 失败优雅降级（grounding 留空、不阻塞）。不复用 `StructuredIntentAgent`（其按段落、检索阶段语义不变）。 |
| `hypothesis_propose` | 逐 argument 调 `propose`（不做判定），产 pending 假说；读取 `paragraph_list`（取该段 `original_content` + `summary`）+ 前置 `grounding_snapshots`（注入六角度 prompt 锚点段、`valid_grounding_ids` 过滤编造 id·issue #15）。ADR-0017 |
| `retrieval` | 批量检索，统一返回 `citations`；真实后端为 vendored SearchAgent V12（ADR-0026），未注入 `retrieval_runtime` 时为占位实现（stub，产空 citations、不联网）。 |
| `judgment` | 五合一节点（原 verification / hypothesis 判定 / merge / impact / consistency 合并为 1，见 ADR-0017）；merge/impact/consistency 纯函数由 judgment 按序串联调用。 |
| `rewrite_loop` | 逐段 LLM 提议重写；产 `proposed_rewrites`。ADR-0017 |
| `hitl2` | 终稿文本人工确认关卡：逐段确认 / 编辑 / 驳回 `proposed_rewrites`，拼 `final_document`；终稿在此产出，无独立回写节点（ADR-0017）。 |

详细控制流（标注每个 stage 是 **单次** 还是 **循环**，以及 channel 路由、降级边界）：

```
START
  │  original_doc: bytes（原始输入，单次写入）
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ① parse+partition                                【单次·有 _guarded·有 LLM】 │
│    partition：段落切分 + 字节级自检 assert（失败即正确性 bug → 立即中止）    │
│    parse：驱动 agentkit 解构子图（唯一读段落文本的环节）                     │
│    失败降级 → argument_tree=[]（空树向前）+ 默认 query_time_range +          │
│              仅含原文的 paragraph_list                                       │
│    writes: original_paragraphs, argument_tree, query_time_range,            │
│            paragraph_list                                                    │
└────────────────────────────────────────────────────────────────────────────┘
  │
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ② hitl1                      【partition 人工确认关卡·有 _guarded】          │
│    gate.review(argument_tree, paragraph_list=...) → SKIP / ACCEPT / EDIT /  │
│    REPLAY（ADR-0017）                                                        │
│    SKIP/ACCEPT/EDIT = 确认继续（EDIT 逐 op validate_tree；改树形不改文本）  │
│    REPLAY = 驳回重跑 parse+partition                                         │
│      预算内（retry_count < max_retries，默认 3）→ route=REPLAY、计数 +1     │
│      超限 → route=CONTINUE + 记 partition_retry_exhausted（受控分支、       │
│              非异常降级）                                                   │
│    writes: argument_tree, hitl1_route, partition_retry_count[, errors]     │
└────────────────────────────────────────────────────────────────────────────┘
  │
  │  hitl1 出条件边（ADR-0017）：route=CONTINUE → 默认下游（hypothesis_propose）；
  │  route=REPLAY → 回 parse+partition（受控驳回、有限次）
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ③ hypothesis_propose          【单次·逐 argument 调 LLM·有 _guarded】       │
│    for argument in argument_tree (EVIDENCE/SUB):                            │
│      proposals = llm.propose(argument, paragraph_summary)                   │
│      → 生成 Hypothesis(status=pending)（hypothesis_id 幂等派生）             │
│    失败降级 → 该节点无假设（空列表向前、不卡死）                             │
│    writes: hypotheses（dict[str, list[Hypothesis]]，partial channel）     │
└────────────────────────────────────────────────────────────────────────────┘
  │
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ④ retrieval         【单次·有 _guarded·真实后端可选注入·ADR-0026】           │
│    读 argument_tree + hypotheses + query_time_range + session_context +     │
│           paragraph_list                                                      │
│    占位实现：未注入 retrieval_runtime → 不联网、产空 citations               │
│    真实后端：注入 lazy_search_agent_runtime() → vendored SearchAgent V12      │
│      （structured_intent_llm_enabled=True + evidence_judge_llm_enabled=True │
│       + evidence_output_mode=judged；Web/KB 检索，ADR-0027/0029）                  │
│      产 citations + EvidenceDecision（raw_verdict/effective_verdict/scope_verified） │
│    失败降级 → 空 citations 向前                                              │
│    writes: citations + evidence_decisions（partial channel）           │
└────────────────────────────────────────────────────────────────────────────┘
  │
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ⑤ judgment             【单次·有 _guarded·有 LLM·五合一·ADR-0017】          │
│    reads: argument_tree + hypotheses + citations + paragraph_list +         │
│           session_context + qtr                                              │
│    result = llm.judge(...)  → per-argument / per-hypothesis 终态裁决         │
│    局部 argument_credibility（verdict→ArgumentStatus）+ 终态化 hypotheses   │
│      （pending→supported/doubtful/refuted）                                  │
│    按序串联纯函数：                                                          │
│      merge_with_partials（字段级合并 + 12 格矩阵裁决）→ impact → consistency │
│    整树写回 argument_tree（单写者，无 argument_credibility partial channel） │
│    失败降级 → 覆盖范围内未判决节点置 error + 记 orchestrator_error:judgment  │
│    writes: argument_tree（整树）, hypotheses（终态化）                       │
└────────────────────────────────────────────────────────────────────────────┘
  │
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ⑥ rewrite_loop       【单次·逐段调 LLM·有 _guarded·ADR-0017】       │
│    reads: argument_tree + citations + paragraph_list +                      │
│           session_context + qtr                                              │
│    改写段判定（逐段）：段内有 supported 假说 / 命中 citations → 待改写        │
│    for 待改写段: text = llm.propose_rewrite(...)                             │
│      非空 → 入 proposed_rewrites；None/空 → 省略；抛错 → 省略 + 记 errors     │
│    失败降级（whole-node 异常） → 空 proposed_rewrites + 日志向前                │
│    ⚠ 不碰 argument_tree（按段/文本工作、与 argument 状态解耦）                 │
│    writes: proposed_rewrites（dict[str,str]，partial channel）[, errors]     │
└────────────────────────────────────────────────────────────────────────────┘
  │
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ ⑦ hitl2        【单次·不可跳过的人工确认关卡（ADR-0010）·有 _guarded】       │
│    reads: original_paragraphs + proposed_rewrites                            │
│    review = build_review(...)  → 待改写段原文 × 提议重写呈现                 │
│    decision = gate.review(review)                                            │
│    ConservativeHitl2Gate：无待决 → PASS / 有待决 → DECIDE+空 ops（全驳回）   │
│    DECIDE: resolve_rewrites（confirm→提议文本 / edit→编辑文本 / reject→省略） │
│    assemble_final_document → 按规范顺序拼 final_document                      │
│    ⚠ Hitl2GateError 原样抛出、不做降级处理（正确性问题立即中止，             │
│      与其它 stage 降级语义不同）                                             │
│    其余异常降级 → 回退原文 bytes 拼接（保护原文底线）                        │
│    writes: final_document                                                    │
│    崩溃恢复（离图入口，非 HITL resume）：                                     │
│      Orchestrator.resume_rewrite(resolved_rewrites, original_paragraphs)     │
│      （按段文本幂等重推导，复用 assemble_final_document）                     │
└────────────────────────────────────────────────────────────────────────────┘
  │
  ▼
END

旁路通道：
  errors（reducer _append_errors） ← 各 _guarded 降级时 _log_error_patch 追加
                                      "[stage] ExcType: msg"，汇总到 RunResult.errors

图例：
  【单次】= 图层级节点一次调用返回一个 patch（无图层级循环）。
  judgment 内部按序串联 merge/impact/consistency 三个纯函数（对 LangGraph 不可见的内部步骤）。
  _guarded 覆盖 7 个 stage（除 partition 字节自检外都做降级处理）；Hitl2GateError 不降级。
```

核心承诺：**无任何采纳改动时，终稿与原始输入逐字节完全一致**（tracer bullet「端到端贯通验证」承诺，贯穿全部 stage）。

两层注入点（区分清楚）：

- **adapter 注入点（实现可换）**：每个智能体是一个 `Protocol` 接口约定 + 一组可注入的 `Agents` dataclass 字段。
  占位实现（stub）与真实实现满足同一接口约定，逐个替换（`create_stub_agents` → `create_real_agents`）。
- **拓扑注入点（参与可换）**：流水线由数据驱动的 `StageSpec` 序列描述（`default_pipeline()`）。
  传入另一种 spec 即另一种拓扑（如省略 `hypothesis_propose` / `judgment`）。

## 2. 模块地图

源码在 `src/`（扁平布局，ADR-0014：`package-dir={""="src"}`、`mypy_path=src` 解析顶层裸名 `domain`/`agents`/`infra`/`runtime`）。

### 领域核心（`src/` 根，共享不变语言；所有 agent 依赖、不反向依赖 agent）

| 模块 | 职责 |
|---|---|
| `domain.py` | `Argument` / `ArgumentType` / `ArgumentStatus` / `Hypothesis` / `HypothesisStatus` / `MergeAction` / `MergeDecision` / `ParagraphRecord`。节点 / 段落聚合根形状为决策、非最终代码；字段由各 agent 分阶段补全。 |
| `original_paragraphs.py` | `OriginalParagraphs`：只读、确定性、字节级无损的原文段落表（ADR-0005/0009）。 |
| `partition.py` | 纯代码段落切分（零 LLM，ADR-0009）+ 分区不变式自检。 |
| `tree_invariants.py` | 论证树结构不变式（`validate_tree` / `rebuild_children`，ADR-0001）。 |
| `status_machine.py` | 集中状态机：`validate_transition` / `transition_argument` / `mark_argument_error` + `ALLOWED_TRANSITIONS`（ADR-0011）。 |

### 公共接口约定与 provider adapter（`src/infra/`）

| 模块 | 职责 |
|---|---|
| `infra/retrieval.py` | `RetrievalLayer` Protocol + Mock + 合规校验（白名单 / 权限 / 模板在接口层强制）+ 纯函数 `redact_query`（PII 脱敏注入点）。retrieval 接口层约定（`RetrievalLayer`/Mock 在 `tests/test_retrieval.py` 独立测）；真实后端不走 `RetrievalLayer`（ADR-0026），`redact_query` 被 `agents/retrieval/` 适配器复用作出网前 PII 脱敏。 |
| `infra/search_agent_vendor/` | vendored SearchAgent V12 子智能体源码（真实检索后端：Volcano 全网检索 + Bisheng KB + 结构化检索 + 证据裁决子图）。作 vendored third-party **carve-out**（整体豁免排除）出 `mypy --strict` / `ruff`（`pyproject.toml` exclude + mypy override `search_agent.*`）；wheel 为权威来源。见 ADR-0026。 |
| `infra/llm_provider.py` | `build_qwen_chat_model()`：`ChatOpenAI` 指向 DashScope 端点；`resolve_node_llm` / `build_node_chat_model`：按节点解析 `<NODE>_LLM_*` 环境变量（未配置回退 `DASHSCOPE_*`）构造各节点专属 chat model。API key 只读环境变量。 |
| `infra/llm_adapters.py` | `QwenParseLlmClient` / `QwenHypothesisLlmClient` / `QwenJudgmentLlmClient` / `QwenRewriteLlmClient`：经 `with_structured_output` 绑各注入点接口约定（扁平 schema、无判别联合）。 |
| `infra/observability.py` | Langfuse 可观测性接入（callback 组装）。 |

### 智能体（`src/agents/`）

每个 **seam agent** 是子包 `agents/<name>/{contract,agent}.py`（ADR-0014）：`contract.py` 放 Protocol + Fake 占位实现 + 结构化 I/O 模型，`agent.py` 放纯函数，`__init__` re-export 保 `from agents.<name> import ...` 路径不变。
**纯函数 agent** 为 `agents/<name>.py` 扁平单文件（无注入点、确定性、占位实现 = 真实实现）。
每个 agent 都是**纯函数 + 注入点 + provider-free Fake**：可独立 import、独立调用、独立单测（见 §8.3）。

| 模块 | 接口 | 注入点 | 覆盖节点 |
|---|---|---|---|
| `agents/parser/{contract,agent}.py` + `agents/parser/deconstruct/` | `parse(original_paragraphs, llm) -> ParseOutput`（真实路径驱动 agentkit 解构子图，`llm` 形参保形注入、agentkit 自建 LLM） | `LlmClient` / `FakeLlmClient` | 全段（唯一读段落文本的环节） |
| `agents/hitl1/{contract,agent}.py` | `confirm_partition(argument_tree, paragraph_list, retry_count, *, gate, max_retries) -> Hitl1Outcome`（partition 人工确认关卡 + 有限次驳回重跑·ADR-0017） | `Hitl1Gate` / `FakeHitl1Gate` | partition 确认（确认继续 / 驳回重跑） |
| `agents/hypothesis/{contract,agent}.py` | `propose_hypotheses(argument_tree, paragraph_list, llm) -> dict[str, list[Hypothesis]]`（仅 propose、产 pending） | `HypothesisLlmClient` / `FakeHypothesisLlmClient` | evidence / sub_claim（不读检索，ADR-0002） |
| `agents/retrieval/{contract,agent}.py` | `retrieval(argument_tree, hypotheses, query_time_range, session_context, paragraph_list) -> dict[str, list[Source]]`（5 输入·ADR-0026；`RetrievalFn` Protocol 在 `assembly.py`，真实 adapter 在 `agent.py`） | `RetrievalRuntime` / `FakeSearchAgentRuntime`（real adapter `agents/retrieval/agent.py`，vendored runtime `infra/search_agent_vendor/`） | 全段（产 `citations` 供 judgment；无命中时产空、终稿逐字节等于原文） |
| `agents/judgment/{contract,agent}.py` | `judge_and_adjudicate(argument_tree, hypotheses, citations, paragraph_list, sc, qtr, llm) -> JudgmentOutcome`（五合一：依据引用判定 + merge/impact/consistency 串联·ADR-0017） | `JudgmentLlmClient` / `FakeJudgmentLlmClient` | main_claim / sub_claim / evidence |
| `agents/rewrite_loop/{contract,agent}.py` + `loop.py` | `propose_rewrites(argument_tree, citations, paragraph_list, sc, qtr, llm) -> RewriteLoopOutcome`（逐段提议重写·ADR-0017；draft/audit 循环在 `loop.py`） | `RewriteLlmClient` / `FakeRewriteLlmClient` | 待改写段（supported 假说 / 命中 citations） |
| `agents/hitl2/{contract,agent}.py` | `confirm(original_paragraphs, proposed_rewrites, gate) -> Hitl2Confirmation` / `build_review(...)` / `assemble_final_document(...)` / `resolve_rewrites(...)` | `Hitl2Gate` / `FakeHitl2Gate` / `ConservativeHitl2Gate` | 待改写段（终稿文本确认、不可跳过的人工确认关卡，ADR-0010/0017） |
| `agents/merge.py` | `merge` / `merge_with_partials` / `apply_partial_updates` | 无（确定性 12 格矩阵纯函数·judgment 串联调用） | 全节点标注 |
| `agents/impact.py` | `impact(argument_tree) -> list[Argument]` | 无（串行·不产文本·剩余支撑率纯函数·judgment 串联调用） | 上层论点 invalid/weakening |
| `agents/consistency.py` | `consistency(argument_tree) -> list[Argument]` | 无（单次扫描·只写 `issue_tags`·judgment 串联调用） | 段落级 / 全局一致性 |

> retrieval 的实现结构（ADR-0026）：`RetrievalFn` Protocol + `_stub_retrieval` 占位实现在 `assembly.py`，真实适配器在 `agents/retrieval/agent.py`，vendored 后端在 `infra/search_agent_vendor/`。
> 组装由 `MANIFEST` 驱动（§4），新增 / 合并节点各加 / 改一条 `AgentEntry`，`default_pipeline()` 自动派生新拓扑，不改 `runtime/orchestrator.py` 图组装。

### 组装与调度（`src/agents/assembly.py` + `src/runtime/`）

| 模块 | 职责 |
|---|---|
| `agents/assembly.py` | `Agents` dataclass（7 接口约定）+ `MANIFEST`（单一 manifest：每 stage 的 `stub`/`real`/`deps`/`build`）+ `create_stub_agents` / `create_real_agents` + `_guarded` 降级处理 + 各 `_X_node` build 闭包。 |
| `runtime/orchestrator.py` | `Orchestrator` 调度中枢 + `StageSpec` / `default_pipeline`（遍历 `MANIFEST` 派生）+ `PipelineState` / `RunResult` / `NodeFn` / `merge_argument_tree` reducer + `resume_rewrite`。 |
| `runtime/cli_gates.py` | `CliHitl1Gate` / `CliHitl2Gate`：交互式同步人工确认关卡（终端 `input()`），非 tty 退化为保守决策。 |
| `runtime/gates.py` | `InterruptHitl1Gate` / `InterruptHitl2Gate`：LangGraph `interrupt` 异步人工确认关卡（ADR-0022）。 |
| `runtime/checkpoint.py` | `AsyncPostgresSaver` checkpointer 组装（ADR-0022，供 interrupt 路径冻结/恢复 state）。 |
| `runtime/run_real.py` | `run_real_pipeline(original_doc)` + `python -m runtime.run_real` 入口 + 异步 resume 循环 CLI 驱动。 |

### Web API 层（`src/api_layer/`）

FastAPI 服务（`server.py`/`app.py`）+ 运行管理（`run.py`/`ops.py`）+ 文档与会话（`documents.py`/`session_cache.py`）+ trace 存储与图视图（`trace_store.py`/`graph_view.py`）+ WebSocket 推送（`ws.py`）+ Langfuse 包装（`langfuse_wrap.py`）等。
前端与部署见 `docs/API.md` / `docs/DEPLOYMENT.md`。

## 3. 注入点（seam）一览

| 注入点 | 类型 | 两个 adapter | 位置 |
|---|---|---|---|
| LLM 解析 | Protocol | `FakeLlmClient` ↔ agentkit 解构子图（`QwenParseLlmClient` adapter 保形注入、真实路径由 agentkit 自建 LLM） | `agents/parser/contract.py`（adapter `infra/llm_adapters.py`；子图 `agents/parser/deconstruct/`） |
| LLM 假说生成 | Protocol | `FakeHypothesisLlmClient` ↔ `QwenHypothesisLlmClient` | `agents/hypothesis/contract.py`（真实 adapter `infra/llm_adapters.py`） |
| LLM 裁决 | Protocol | `FakeJudgmentLlmClient` ↔ `QwenJudgmentLlmClient` | `agents/judgment/contract.py`（真实 adapter `infra/llm_adapters.py`） |
| LLM 重写提议 | Protocol | `FakeRewriteLlmClient` ↔ `QwenRewriteLlmClient` | `agents/rewrite_loop/contract.py`（真实 adapter `infra/llm_adapters.py`） |
| HITL-1 关卡 | Protocol | `FakeHitl1Gate` ↔ `CliHitl1Gate` / `InterruptHitl1Gate` | `agents/hitl1/contract.py`（真实 adapter `runtime/cli_gates.py` / `runtime/gates.py`） |
| HITL-2 关卡 | Protocol | `FakeHitl2Gate` / `ConservativeHitl2Gate` ↔ `CliHitl2Gate` / `InterruptHitl2Gate` | `agents/hitl2/contract.py`（真实 adapter `runtime/cli_gates.py` / `runtime/gates.py`） |
| 检索层 | Protocol（`RetrievalFn`） | `_stub_retrieval` ↔ `real_retrieval`（vendored SearchAgent V12） | `assembly.py`（`RetrievalFn` Protocol + `_stub_retrieval`）；真实 adapter `agents/retrieval/agent.py`；vendored runtime `infra/search_agent_vendor/`（ADR-0026） |
| agent 实现 | dataclass 字段 | stub ↔ real（`MANIFEST` 驱动 `dataclasses.replace` 逐条换） | `agents/assembly.py: Agents` |
| **拓扑** | `StageSpec` 序列 | `default_pipeline()`（遍历 `MANIFEST` 派生）↔ 自定义 spec（省略 stage） | `runtime/orchestrator.py: default_pipeline` |

每个注入点都有「第二个 adapter」——按 deep-module 原则（two adapters means a real seam），每个注入点都是真实可替换的边界，而非形式摆设。

## 4. 组装：从占位实现到真实实现（manifest 驱动）

`MANIFEST`（`agents/assembly.py`）是唯一组装事实来源：每条 `AgentEntry` 含 `name`/`field`/`stub`/`real`/`deps`/`build`。
它同时驱动两件事——typed `Agents` dataclass 构造与 `default_pipeline()` 拓扑（`StageSpec(name, build, deps)` per entry）。

- `create_stub_agents()`：遍历 `MANIFEST`，按 `field` 把 `stub` 装入 `Agents`。返回全套占位实现——tracer bullet 端到端回路（无采纳改动 → 终稿逐字节等于原文）。
- `create_real_agents(...)`：在占位实现基础上遍历 `MANIFEST`，对有 `real` 工厂的条目调 `real(RealDeps)`，返回非 `None` 者替换对应 `field`（`dataclasses.replace`）。纯函数 agent（merge / impact / consistency）无 `real`、不替换（占位实现 = 真实实现）；retrieval 的 `real` 工厂（`_real_retrieval_factory`）在未注入 `retrieval_runtime` 时返回 `None` 保留占位实现、注入时返回绑定 vendored V12 runtime 的 `RetrievalFn`（ADR-0026，与 judgment 同形）。

条件替换矩阵（`real` 工厂返回 `None` 即保留占位实现）：

| 入参 | 替换 |
|---|---|
| `llm`（必填） | 解析占位实现 → 真实解析 |
| `hitl1_gate`（必填） | HITL-1 占位实现 → 真实人工确认关卡 |
| `hypothesis_llm`（可选） | 假说生成占位实现 → 真实「投机生成」（产 pending 假说） |
| `judgment_llm`（可选） | 裁决占位实现 → 真实裁判（读取 citations 判终态 + 串联 merge/impact/consistency） |
| `rewrite_llm`（可选） | 重写占位实现 → 真实逐段提议重写（产 `proposed_rewrites`） |
| `hitl2_gate`（可选，缺省 `ConservativeHitl2Gate`） | HITL-2 占位实现 → 真实 confirm（终稿文本确认） |
| `retrieval_runtime`（可选） | 检索占位实现 → 真实检索（vendored SearchAgent V12；`structured_intent_llm_enabled=True` + `evidence_judge_llm_enabled=True` + `evidence_output_mode="judged"`，三路检索+候选治理+Evidence Judge，产 `citations` + `EvidenceDecision`；未注入则保留占位实现、产空 `citations`、终稿逐字节等于原文；ADR-0026 / ADR-0027 / ADR-0029） |

merge / impact / consistency 均为确定性纯函数、无 LLM / 检索依赖——占位路径与真实组装共用同一实现（由 judgment 串联调用），故字节级承诺在任一替换组合下都成立。
`real` 工厂以 lambda 包裹 `functools.partial` 绑定依赖，保持签名与依赖可见。
每条 `AgentEntry` 的 `stub`/`real`/`build`/`deps` 四字段逐项含义与新增 agent 的三触点见 §8.3。

## 5. 异常降级与单向流控（issue #11 · PRD §13）

每个下游 stage 经 `_guarded(stage, body, fallback)` 统一降级处理：

- `body()` 正常返回 patch；
- `Hitl2GateError`（人工确认关卡正确性问题立即中止，ADR-0010）**原样抛出、不降级**——绝不在无人确认时自动采纳；
- 其余异常 → `fallback()` 降级 patch + `_log_error_patch` 日志、单向向前推进。

各 stage 只声明「正常返回」与「降级 patch」两件本质之事，样板统一集中于一处（locality）。
逐 stage 降级语义见 §1 大框每 stage 的 `失败降级 →` 标注（图细节，不再于此重复表）。

终稿拼装幂等续跑入口：`Orchestrator.resume_rewrite(resolved_rewrites, original_paragraphs)`（崩溃恢复，复用 `assemble_final_document` 纯函数按段文本幂等再推导）。

## 6. judgment 的 partial 合并（ADR-0017 五合一）

judgment 是单一节点，合并了原 verification 依据引用判定 / hypothesis 判定 / merge / impact / consistency 五项职责（见 ADR-0017）。
hypothesis_propose 写 `hypotheses` partial channel（候选假设列表、`status=pending`）、retrieval 写 `citations` partial channel（`list[Source]`）。
judgment 读两 partial + `argument_tree` + `paragraph_list`，经 `llm.judge(...)` 取 per-argument / per-hypothesis 终态后：

- 构造局部 `argument_credibility`（verdict → `ArgumentStatus`）+ 终态化 `hypotheses`（`pending`→终态）；
- 按序串联纯函数 `merge_with_partials`（字段级合并 + 12 格矩阵裁决）→ `impact` → `consistency`；
- **整树写回** `argument_tree`（单写者）。

judgment 是检索之后唯一的整树写者、直接把终态写回树，故无独立的 `argument_credibility` partial channel（ADR-0017）——避免多线路整节点 upsert 互相覆盖丢字段（§11 硬性规则：共享可变状态换成带 reducer 的 channel）。
`argument_tree` channel 的 `merge_argument_tree` reducer 负责整树 upsert（首见顺序、同 id 覆盖）。

## 7. 状态机集中化（ADR-0011）

`status_machine.py` 是唯一的状态迁移裁判：`ALLOWED_TRANSITIONS` 表 + `validate_transition`。
HITL-2 采纳（`_apply_adopt`）与 orchestrator 降级处理（`mark_argument_error`）都经此一处，杜绝规则失同步。
非法迁移一律拦截（`IllegalStatusTransitionError` / `Hitl2GateError`）。

## 8. 扩展点

### 8.1 接入真实 LLM provider

四条 LLM 注入点（解析 / 假说生成 / 裁决 / 重写提议）均有真实 adapter——provider 工厂 + 四个 adapter + 人工确认关卡 + 入口：

| 模块 | 角色 |
|---|---|
| `infra/llm_provider.py` | `build_qwen_chat_model()`：把 `ChatOpenAI` 指向 DashScope OpenAI-compatible 端点（`base_url` + `qwen-max`）。`resolve_node_llm(node)` / `build_node_chat_model(node)`：按节点解析 `<NODE>_LLM_*` 环境变量（`PARSE_LLM_*` / `HYPOTHESIS_LLM_*` 等，未配置回退 `DASHSCOPE_*`），各节点可独立指定模型与端点。API key **只**读环境变量，绝不硬编码。 |
| `infra/llm_adapters.py` | `QwenParseLlmClient` / `QwenHypothesisLlmClient` / `QwenJudgmentLlmClient` / `QwenRewriteLlmClient`：经 `with_structured_output(<schema>)` 满足各注入点接口约定（§11 硬性规则：结构化输出 + 校验重试）。schema 均为扁平 BaseModel（`ParseResult` / `_ProposalsEnvelope` / `JudgmentResult` / `RewriteDraftEnvelope`、无判别联合 `oneOf`）；结构化链**懒构建**，构造期不触碰 provider 特性。注意：parse 真实路径由 agentkit 解构子图自建 LLM，`QwenParseLlmClient` 保形注入但被旁路（见 `agents/parser/agent.py` docstring）。 |
| `runtime/cli_gates.py` | `CliHitl1Gate` / `CliHitl2Gate`：交互式同步人工确认关卡（终端 `input()` 收决策）；非 tty 退化为保守决策（HITL-1 `SKIP`、HITL-2 有待决则全驳回、原文逐字节保留），守住「绝不代替用户决定」。 |
| `runtime/gates.py` + `runtime/checkpoint.py` | `InterruptHitl1Gate` / `InterruptHitl2Gate` + `AsyncPostgresSaver`：LangGraph `interrupt` + `Command(resume)` 异步人工确认关卡（ADR-0022）；`thread_id = session_id`，跨进程以同 session_id 启动即复用断点。 |
| `runtime/run_real.py` | `run_real_pipeline(original_doc)` 全真实组装：四条 LLM 注入点（经 `build_node_chat_model` 按节点构造）+ CLI 人工确认关卡 + `retrieval_runtime=lazy_search_agent_runtime()`（进程级单例）；`python -m runtime.run_real [input] [-o output]`。另含异步 resume 循环 CLI 驱动（interrupt 路径）。 |

检索真实后端（ADR-0026 / ADR-0027 / ADR-0029）：vendored SearchAgent V12（`infra/search_agent_vendor/`）经 `agents/retrieval/agent.py` 的 `real_retrieval` 适配器接入 retrieval 注入点。
生产运行时配置 `structured_intent_llm_enabled=True` + `evidence_judge_llm_enabled=True` + `evidence_output_mode="judged"`（v4 更新）：SearchAgent 完成三路检索 + 候选治理 + Evidence Judge，产 `citations` + `EvidenceDecision`（含 raw_verdict / effective_verdict / scope_verified）。HypoArgus `decision_apply` 经 Scope Guard 安全兜底后做状态映射 + Merge/Impact/Consistency（纯代码，无 LLM）。
loop-affine httpx client 由适配器自持的 daemon worker event loop + 进程级单例 runtime + `run_coroutine_threadsafe` 桥接（零框架改动）。
`infra/retrieval.py` 的 `redact_query` 在出网前对 `target_text`/`paragraph_text` 做 PII 脱敏（domain whitelist 作废、作为已记录 PRD §6 偏差）。
真实联网全链走 `real_llm` 标记慢集成测试（`tests/test_real_llm_retrieval.py`，默认 deselected）。

API key 配置：复制 `.env.example` 为 `.env`（已被 `.gitignore` 忽略、不会提交）并填入 `DASHSCOPE_API_KEY`；`build_qwen_chat_model()` 启动时自动从 cwd 下 `.env` 加载（无依赖极简加载器，亦可改用环境变量）。`.env` 可选 `DASHSCOPE_MODEL` 覆盖默认 `qwen-max`。

最小跑法：

```bash
cp .env.example .env          # 填入 DASHSCOPE_API_KEY
python -m runtime.run_real input.txt -o final.md
```

注入其它 `BaseChatModel` 即指向别的网关；实现自定义 `Protocol`（如 `LlmClient`）用 `with_structured_output(Schema)` 保证结构合法，注入 `create_real_agents(...)` 即可，核心管线不变。

真实联网自检（需 key + 网络 + token，默认 deselected）：`conda run -n HypoArgus python -m pytest -m real_llm`。

### 8.2 自定义拓扑

`default_pipeline()` 返回 `tuple[StageSpec, ...]`。
传入 `Orchestrator(spec=...)` 即可表达不同拓扑——例如省略 `judgment`：删除该 stage 并把 `hitl2` 的 `deps` 改为 `("retrieval",)`；或省略 `hypothesis_propose`：删除该 stage 并把 `retrieval` 的 `deps` 改为 `("hitl1",)`。
约束：`deps` 引用的 stage 必须在 spec 中存在（否则 LangGraph 报错）；被省略 stage 的下游须相应重连 `deps`。

### 8.3 新增 agent

manifest 驱动下触点为 **3**（ADR-0014，触点统一集中于 `MANIFEST`）：

1. **新子包** `agents/<name>/{contract,agent,__init__}.py`（seam agent）或扁平 `agents/<name>.py`（纯函数 agent）：`Protocol` 注入点 + provider-free `Fake*` + 纯函数主逻辑（`argument_tree -> patch`，`model_copy` 不改输入）。
2. **`agents/assembly.py`**：加 `Agents` 字段（typed）+ 一条 `MANIFEST` 条目（`stub` / `real` 工厂 / `deps` / `build` 闭包，后者用 `_guarded` 降级处理）。
3. **测试**：`tests/test_<name>.py`（纯函数单测）+ `test_orchestrator_e2e.py` 加集成断言。

`default_pipeline()` 自动纳入新 stage（遍历 `MANIFEST`），无需改 `runtime/orchestrator.py`。
真实范例可对照 `agents/judgment/`（seam agent 全要素）与 `agents/merge.py`（纯函数 agent）。

## 9. 质量门

```bash
ruff check src tests          # E/F/I/UP/B，line-length 99，不强制 ruff format
mypy --strict src             # 扁平 src 布局（ADR-0014），mypy_path=src 解析顶层裸名
pytest -q                     # 离线基线（real_llm 标记默认 deselected）
```

不强制 `ruff format`——不重排既有文件（既有缩进风格保持）。
lint / 类型 / 测试失败一律修，即使非本次改动引入（见 `CLAUDE.md`）。

## 10. 关键约束速查

- **一段一节点**：`paragraph_id` 单数，不跨段（ADR-0001）。
- **段落原文永不被 LLM 改写**：段落原文 `original_content`（存于 `ParagraphRecord`，ADR-0025）只来自只读字节表解码、`Argument` 不存原句字段（by construction）。rewrite_loop 对**待改写段**产**提议重写文本**（写入 `proposed_rewrites`、不回写 `ParagraphRecord.original_content`），最终是否采纳由 hitl2 人确认——这是 ADR-0017 对「终稿逐字节一致 / 段落原文不被 LLM 改写」承诺的受控放宽（仅待改写段、需人确认；未改写段仍逐字节忠实）。
- **绝不代替用户决定**：judgment（含 merge/impact/consistency）不置 `adopted`、不改 `content`。`adopted`/`corrected`/`adopted_hypothesis_id` 在当前流程无写入者（domain 字段保留不删，见 ADR-0017）；终稿文本确认只经 hitl2 逐段确认 / 编辑 / 驳回 `proposed_rewrites`。
- **HITL-2 不可跳过**：不可跳过的人工确认关卡，无待决→一键通过、有待决→绝不可 PASS（ADR-0010）。
- **单向流控**：异常即记日志、就地降级、继续向前；无复杂分布式重试（PRD §13）。唯 `hitl1` 有**有限次驳回重跑**（条件边回 `parse+partition`，max retries 默认 3；超限改向前 + 记 `partition_retry_exhausted`，受控分支、非异常降级，ADR-0017）——其余 stage 绝不回退。
- **幂等终稿拼装**：`assemble_final_document` 从只读原文表 + `resolved_rewrites` 按规范顺序重推导 `final_document`，重跑得同一份 bytes（ADR-0017）；崩溃恢复续跑入口 `Orchestrator.resume_rewrite`。

## 11. LangGraph 编程硬性规则

本节统一集中贯穿设计的几条 durable 规则；具体节点组装见 §1、状态机见 §7、扩展点见 §8。

- **控制流以图边显式实现，不落 prompt 散文**：Agent 是一张状态图，LLM 每步只做极窄的结构化决策（要不要继续、调哪个工具），「接下来执行什么」由图的拓扑 + 条件边决定，不由模型散文决定。
  凡是能靠 prompt「请你务必…」被模型忽略的规则，都要落成图里可执行的边或校验。
- **结构化输出 + 校验重试**：用 `with_structured_output(schema)` 让 SDK 层保证结构，拿到即合法对象；校验失败在 node 里 catch，把错误拼进下次 prompt 重调或用条件边路由回同一 node。
  各 LLM 注入点的扁平 BaseModel envelope（`ParseResult` / `_ProposalsEnvelope` / `JudgmentResult` / `RewriteDraftEnvelope`）即此实践。
- **共享可变状态换成带 reducer 的 state channel**：LangGraph 里几乎不该手写 `asyncio.Lock`；并行 worker 只 `return` partial state，由 reducer 无锁合并。
  `merge_argument_tree`（整树 upsert、首见顺序、同 id 覆盖）与 `_merge_dict` 即此模式——避免多线路整节点 upsert 互相覆盖丢字段。
- **interrupt + Command(resume) 三条坑**（异步 HITL 实现见 `runtime/gates.py` / `runtime/checkpoint.py`，ADR-0022）：① 必须配 `checkpointer`，否则无法冻结 state；② 恢复时整个 node 从头重跑（不是从 `interrupt()` 那行继续）——别把 interrupt 放在有副作用的代码后面；③ 多个 interrupt 按顺序索引匹配 resume 值，别在节点里条件跳过 interrupt。
- **失败要么被修复、要么被如实标注，绝不静默吞或伪装成功**：图该有 `errors` / `status` 的 state key 让下游与前端看得见降级。
  `_guarded` 降级处理 + `errors` channel（reducer `_append_errors`）即此实践；`Hitl2GateError` 是正确性问题立即中止、不降级。

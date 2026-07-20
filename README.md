# HypoArgus

论证驱动型文档修订多智能体系统：纯文本进、修订后的终稿出。
系统把一篇文档解构为论证树，对每个论点依据引用判定（检索 + 裁决）、生成候选假说、按段提议重写，最后经人确认（HITL-2）拼装终稿。

本文件是项目全景概览，便于快速建立整体认识。
术语定义见 `CONTEXT.md`；模块边界与组装见 `docs/DEVELOPMENT.md`；测试分层见 `docs/TESTING.md`；状态树字段流向见 `docs/STATE.md`；架构决策见 `docs/adr/`。

## 1. 系统定位

HypoArgus 把「文档修订」建模为**论证状态机上的有向流水线**，而非自由文本生成。
核心承诺贯穿全链：**无任何采纳改动时，终稿与原始输入逐字节完全一致**（含空行 / 缩进 / 换行 / 末尾空格）。
这条 tracer-bullet（端到端贯通验证）不变量是所有 stage 的共同断言，任何破坏它的改动会被参数化样例立即捕获。

控制流以代码显式实现而非 prompt 散文：流水线是一张 LangGraph `StateGraph`，stage 间经 state channel 路由、无跨模块直接调用。
流控严格单向——唯 `hitl1` 经条件边有**有限次驳回重跑**（回 `parse+partition`，max retries 默认 3；ADR-0017），其余 stage 绝不驳回重跑。
异常即记日志、就地降级处理、继续向前（PRD §13），唯 HITL-2 硬性人工确认关卡(gate)为正确性立即中止、绝不代替用户决定自动采纳（ADR-0010）。

## 2. 流水线（7 阶段）

```
START → parse+partition → hitl1 → hypothesis_propose → retrieval
      → judgment → rewrite_loop → hitl2 → END
```

| # | 节点 | 职责 | 实现方式 |
|---|---|---|---|
| ① | `parse+partition` | 段落切分（零 LLM、字节级无损）+ 论证树解析（唯一读段落文本的环节）+ `paragraph_list` + `query_time_range` | 真实 LLM |
| ② | `hitl1` | partition 确认人工确认关卡；可驳回重跑 parse+partition（有限次） | CLI 关卡 + interrupt 异步关卡 |
| ③ | `hypothesis_propose` | 逐 argument 仅 propose 产 pending 候选假说（不做依据引用判定） | 真实 LLM |
| ④ | `retrieval` | 批量检索，统一返回 `citations` | 真实后端（SearchAgent V12） |
| ⑤ | `judgment` | 五合一：依据引用判定 + merge + impact + consistency 串联 | 真实 LLM |
| ⑥ | `rewrite_loop` | 逐段提议重写；未改写段逐字节复制 | 真实 LLM |
| ⑦ | `hitl2` | 终稿文本确认硬性人工确认关卡：逐段确认 / 编辑 / 驳回 → 拼 `final_document` | CLI 关卡 + interrupt 异步关卡 |

全链透传 state：`session_context`（session/user/current_time/user_prompt）+ `query_time_range`（ADR-0017）。

## 3. 系统能力

### 3.1 真实 LLM 四条可替换注入点（seam）

四条 LLM 可替换注入点（seam）（解析 / 假说生成 / 裁决 / 重写提议）均有真实 adapter：
`infra/llm_provider.py` 把 `ChatOpenAI` 指向 DashScope OpenAI-compatible 端点（`qwen-max`，API key 只读 `DASHSCOPE_API_KEY`、绝不硬编码）；
`infra/llm_adapters.py` 经 `with_structured_output` 绑各可替换注入点的接口约定（扁平 schema、无判别联合）。
占位实现（stub，`Fake*`）与真实实现满足同一 `Protocol` 接口约定，逐个替换（`create_stub_agents` → `create_real_agents`，manifest 驱动）。

真实联网验证：`test_real_llm_parse.py`（真实论文驱动的行为断言）+ `test_real_llm_pipeline_e2e.py`（E2E 终稿逐字节还原），`real_llm` 标记、默认 deselected。

### 3.2 真实检索后端（SearchAgent V12 · ADR-0026）

retrieval 由 SearchAgent V12 提供真实检索（无凭证时降级处理为空 `citations`）：vendored SearchAgent V12（`src/infra/search_agent_vendor/`）经 `agents/retrieval/agent.py` 的 `real_retrieval` 适配器接入 retrieval 可替换注入点（seam）。
HypoArgus 的生产检索运行时配置 `structured_intent_llm_enabled=True, evidence_judge_llm_enabled=True, evidence_output_mode="judged"`（见 ADR-0027 / ADR-0029，v4 更新）：SearchAgent 完成三路检索（Web/KB/Structured）+ 候选治理 + Evidence Judge，产出 `citations` + `EvidenceDecision`（含 `raw_verdict` / `effective_verdict` / `scope_verified`）。`TaskDecision.verdict` 经 `map_decisions` 无损映射为 `EvidenceDecision` 跨适配器边界。HypoArgus `decision_apply` 节点经 Scope Guard 安全兜底后做状态映射 + Merge/Impact/Consistency（纯代码，无 LLM）；`QwenJudgmentLlmClient` 已从生产装配移除（v4）。

真实后端能力：Volcano 全网检索 + Bisheng KB + 结构化检索。
loop-affine httpx client 经适配器自持的 daemon worker event loop + 进程级单例 runtime + `run_coroutine_threadsafe` 桥接同步 `NodeFn`（零框架改动）。
PII 脱敏（`infra/retrieval.py:redact_query` 出网前对 `target_text`/`paragraph_text` 脱敏）+ 可溯源审计（`Source.origin`/`locator`）归属可替换注入点（seam）适配器。
domain whitelist 作废（已记录 PRD §6 偏差）。

### 3.3 异步 HITL + 持久化（ADR-0022）

HITL 人工确认关卡经 LangGraph `interrupt` + `AsyncPostgresSaver` 实现跨进程续跑：
`session_id` 作 checkpointer `thread_id`、`trace_id` 标一次修订执行链路；
执行锁用 `session_locks` 表行。
`HypoArgusSerializer`（`JsonPlusSerializer` 子类）保证 `OriginalParagraphs` 经 checkpointer 写读等价。
崩溃恢复续跑入口 `Orchestrator.resume_rewrite(resolved_rewrites, original_paragraphs)`（按段文本幂等重推导 `final_document`）。

### 3.4 HTTP 控制面 + 显示层（ADR-0023 / ADR-0024）

`src/api_layer/`（FastAPI）提供 `POST /api/agent/run`（fresh-run `document` 字段）+ `GET /api/agent/graph`（图视图）等控制面。
显示层为 `trace_events` 只读尾随视图：WS 断开不中止 run、`LISTEN/NOTIFY` 回放；`event_seq` 保事件时序。
配套 ops / metrics / redaction / session_cache / langfuse_wrap / logging_setup 子模块。

### 3.5 领域核心与组装

- **领域核心**（`src/` 根，共享不变语言）：`domain.py` / `original_paragraphs.py`（只读字节表·ADR-0005）/ `partition.py`（零 LLM 切分·ADR-0009）/ `tree_invariants.py` / `status_machine.py`（ADR-0011）。
- **段落聚合根**（ADR-0025）：`ParagraphRecord` 正向拥有与论证节点的一对多关系，原句由段落侧单份持有；`Argument` 是纯推理结构、不持 `paragraph_id`/`content`。
- **manifest 驱动组装**（ADR-0014）：`agents/assembly.py` 的 `MANIFEST` 是唯一组装事实来源——每条 `AgentEntry` 含 `stub`/`real`/`deps`/`build`，同时驱动 typed `Agents` dataclass 构造与 `default_pipeline()` 拓扑。新增 Agent 触点为 3。
- **拓扑可替换注入点（seam）**：`default_pipeline()` 返回 `tuple[StageSpec, ...]`；传入自定义 spec 即不同拓扑（如省略 `judgment` / `hypothesis_propose`）。

## 4. 仓库布局

```
CONTEXT.md   (领域术语表，仓库根)
src/
  domain.py ... (领域核心纯函数)
  agents/      parser hitl1 hypothesis retrieval judgment rewrite_loop hitl2  +  merge/impact/consistency
  infra/       llm_provider llm_adapters retrieval  +  search_agent_vendor/ (vendored V12)
  runtime/     orchestrator cli_gates gates checkpoint run_real
  api_layer/   app server run ws translator trace_store ops metrics redaction ...
docs/
  DEVELOPMENT.md  TESTING.md  STATE.md  adr/  contracts/
markdown/     (真实论文样本，供 real_llm 套件)
tests/        (离线套件 + real_llm 标记套件)
```

源码扁平布局（ADR-0014：`package-dir={""="src"}`、`mypy_path=src` 解析顶层裸名 `domain`/`agents`/`infra`/`runtime`）。
vendored 第三方 `src/infra/search_agent_vendor/` 作 carve-out 排除出 `mypy --strict` / `ruff`（`pyproject.toml` exclude + mypy override `search_agent.*`）；wheel 为权威来源。

## 5. 运行

所有安装 / 运行 / 测试在 conda 环境 `HypoArgus` 中（`conda run -n HypoArgus ...`）。

```bash
# 离线全量测试（~2min，含 Postgres checkpointer 集成）
conda run -n HypoArgus pytest -m "not real_llm" -q

# 真实全链跑一篇文档
cp .env.example .env                      # 填 DASHSCOPE_API_KEY
conda run -n HypoArgus python -m runtime.run_real input.txt -o final.md
```

真实检索 e2e 需额外 `VOLCANO_SEARCH_API_KEY` + `BISHENG_BASE_URL`（内网）：把 `src/infra/search_agent_vendor/search_agent.env.example` 复制为 `src/infra/search_agent_vendor/search_agent/.env`（`*.env` 已 gitignore）。
真实 LLM 套件 `real_llm` 标记 gating：无凭证整模块 skip、离线门 deselect。

## 6. 质量门

```bash
ruff check src tests          # E/F/I/UP/B，line-length 99，不强制 ruff format
mypy --strict src             # 扁平 src 布局，mypy_path=src；vendored carve-out 排除
pytest -m "not real_llm" -q    # 离线门；真实 LLM（real_llm 标记）单独按需跑
```

不强制 `ruff format`——不重排既有文件。
lint / 类型 / 测试失败一律修，即使非本次改动引入（见 `CLAUDE.md`）。

## 7. 文档索引

- [`CONTEXT.md`](CONTEXT.md) — 领域术语表（Ubiquitous Language）。
- [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) — 模块边界、可替换注入点(seam)、组装、扩展点。
- [`docs/TESTING.md`](docs/TESTING.md) — 测试分层、约定、运行、已知边界。
- [`docs/STATE.md`](docs/STATE.md) — 状态树字段流向（主/子智能体 state、LLM 可替换注入点(seam)输入形式）。
- [`docs/adr/`](docs/adr/) — 架构决策记录（编号永久、不重排）。
- [`docs/contracts/`](docs/contracts/) — 节点接口约定（parse-partition / retrieval）。

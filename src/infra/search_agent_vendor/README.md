# Vendored SearchAgent V12（检索子智能体）

本目录是 SearchAgent V12 子智能体的 vendored third-party 源码，作真实检索后端的物理落点
（PRD §Q3/B1：真实后端放 `infra/` 层）。

## 来源

源码从 `standby_agents/SearchAgent_V12_Delivery_v2/dist/search_agent-0.3.0-py3-none-any.whl`
解出（standby 源目录是 *不完整* 的抽取——缺 `base.py` / `retrieval.py` /
`evidence_retrieval/semantic_validation.py` 等，故以 wheel 为准正典完整源码）。
wheel 是纯 Python（`py3-none-any`），解出的 `.py` 即源码，可审计。

## 导入结构

V12 内部全用相对导入（`.` / `..` / `...`），无绝对 `from evidence_retrieval...`。
故只需 `search_agent` 为顶层可导入包；`evidence_retrieval` / `providers` / `edre` 是其
子包，随相对导入解析。`pyproject.toml` 的 `[tool.setuptools.packages.find]` 用
`where = ["src", "src/infra/search_agent_vendor"]` 让 `search_agent` 在本目录下被发现为
顶层包。

## 质量门 carve-out

vendored 源码**排除出** `ruff check` / `mypy --strict`（见 `pyproject.toml` 的
`[tool.ruff] exclude` 与 `[tool.mypy] exclude`）。新增适配器代码（Slice 2，
`src/agents/retrieval/`）才全量进严格门。

## 运行时契约要点（供 Slice 2 适配器）

- HypoArgus 使用 `structured_intent_llm_enabled=True`、`evidence_judge_llm_enabled=False`、
  `evidence_output_mode="candidate_passthrough"`：LLM 只选择结构化 Function Tool，SearchAgent
  不做证据裁决；Web/KB/Doris 候选统一交给下游 Judgment LLM。
- Doris 通过 FE MySQL 协议直连，SQLAlchemy QueuePool 跨请求复用连接；12 个只读场景 YAML、
  表白名单和返回字段契约均由 SearchAgent 自己维护，不再依赖 Structured HTTP/SSH 中转。
- `ainvoke` 是 async；`aclose` 是 async。
- `load_env()` 在 `search_agent/__init__.py` 导入期执行（读包内 `.env`；本仓不提交 `.env`，
  故为 no-op；进程环境变量优先）。
- 环境变量见 `search_agent.env.example`（`LLM_*` / `VOLCANO_*` / `BISHENG_*` / `DORIS_*` / `LANGFUSE_*` /
  `EVIDENCE_RETRIEVAL_*` 调参），与主仓 `DASHSCOPE_API_KEY` 不冲突。

## 维护方式

该目录最初来自 V12 wheel，目前已作为 HypoArgus 内置 SearchAgent 共同维护；对外契约仍由
`src/agents/retrieval/contract.py` 收口，内部后端与 Function Tool 可以在此按项目规范演进。

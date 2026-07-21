# 测试文档（TESTING）

套件只分两类：**单个子智能体** + **全量主智能体**。核心断言贯穿全程——无采纳改动时终稿与原文逐字节一致。

质量门：`ruff check src tests` + `mypy --strict src` + `pytest -m "not real_llm" -q`。

## 1. 单个子智能体怎么测

每个子智能体一个 `tests/test_<agent>.py`，直接 import 其纯函数 + 注入 `Fake*` 占位实现（stub），手建 `Argument` 树，断言接口约定——不经编排层、不触网。

覆盖：`test_parser` / `test_hypothesis` / `test_retrieval` / `test_retrieval_adapter` / `test_merge` / `test_consistency` / `test_impact` / `test_hitl1` / `test_hitl2` / `test_rewrite_*`。

例（SearchAgent 决策整合）：

```python
from agents.judgment import apply_evidence_decisions
from domain import Argument, ArgumentType, EvidenceDecision, EvidenceVerdict, ParagraphRecord

tree = [Argument(argument_id="n0", argument_type=ArgumentType.MAIN_CLAIM)]
plist = [ParagraphRecord(paragraph_id="p0001", argument_tree_ids=["n0"])]
outcome = apply_evidence_decisions(
    tree, {}, {},
    {"n0": EvidenceDecision(item_id="n0", verdict=EvidenceVerdict.INCONCLUSIVE)},
    plist,
)
```

约定：断言纯函数返回新实例（`model_copy`）、输入树不变；检索用 `create_mock_retrieval_layer()` 不触网。

## 2. 真实 LLM 怎么测

`real_llm` 标记（`pyproject.toml` 注册）gating 真调模型及检索后端：无凭证整模块 skip、离线门 `-m "not real_llm"` deselect 之。

```bash
pytest -m "not real_llm" -q          # 离线全量（~3s、无 PG 依赖）
pytest -m real_llm -q                # 全量真实 LLM（~40min+、需凭证 + 网络）
pytest tests/test_real_llm_retrieval.py -q  # Web + KB + Structured + Evidence Judge
```

- **单调用**：`test_real_llm_parse` / `_hypothesis` / `_retrieval` / `_rewrite`——直接调各子智能体可替换注入点（seam，薄 adapter、无 `_guarded` 降级处理），provider 失败原样抛出 → 硬失败。`test_real_llm_judgment.py` 仅保留为旧组件兼容测试，不属于生产主图验收。
- **整条管线**：`test_real_llm_pipeline_e2e`——保守人工确认关卡 → 终稿逐字节还原原文 + `report.errors == []` 硬失败。

凭证：`DASHSCOPE_API_KEY`（解析/假说生成/裁决/重写）；检索另需 `VOLCANO_SEARCH_API_KEY` + `BISHENG_BASE_URL`。检索后端 `.env` 由 `src/infra/search_agent_vendor/search_agent.env.example` 复制为 `search_agent/.env`（gitignored）。

## 3. 怎么传入数据

- **单调用真跑**：内联单段 fixture，集中在 `tests/_real_subagent_fixtures.py`（「培养目标与培养规格」章段 + `Argument`/`Hypothesis`/`Source` 常量），各 `test_real_llm_*.py` import 取用。
- **整条管线真跑**：默认读 `markdown/*.md` 真实论文，经 `tests/real_papers.py::REAL_PAPER_CASES` 参数化（`test_real_llm_pipeline_e2e` 默认选其中 2 篇）；目录缺失则参数化为空、不阻塞离线单测。
- **运行者指定输入文档**：
  - 跑整条管线测试：`HYPOARGUS_E2E_DOC=path/to/doc.md pytest tests/test_real_llm_pipeline_e2e.py -q`（只跑该文档；不设则默认跑那 2 篇）。`conftest` 的 `load_dotenv()` 亦认 `.env` 里的值；路径不可读收集期即报错。
  - 跑 CLI（不经 pytest）：`conda run -n HypoArgus python -m runtime.run_real path/to/doc.md -o out.md`（`input` 位置参数默认 stdin、`-o` 输出、`--model`、`--prompt` 修订提示词）。
- **离线字节级**：`conftest.py::SAMPLE_DOCS` 覆盖空行/缩进/列表/代码围栏等边界形态，`sample_doc` fixture 参数化。

## 4. 全量主智能体怎么测

- **离线**（`test_orchestrator_e2e.py`）：黑盒 `assert orch.run(doc) == doc`——默认占位实现全链终稿逐字节还原原文、各 stage 单向推进无驳回重跑；生产拓扑为 `hypothesis_propose → retrieval → decision_apply → rewrite_loop`，`decision_apply` 不调用事实 Judgment LLM。
- **真跑**（`test_real_llm_pipeline_e2e.py`）：`markdown/` 真实论文跑整条 `run_real_pipeline`，保守 HITL 人工确认关卡下终稿逐字节等于原文、且无错误。

新增端到端断言在 `test_orchestrator_e2e.py` 加：`create_real_agents(...)` 组装 + `replace(agents, X=wrapped_X)` 捕获中间态、断言字节级承诺 + 该 stage 语义落位。

## 5. SearchAgent Evidence Judge 与决策传输测试

先跑离线接口约定与回归：

```bash
python -m pytest tests/test_search_agent_prefetch_optimization.py tests/test_retrieval_adapter.py tests/test_evidence_judge_compact_contract.py tests/test_evidence_decision_apply.py -rsv
```

再跑真实后端单调用：

```bash
python -m pytest tests/test_real_llm_retrieval.py -rsv
```

离线测试必须证明生产模式为 `judged`，Web/KB/Structured 候选经过 Evidence Judge，
`TaskDecision → EvidenceDecision` 与 `CitationRecord → Source` 均不丢失；Judge 失败必须
fail closed 为 `INCONCLUSIVE`。真实测试的通过标准是 citations 非空、Source 可溯源、
Web/KB 有真实候选、Structured 强制路径至少执行一次，并且 EvidenceDecision 与 citation
通过稳定 item_id 对齐。HypoArgus 随后的 `decision_apply` 只做状态映射、Merge、Impact、
Consistency，不再调用重复事实 Judgment LLM。

## 6. SearchAgent Doris Function Tool 测试

离线先验证 12 个场景 YAML、只读 SQL/表白名单、参数与返回字段接口约定、连接池执行边界：

```bash
conda run -n HypoArgus python -m pytest tests/test_search_agent_doris_structured.py -rsv
```

真实检索使用根目录 `.env` 的 `DORIS_HOST` / `DORIS_PORT` / `DORIS_DATABASE` /
`DORIS_USERNAME` / `DORIS_PASSWORD`，不使用 SSH，也不依赖外部 Structured HTTP 服务。
`tests/test_real_llm_retrieval.py` 同时硬检查 Web、KB、Structured 三类 citation，并逐一执行
12 个 Doris 场景；任一正常后端报错、Web/KB 空结果或结构化最少调用未兑现都直接失败。

单 Agent 完整测试：

```bash
python -m pytest tests/test_search_agent_doris_structured.py tests/test_search_agent_prefetch_optimization.py tests/test_retrieval_adapter.py tests/test_evidence_judge_compact_contract.py tests/test_evidence_decision_apply.py -rsv
python -m pytest tests/test_real_llm_retrieval.py -rsv
```

总 Agent 测试：

```bash
python -m pytest tests/test_orchestrator_e2e.py -rsv
python -m pytest tests/test_real_llm_pipeline_e2e.py -rsv
```

## 7. V7 重写链路测试

离线资格、裁决映射、重写与 API/WS 全链路：

```bash
python -m pytest tests/test_rewrite_eligibility.py tests/test_evidence_decision_apply.py tests/test_rewrite_loop_seam.py tests/test_rewrite_outcome_contract.py tests/test_result_projector.py tests/test_talent_program_api.py -rsv
```

真实正向验收（Doris + Web + KB + SearchAgent Evidence Judge + Rewrite LLM）：

```bash
python -m pytest tests/test_v7_real_rewrite.py -rsv
python scripts/run_v7_real_rewrite_acceptance.py --output-dir docs
```

第二条命令额外导出 Langfuse 父级 Trace 与 `docs/v7-real-rewrite-acceptance.json`。验收必须同时满足：SUPPORTED hypothesis、准入 citation、可重写 MergeAction、`eligible=true`、Rewrite LLM 调用、非空 `proposed_rewrites` 和 HITL-2 `has_pending=true`；任一不满足即硬失败。

对指定真实文档导出逐级 RewriteEligibility、阻塞原因和 Langfuse 父级 Trace：

```bash
python scripts/run_v7_document_rewrite_diagnostics.py markdown/04_leader_paper.md --output-dir docs
```

该命令允许文档因证据不足而没有自动重写，但强制 `skipped_paragraph_count > 0` 时
`blocked_reason_counts` 非空，并强制存在 eligible paragraph 时必须真正调用 Rewrite LLM。

## 8. V8 Result 三列数据与 HTTP/WS 回归

先跑完全离线的结果投影、零可重写项恢复、真实路由/Job Runner/业务 WS 契约：

```bash
python -m pytest tests/test_result_projector.py tests/test_rewrite_recovery.py tests/test_talent_program_api.py tests/test_v8_api_result_contract.py -rsv
```

其中 `test_v8_api_result_contract.py` 会从真实 multipart 创建路由启动后台 Job，等待
`RESULT_READY`，再断言：

- `outline`、`document.blocks`、`diagnoses` 非空；正向用例的 `revisions`、`sources` 非空；
- `summary` 数量与实际数组一致，修订、正文块和来源 ID 可相互关联；
- 业务 WS 完整回放四阶段，并包含 Citation、Rewrite、Result Projection 日志；
- `event_seq` 单调递增且最终收到 `result_ready`。

真实服务回归（需要 PostgreSQL、Redis、PDF 解析、DashScope、Web、KB、Doris 配置均可用）：

```bash
python -m api_layer.server
```

随后按 [API_V1_TALENT_PROGRAM.md](API_V1_TALENT_PROGRAM.md) 的完整时序执行 multipart 创建、
业务 WS、`GET /result`、Review 和 `GET /final-document`。真实正向重写仍用：

```bash
python -m pytest tests/test_v7_real_rewrite.py -rsv
python scripts/run_v7_real_rewrite_acceptance.py --output-dir docs
```

离线 HTTP/WS 测试使用确定性外部 Fake，但不会绕过 API 路由、Job Runner、LangGraph、
HITL-2 和 ResultProjector；真实命令负责验证 Web/KB/Doris/LLM 的在线能力。

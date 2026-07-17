# ADR-0027：拆分 SearchAgent LLM 能力并缓存 Structured 健康检查

## 状态

已接受（2026-07-16）。

能力拆分和 Structured 健康缓存仍有效；其中“HypoArgus 生产入口开启 Structured Intent
LLM”的装配决定已由 ADR-0029 取代。当前生产入口固定 `with_llm=False`，Structured 尚未开放，
Web/KB 候选走 `candidate_passthrough`。

本 ADR 修订 ADR-0026 中「真实 retrieval 统一以 `with_llm=False` 运行」的局部决策；
retrieval seam、单段输入契约、verdict 丢弃、上层 judgment 唯一裁决者和 daemon worker
event loop 等其余决策不变。

## 背景

`with_llm` 同时控制 Structured Intent 与 SearchAgent 内部 Evidence Judge。生产入口为避免
双重 LLM 裁决而传 `with_llm=False`，结果也关闭了 Structured Intent，所有段落都降级为
`no_structured_query`。同时，每次单段调用都会远程请求 `/health`；一次三段真实 trace 中
`shared.prefetch` 分别耗时 6.071s、4.161s、4.284s，共 14.516s。

prefetch 还会把一次远程健康结果写入本地 TTL 场景缓存的 `scenario.healthy`。失败状态因此
可能污染后续请求；而 Tool Calling 新路径从静态注册表重建工具，该写入也不是可靠的下游闸门。

## 决策

1. `SearchAgentRuntime.from_env` 增加两个独立能力开关：
   `structured_intent_llm_enabled` 与 `evidence_judge_llm_enabled`。显式能力参数优先，其次为
   兼容参数 `with_llm`，最后读取同名 `SEARCH_AGENT_*` 环境变量。
2. 任一能力开启时只构造一个共享 LLM client。HypoArgus 生产组合固定为 Structured Intent
   开启、内部 Evidence Judge LLM 关闭；后者继续使用 `DeterministicEvidenceJudge` 与
   `SingleJudgeBatchAdapter`。上层 judgment 不变。
3. `StructuredQueryClient` 在长生命周期实例内缓存健康状态：True 默认 60 秒、False 默认
   30 秒（覆盖真实三段调用约 20 秒的首尾间隔，仍显著短于正 TTL）。使用
   `time.monotonic()`、`asyncio.Lock()` 与双重检查合并并发探活；`force=True`
   绕过缓存。
4. `healthy() -> bool` 公共接口不变；新增 `healthy_with_meta()` 为本次调用返回 cache hit、
   是否真实探活、TTL 与状态，供 `shared.prefetch` trace 使用。
5. 场景注册状态与当前服务健康状态分离。prefetch 不再修改缓存的 `Scenario`；
   `structured_healthy` 独立传给 Parallel Sources Flow。服务不健康时只跳过 Structured 路径，
   Web 与 Bisheng KB 继续运行；健康时只向 Intent 暴露注册状态健康的场景工具。
6. Judge 可观测性按实际能力记录：`StructuredLLMBatchEvidenceJudge` 才创建 Langfuse
   `GENERATION` 并计入 `llm_batch_evidence_judge`；`SingleJudgeBatchAdapter` 创建普通 `SPAN`
   （`judge_mode=deterministic`）并计入 `deterministic_batch_evidence_judge`，不得沿用
   `JUDGE_MODEL=qwen-turbo` 形成虚假模型调用。

## 影响

- Structured Intent 能真实绑定 Function Tools；内部 Evidence Judge 仍为确定性代码，上层
  judgment 仍是唯一最终裁决者。
- 连续单段调用在 TTL 内只发生一次 `/health`；并发调用也只执行一次真实探活。
- 正/负 TTL 有界，不形成永久失败状态或无限缓存。
- Deterministic Judge 不再被 Langfuse 标记为 `qwen-turbo` Generation，调用数与模型成本统计
  与真实执行方式一致；普通批次与 Gap Retrieval 同时受此约束。
- 不改变 `SearchAgentInputState`、`SearchAgentOutputState`、`Source`、citations reducer、主图
  拓扑、单段调用契约、Gap Retrieval、Citation 准入或上层 judgment。
- `with_llm=True/False` 保留明确兼容行为；未传任何参数时读取新环境变量，变量缺失时保持
  历史默认（两个能力均开启）。

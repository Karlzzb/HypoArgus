# SearchAgent V12 接入 HypoArgus:领导的设计选择与边界澄清

> 本文沉淀 SearchAgent V12(子智能体)接入 HypoArgus(主智能体)时,领导做的五项关键决策,以及我们在复现 trace 过程中对"Judge / Verdict / judgment"三个易混概念的逐步澄清。文档不进 git,仅作接手者参考。
>
> 关联文件:
> - 主仓:`E:\Work\GXY\pythonCode\HypoArgus\`
> - 子智能体:`E:\Work\GXY\pythonCode\search_agent-main\`
> - 领导原 trace:`docs/trace-ae9d7ef22491f7059f8305fae730c1e3.json`(注意:文件已被本会话覆盖为本次复现的 trace,trace.id = `b090d57dd8785cf6dc6c2af9b73d5e8b`,非文件名所述)

> **2026-07-16 维护修订（优先于下文全部历史代码片段）**：当前 HypoArgus 生产入口按
> ADR-0029 固定 `with_llm=False` + `evidence_output_mode="candidate_passthrough"`。SearchAgent
> 完成 Web/KB 检索、合并、去重、排序后，把非空候选直接包装进现有
> EvidenceItem → CitationRecord → Source 传输链；**不调用 LLM Judge，也不调用确定性
> Judge，不产生 SUPPORT/REFUTE/NEUTRAL 判定意见**。兼容字段中的 `SUPPLEMENT` 只是传输
> 占位。`state.citations` 保留 citation id、原文片段和 URL/KB locator，最终事实裁决只由
> HypoArgus `judgment` 完成。下文关于 Structured Intent LLM、确定性 Judge 和旧组合矩阵
> 均是初始接入或 ADR-0027/0028 阶段的历史分析，不描述当前生产路径。

---

## 1. 背景

### 1.1 两个项目的角色

| 项目 | 角色 | 入口 |
|---|---|---|
| **HypoArgus** | 论证驱动型文档修订多智能体系统(主智能体) | `src/runtime/run_real.py` |
| **search_agent-main(V12)** | 真实检索子智能体,被 vendored 进 HypoArgus 的 `src/infra/search_agent_vendor/` | `src/infra/search_agent_vendor/search_agent/api.py` |

### 1.2 HypoArgus 流水线(7 阶段)

```
START → parse+partition → hitl1 → hypothesis_propose → retrieval → judgment → rewrite_loop → hitl2 → END
```

retrieval 节点产 `citations`;judgment 节点吃 `citations` 判 argument/hypothesis 终态;rewrite_loop 据终态逐段提议重写;hitl2 终稿确认。

### 1.3 接入关系

领导把 V12 整个**作为 vendored 源码**放进 HypoArgus 的 `src/infra/search_agent_vendor/`,通过 `agents/retrieval/agent.py` 的 `real_retrieval` 适配器接到 retrieval 节点上。初始接入保持源码原样；共同维护阶段已按 ADR-0027/0028/0029 修改 vendored 内部能力拆分、缓存和候选直通逻辑。

---

## 2. 领导的五项接入决策

### 2.1 决策清单

| # | 决策 | 代码落点 |
|---|---|---|
| ① | V12 负责检索与候选 citation 传输，**不负责任何事实裁决** | `candidate_passthrough` 跳过全部 Evidence Judge；judgment 由 `QwenJudgmentLlmClient` 完成 |
| ② | HypoArgus 生产运行时固定关闭 SearchAgent LLM | `SearchAgentRuntime.from_env(with_llm=False, evidence_output_mode="candidate_passthrough")` |
| ③ | **丢弃** V12 的 `TaskDecision.verdict` | `agents/retrieval/contract.py:90-131` 的 `map_citations` 只遍历 `output.citations`,不读 verdict |
| ④ | **vendor 源码而非装 Wheel** | `src/infra/search_agent_vendor/search_agent/` 解出的 `.py`;`pyproject.toml:73` `where=["src","src/infra/search_agent_vendor"]` 让 `search_agent` 当顶层包被发现 |
| ⑤ | `CitationRecord → Source` 类型转换 | `agents/retrieval/contract.py:map_citations` 把 V12 的 `CitationRecord` 映射成 `infra.retrieval.Source`(`origin`/`locator` 可溯源) |

### 2.2 决策证据(代码引用)

**决策 ②：拆分 LLM 能力（当前实现）**

`src/agents/retrieval/agent.py:111-126`:
```python
class _LazySearchAgentRuntime:
    """...
    ``from_env(with_llm=False)`` 走 ``EvidenceRetrievalDependencies.defaults``:构造四个
    httpx client(首请求绑 worker loop)+ 确定性 ``DeterministicEvidenceJudge``、不调 LLM、
    不需 VOLCANO/BISHENG 凭证即可构造(凭据校验在请求期才触发)。本 proxy 的 ``ainvoke``
    经 :func:`run_coroutine_threadsafe` 在 worker loop 上执行——runtime 构造与首请求都在
    worker loop、httpx client 绑之,无 loop-bind 炸点。

    丢弃 ``TaskDecision.verdict``(Q1:judgment 重判、无双倍 LLM 成本)——``map_citations``
    不读 verdict。
    """
    async def ainvoke(self, payload: Any) -> dict[str, Any]:
        from search_agent.api import SearchAgentRuntime
        runtime = self._runtime
        if runtime is None:
            with self._lock:
                runtime = self._runtime
                if runtime is None:
                    runtime = SearchAgentRuntime.from_env(
                        structured_intent_llm_enabled=True,
                        evidence_judge_llm_enabled=False,
                    )
                    self._runtime = runtime
        return cast(dict[str, Any], await runtime.ainvoke(payload))
```

**决策 ③:`map_citations` 不读 verdict**

`src/agents/retrieval/contract.py:90-131`:
```python
def map_citations(output: SearchAgentOutputState) -> dict[str, list[Source]]:
    """...
    全映射(ACCEPTED + DEGRADED):``status`` 非拒(...)的 citation 全落 ``citations``;
    ``Source`` schema 无 status 字段(Q2 不动),故全映射让 judgment 按内容自加权。
    **verdict 丢弃**(Q1:judgment 重判、无双倍 LLM 成本)。
    """
    task_id_to_item_id: dict[str, str] = {
        result.task_id: result.item_id for result in output.results  # ← 只取 item_id,不读 decision
    }
    out: dict[str, list[Source]] = {}
    for citation in output.citations:                                # ← 只遍历 citations
        kind = SOURCE_TYPE_TO_KIND[citation.source_type]
        source = Source(
            source_id=citation.citation_id,    # ← citation_id
            kind=kind,                            # ← source_type
            origin=citation.source_name,         # ← source_name
            title=citation.title,
            snippet=citation.content,             # ← content(非 summary)
            locator=citation.url,
        )
        for task_id in citation.task_ids:
            item_id = task_id_to_item_id.get(task_id)
            if item_id is None:
                continue
            out.setdefault(item_id, []).append(source)
    return out
```

**决策 ④:vendor 源码 + 包发现**

`pyproject.toml:63-73`:
```toml
[tool.setuptools]
package-dir = {"" = "src"}            # 扁平 src 布局
include-package-data = true
py-modules = ["domain", "original_paragraphs", "partition", "status_machine", "tree_invariants"]

[tool.setuptools.packages.find]
# `src/` 发现主仓顶层裸包;`src/infra/search_agent_vendor/` 让 vendored 子智能体
# 以 `search_agent` 顶层包被发现
where = ["src", "src/infra/search_agent_vendor"]
```

`src/infra/search_agent_vendor/README.md:38-40`:
> **不改 V12 源码**:PRD 硬约束:vendor 源码原样,不改 V12 内部逻辑。脱敏 / 审计 / 映射在 Slice 2 适配器侧承载。

---

## 3. 完整架构图

```
┌─────────── HypoArgus 主图(领导的代码)─────────────────────────────────┐
│                                                                          │
│  START → parse+partition → hitl1 → hypothesis_propose                    │
│                                                          │               │
│                                                          ▼               │
│  ┌───────────── retrieval 节点 ─────────────┐    ┌── judgment 节点 ──┐   │
│  │ real_retrieval (agents/retrieval/agent.py)│    │ QwenJudgmentLlmClient │   │
│  │   ↓ 调用                                  │ →  │ (qwen-max LLM 调用)   │   │
│  │ V12 SearchAgentRuntime (with_llm=False)  │    │                      │   │
│  │   ↓ ainvoke                              │    │ 读 state.citations   │   │
│  │   ↓ 经 map_citations 取 citations         │    │ 写 arg/hyp 终态       │   │
│  │   ↓ 写 state.citations                    │    │                      │   │
│  └──────────────────────────────────────────┘    └──────────────────────┘   │
│                                                                          │
│  → rewrite_loop → hitl2 → END                                            │
└──────────────────────────────────────────────────────────────────────────┘

         ┌─────────── V12 子图(vendored,with_llm=False 时)──────────┐
         │                                                            │
         │  retrieval 部分:真的联网跑                                 │
         │   web.search ×N  public_kb.retrieve ×M  web.fetch ×K       │
         │   candidate.merge / numeric.verify / slot.aggregate         │
         │       ↓ 产 EvidenceCandidate 列表                          │
         │                                                            │
         │  Judge 节点位置(拓扑硬编进 V12 LangGraph,不能 skip):    │
         │  ┌──────────────────────────────────────────────────┐     │
         │  │ with_llm=True  → StructuredLLMEvidenceJudge(调 LLM)│     │
         │  │ with_llm=False → DeterministicEvidenceJudge(词法桩,0 秒) │ ← 领导选这条
         │  └──────────────────────────────────────────────────┘     │
         │       ↓ 产 JudgeResult,封装进 TaskDecision.verdict        │
         │                                                            │
         │  出口:SearchAgentOutputState{                              │
         │      citations: [...],                                      │
         │      results: [{task_id, item_id, decision(verdict)...}]   │
         │  }                                                          │
         └──────────────────────────┬─────────────────────────────────┘
                                    │
                                    │ 领导的 map_citations 边界
                                    │ (contract.py:114-130)
                                    │ 只取 citations,丢 verdict
                                    ▼
                              state.citations
```

### 3.1 V12 架构是一个子图,但被适配器调用 N 次(段落数)

V12 架构上**是**一个 LangGraph 子图(内部 InputState / InternalState(tasks/claims/candidates)/ 三路并行搜索 Web / Structured / KB / 合并去重,见上图)。但领导的适配器 `real_retrieval`(`agents/retrieval/agent.py:175-205`)是个 **for 循环**,对**每个段落**调一次 V12:

```python
def real_retrieval(argument_tree, hypotheses, ..., paragraph_list, *, runtime):
    payloads = build_search_agent_payload(...)   # 按段展开成 N 个 payload
    citations = {}
    for payload in payloads:                     # ← N 段 = N 次循环
        output_dict = _invoke_sync(runtime, payload)   # ← 每次调一次 V12 完整子图
        output = SearchAgentOutputState.model_validate(output_dict)
        for item_id, sources in map_citations(output).items():
            citations.setdefault(item_id, []).extend(sources)
    return citations
```

`build_search_agent_payload`(`contract.py:197`)按 `for record in paragraph_list:` 产出 N 个 `SearchAgentInputState`(每个对应一段)。所以 trace 里会看到 N 个 `LangGraph` 跨度,每个跨度都是 V12 一次**完整运行**(prefetch → structured → task → batch_judge → gap.retrieve → finalize)。本次复现输入是 3 段(`p0001`/`p0002`/`p0003`),trace 里就有 3 个 V12 子图跨度(详见 §8)。

> 这条边界源于 V12 自己的契约——`contract.py:166` docstring 明写:"V12 ``ainvoke`` 单段输入(``paragraph: ParagraphInput``),故适配器按段展开为多条 payload、逐段 ainvoke、汇总 citations。" 改不了,除非改 V12 源码,而领导承诺不改。

---

## 4. 三个 Judge 的区分(最易混淆点)

V12 和 HypoArgus 各有自己的 judge,它们是**不同范畴的东西**,**不存在互相替换**的关系。

| 代号 | 是什么 | 代码在哪 | 调 LLM 吗 | 谁控制是否启用 |
|---|---|---|---|---|
| **A** | V12 的 LLM judge(`StructuredLLMEvidenceJudge` + `StructuredLLMBatchEvidenceJudge`) | `search_agent/evidence_retrieval/evidence_judge.py:130,148` | ✅ 调(用 V12 自己的 `LLM_KEY`/`LLM_MODEL`) | `with_llm=True` 时启用 |
| **B** | V12 的词法桩(`DeterministicEvidenceJudge`) | `search_agent/evidence_retrieval/evidence_judge.py:115` | ❌ 不调,纯词法重叠 | `with_llm=False` 时启用 |
| **C** | HypoArgus 的 judgment 节点(`QwenJudgmentLlmClient`) | `src/infra/llm_adapters.py` + `src/agents/judgment/` | ✅ 调(用 `DASHSCOPE_API_KEY`/qwen-max) | **永远跑**,与 `with_llm` 无关 |

### 4.1 关键认知

- `with_llm` 是 **V12 自己的开关**(`search_agent/api.py:52` 的 `from_env` 入参),只决定 V12 内部用 A 还是用 B
- **C 永远跑**,因为 C 是 HypoArgus 主图里一个独立的节点,不在 V12 子图内,与 `with_llm` 毫无关系
- 这三者**不存在"二选一"**——A/B 是 V12 内部互斥,V12(A 或 B)与 C 是**串联**关系,V12 在前产 citations,C 在后基于 citations 重判

### 4.2 三个 judge 判什么的差异

| 维度 | V12 内部 Judge(A 或 B) | HypoArgus 的 judgment 节点(C) |
|---|---|---|
| 判什么 | 证据 vs claim 的**关系**(`EvidenceRelation.SUPPLEMENT/NEUTRAL` 等) | argument/hypothesis 的**终态**(`credible/doubtful/supported/refuted`)+ merge(12 格矩阵)+ impact(传导)+ consistency(批注)五合一 |
| 输出 | `JudgeResult`(relation、confidence、quoted_spans)→ 封进 `TaskDecision.verdict` | `argument.status`、`hypothesis.status` → 落最终态 |
| 走 LLM 吗 | A 走,B 不走 | 永远走 |

---

## 5. `with_llm=False` 参数的真实作用范围

`search_agent/api.py:48-83`(`SearchAgentRuntime.from_env`):
```python
@classmethod
def from_env(cls, *, with_llm: bool = True, callbacks: list[Any] | None = None) -> "SearchAgentRuntime":
    """Create runtime from environment configuration."""
    config = EvidenceRetrievalConfig.from_env()
    cb = list(callbacks or [])
    callback = get_langfuse_callback()
    if callback is not None:
        cb.append(callback)

    if with_llm:                                       # ← V12 默认行为(未被领导选)
        llm = OpenAICompatibleChatClient.from_env(...)
        if llm is None:
            raise SearchAgentConfigurationError(
                "LLM_KEY / LLM_BASE_URL / LLM_MODEL is not configured. ..."
            )
        dependencies = EvidenceRetrievalDependencies.with_llm(config, llm)
        # ↑ 装 A:StructuredLLMEvidenceJudge + StructuredLLMBatchEvidenceJudge(调 LLM)
    else:                                              # ← 领导选了这条
        dependencies = EvidenceRetrievalDependencies.defaults(config)
        # ↑ 装 B:DeterministicEvidenceJudge(词法桩,不调 LLM)

    graph = build_search_agent_graph(config, dependencies, callbacks=cb or None)
    return cls(config=config, dependencies=dependencies, graph=graph, callbacks=cb)
```

### 5.1 `defaults()` 工厂装 B

`search_agent/evidence_retrieval/dependencies.py:51-57`:
```python
@classmethod
def defaults(cls, config: EvidenceRetrievalConfig) -> "EvidenceRetrievalDependencies":
    return cls(
        web_search=VolcanoWebSearchClient(config),
        web_fetcher=WebContentFetcher(config),
        kb_client=BishengRetrieveClient(config),
        structured_client=StructuredQueryClient(config),
        judge=DeterministicEvidenceJudge(),   # ← V12 自带的桩,不是领导写的
    )
```

### 5.2 `with_llm` 不影响 HypoArgus 的 judgment 节点

无论 `with_llm=True` 还是 `False`:
- HypoArgus 主图的 `judgment` 节点(`agents/judgment/`)永远会被 LangGraph 拓扑调度
- `QwenJudgmentLlmClient`(`src/infra/llm_adapters.py`)永远调 `DASHSCOPE_API_KEY`(qwen-max)
- 与 V12 的 `with_llm` 配置完全无关

---

## 6. 四种组合对照表(穷举 `with_llm` × `map_citations`)

| `with_llm` | V12 内部 judge | V12 产出的 verdict | HypoArgus 的 judgment 节点(C) | 最终态谁说了算 | LLM 成本 |
|---|---|---|---|---|---|
| `True`(假设,未选) | A 跑,调 LLM | A 产真实 verdict | **照常跑,调 LLM** | C 覆盖 V12 verdict(`map_citations` 丢) | **双倍**(A + C 都调 LLM) |
| `False`(**领导选的**) | B 跑,0 秒 | B 产占位 verdict | **照常跑,调 LLM** | C 重判终态 | **单倍**(只有 C 调 LLM) |

> 领导选 `False` 的理由:**V12 的 verdict 反正要被 `map_citations` 丢,那 V12 内部何必再花 LLM 钱去产一个注定要丢的 verdict?用 0 秒桩跑一遍把拓扑位置占住就行。**

---

## 7. 为什么 `DeterministicEvidenceJudge` 跑 0 秒

`search_agent/evidence_retrieval/evidence_judge.py:115-127`:
```python
class DeterministicEvidenceJudge:
    """Conservative no-LLM fallback suitable for tests and degraded operation."""
    async def judge(self, task: RetrievalTask, candidate: EvidenceCandidate, context=None) -> JudgeResult:
        # 把 target_text 切成词
        target_terms = set(re.findall(r"[\w\u3400-\u9fff]+", task.target_text.lower()))
        content = candidate.content.lower()
        # 数 target_text 里的词有多少出现在 candidate.content 里
        overlap = sum(term in content for term in target_terms) / max(1, len(target_terms))
        # 重叠 ≥ 0.25 就说"SUPPLEMENT"(补充),否则"NEUTRAL"(无关)
        relation = EvidenceRelation.SUPPLEMENT if overlap >= 0.25 else EvidenceRelation.NEUTRAL
        quote = candidate.content[:160] if relation == EvidenceRelation.SUPPLEMENT else ""
        return JudgeResult(
            relation=relation,
            confidence=min(0.55, overlap),
            directness=0.2 if relation == EvidenceRelation.SUPPLEMENT else 0,
            reason="Conservative lexical fallback; no direct factual direction inferred.",
            quoted_spans=[quote] if quote else [],
            covered_slots=[],
            missing_slots=task.required_slots,
        )
```

### 7.1 什么叫"词法桩"

- **桩(stub)**:接口签名和真 judge 一模一样(都叫 `judge()`,都返 `JudgeResult`),但**内部逻辑被掏空**——不调 LLM,只用最笨的词法匹配代替
- **词法(lexical)**:纯正则切词 + 数词重叠率,无语义理解
- **0 秒的原因**:没有网络、没有 LLM、没有 I/O 等待,只有 CPU 数几个词——微秒级,trace 精度是毫秒,显示为 `0.0s`

trace 中的 `batch_judge.batch_001 (0.0s)` 即此桩。

---

## 8. trace 证据(本次复现)

### 8.1 retrieval 节点下有 3 个 V12 子图(每段一个)

```
07:08:51.012 (45.7s) | retrieval
├── 07:08:53.642 (12.8s) | LangGraph ← 子图 1(p0001,main_claim,1 forward)
├── 07:09:06.477 (20.2s) | LangGraph ← 子图 2(p0002,evidence,1 forward + 3 reverse)
└── 07:09:26.684 (10.0s) | LangGraph ← 子图 3(p0003,sub_claim,1 forward)
                                       (调用间开销 2.7s)
```

每个子图对应一段段落,内部跑完整 V12 拓扑:

```
1. request.validate / request.prepare          校验+准备入参
2. shared.prefetch (4-6s)                       预热共享资源(Bisheng 连接 / httpx client)
3. structured.intent                           调结构化 DB(LLM 判是否需要查)
4. structured.tool_call / tool_execute / result 调结构化 DB 工具
5. structured.candidate_map                    把结构化结果映射成候选证据
6. task.forward:N (per argument)              为 argument 正向取证
   ├── claim.atomize                          把 argument 拆成原子 claim
   ├── web.search ×4  (Volcano 全网,并行)     联网搜
   ├── public_kb.retrieve ×1 (Bisheng)        知识库查
   ├── web.filter                             过滤 web.search 结果
   ├── web.fetch (1.3s)                       抓取过滤后 URL 的全文
   ├── candidate.merge                        合并所有源候选
   ├── numeric.verify                         数值校验(如"20%")
   ├── slot.aggregate                         填进 required_slots
   ├── gap.analyze                            看缺什么
   └── verification.forward                   正向验证收尾
7. task.reverse:N (per hypothesis)            为 hypothesis 反向取证(只有子图 2 有)
   ├── ... (同 forward 的中后段 + hypothesis.normalize)
   └── verification.reverse
8. batch_judge.batch_00X (0.0s)               V12 内部 Judge(DeterministicEvidenceJudge)
                                                产出 TaskDecision.verdict → 被 map_citations 丢
9. gap.retrieve (per task)                    gap.analyze 发现缺槽 → 补一轮联网搜
10. gap.batch_judge (0.0s)                    对补搜结果再判一次(同样 0 秒)
11. pair.consistency                          (子图 2 才有)交叉一致性检查
12. parallel.finalize / request.finalize       收尾
```

### 8.2 45.7s 的时间分布

| 阶段 | 子图 1 | 子图 2 | 子图 3 | 三子图累计 | 占比 | 干什么 |
|---|---|---|---|---|---|---|
| `shared.prefetch` | 6.1s | 4.2s | 4.3s | **14.6s** | **32%** | 预热 Bisheng 连接 + httpx client 绑 loop(每个 V12 调用都重跑) |
| `task.forward/reverse` | 4.4s | 7.9s(4 并行) | 3.2s | **15.5s** | **34%** | 主检索循环(web.search + KB + filter + fetch + merge + verify) |
| `gap.retrieve` | 1.9s | 7.8s(4 并行) | 2.1s | **11.8s** | **26%** | gap.analyze 发现缺槽后补搜 |
| 框架开销 + 0 秒桩 | ~0.4s | ~0.3s | ~0.4s | 1.1s | 2% | validate/prepare/finalize/batch_judge |
| 子图小计 | 12.8s | 20.2s | 10.0s | 43.0s | 94% | |
| 调用间开销 | | | | 2.7s | 6% | V12 构造 + ainvoke 桥接 |
| **合计** | | | | **45.7s** | **100%** | |

**task 内部时间细分**(以子图 2 的 4 个并行 task 为例,每个 wall ≈ 7.9s):

| 子阶段 | wall | 说明 |
|---|---|---|
| `claim.atomize` | 0.0s | 切原子 claim,纯 CPU |
| `web.search × 4`(并行) | ~0.8s | Volcano 全网搜,4 个查询并行,wall = max(0.5-0.8s) |
| `public_kb.retrieve` | 0.1s | Bisheng KB,内网快 |
| `web.filter` | 0.1s | 过滤 web.search 结果 |
| **`web.fetch`** | **~1.3s** | **抓过滤后 URL 全文——单 task 里最大头** |
| `candidate.merge` / `numeric.verify` / `slot.aggregate` | 0.1s | 合并 + 数值校验 + 填槽 |
| `gap.analyze` | 0.1s | 分析还缺什么 |

**全网累计**(跨 3 子图):
- 30 次 `web.search`(累计 CPU 时间 28.9s,但并行 wall 只 6-8s)
- 12 次 `web.fetch`(累计 16.5s,wall ~6s)
- 12 次 `public_kb.retrieve`(累计 1.2s)

**一句话**:**32% 预热连接 + 34% 主检索循环 + 26% 补搜**。在主循环里,`web.fetch` 抓网页全文是单 task 最大头(每 task ~1.3s),`web.search` 4 并行 wall ~0.8s,KB 极快 0.1s。

> 注:`shared.prefetch` 14.6s 是非生产性的——每个 V12 调用都重跑一遍。如果 V12 改成"一次调用处理所有段落",理论上能省 2 × 4-6s = 8-12s。但 V12 的 `SearchAgentInputState` 设计是单段输入(`contract.py:166` docstring:"V12 ``ainvoke`` 单段输入"),改不了——除非改 V12 源码,而领导承诺不改。

### 8.3 V12 内部 Judge 跑了,但是 0 秒

```
07:08:53.674  12.8s | SearchAgentEvidenceRetrieval  ← V12 子图 1(p0001)
  07:08:53.692   6.1s | shared.prefetch
  07:09:00.038   4.4s | task.forward.10d93c6f-...:task:1
    07:09:00.039   0.0s | claim.atomize
    07:09:00.058   0.8s | web.search      ← 真实联网检索
    07:09:00.063   0.2s | public_kb.retrieve  ← Bisheng KB
    07:09:00.896   0.6s | web.search
    ...
    07:09:04.238   0.0s | candidate.merge
    07:09:04.394   0.0s | numeric.verify
    07:09:04.395   0.0s | slot.aggregate
    07:09:04.396   0.1s | gap.analyze
    07:09:04.454   0.0s | verification.forward
  07:09:04.257   0.0s | batch_judge.batch_001   ← ★ V12 内部 Judge 跑了,0 秒 = DeterministicEvidenceJudge
  07:09:06.417   0.0s | gap.batch_judge          ← 同样 0 秒
  07:09:06.422   0.0s | parallel.finalize
  07:09:06.437   0.0s | request.finalize
```

`batch_judge.batch_001 (0.0s)` = `DeterministicEvidenceJudge` 跑了一遍,产 `JudgeResult`,封装进 `TaskDecision.verdict`,然后在 `map_citations` 出口被丢。

### 8.4 HypoArgus 的 judgment 节点跑了,3.7 秒 LLM 调用

```
07:09:36.666..07:09:40.381 (3.7s) | judgment
07:09:36.675   3.7s | ChatOpenAI   ← qwen-max LLM 调用,这是 HypoArgus 的 QwenJudgmentLlmClient
```

产出的终态:
- `n0001` 的 3 个假说分别判为 `doubtful`(oppose)/ `supported`(advance)/ `supported`(expand)

### 8.5 `citations` channel 在最终态为空(非 bug)

retrieval 节点跑完写了 `state.citations`,judgment 节点读 `citations` 后判终态。最终态 snapshot 时 `citations` 已被消费(或被 judgment 节点读后清),故 `output.citations = {}`。这是 LangGraph channel 设计,不是 bug。

`tests/test_real_retrieval_e2e.py:126` 直接断言 `citations` 非空,说明该测试跑的图拓扑/取态时机与 `tests/test_e2e_real_langfuse.py` 不同(后者只断言 `final_document` 非空 + trace 落地)。

---

## 9. 易混概念逐步澄清记录

### 9.1 一开始我们的混淆

> "Judge(利用LLM对前面的Search做判断动作)在前,Verdict是对Judge的最终结论在后。如果领导只替换了 Verdict,那是不是 Judge 还是用的我们的,只是最后的封装输出用的是 Verdict?"

**纠正**:领导没有"替换"任何 V12 代码。V12 的 Judge 拓扑位置原样保留,跑的是 V12 **自带的桩** `DeterministicEvidenceJudge`(不是 V12 的 LLM judge,也不是领导的 judge)。V12 的 Verdict 字段也跑了(桩产出了 `JudgeResult`),只是值在 `map_citations` 出口被丢。

### 9.2 第二轮混淆

> "我们的 Judge 领导接了进去,代码放进去了,只是没有用,但是我们跑流程的时候还是会跑到我们的 judgment,跑完领导又用自己的 judgment LLM 重判;然后 Verdict 代码是直接没有接进来"

**纠正**:
- V12 的 Judge **code 接进来了**(vendor 在 `evidence_judge.py`),**拓扑位置也跑了**(trace 里 `batch_judge.batch_001 0.0s` 就是它),但跑的是**桩版本**而非 LLM 版本
- V12 的 Verdict **code 也接进来了**(`TaskDecision` 数据结构在 V12 里),**也跑了**(桩产出了 verdict 值),只是 verdict **值**在 `map_citations` 出口被丢
- 所以"Verdict 没接进来"是不准确的——code 全在,run 也跑了,只是 value 被丢

### 9.3 第三轮混淆(关于 `with_llm` 的作用范围)

> "V12 的 judge 是 DeterministicEvidenceJudge,HypoArgus 的 judgment 节点是 QwenJudgmentLlmClient,他们之间跑谁的用 with_llm=False 参数来决定?如果是 true 的话跑的就是 DeterministicEvidenceJudge,不跑 QwenJudgmentLlmClient"

**纠正**(完全反了):
- `with_llm=True` → V12 内部跑 `StructuredLLMEvidenceJudge`(LLM judge,**不是**桩),HypoArgus 的 `QwenJudgmentLlmClient` **照常跑**
- `with_llm=False` → V12 内部跑 `DeterministicEvidenceJudge`(桩),HypoArgus 的 `QwenJudgmentLlmClient` **照常跑**
- HypoArgus 的 judgment 节点**不管 `with_llm` 是 true 还是 false 都会跑**
- `with_llm` 只控制 V12 内部用 A 还是用 B,**完全不影响** C

---

## 10. 一句话总结

> **V12 的 Judge 和 Verdict 代码都在、都跑了,但 Judge 跑的是 V12 自带的词法桩(因为 `with_llm=False`),Verdict 的值在 `map_citations` 出口被丢弃。领导的 HypoArgus `judgment` 节点用 qwen-max 拿 V12 采集的 citations 重新判一遍,才是最终态的真相源。`with_llm` 只控制 V12 内部用 LLM judge 还是词法桩,不影响 HypoArgus 的 judgment 节点(它永远跑)。领导选 `False` 是为了不让 V12 浪费 LLM 钱去产一个注定要被丢的 verdict。**

---

## 附录:复现步骤

1. `cd E:\Work\GXY\pythonCode\HypoArgus`
2. 创建 venv:`python -m venv .venv`
3. 装依赖:`./.venv/Scripts/python.exe -m pip install -e ".[dev]"`(注意:`pyproject.toml` 漏列 `pytest-asyncio`,要手动 `pip install pytest-asyncio`)
4. 配 `.env`:从 `search_agent-main/.env` 整体复制,追加 `DASHSCOPE_API_KEY`(= `LLM_KEY` 同值)+ `DASHSCOPE_MODEL=qwen-max`
5. 配 vendored `.env`:`cp src/infra/search_agent_vendor/search_agent.env.example src/infra/search_agent_vendor/search_agent/.env`
6. 离线门:`./.venv/Scripts/python.exe -m pytest -m "not real_llm" -q`(基线 601 passed,40 skipped)
7. 复现领导:`./.venv/Scripts/python.exe -m pytest tests/test_e2e_real_langfuse.py -rsv`

# HypoArgus 架构文档

论证驱动型文档修订多智能体系统架构说明。

## 1. 整体流程

HypoArgus 将文档修订拆解为清晰的流水线，每个环节各司其职：

```
原始文档
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ① 解析与切分 (parse+partition)                                │
│    输入：原始文本 bytes                                        │
│    输出：论证树 + 段落列表 + 查询时间范围                      │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ② 人工确认切分 (hitl1)                                        │
│    输入：论证树 + 段落列表                                     │
│    输出：确认继续 / 驳回重跑（有限次）                         │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ③ 结构化预取 (structured_prefetch)                           │
│    输入：文档上下文                                            │
│    输出：结构化快照（专业/地区/年份等锚点数据）                │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ④ 假说生成 (hypothesis_propose)                              │
│    输入：论证树 + 段落摘要 + 结构化锚点                        │
│    输出：每个论据节点的候选修订假说（六角度可证伪假说）        │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑤ 检索验证 (retrieval)                                       │
│    输入：论证树 + 假说 + 查询时间范围 + 会话上下文            │
│    输出：引用来源列表（citations）                             │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑥ 裁决判定 (judgment)                                        │
│    输入：论证树 + 假说 + 引用来源 + 段落列表                  │
│    输出：原文可信度判定 + 假说终态 + 合并决策 + 影响传导      │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑦ 重写提议 (rewrite_loop)                                    │
│    输入：论证树 + 引用来源 + 段落列表 + 会话上下文            │
│    输出：重写计划 (rewrite_map) + 提议重写文本                │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ ⑧ 人工确认终稿 (hitl2)                                       │
│    输入：原始段落 + 提议重写                                  │
│    输出：最终文档（确认/编辑/驳回各段提议）                   │
└─────────────────────────────────────────────────────────────┘
    ↓
最终文档
```

### 核心设计原则

- **单向流动**：流程严格单向推进，除 hitl1 可有限次驳回重跑外，其他环节不回退
- **降级保护**：任何环节失败都有降级策略，确保能输出结果（最差情况保留原文）
- **人工把关**：两个人工确认关卡确保质量（hitl1 确认切分、hitl2 确认终稿）
- **字节忠实**：未被修改的段落逐字节保留原文，不做任何改动

## 2. 各环节详细说明

### 2.1 解析与切分 (parse+partition)

**职责**：
- 将原始文档切分为段落（确定性算法，零 LLM）
- 解析每段的论证结构（论点、论据、限定条件等）
- 提取文档涉及的时间范围（供后续检索使用）
- 生成段落摘要（避免后续环节重复读取长文本）

**输入**：
- `original_doc`: bytes（原始文档）

**输出**：
- `argument_tree`: 论证树（每个节点是一个论点/论据）
- `paragraph_list`: 段落列表（含原文、摘要、归属的论证节点）
- `query_time_range`: 查询时间范围（起止时间 + 理由）
- `original_paragraphs`: 只读原文段落表（字节级无损存储）

**Prompt 位置**：
- 解构子图：`src/agents/parser/deconstruct/nodes.py`（agentkit 子图定义）
- 时间提取：`src/agents/parser/deconstruct/nodes.py:135` `_extract_query_time_range`
- LLM adapter：`src/infra/llm_adapters.py` `QwenParseLlmClient`

**失败降级**：
- 返回空论证树 + 默认时间范围 + 仅含原文的段落列表

### 2.2 人工确认切分 (hitl1)

**职责**：
- 让用户确认段落切分是否合理
- 提供驳回重跑机会（最多 3 次）
- 超限后向前推进并标记 `partition_retry_exhausted`

**输入**：
- `argument_tree`: 论证树
- `paragraph_list`: 段落列表
- `retry_count`: 当前重试次数

**输出**：
- `hitl1_route`: 路由决策（CONTINUE / REPLAY）
- `partition_retry_count`: 更新后的重试计数
- `argument_tree`: 可能经过人工编辑的论证树

**Prompt 位置**：
- 无 LLM prompt（纯人工交互）
- Gate 实现：`src/runtime/cli_gates.py` `CliHitl1Gate`（CLI 交互）
- Gate 实现：`src/runtime/gates.py` `InterruptHitl1Gate`（异步中断）

**失败降级**：
- 非 tty 环境自动 SKIP（保守策略）

### 2.3 结构化预取 (structured_prefetch)

**职责**：
- 在生成假说前，预先从结构化数据库获取锚点信息
- 提供专业、地区、年份等确定性上下文
- 减少假说生成阶段的盲目性

**输入**：
- `paragraph_list`: 段落列表
- `session_context`: 会话上下文

**输出**：
- `grounding_snapshots`: 结构化快照列表（专业信息、地区数据等）

**Prompt 位置**：
- 场景选择器：`src/agents/hypothesis/structured_prefetch.py`（确定性，无 LLM）
- Doris 查询：`src/infra/search_agent_vendor/search_agent/evidence_retrieval/providers/doris_query.py`
- 18 个场景模板：`src/infra/search_agent_vendor/search_agent/evidence_retrieval/structured/scenarios/*.yaml`

**失败降级**：
- 返回空快照列表，不阻塞后续流程

### 2.4 假说生成 (hypothesis_propose)

**职责**：
- 为每个论据节点生成可证伪的修订假说
- 采用六角度生成法：假设/失效模式/边界条件/竞争解释/预言/反事实
- 每个假说带有证伪条件和具体检索查询
- 注入预取的结构化锚点，提高假说质量

**输入**：
- `argument_tree`: 论证树
- `paragraph_list`: 段落列表（取段落摘要，不读全文）
- `grounding_snapshots`: 结构化锚点

**输出**：
- `hypotheses`: 字典 `{argument_id: [Hypothesis, ...]}`（每个假说状态为 pending）

**Prompt 位置**：
- 主生成逻辑：`src/agents/hypothesis/agent.py` `propose_hypotheses`
- 六角度常量：`src/agents/hypothesis/external.py:142` `HYPOTHESIS_ANGLES`
- LLM adapter：`src/infra/llm_adapters.py` `QwenHypothesisLlmClient`
- Hypothesis 契约：`src/agents/hypothesis/contract.py`（定义 `text`/`refute_condition`/`web_query`/`angle`/`grounding_result_ids` 字段）

**关键字段**：
- `text`: 假说陈述
- `refute_condition`: 什么情况下假说被证伪
- `web_query`: 具体检索查询（实体+数值+年份，≤120字）
- `angle`: 六角度之一
- `grounding_result_ids`: 绑定的结构化锚点 ID

**失败降级**：
- 该节点返回空假说列表，不阻塞其他节点

### 2.5 检索验证 (retrieval)

**职责**：
- 批量检索原文论据和假说的支撑证据
- 整合全网检索、知识库检索、结构化查询三路结果
- 返回统一的引用来源列表

**输入**：
- `argument_tree`: 论证树
- `hypotheses`: 假说字典
- `query_time_range`: 查询时间范围
- `session_context`: 会话上下文
- `paragraph_list`: 段落列表

**输出**：
- `citations`: 引用来源字典 `{argument_id/hypothesis_id: [Source, ...]}`
- `evidence_decisions`: 证据裁决（SearchAgent V12 的内部判定）

**Prompt 位置**：
- 真实后端适配器：`src/agents/retrieval/agent.py` `real_retrieval`
- SearchAgent V12：`src/infra/search_agent_vendor/`（vendored 第三方子智能体）
- 结构化意图：`src/infra/search_agent_vendor/search_agent/evidence_retrieval/structured/intent_agent.py`
- PII 脱敏：`src/infra/retrieval.py` `redact_query`（出网前处理）

**配置**：
- `structured_intent_llm_enabled=True`：开启结构化意图识别
- `evidence_judge_llm_enabled=True`：开启证据裁决子图
- `evidence_output_mode="judged"`：输出经裁决的证据

**失败降级**：
- 返回空引用列表，后续环节无证据支撑则保留原文

### 2.6 裁决判定 (judgment)

**职责**：
- 根据检索到的引用来源，判定原文可信度（credible / doubtful / error）
- 判定每个假说的终态（supported / doubtful / refuted）
- 执行合并算子：12 格矩阵裁决原文×假说的处理策略
- 影响传导：上层论点是否因论据失效而失去支撑
- 一致性检查：跨段语义是否矛盾

**输入**：
- `argument_tree`: 论证树
- `hypotheses`: 假说字典
- `citations`: 引用来源
- `paragraph_list`: 段落列表
- `session_context`: 会话上下文
- `query_time_range`: 查询时间范围

**输出**：
- `argument_tree`: 更新后的论证树（每个节点带可信度状态）
- `hypotheses`: 终态化的假说（pending → 终态）

**Prompt 位置**：
- 主判定逻辑：`src/agents/judgment/agent.py` `judge_and_adjudicate`
- LLM adapter：`src/infra/llm_adapters.py` `QwenJudgmentLlmClient`
- 合并算子：`src/agents/merge.py` `merge_with_partials`（12 格矩阵，纯函数）
- 影响传导：`src/agents/impact.py` `impact`（纯函数）
- 一致性检查：`src/agents/consistency.py` `consistency`（纯函数）

**决策类型（MergeAction）**：
- `keep`: 保留原文
- `replace`: 替换为假说（原文错误且有对立假说成立）
- `rewrite`: 改写原文（原文可改进且有递进假说成立）
- `supplement`: 补充原文（原文正确且有扩展假说成立）
- `conflict`: 冲突（原文可信且对立假说也成立，交人工判）
- `freeze`: 冻结（原文可信且递进/扩展假说成立，严格保留原文）

**失败降级**：
- 未判决节点置 error 状态，记录 `orchestrator_error:judgment`

### 2.7 重写提议 (rewrite_loop)

**职责**：
- 逐段提议重写文本（仅对有 supported 假说或命中 citations 的段落）
- 分两阶段：plan（规划重写映射）→ write（执行重写）
- 生成 rewrite_map：逐句标注缺陷、动作、绑定证据、增量事实、新措辞
- 未改写段省略，hitl2 时逐字节复制原文

**输入**：
- `argument_tree`: 论证树
- `citations`: 引用来源
- `paragraph_list`: 段落列表
- `session_context`: 会话上下文
- `query_time_range`: 查询时间范围

**输出**：
- `proposed_rewrites`: 字典 `{paragraph_id: rewritten_text}`（仅含待改写段）

**Prompt 位置**：
- 主循环逻辑：`src/agents/rewrite_loop/loop.py` `run_rewrite_full_loop`
- LLM adapter：`src/infra/llm_adapters.py` `QwenRewriteLlmClient`
- Plan 阶段：生成 `RewriteMap`（逐句映射）
- Write 阶段：执行 `RewriteMap` 产出散文
- 风格 linter：`src/agents/rewrite_loop/style_linter.py`（标点/间距/语体检查）

**RewriteMap 结构**（单条）：
- `original_span`: 被改的原句
- `defect`: 原句缺陷陈述
- `action`: 修订动作意图
- `evidence_kind`: 证据类型（external_citation / internal_arithmetic）
- `bound_evidence_id`: 绑定的引用来源 ID
- `delta_fact`: 相对原文的新增事实（必须来自证据片段）
- `new_phrasing`: 替换该句的新措辞（含 `[[source_id]]` 标记）

**失败降级**：
- whole-node 异常：返回空 `proposed_rewrites`，hitl2 全部逐字节复制原文
- 单段异常：省略该段，记录 errors

### 2.8 人工确认终稿 (hitl2)

**职责**：
- 逐段让用户确认/编辑/驳回提议重写
- 拼装最终文档（确认/编辑段用新文本，驳回/未改写段用原文）
- 不可跳过的人工确认关卡（有待决段落时必须人工决策）

**输入**：
- `original_paragraphs`: 只读原文段落表
- `proposed_rewrites`: 提议重写字典

**输出**：
- `final_document`: 最终文档 bytes

**Prompt 位置**：
- 无 LLM prompt（纯人工交互）
- Gate 实现：`src/runtime/cli_gates.py` `CliHitl2Gate`（CLI 交互）
- Gate 实现：`src/runtime/gates.py` `InterruptHitl2Gate`（异步中断）
- 拼装逻辑：`src/agents/hitl2/agent.py` `assemble_final_document`（纯函数）

**决策类型**：
- PASS: 无待决段落，一键通过
- DECIDE: 有待决段落，逐段确认/编辑/驳回

**失败降级**：
- `Hitl2GateError` 原样抛出（不降级，正确性问题立即中止）
- 其他异常：回退到原文 bytes 拼接（保护原文底线）

## 3. 触发章节修改的类型与条件

### 3.1 修改触发条件

一个段落会被提议修改，当且仅当满足以下任一条件：

**条件 1：有成立的假说**
- judgment 判定该段至少有一个假说状态为 `supported`
- 该假说绑定了有效的引用来源（`bound_evidence_id` 在 `allowed_citation_ids` 内）
- MergeAction 为 `replace` / `rewrite` / `supplement` 之一

**条件 2：有命中的引用来源**
- retrieval 为该段返回了非空的 `citations`
- judgment 判定这些 citations 可信度足够（confidence ≥ 阈值）

**条件 3：原文存在内部缺陷**
- 内部算术错误（学分合计不对、占比算错）由确定性计算器检出
- 生成 `evidence_kind=internal_arithmetic` 的 rewrite_map 条目

### 3.2 修改类型分类

#### 3.2.1 基于证据来源

**外部引用型修改（external_citation）**
- 来源：全网检索、知识库、结构化数据库
- 触发：假说生成 → 检索验证 → judgment 判定成立
- 示例：补充权威数据、更新过时信息、纠正事实错误
- RewriteMap 特征：`evidence_kind=external_citation`，`bound_evidence_id` 指向 citations

**内部算术型修改（internal_arithmetic）**
- 来源：确定性计算器（无需 LLM）
- 触发：计算器检出学分/学时/占比等数值不一致
- 示例：修正"总学分 160，实际只加到 155"
- RewriteMap 特征：`evidence_kind=internal_arithmetic`，`bound_evidence_id=none`

#### 3.2.2 基于修订关系

**对立型修改（oppose → replace）**
- 原文陈述与事实相反
- 判定：原文 error/doubtful + 对立假说 supported
- 动作：直接替换错误句
- 示例："2020 年"改为"2023 年"

**递进型修改（advance → rewrite）**
- 原文基本正确但表述可改进
- 判定：原文 credible + 递进假说 supported
- 动作：改写句子，提升准确性/完整性
- 示例："部分专业"改为"机械工程、电子信息等 5 个专业"

**扩展型修改（expand → supplement）**
- 原文正确但信息不足
- 判定：原文 credible + 扩展假说 supported
- 动作：在原句后补充新信息
- 示例：原句"实行学分制"后补充"每学分对应 16 学时理论教学或 32 学时实践教学"

### 3.3 不触发修改的情况

以下情况段落保持原文不变：

**情况 1：无假说生成**
- 该段落的论据节点未生成任何假说
- 或生成的假说未通过结构卫生检查（缺字段、非法 angle）

**情况 2：检索无结果**
- retrieval 未找到相关引用来源
- 或找到的来源被 eligibility 层过滤掉（冲突型错域、非权威来源）

**情况 3：judgment 判定不成立**
- 原文判定为 credible，且无成立的修订假说
- 或假说判定为 doubtful/refuted（证据不足/被证伪）
- MergeAction 为 `keep`

**情况 4：rewrite_loop 产出空**
- plan 阶段返回空 rewrite_map（honest no-op）
- 或 plan-gate 不通过，重试穷尽后降级为 KEEP
- 或 write 阶段漂移，重试穷尽后降级为 KEEP

**情况 5：hitl2 驳回**
- 用户在终稿确认时主动驳回该段的提议重写
- 该段回退到原文 bytes

### 3.4 修改流程决策树

```
段落输入
    │
    ├─→ 无实质论据节点？ ──YES──→ 保留原文
    │         │
    │        NO
    ↓
假说生成
    │
    ├─→ 无假说生成？ ──YES──→ 保留原文
    │         │
    │        NO
    ↓
检索验证
    │
    ├─→ 无引用来源？ ──YES──→ 保留原文
    │         │
    │        NO
    ↓
judgment 裁决
    │
    ├─→ MergeAction = keep？ ──YES──→ 保留原文
    ├─→ MergeAction = conflict？ ──YES──→ 打标交人判
    │         │
    │        NO（replace/rewrite/supplement）
    ↓
rewrite_loop 提议
    │
    ├─→ 产出空 rewrite_map？ ──YES──→ 保留原文
    │         │
    │        NO
    ↓
hitl2 人工确认
    │
    ├─→ 用户驳回？ ──YES──→ 保留原文
    ├─→ 用户编辑？ ──YES──→ 采用编辑文本
    │         │
    │        NO（用户确认）
    ↓
采用提议重写
```

## 4. 关键约束

### 4.1 数据约束

- **段落原子性**：一个论证节点不可跨段落（ADR-0001）
- **原文不可变**：`original_paragraphs` 只读，永不被 LLM 改写（ADR-0005）
- **字节忠实性**：未改写段落逐字节等于原文（端到端核心承诺）

### 4.2 流程约束

- **单向流动**：除 hitl1 有限次驳回外，流程严格单向推进（PRD §13）
- **降级保护**：任何环节失败都降级向前，不阻塞流程（DEVELOPMENT.md §5）
- **人工把关**：hitl2 不可跳过，有待决段必须人工决策（ADR-0010）

### 4.3 质量约束

- **可证伪性**：每个假说必须带 `refute_condition`（证伪条件）
- **证据绑定**：每条 rewrite_map 的 `delta_fact` 必须来自 `bound_evidence_id` 的 snippet
- **引用一致**：新措辞中的 `[[source_id]]` 必须等于该条的 `bound_evidence_id`

## 5. 扩展阅读

- 术语表：`CONTEXT.md`
- 开发指南：`DEVELOPMENT.md`
- 状态流向：`STATE.md`
- 架构决策：`docs/adr/`
- API 文档：`API.md`
- 测试指南：`TESTING.md`

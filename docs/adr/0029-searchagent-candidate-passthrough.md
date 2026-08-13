# ADR-0029：SearchAgent 候选 citation 直通与下游唯一裁决

## 状态

已接受（2026-07-16），取代 ADR-0028 在 HypoArgus 生产运行时中的确定性 citation
准入方案。

## 背景

HypoArgus 的 `judgment` 节点需要同时完成取证裁决、12 格 merge、impact 传导和
consistency 批注，是 argument / hypothesis 终态的唯一真相源。SearchAgent 在它之前
只应负责采集材料。如果 SearchAgent 先用 LLM 或确定性规则判断候选关系，会产生两类
问题：一是下游看到的材料已被上游意见过滤，二是 SearchAgent 生成的 verdict 最终仍被
适配器丢弃，增加无效语义和成本。

现有下游契约已经足够：`state.citations: dict[item_id, list[Source]]` 包含 source id、来源
类型、origin、title、原文 snippet 和 locator。无需为候选新增公共字段或改变 Judgment
函数签名。

## 决策

1. HypoArgus 生产运行时固定以
   `SearchAgentRuntime.from_env(with_llm=False, evidence_output_mode="candidate_passthrough")`
   创建。
2. SearchAgent 仍执行 Web/KB（以及将来恢复的 Structured）检索、标准化、合并、去重和
   排序；随后将所有内容非空的排序候选直接包装为 `EvidenceItem`，不调用
   `batch_judge`、`DeterministicEvidenceJudge` 或任何 LLM Evidence Judge。
3. 继续复用 `CitationRecord → Source → state.citations` 公共链路，不新增下游参数。
   `CitationRecord.relation=SUPPLEMENT`、零置信度和 `INCONCLUSIVE` verdict 只用于满足
   现有 V12 schema，不表达事实判断，也不被下游用于裁决。
4. Web locator 使用 URL；KB locator 使用现有字段合成
   `kb://{knowledge_id}/{file_id}/{chunk_id}`，确保无 URL 的知识库片段仍可追溯。
5. HypoArgus Judgment prompt 读取每条 Source 的 citation id、origin、title、snippet 和
   locator，并由 `QwenJudgmentLlmClient` 独立产生 argument / hypothesis verdict。
6. SearchAgent 独立使用场景继续保留默认 `evidence_output_mode="judged"`，避免改变其原有
   公共默认行为；该模式不属于 HypoArgus 生产链路。

## 影响

- `with_llm=False` 在生产路径中严格表示 SearchAgent 不调用 LLM；Structured 当前未开放，
  不影响 Web/KB 候选直通。
- citation 是否非空只由后端是否返回内容非空候选决定，不再受 relation、claim mapping、
  confidence、scope 或 Evidence Judge 输出过滤。
- 下游无需读取 SearchAgent 的 relation、confidence 或 verdict；它只消费材料和溯源信息。
- 后端失败或零候选时仍返回空 citations，这属于真实的“无材料”，而不是 Judge 过滤结果。

## 验证

- `tests/test_search_agent_candidate_passthrough.py`：覆盖 Web + KB 候选、Judge 零调用、公共
  citation 映射、URL/KB locator，以及 Judgment prompt 实际读取这些字段。
- `tests/test_real_llm_retrieval.py`：同一批真实检索 citations 先验证非空与可追溯，再交给
  真实 HypoArgus Judgment LLM，并要求至少产出一个 argument 或 hypothesis verdict。

## 附记（2026-08-13，issue #35）：博查迁移引入的上游打分回归与移除

博查迁移（commit 66e40e9，2026-07-31「使用博查Search 替代原有复杂查询」）在本 ADR 的候选
直通架构之上叠加了上游打分 / 策展层：retrieval 对候选做 AI 打分（`_source_quality_score`）、
策展 ai_search bundle（`_curate_ai_search_bundle`），并附带 rewrite_recovery 兜底分支。
这与本 ADR 决策 2 / 3 冲突——上游意见先行过滤材料，下游看到的不再是完整保留的排序候选，
构成对「候选直通、下游唯一裁决」的回归。

issue #35 移除该打分 / 策展层，恢复候选直通：

1. `src/agents/retrieval/source_quality.py` 收敛为纯安全黑名单
   `filter_web_bundle_sources(bundle)`（无 `paragraph` / `session_context` 参数、无相关性或
   适用性裁决）；被丢弃来源的 `source_id` / `url` / 理由逐条落盘
   `metadata["web_source_filter"]["dropped_sources"]`，保证事后可取证。
2. `real_retrieval` 对过滤后 bundle 直通发布，citation 的 canonical id 即 bundle 内
   `AISearchSource.source_id`，全链路单一命名空间、无跨层翻译。
3. `citations` / `valid_citation_ids` 两个 channel 一并删除：citation 事实源改由下游从
   `ai_search_bundles` 就地推导（result_projector 经 `_direct_ai_search_sources`）；
   credibility_judge 的白名单由 `_render_citations` 在渲染 bundle 时就地推导，渲染集 ≡
   白名单，结构性消除跨通道同步。

确定性安全黑名单保留——它只移除不可安全支撑改写的来源、不表达事实判断，与本 ADR 的
直通语义相容；上游对材料相关性 / 适用性的任何 LLM 或启发式裁决均属本 ADR 禁止的上游过滤。

# ADR-0028：确定性 citation 准入与上层唯一裁决

## 状态

已被 ADR-0029 取代（2026-07-16）。确定性准入仍可作为 SearchAgent 独立运行时的
`judged` 兼容模式，但 HypoArgus 生产路径不再执行它。

本 ADR 延续 ADR-0027 的能力拆分：SearchAgent 内部 Evidence Judge 不调用 LLM，HypoArgus
`judgment` 是唯一最终事实裁决者。

## 背景

SearchAgent 的公共 `citations` 不是三路 Search 原始候选的直接映射。内部链路为：

`EvidenceCandidate → JudgeResult/ClaimJudgeResult → EvidenceItem → CitationRecord`。

旧 `DeterministicEvidenceJudge` 只返回候选级 `SUPPLEMENT`。当任务被拆成多个 atomic claim
时，它没有返回明确的 `claim_id`；`_claim_results_for_candidate()` 按 fail-closed 契约把所有
claim 降为 `NEUTRAL`，因此没有 `EvidenceItem`，公共 `citations` 最终为空。

HypoArgus 适配器又会丢弃 SearchAgent 的 `TaskDecision.verdict`，只把 `CitationRecord` 映射成
`state.citations`。所以空 citation 会使下游 `judgment` 缺少外部证据，也会让
`rewrite_loop` 的 citation 触达条件失效。

直接重新开启 SearchAgent 的 LLM Evidence Judge 会恢复 citation，但会与上层
`QwenJudgmentLlmClient` 形成双重 LLM 裁决和额外耗时，违背 ADR-0027。

## 决策

1. `DeterministicEvidenceJudge` 定位为 **retrieval-only citation admission**，不是事实裁判。
2. 使用现有 BM25 CJK-aware tokenizer，在候选原文句子与各 atomic claim 之间计算保守词法
   相关性；只接纳存在足够共享词项的候选。
3. 每个接纳候选显式绑定最佳 `claim_id`，返回有原文精确 quote 的 claim-level
   `SUPPLEMENT`。确定性路径永不直接返回 `SUPPORT` 或 `REFUTE`。
4. 复用现有 scope guard、quote grounding、置信度阈值、EvidenceItem 和 CitationRecord
   公共输出链路；无候选、无相关原文或 scope 不兼容时仍保持无 citation，而不是造假证据。
5. 给 retrieval-only 结果附加内部 marker，禁止 numeric relation safety rail 把
   `SUPPLEMENT` 再升级为 `SUPPORT/REFUTE`。
6. `map_citations` 继续丢弃 SearchAgent verdict，只把可追溯 citation 映射为 `Source`；
   HypoArgus `judgment` 读取 `state.citations` 并完成唯一最终裁决。

## 影响

- `evidence_judge_llm_enabled=False` 不再意味着 citation 必然为空；它只表示内部不做 LLM
  事实裁决。
- 正常命中 Web/KB/Structured 相关候选时，下游获得 `origin`、`locator`、原文 snippet 完整的
  `Source`，可以据此裁决 argument/hypothesis。
- SearchAgent 自己的 `TaskDecision.verdict` 在该模式下通常仍为 `INCONCLUSIVE`，这是预期行为，
  因为该 verdict 不跨适配器边界。
- 不保证所有请求都非空：后端失败、零候选、候选不相关或 scope/quote 质量闸失败时必须返回空，
  以避免把噪声伪装成 citation。

## 后续

该方案已由 ADR-0029 的候选直通取代；当前回归测试不再把确定性 Judge 当作 HypoArgus
生产 citation 的前置条件。

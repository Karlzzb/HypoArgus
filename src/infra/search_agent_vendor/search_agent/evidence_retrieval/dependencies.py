"""Shared dependencies and context builder for evidence retrieval."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from .config import EvidenceRetrievalConfig
from .evidence_judge import DeterministicEvidenceJudge, EvidenceJudge, SingleJudgeBatchAdapter
from .providers.bisheng_retrieve import BishengRetrieveClient
from .providers.bocha_web import (
    BochaAISearchClient,
    BochaHybridSearchClient,
    BochaWebSearchClient,
    FallbackWebSearchClient,
)
from .providers.doris_query import DorisQueryClient
from .providers.volcano_web import VolcanoWebSearchClient
from .providers.web_content_fetcher import WebContentFetcher
from .schemas import PreparedContext, RetrievalTask

logger = logging.getLogger(__name__)


def build_prepared_context(task: RetrievalTask) -> PreparedContext:
    combined = " ".join(filter(None, [task.target_text, task.boundary or "", task.paragraph_text]))
    years = list(dict.fromkeys(re.findall(r"(?:19|20)\d{2}(?:年)?|近[一二三四五六七八九十\d]+年", combined)))
    regions = list(dict.fromkeys(re.findall(r"[\u4e00-\u9fff]{2,12}(?:省|市|区|县|州|自治区)", combined)))
    subject_terms = [token for token in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,24}", task.target_text)[:8]]
    metric_terms = [slot for slot in task.required_slots if any(key in slot for key in ("指标", "数量", "比例", "金额", "增速", "变化"))]
    parent = " > ".join(item.text for item in task.argument_path)
    existing = (task.existing_evidence_text or "")[:800]
    query_context = "；".join(filter(None, [
        f"目标：{task.target_text}", f"上位论证：{parent}" if parent else "",
        f"限定：{task.boundary}" if task.boundary else "", f"时间：{'、'.join(years)}" if years else "",
        f"地域：{'、'.join(regions)}" if regions else "", f"原有论据：{existing}" if existing else "",
    ]))
    return PreparedContext(
        target_text=task.target_text, paragraph_text=task.paragraph_text,
        argument_path=task.argument_path, boundary=task.boundary,
        required_slots=task.required_slots, subject_terms=subject_terms,
        time_scope=years, region_scope=regions, metric_terms=metric_terms,
        parent_argument_summary=parent, existing_evidence_summary=existing,
        source_refs=task.source_refs, query_context=query_context,
    )


@dataclass(slots=True)
class EvidenceRetrievalDependencies:
    web_search: Any | None = None
    web_fetcher: Any | None = None
    kb_client: Any | None = None
    structured_client: Any | None = None
    judge: EvidenceJudge | None = None
    batch_judge: Any | None = None
    # Shared ReAct Planner model.  ``structured_intent_model`` remains as a
    # compatibility alias for callers that still inject the old dependency,
    # but the execution path must use the shared planner only once.
    planner_model: Any | None = None
    structured_intent_model: Any | None = None
    structured_snapshot_repository: Any | None = None

    @classmethod
    def defaults(cls, config: EvidenceRetrievalConfig) -> EvidenceRetrievalDependencies:
        return cls.with_capabilities(
            config,
            None,
            structured_intent_llm_enabled=False,
            evidence_judge_llm_enabled=False,
        )

    @classmethod
    def with_capabilities(
        cls,
        config: EvidenceRetrievalConfig,
        llm: Any | None,
        *,
        structured_intent_llm_enabled: bool = False,
        evidence_judge_llm_enabled: bool,
        planner_llm_enabled: bool | None = None,
        **overrides: Any,
    ) -> EvidenceRetrievalDependencies:
        """Build one dependency graph while independently wiring both LLM capabilities."""
        from .evidence_judge import (
            StructuredLLMBatchEvidenceJudge,
            StructuredLLMEvidenceJudge,
        )

        planner_enabled = (
            structured_intent_llm_enabled
            if planner_llm_enabled is None
            else planner_llm_enabled
        )
        if (planner_enabled or evidence_judge_llm_enabled) and llm is None:
            raise ValueError("enabled SearchAgent LLM capabilities require one shared LLM client")

        deterministic_judge = DeterministicEvidenceJudge()
        values = dict(
            judge=(
                StructuredLLMEvidenceJudge(llm)
                if evidence_judge_llm_enabled and hasattr(llm, "with_structured_output")
                else deterministic_judge
            ),
            batch_judge=(
                StructuredLLMBatchEvidenceJudge(llm, config)
                if evidence_judge_llm_enabled
                else SingleJudgeBatchAdapter(deterministic_judge)
            ),
            planner_model=llm if planner_enabled else None,
            # Keep the alias populated only for legacy callers.  New code must
            # read planner_model and must not create a nested SQ LLM call.
            structured_intent_model=llm if planner_enabled else None,
        )
        values.update(overrides)
        return cls(**values).complete(config)

    def complete(self, config: EvidenceRetrievalConfig) -> EvidenceRetrievalDependencies:
        if self.web_search is None:
            if config.web_search_provider == "bocha":
                web = BochaWebSearchClient(config)
                ai = BochaAISearchClient(
                    config,
                    runtime_state=web._runtime_state,
                )
                primary = (
                    BochaHybridSearchClient(
                        web,
                        ai,
                    )
                    if config.bocha_ai_search_enabled
                    else web
                )
                if (
                    config.web_search_fallback_enabled
                    and config.volcano_api_key is not None
                ):
                    self.web_search = FallbackWebSearchClient(
                        primary,
                        VolcanoWebSearchClient(config),
                    )
                else:
                    self.web_search = primary
            else:
                self.web_search = VolcanoWebSearchClient(config)
        if self.web_fetcher is None:
            self.web_fetcher = WebContentFetcher(config)
        if self.kb_client is None:
            self.kb_client = BishengRetrieveClient(config)
        if self.structured_client is None:
            self.structured_client = DorisQueryClient(config)
        if self.structured_snapshot_repository is None:
            from infra.structured_snapshot_redis import StructuredSnapshotRepository

            self.structured_snapshot_repository = StructuredSnapshotRepository.from_env()
        if self.judge is None:
            self.judge = DeterministicEvidenceJudge()
        if self.batch_judge is None:
            self.batch_judge = SingleJudgeBatchAdapter(self.judge)
        logger.info(
            "AI Search retrieval wiring: direct=%s ai_enabled=%s answer=%s "
            "provider=%s provider_module=%s base_url=%s ai_path=%s "
            "credential_configured=%s",
            config.ai_search_direct_rewrite_enabled,
            config.bocha_ai_search_enabled,
            config.bocha_ai_search_answer,
            type(self.web_search).__name__,
            type(self.web_search).__module__,
            config.bocha_base_url,
            config.bocha_ai_search_path,
            config.bocha_api_key is not None,
        )
        return self

    async def aclose(self) -> None:
        import inspect
        seen: set[int] = set()
        dependencies = [
            self.web_search, self.web_fetcher, self.kb_client,
            self.structured_client,
            self.structured_snapshot_repository,
        ]
        batch_model = getattr(self.batch_judge, "model", None)
        planner_model = self.planner_model or self.structured_intent_model
        if planner_model is not None and planner_model is not batch_model:
            dependencies.append(planner_model)
        dependencies.append(self.batch_judge)
        for dependency in dependencies:
            if dependency is None or id(dependency) in seen:
                continue
            seen.add(id(dependency))
            close = getattr(dependency, "aclose", None) or getattr(dependency, "close", None)
            if close is None:
                continue
            result = close()
            if inspect.isawaitable(result):
                await result

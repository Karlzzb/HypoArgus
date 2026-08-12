"""LLM 驱动的 prefetch plans 构建测试（issue #23）。

测试 build_prefetch_plans_with_llm 函数的参数绑定逻辑。
"""

from __future__ import annotations

from datetime import date

from search_agent.evidence_retrieval.structured.contracts import (
    StructuredQueryResponse,
)

from agents.hypothesis.structured_prefetch import (
    build_prefetch_plans_with_llm,
)
from domain import ProgramContext, TimeRange


# --------------------------------------------------------------------------- #
# Fakes / fixtures
# --------------------------------------------------------------------------- #


class FakeScenarioSelectorLlmClient:
    """Fake scenario selector LLM client for tests."""

    def __init__(self, selected_keys: list[str]) -> None:
        self._selected_keys = selected_keys

    def __call__(
        self,
        document_summary: str,
        program_context_summary: str,
        query_time_range_summary: str,
        scenario_catalog: str,
        min_count: int = 3,
        max_count: int = 5,
    ) -> list[str]:
        return self._selected_keys


def _full_context() -> ProgramContext:
    return ProgramContext(
        major_name="计算机",
        employment_region="湖北",
        enrollment_year=2020,
    )


def _full_time_range() -> TimeRange:
    return TimeRange(
        start=date(2025, 1, 1),
        end=date(2026, 12, 31),
        rationale="文档涉及 2025-2026 学年数据",
    )


# --------------------------------------------------------------------------- #
# build_prefetch_plans_with_llm
# --------------------------------------------------------------------------- #


def test_build_prefetch_plans_with_llm_binds_scenario_4_params() -> None:
    client = FakeScenarioSelectorLlmClient(["scenario_4"])

    plans = build_prefetch_plans_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
    )

    assert len(plans) == 1
    assert plans[0].scenario_key == "scenario_4"
    assert plans[0].params == {
        "major_name": "计算机",
        "start_year": "2020级",
        "end_year": "2020级",
    }


def test_build_prefetch_plans_with_llm_binds_scenario_15_params() -> None:
    client = FakeScenarioSelectorLlmClient(["scenario_15"])

    plans = build_prefetch_plans_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
    )

    assert len(plans) == 1
    assert plans[0].scenario_key == "scenario_15"
    assert plans[0].params == {
        "major_name": "计算机",
        "start_date": "2025-01-01",
        "end_date": "2026-12-31",
    }


def test_build_prefetch_plans_with_llm_binds_scenario_8_params() -> None:
    client = FakeScenarioSelectorLlmClient(["scenario_8"])

    plans = build_prefetch_plans_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
    )

    assert len(plans) == 1
    assert plans[0].scenario_key == "scenario_8"
    assert plans[0].params == {
        "start_date": "2025-01-01",
        "end_date": "2026-12-31",
        "province": "湖北",
    }


def test_build_prefetch_plans_with_llm_binds_multiple_scenarios() -> None:
    client = FakeScenarioSelectorLlmClient(
        ["scenario_4", "scenario_15", "scenario_8", "scenario_10"]
    )

    plans = build_prefetch_plans_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
    )

    assert len(plans) == 4
    assert [p.scenario_key for p in plans] == [
        "scenario_4",
        "scenario_15",
        "scenario_8",
        "scenario_10",
    ]


def test_build_prefetch_plans_with_llm_filters_unsatisfiable_scenarios() -> None:
    # scenario_2 需要 enterprise_name（必需参数），ProgramContext 无法提供
    client = FakeScenarioSelectorLlmClient(["scenario_4", "scenario_2", "scenario_15"])

    plans = build_prefetch_plans_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
    )

    # scenario_2 被过滤掉
    assert len(plans) == 2
    assert [p.scenario_key for p in plans] == ["scenario_4", "scenario_15"]


def test_build_prefetch_plans_with_llm_handles_major_only_scenarios() -> None:
    # scenario_10/13/17 只需要 major_name
    client = FakeScenarioSelectorLlmClient(["scenario_10", "scenario_13", "scenario_17"])

    plans = build_prefetch_plans_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=ProgramContext(major_name="计算机"),
        query_time_range=None,
        llm_client=client,
    )

    assert len(plans) == 3
    assert all(p.params == {"major_name": "计算机"} for p in plans)


def test_build_prefetch_plans_with_llm_handles_date_only_scenarios() -> None:
    # scenario_14/18 只需要日期
    client = FakeScenarioSelectorLlmClient(["scenario_14", "scenario_18"])

    plans = build_prefetch_plans_with_llm(
        document_summary="2025-2026 学年招聘数据",
        program_context=None,
        query_time_range=_full_time_range(),
        llm_client=client,
    )

    assert len(plans) == 2
    assert all(
        p.params["start_date"] == "2025-01-01" and p.params["end_date"] == "2026-12-31"
        for p in plans
    )


def test_build_prefetch_plans_with_llm_handles_no_required_params_scenarios() -> None:
    # scenario_1/3/12 无必需参数
    client = FakeScenarioSelectorLlmClient(["scenario_1", "scenario_3", "scenario_12"])

    plans = build_prefetch_plans_with_llm(
        document_summary="企业资质审查",
        program_context=None,
        query_time_range=None,
        llm_client=client,
    )

    # 这些 scenario 无必需参数，应该全部通过
    assert len(plans) == 3


def test_build_prefetch_plans_with_llm_respects_min_max_count() -> None:
    client = FakeScenarioSelectorLlmClient(
        ["scenario_4", "scenario_15", "scenario_8", "scenario_10"]
    )

    plans = build_prefetch_plans_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
        min_count=2,
        max_count=6,
    )

    # LLM 返回 4 个，全部满足参数要求
    assert len(plans) == 4


def test_build_prefetch_plans_with_llm_handles_empty_context() -> None:
    # 空 context + 空 time_range，只能选无必需参数的 scenario
    client = FakeScenarioSelectorLlmClient(
        ["scenario_1", "scenario_3", "scenario_4", "scenario_15"]
    )

    plans = build_prefetch_plans_with_llm(
        document_summary="企业资质审查",
        program_context=None,
        query_time_range=None,
        llm_client=client,
    )

    # scenario_4/15 需要参数但无法提供，被过滤
    assert len(plans) == 2
    assert [p.scenario_key for p in plans] == ["scenario_1", "scenario_3"]

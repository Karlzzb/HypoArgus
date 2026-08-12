"""Scenario selector 智能选择测试（issue #23）。

测试 LLM 驱动的 scenario 智能选择逻辑。
"""

from __future__ import annotations

from agents.hypothesis.scenario_selector import (
    render_program_context_summary,
    render_query_time_range_summary,
    render_scenario_catalog,
    select_scenarios_with_llm,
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
    from datetime import date

    return TimeRange(
        start=date(2025, 1, 1),
        end=date(2026, 12, 31),
        rationale="文档涉及 2025-2026 学年数据",
    )


# --------------------------------------------------------------------------- #
# render_program_context_summary
# --------------------------------------------------------------------------- #


def test_render_program_context_summary_with_full_context() -> None:
    ctx = _full_context()
    summary = render_program_context_summary(ctx)

    assert "专业：计算机" in summary
    assert "就业地区：湖北" in summary
    assert "入学年份：2020级" in summary


def test_render_program_context_summary_with_partial_context() -> None:
    ctx = ProgramContext(major_name="计算机")
    summary = render_program_context_summary(ctx)

    assert "专业：计算机" in summary
    assert "就业地区" not in summary
    assert "入学年份" not in summary


def test_render_program_context_summary_with_none() -> None:
    summary = render_program_context_summary(None)
    assert "未提供程序上下文" in summary


def test_render_program_context_summary_with_empty_context() -> None:
    ctx = ProgramContext()
    summary = render_program_context_summary(ctx)
    assert "程序上下文为空" in summary


# --------------------------------------------------------------------------- #
# render_query_time_range_summary
# --------------------------------------------------------------------------- #


def test_render_query_time_range_summary_with_full_range() -> None:
    time_range = _full_time_range()
    summary = render_query_time_range_summary(time_range)

    assert "2025-01-01" in summary
    assert "2026-12-31" in summary
    assert "文档涉及 2025-2026 学年数据" in summary


def test_render_query_time_range_summary_with_none() -> None:
    summary = render_query_time_range_summary(None)
    assert "未提供时间范围" in summary


# --------------------------------------------------------------------------- #
# render_scenario_catalog
# --------------------------------------------------------------------------- #


def test_render_scenario_catalog_contains_all_18_scenarios() -> None:
    catalog = render_scenario_catalog()

    # 验证包含所有 18 个 scenario
    for i in range(1, 19):
        assert f"scenario_{i}" in catalog

    # 验证包含关键字段
    assert "scenario_4: 各专业毕业生实习薪资质量评估" in catalog
    assert "scenario_15: 专业对口岗位薪资排行榜" in catalog
    assert "scenario_8: 区域产业人才需求热力图" in catalog


def test_render_scenario_catalog_includes_required_params() -> None:
    catalog = render_scenario_catalog()

    # scenario_4 需要 major_name, start_year, end_year
    assert "必需参数：major_name、start_year、end_year" in catalog

    # scenario_1 无必需参数
    assert "scenario_1" in catalog and ("必需参数：无" in catalog or "必需参数\n" in catalog)


# --------------------------------------------------------------------------- #
# select_scenarios_with_llm
# --------------------------------------------------------------------------- #


def test_select_scenarios_with_llm_returns_selected_keys() -> None:
    client = FakeScenarioSelectorLlmClient(["scenario_4", "scenario_15", "scenario_8"])

    selected = select_scenarios_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
    )

    assert selected == ["scenario_4", "scenario_15", "scenario_8"]


def test_select_scenarios_with_llm_validates_keys() -> None:
    import pytest

    # LLM 返回无效的 scenario_key
    client = FakeScenarioSelectorLlmClient(["scenario_99", "invalid_key"])

    with pytest.raises(ValueError, match="无效的 scenario_key"):
        select_scenarios_with_llm(
            document_summary="计算机专业人才培养方案",
            program_context=_full_context(),
            query_time_range=_full_time_range(),
            llm_client=client,
        )


def test_select_scenarios_with_llm_rejects_empty_summary() -> None:
    import pytest

    client = FakeScenarioSelectorLlmClient(["scenario_4"])

    with pytest.raises(ValueError, match="document_summary 不能为空"):
        select_scenarios_with_llm(
            document_summary="",
            program_context=_full_context(),
            query_time_range=_full_time_range(),
            llm_client=client,
        )


def test_select_scenarios_with_llm_rejects_empty_result() -> None:
    import pytest

    client = FakeScenarioSelectorLlmClient([])

    with pytest.raises(ValueError, match="LLM 未返回任何 scenario"):
        select_scenarios_with_llm(
            document_summary="计算机专业人才培养方案",
            program_context=_full_context(),
            query_time_range=_full_time_range(),
            llm_client=client,
        )


def test_select_scenarios_with_llm_respects_min_max_count() -> None:
    # 验证 min_count 和 max_count 被传递给 LLM client
    selected_keys = ["scenario_4", "scenario_15", "scenario_8", "scenario_10"]

    class CountCheckingClient:
        def __call__(
            self,
            document_summary: str,
            program_context_summary: str,
            query_time_range_summary: str,
            scenario_catalog: str,
            min_count: int = 3,
            max_count: int = 5,
        ) -> list[str]:
            assert min_count == 2
            assert max_count == 6
            return selected_keys

    client = CountCheckingClient()

    selected = select_scenarios_with_llm(
        document_summary="计算机专业人才培养方案",
        program_context=_full_context(),
        query_time_range=_full_time_range(),
        llm_client=client,
        min_count=2,
        max_count=6,
    )

    assert len(selected) == 4

"""ID 防幻觉工具函数测试（issue #22）。

覆盖三种场景：全部幻觉、全部合法、混合场景。
"""

from __future__ import annotations

import pytest

from id_validation import filter_hallucinated_ids


class TestFilterHallucinatedIds:
    """测试 _filter_hallucinated_ids 工具函数。"""

    def test_all_hallucinated(self) -> None:
        """场景 1：所有 ID 都是幻觉，应返回空列表。"""
        valid_ids = frozenset(["scenario_job_001", "scenario_edu_002"])
        claimed_ids = ["scenario_fake_001", "scenario_invalid_002", "scenario_bogus_003"]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_all_hallucinated")

        assert result == []

    def test_all_valid(self) -> None:
        """场景 2：所有 ID 都合法，应返回完整列表。"""
        valid_ids = frozenset(["scenario_job_001", "scenario_edu_002", "citation_web_001"])
        claimed_ids = ["scenario_job_001", "citation_web_001", "scenario_edu_002"]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_all_valid")

        assert result == ["scenario_job_001", "citation_web_001", "scenario_edu_002"]

    def test_mixed_valid_and_hallucinated(self) -> None:
        """场景 3：混合合法和幻觉 ID，应只保留合法的。"""
        valid_ids = frozenset(["scenario_job_001", "scenario_edu_002", "citation_web_001"])
        claimed_ids = [
            "scenario_job_001",  # 合法
            "scenario_fake_999",  # 幻觉
            "citation_web_001",  # 合法
            "scenario_invalid_003",  # 幻觉
            "scenario_edu_002",  # 合法
        ]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_mixed")

        assert result == ["scenario_job_001", "citation_web_001", "scenario_edu_002"]

    def test_empty_claimed_ids(self) -> None:
        """边界场景：LLM 未声称任何 ID。"""
        valid_ids = frozenset(["scenario_job_001"])
        claimed_ids: list[str] = []

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_empty")

        assert result == []

    def test_empty_valid_ids(self) -> None:
        """边界场景：白名单为空，所有声称的 ID 都是幻觉。"""
        valid_ids = frozenset()
        claimed_ids = ["scenario_job_001", "citation_web_002"]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_empty_whitelist")

        assert result == []

    def test_accepts_set_input(self) -> None:
        """输入可以是 set 类型。"""
        valid_ids = {"scenario_job_001", "scenario_edu_002"}
        claimed_ids = ["scenario_job_001", "scenario_fake_999"]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_set")

        assert result == ["scenario_job_001"]

    def test_accepts_list_input(self) -> None:
        """输入可以是 list 类型。"""
        valid_ids = ["scenario_job_001", "scenario_edu_002"]
        claimed_ids = ["scenario_job_001", "scenario_fake_999"]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_list")

        assert result == ["scenario_job_001"]

    def test_preserves_order(self) -> None:
        """过滤后保持原始顺序。"""
        valid_ids = frozenset(["a", "b", "c", "d"])
        claimed_ids = ["d", "fake", "b", "invalid", "a", "c"]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_order")

        assert result == ["d", "b", "a", "c"]

    def test_handles_duplicate_claimed_ids(self) -> None:
        """LLM 重复声称同一 ID（保留所有重复）。"""
        valid_ids = frozenset(["scenario_job_001"])
        claimed_ids = ["scenario_job_001", "scenario_job_001", "scenario_fake_999"]

        result = filter_hallucinated_ids(claimed_ids, valid_ids, "test_duplicates")

        assert result == ["scenario_job_001", "scenario_job_001"]

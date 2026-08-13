"""Offline contracts for SearchAgent-owned Doris Function Tools."""
from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import pytest


def test_all_twelve_scenario_templates_match_search_agent_contracts() -> None:
    from search_agent.evidence_retrieval.structured.scenario_loader import (
        load_scenario_templates,
    )
    from search_agent.evidence_retrieval.structured.scenario_registry import (
        SCENARIO_REGISTRY,
    )

    templates = load_scenario_templates()

    assert set(templates) == set(SCENARIO_REGISTRY)
    assert "red_flag" in templates["scenario_1"].return_columns
    assert "cumulative_count" not in templates["scenario_2"].return_columns
    assert "salary_multiplier" not in templates["scenario_4"].params
    assert all(template.sql.lstrip().upper().startswith(("SELECT", "WITH")) for template in templates.values())


def test_scenario_binding_applies_defaults_and_like_wildcards() -> None:
    from search_agent.evidence_retrieval.structured.scenario_loader import (
        load_scenario_templates,
    )

    templates = load_scenario_templates()
    bound = templates["scenario_2"].bind_params({"enterprise_name": "某科技"})

    assert bound == {"enterprise_name": "%某科技%", "school_id": ""}
    with pytest.raises(ValueError, match="unknown parameters"):
        templates["scenario_2"].bind_params(
            {"enterprise_name": "某科技", "raw_sql": "SELECT 1"}
        )


def test_occupation_mapping_scenario_accepts_code_or_name_as_one_intent_value() -> None:
    from search_agent.evidence_retrieval.structured.scenario_loader import (
        load_scenario_templates,
    )

    scenario = load_scenario_templates()["scenario_19"]

    assert scenario.bind_params({"occupation_query": "4-02-01"}) == {
        "occupation_query": "%4-02-01%"
    }
    assert "gb_occupation_code LIKE :occupation_query" in scenario.sql
    assert "gb_occupation_name LIKE :occupation_query" in scenario.sql
    assert "match_reason" in scenario.return_columns


class _FakeMappings:
    def all(self) -> list[dict[str, Any]]:
        return [{"ent_name": "测试企业", "red_flag": 0}]


class _FakeResult:
    def mappings(self) -> _FakeMappings:
        return _FakeMappings()

    def keys(self) -> list[str]:
        return ["ent_name", "red_flag"]


class _FakeConnection(AbstractContextManager["_FakeConnection"]):
    def __init__(self, engine: _FakeEngine) -> None:
        self.engine = engine

    def __exit__(self, *args: Any) -> None:
        return None

    def exec_driver_sql(self, statement: str) -> None:
        self.engine.session_statements.append(statement)

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _FakeResult:
        self.engine.query = str(statement)
        self.engine.params = dict(params or {})
        return _FakeResult()


class _FakeEngine:
    def __init__(self) -> None:
        self.session_statements: list[str] = []
        self.query = ""
        self.params: dict[str, Any] = {}
        self.dispose_count = 0

    def connect(self) -> _FakeConnection:
        return _FakeConnection(self)

    def dispose(self) -> None:
        self.dispose_count += 1


async def test_doris_client_executes_only_registered_scenario_with_row_cap() -> None:
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.providers.doris_query import DorisQueryClient

    engine = _FakeEngine()
    config = EvidenceRetrievalConfig(
        doris_host="doris.test",
        doris_username="hypoargus_user",
        doris_password="test-only-password",
        structured_max_rows=2,
        structured_retry_count=0,
    )
    client = DorisQueryClient(config, engine=engine)  # type: ignore[arg-type]

    result = await client.query("scenario_1", {})

    assert result.row_count == 1
    assert result.dataset_id == "hypoargus-doris-structured"
    assert result.query_execution_id and result.query_execution_id.startswith("doris-")
    assert engine.query.endswith("LIMIT 2")
    assert engine.params == {"label_type": ""}
    assert engine.session_statements == ["SET query_timeout = 30"]


def test_doris_configuration_requires_complete_credentials() -> None:
    from pydantic import ValidationError
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig

    with pytest.raises(ValidationError, match="configured together"):
        EvidenceRetrievalConfig(doris_host="doris.test")
    with pytest.raises(ValidationError, match="cannot exceed"):
        EvidenceRetrievalConfig(
            structured_min_tool_calls=2,
            structured_max_tool_calls=1,
        )

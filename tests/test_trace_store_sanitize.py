"""``trace_store._sanitize_payload`` 回归测试（NUL-byte 可见性空洞根因）。

LLM 输出偶发注入 NUL (``\\u0000``)；PG JSON 拒绝之 → ``trace_events.append`` 抛
``UntranslatableCharacter`` → 事件永不入库 → WS-sender（只读尾随 ``trace_events``）永不投递
→ 前端「节点 end 丢失、卡 running」可见性空洞（曾表现为「检索还在跑却跳到裁决」）。
``_sanitize_payload`` 在落库前递归剥 NUL，保落库 + WS 投递恒成立。
"""

from __future__ import annotations

from api_layer.trace_store import _sanitize_payload


def test_strips_nul_from_plain_string() -> None:
    assert _sanitize_payload("雅思 等考试的高\x00等") == "雅思 等考试的高等"


def test_strips_nul_from_nested_dict_values_and_keys() -> None:
    payload = {"paragraph": "高\x00等", "nested": {"deep": "x\x00y"}, "ok": "clean"}
    assert _sanitize_payload(payload) == {
        "paragraph": "高等",
        "nested": {"deep": "xy"},
        "ok": "clean",
    }


def test_strips_nul_from_lists() -> None:
    payload = ["a\x00b", {"c": "d\x00"}, ["e\x00f"]]
    assert _sanitize_payload(payload) == ["ab", {"c": "d"}, ["ef"]]


def test_leaves_non_string_scalars_untouched() -> None:
    payload = {"n": 3, "f": 1.5, "b": True, "none": None}
    assert _sanitize_payload(payload) == payload


def test_no_nul_passes_through_unchanged_for_str() -> None:
    assert _sanitize_payload("clean text") == "clean text"


def test_multiple_nul_in_one_string_all_stripped() -> None:
    assert _sanitize_payload("a\x00b\x00c") == "abc"

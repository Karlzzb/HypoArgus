#!/usr/bin/env python3
"""HypoArgus trace 分析报告生成器（确定性统计层）。

输入一次 e2e 的 trace json，输出 Markdown 报告骨架：
- 总览统计（改写点类别分布、字段填写率、judge 信号分布、防线状态）
- prompt 契约检查（KEEP+anchor、空白锚点、非精确子串锚点、必填字段缺失）
- 引用标记核验（[[...]] marker vs 检索 bundle source_ids，标记幻觉 ID）
- 批准 RewriteMap 回放面（issue #37：逐 entry 离线复核 span 命中/绑定一致）
- 可疑内容标记清单（供 agent 做内容层幻觉复核，脚本本身不做语义判断）
  · 含引用字面命中诊断（issue #41：数字/书名/机构 vs 绑定来源文本）
- 全部改写点逐条明细附录表

用法：
    uv run python scripts/trace_report.py var/trace-<id>.json [-o OUT.md]

输出默认写到 trace 同目录的 <trace-stem>-report.md。
内容层幻觉（跨主体事实污染、传播路径归因）需要语义判断，
由 trace-report skill 在本脚本产出的「待复核清单」上补写。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from planner_model import EditorialPoint, RetrievalPoint

# 原文短于此字数且改写后显著变长 → 疑似「纯标题段落整段搬运」
_HEADING_ONLY_MAX_CHARS = 40
# marker 前后紧贴这些字 → 疑似 marker 被当作句子成分
_MARKER_AS_CONTENT_RE = re.compile(r"(如|并|为|是|：)\[\[[^\]]+\]\]|，并\[\[[^\]]+\]\]。?")
# marker 单独构成整个分句/句子（「当前，[[id]]。」这类空句：前是逗号/顿号/句末标点
# 或行首，标记后紧跟句末标点）→ 旧规则只认 如/并/为/是/： 前缀会漏检此形态，
# 而分句内容仅由引用标记构成同样是 marker 被当作句子成分。
# 与上一条互补而非重叠：本条要求标记紧贴前置标点（中间不能有「并」等实字），
# 且要求句末标点收尾，故不会误伤「如《书名》[[id]]所示」这类限定用法。
_MARKER_ONLY_CLAUSE_RE = re.compile(
    r"(?:^|[\n，,、。！？!?])\s*\[\[[^\]]+\]\]\s*[。！？!?]"
)
# refined instruction 中出现机构名 → 提示跨主体污染复核
_ORG_NAME_RE = re.compile(r"[一-鿿]{2,}(?:大学|学院|学校|职业技术学院|专科学校)")

# 离线扫描用宽松标记正则：故意比 contract.CITATION_MARKER_RE（`[[id]]`
# 无空白严格形态）宽——幻觉分析要连畸形标记（含空白/异常内容）一并捞出，
# 严格形态是「合法标记」定义，宽松形态是「可疑标记」渔网，二者分工不同。
CITATION_MARKER_RE = re.compile(r"\[\[([^\]]+)\]\]")

# issue #41：引用字面命中离线诊断的抽取口径，对齐
# src/agents/rewrite_loop/quality.py 的 _NUMBER_RE / _DOC_TITLE_RE / _ORG_RE
# （该模块在新 edit-point 管线中不被调用，此处仅借其抽取口径做离线诊断，
# 不改管线任何行为）。
_LIT_NUMBER_RE = re.compile(
    r"(?<![\d.])(?:\d{4}年|\d+(?:\.\d+)?(?:%|％|学分|学时|周|个月|门|项|人|元)?)"
)
_LIT_DOC_TITLE_RE = re.compile(r"《([^》]{2,80})》")
_LIT_ORG_RE = re.compile(
    r"(?:教育部|国家[一-鿿]{0,12}(?:委员会|部门|中心)|"
    r"[一-鿿A-Za-z0-9·（）()]{2,36}(?:大学|学院|研究院|公司|集团|"
    r"协会|委员会|学会|学校|实验室)|华为|腾讯|阿里|AWS|Microsoft|Google)"
)
# 句边界：检查范围限定为携带标记的断言所在句，避免无关句子的数字造成噪声。
_SENTENCE_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;\n]*")

# 判别联合契约（issue #34）：KEEP 无任何载荷/推理字段（豁免填写率统计）；
# EDITORIAL / RETRIEVAL_AUGMENTED 各有必填字段集，填写率按类别分母统计。
# 字段集单一出处 = planner_model 的 TypedDict 注解（与运行时归一化共用同一来源，
# 契约演进时两侧自动跟随）。
_COMMON_FIELDS = frozenset({"paragraph_id", "edit_class", "scope_description"})
_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "EDITORIAL": tuple(
        f for f in EditorialPoint.__annotations__ if f not in _COMMON_FIELDS
    ),
    "RETRIEVAL_AUGMENTED": tuple(
        f for f in RetrievalPoint.__annotations__ if f not in _COMMON_FIELDS
    ),
}
# KEEP 契约外字段：出现即违规（运行时已在类型层杜绝，离线检查兜底）。
_KEEP_FORBIDDEN: tuple[str, ...] = tuple(
    dict.fromkeys(
        f
        for cls in (EditorialPoint, RetrievalPoint)
        for f in cls.__annotations__
        if f not in _COMMON_FIELDS
    )
)


def _short(s: Any, n: int = 90) -> str:
    s = "" if s is None else str(s)
    s = s.replace("\n", "⏎").replace("|", "\\|")
    return s if len(s) <= n else s[:n] + "…"


def _pid_of_bundle_key(key: str) -> str:
    return key.rsplit("-ep", 1)[0]


def load_trace(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        sys.exit(f"trace 顶层应为 dict，实际 {type(data).__name__}")
    return data


def paragraph_texts(trace: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in trace.get("paragraph_list") or []:
        if isinstance(p, dict) and p.get("paragraph_id") is not None:
            out[str(p["paragraph_id"])] = p.get("original_content") or ""
    return out


def bundle_source_ids(trace: dict[str, Any]) -> dict[str, set[str]]:
    avail: dict[str, set[str]] = {}
    for key, bundle in (trace.get("ai_search_bundles") or {}).items():
        if not isinstance(bundle, dict):
            continue
        pid = _pid_of_bundle_key(str(key))
        avail.setdefault(pid, set()).update(bundle.get("source_ids") or [])
    return avail


def collect_marker_occurrences(trace: dict[str, Any]) -> Counter[str]:
    """全 trace 文本中每个 ID 的裸子串出现次数。

    bundle/judgment 里 source_id 以裸字符串存储，rewrite 里才是 [[id]] 形态，
    所以必须数裸子串：真实 ID 出现多次，编造的 ID 只出现在最终文本里（1 次）。
    """
    raw = json.dumps(trace, ensure_ascii=False)
    ids = set(CITATION_MARKER_RE.findall(raw))
    return Counter({i: raw.count(i) for i in ids})


def _extract_org(text: str) -> str | None:
    m = _ORG_NAME_RE.search(text)
    if not m:
        return None
    name = m.group(0)
    # 剥掉机构名前的动词前缀（「可以提到山西…」→「山西…」）
    return re.sub(r"^(?:可以|可|建议|提到|参考|如|是|向|对)+", "", name)


def _iter_assertion_items(sentence: str) -> list[tuple[int, int, str, str]]:
    """从句中抽取待核验项，返回 (start, end, 类别, 项文本)。

    书名 > 机构 > 数字优先级去重叠（如《2023年报告》内的数字不重复成项）。
    """
    candidates: list[tuple[int, int, int, str, str]] = []
    for pri, pattern, category, group in (
        (0, _LIT_DOC_TITLE_RE, "书名", 1),
        (1, _LIT_ORG_RE, "机构", 0),
        (2, _LIT_NUMBER_RE, "数字", 0),
    ):
        for m in pattern.finditer(sentence):
            candidates.append((pri, m.start(group), m.end(group), category, m.group(group)))
    accepted: list[tuple[int, int, str, str]] = []
    spans: list[tuple[int, int]] = []
    for _pri, s, e, category, item in sorted(candidates):
        if any(s < pe and ps < e for ps, pe in spans):
            continue
        spans.append((s, e))
        accepted.append((s, e, category, item))
    return accepted


def _nearest_marker(markers: list[tuple[int, int, str]], start: int, end: int) -> str | None:
    """项的就近归属：优先归入项后最近的标记（引用标记支撑其前断言），
    项后无标记时归入项前最近的标记。"""
    following = [(ms, mid) for ms, _me, mid in markers if ms >= end]
    if following:
        return min(following)[1]
    preceding = [(me, mid) for _ms, me, mid in markers if me <= start]
    if preceding:
        return max(preceding)[1]
    return None


def literal_citation_misses(trace: dict[str, Any]) -> list[dict[str, str]]:
    """issue #41：终稿引用标记的字面命中离线诊断。

    对 proposed_rewrites 中每个 [[id]] 标记，取其所在句内抽取的
    数字/《书名》/机构项，按就近归属绑定到具体标记，再在绑定来源的文本
    （title + summary + snippet，NFKC 归一化）中做子串查找；查不到的项
    即疑似错挂/无支撑，列入待复核清单。
    幻觉标记（不在本段 bundle 白名单）由「引用标记核验」章节负责，此处跳过。
    """
    avail = bundle_source_ids(trace)
    src_text: dict[str, tuple[str, str]] = {}
    for bundle in (trace.get("ai_search_bundles") or {}).values():
        if not isinstance(bundle, dict):
            continue
        for s in bundle.get("sources") or []:
            if not isinstance(s, dict) or not s.get("source_id"):
                continue
            sid = str(s["source_id"])
            if sid in src_text:
                continue
            title = str(s.get("title") or "")
            body = unicodedata.normalize(
                "NFKC",
                title + " " + str(s.get("summary") or "") + " " + str(s.get("snippet") or ""),
            )
            src_text[sid] = (title, body)

    misses: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for pid, rewritten in (trace.get("proposed_rewrites") or {}).items():
        text = unicodedata.normalize("NFKC", str(rewritten))
        for sent in _SENTENCE_RE.finditer(text):
            sentence = sent.group(0)
            markers = [
                (m.start(), m.end(), m.group(1))
                for m in CITATION_MARKER_RE.finditer(sentence)
            ]
            if not markers:
                continue
            marker_spans = [(ms, me) for ms, me, _ in markers]
            for start, end, category, item in _iter_assertion_items(sentence):
                # marker id 是 hex 串，内部数字不应被抽成待核验项。
                if any(start < me and ms < end for ms, me in marker_spans):
                    continue
                marker_id = _nearest_marker(markers, start, end)
                if marker_id is None or marker_id not in avail.get(str(pid), set()):
                    continue
                record = src_text.get(marker_id)
                if record is None:
                    continue
                title, body = record
                if item in body:
                    continue
                key = (str(pid), marker_id, category, item)
                if key in seen:
                    continue
                seen.add(key)
                misses.append(
                    {
                        "pid": str(pid),
                        "marker": marker_id,
                        "item": f"《{item}》" if category == "书名" else item,
                        "category": category,
                        "source_title": title,
                    }
                )
    return misses


def analyze(trace: dict[str, Any]) -> dict[str, Any]:
    pmap = paragraph_texts(trace)
    pe: dict[str, list[dict[str, Any]]] = trace.get("paragraph_edit_points") or {}
    cj: dict[str, dict[str, Any]] = trace.get("credibility_judgments") or {}
    pr: dict[str, str] = trace.get("proposed_rewrites") or {}
    avail = bundle_source_ids(trace)
    marker_hits = collect_marker_occurrences(trace)

    class_dist: Counter[str] = Counter()
    # 填写率按类别分母统计：fill[(class, field)] = 非空数；class_total[class] = 该类别点数。
    fill: Counter[tuple[str, str]] = Counter()
    class_total: Counter[str] = Counter()
    anchor_violations: list[dict[str, Any]] = []
    missing_required: list[dict[str, Any]] = []
    signal_dist: Counter[str] = Counter()
    quality_dist: Counter[str] = Counter()
    cited_rows: list[dict[str, Any]] = []
    suspicious: list[dict[str, Any]] = []
    total = 0

    for pid, eps in pe.items():
        text = pmap.get(pid, "")
        for i, ep in enumerate(eps):
            total += 1
            cls = ep.get("edit_class") or "?"
            class_dist[cls] += 1
            class_total[cls] += 1
            # KEEP 豁免填写率；其他类别按各自必填字段集统计。
            for field in _REQUIRED_FIELDS.get(cls, ()):  # type: ignore[arg-type]
                if ep.get(field):
                    fill[(cls, field)] += 1
            anchor = ep.get("original_anchor")
            if anchor is not None:
                if not str(anchor).strip():
                    anchor_violations.append(
                        {"pid": pid, "idx": i, "kind": "空白锚点", "anchor": repr(anchor)}
                    )
                elif anchor not in text:
                    anchor_violations.append(
                        {"pid": pid, "idx": i, "kind": "非原文精确子串", "anchor": str(anchor)[:80]}
                    )
            if cls == "KEEP":
                # KEEP 契约外字段兜底检查（运行时类型层已杜绝，离线侧仍报）。
                for field in _KEEP_FORBIDDEN:
                    if ep.get(field) is not None:
                        anchor_violations.append(
                            {
                                "pid": pid,
                                "idx": i,
                                "kind": f"KEEP 携带契约外字段 {field}",
                                "anchor": _short(ep.get(field), 80),
                            }
                        )
            for field in _REQUIRED_FIELDS.get(cls, ()):  # type: ignore[arg-type]
                if not ep.get(field):
                    missing_required.append(
                        {"pid": pid, "idx": i, "kind": f"{cls} 缺必填字段 {field}"}
                    )

    for pid, jud in cj.items():
        for e in jud.get("edit_point_judgments") or []:
            signal_dist[e.get("rewrite_signal") or "?"] += 1
            if e.get("citation_quality"):
                quality_dist[e["citation_quality"]] += 1
            refined = e.get("refined_rewrite_instruction") or ""
            org = _extract_org(refined)
            if org:
                suspicious.append(
                    {
                        "kind": "refined 提及机构名（复核跨主体污染）",
                        "pid": pid,
                        "detail": f"idx={e.get('edit_point_index')} 机构={org} refined={_short(refined, 120)}",
                    }
                )

    for pid, rewritten in pr.items():
        cited = CITATION_MARKER_RE.findall(rewritten)
        ok_ids = avail.get(pid, set())
        for c in cited:
            verdict = "真实" if c in ok_ids else "幻觉（不在本段 bundle）"
            if marker_hits.get(c, 0) <= 1:
                verdict += "；全 trace 仅出现 1 次"
            cited_rows.append({"pid": pid, "marker": c, "verdict": verdict})
            if "幻觉" in verdict:
                suspicious.append(
                    {"kind": "幻觉引用标记", "pid": pid, "detail": f"[[{c}]] {verdict}"}
                )
        for pattern in (_MARKER_AS_CONTENT_RE, _MARKER_ONLY_CLAUSE_RE):
            for m in pattern.finditer(rewritten):
                suspicious.append(
                    {"kind": "引用标记疑似充当句子成分", "pid": pid, "detail": _short(m.group(0), 60)}
                )
        orig = pmap.get(pid, "")
        if len(orig.strip()) <= _HEADING_ONLY_MAX_CHARS and len(rewritten) > len(orig.strip()) * 2 + 60:
            suspicious.append(
                {
                    "kind": "原文近空（纯标题）且改写大幅扩写（复核整段搬运外主体事实）",
                    "pid": pid,
                    "detail": f"原文 {len(orig.strip())} 字 → 改写 {len(rewritten)} 字；原文={_short(orig.strip(), 60)}",
                }
            )

    # issue #37：批准 RewriteMap 回放面——逐 entry 离线复核契约规则
    # （span 命中/唯一/不重叠、绑定与标记一致、绑定 id 在本段 bundle 内）。
    approved_maps: dict[str, dict[str, Any]] = trace.get("approved_rewrite_maps") or {}
    approved_map_rows: list[dict[str, Any]] = []
    for pid, amap in approved_maps.items():
        if not isinstance(amap, dict):
            continue
        text = pmap.get(pid, "")
        entries = [e for e in (amap.get("entries") or []) if isinstance(e, dict)]
        intervals: list[tuple[int, int, int]] = []  # (start, end, entry 序号)
        for i, entry in enumerate(entries):
            span = str(entry.get("original_span") or "")
            bound = entry.get("bound_evidence_id") or None
            kind = str(entry.get("evidence_kind") or "?")
            markers = set(CITATION_MARKER_RE.findall(str(entry.get("new_phrasing") or "")))
            problems: list[str] = []
            if not span:
                problems.append("span 为空")
            else:
                hit = text.count(span)
                if hit == 0:
                    problems.append("span 未命中原文")
                elif hit > 1:
                    problems.append(f"span 多义（命中 {hit} 次）")
                else:
                    start = text.find(span)
                    intervals.append((start, start + len(span), i))
            if kind == "external_citation" and bound is None:
                problems.append("external_citation 未绑定 bound_evidence_id")
            expected = {bound} if bound else set()
            if markers != expected:
                problems.append(f"[[id]] 标记 {sorted(markers)} ≠ 绑定 {sorted(expected)}")
            if bound and bound not in avail.get(pid, set()):
                problems.append("绑定 id 不在本段 bundle")
            approved_map_rows.append(
                {
                    "pid": pid,
                    "idx": i,
                    "kind": kind,
                    "bound": bound or "—",
                    "span": span,
                    "verdict": "✓" if not problems else "✗ " + "；".join(problems),
                }
            )
        intervals.sort()
        for (_prev_start, prev_end, prev_i), (start, _end, cur_i) in zip(
            intervals, intervals[1:], strict=False
        ):
            if start < prev_end:
                for row in approved_map_rows:
                    if row["pid"] == pid and row["idx"] in (prev_i, cur_i):
                        if row["verdict"] == "✓":
                            row["verdict"] = "✗ 与其他 entry span 重叠"
                        elif "重叠" not in row["verdict"]:
                            row["verdict"] += "；span 重叠"

    return {
        "total_edit_points": total,
        "class_dist": class_dist,
        "fill": fill,
        "class_total": class_total,
        "signal_dist": signal_dist,
        "quality_dist": quality_dist,
        "anchor_violations": anchor_violations,
        "missing_required": missing_required,
        "cited_rows": cited_rows,
        "suspicious": suspicious,
        "approved_map_rows": approved_map_rows,
        "approved_map_count": len(approved_maps),
        "literal_misses": literal_citation_misses(trace),
        "pmap": pmap,
        "avail": avail,
    }


def render(trace_path: Path, trace: dict[str, Any], a: dict[str, Any]) -> str:
    pe = trace.get("paragraph_edit_points") or {}
    cj = trace.get("credibility_judgments") or {}
    pr = trace.get("proposed_rewrites") or {}
    total = a["total_edit_points"]
    L: list[str] = []
    add = L.append

    add(f"# Trace 分析报告：{trace_path.stem}")
    add("")
    add("由 `scripts/trace_report.py` 生成（确定性统计层）；「内容层复核」一节需 agent 补写。")
    add("")
    add("---")
    add("")
    add("## 一、总览")
    add("")
    add(f"- 段落数：{len(pe)}；改写点总数：{total}（" +
        " / ".join(f"{k} {v}" for k, v in a["class_dist"].most_common()) + "）。")
    # 填写率按类别展示（KEEP 无载荷字段，豁免统计）。
    fill_parts: list[str] = []
    for cls in ("EDITORIAL", "RETRIEVAL_AUGMENTED"):
        denom = a["class_total"].get(cls, 0)
        if not denom:
            continue
        fields_desc = "；".join(
            f"`{f}` {a['fill'].get((cls, f), 0)}/{denom}" for f in _REQUIRED_FIELDS[cls]
        )
        fill_parts.append(f"{cls}（{fields_desc}）")
    keep_n = a["class_total"].get("KEEP", 0)
    if keep_n:
        fill_parts.append(f"KEEP {keep_n} 点（契约豁免，无载荷字段）")
    add("- 字段填写率（按类别分母）：" + ("；".join(fill_parts) or "无改写点") + "。")
    add("- judge 信号分布：" + " / ".join(f"{k} {v}" for k, v in a["signal_dist"].most_common()) +
        "；citation_quality：" + (" / ".join(f"{k} {v}" for k, v in a["quality_dist"].most_common()) or "无") + "。")
    add(f"- 最终改写段落数：{len(pr)}。")
    # issue #37：批准 RewriteMap 回放面 + plan 校验防线状态。
    add(f"- 批准 RewriteMap 段落数：{a['approved_map_count']}"
        f"（entry 共 {len(a['approved_map_rows'])} 条）。")
    rd = trace.get("rewrite_diagnostics") or {}
    if rd:
        add(f"- plan 校验防线：校验拒绝 {rd.get('plan_validation_rejection_count', 0)} 条 / "
            f"校验耗尽降 KEEP {rd.get('plan_validation_exhausted_keep_count', 0)} 段 / "
            f"applier 断言降 KEEP {rd.get('applier_assertion_keep_count', 0)} 段 / "
            f"provider 耗尽降 KEEP {rd.get('plan_retry_exhausted_keep_count', 0)} 段。")
    # issue #35：citations / valid_citation_ids channel 已删除，citation 事实源 =
    # ai_search_bundles 就地推导（白名单 = 渲染进 prompt 的 bundle source_id 集合）。
    bundles = trace.get("ai_search_bundles") or {}
    n_answer_only = sum(
        1
        for b in bundles.values()
        if isinstance(b, dict) and not (b.get("sources") or b.get("source_ids"))
    )
    whitelist_ids = {sid for ids in a["avail"].values() for sid in ids}
    add(f"- `valid_prefetch_ids`：{len(trace.get('valid_prefetch_ids') or [])} 个；"
        f"ai_search_bundles：{len(bundles)} 个（有来源 {len(bundles) - n_answer_only} / "
        f"ANSWER_ONLY {n_answer_only}）；bundle source_id 去重共 {len(whitelist_ids)} 个"
        f"（judge 引用白名单，结构性恒等于渲染进 prompt 的 source_id 集合）。")
    add(f"- `hitl1_route`：{trace.get('hitl1_route')}；`errors`：{_short(trace.get('errors'), 100)}。")
    pd = trace.get("prefetch_diagnostics") or {}
    if pd:
        add(f"- prefetch：plan {pd.get('plan_count')} / executed {pd.get('executed_count')} / "
            f"succeeded {pd.get('succeeded_count')} / degraded {pd.get('degraded')}。")
    ae = trace.get("arithmetic_errors")
    add(f"- `arithmetic_errors`：{'空（internal_arithmetic_check 无产出）' if not ae else _short(ae, 120)}。")
    pac = trace.get("paragraph_arithmetic_claims") or {}
    pac_n = sum(len(v) for v in pac.values())
    add(f"- `paragraph_arithmetic_claims`：{pac_n} 条疑似算术声明（"
        + (f"{len(pac)} 段）。" if pac_n else "planner 未上报）。"))
    add("")

    add("## 二、prompt 契约检查")
    add("")
    if a["anchor_violations"]:
        add("锚点违规：")
        add("")
        for v in a["anchor_violations"]:
            add(f"- 段落 {v['pid']}[{v['idx']}]：{v['kind']} —— `{_short(v['anchor'], 80)}`")
    else:
        add("- 锚点全部合规（非空、原文精确子串、KEEP 不带锚点）。")
    add("")
    if a["missing_required"]:
        add("必填字段缺失：")
        add("")
        for v in a["missing_required"]:
            add(f"- 段落 {v['pid']}[{v['idx']}]：{v['kind']}")
    else:
        add("- 必填字段无缺失（EDITORIAL：anchor/rewrite_instruction/advantages/disadvantages/rewrite_direction；"
            "RETRIEVAL_AUGMENTED：anchor/retrieval_query/advantages/disadvantages/retrieval_direction；KEEP 豁免）。")
    add("")

    add("## 三、引用标记核验")
    add("")
    if a["cited_rows"]:
        add("| 段落 | 标记 | 核验 |")
        add("|---|---|---|")
        for r in a["cited_rows"]:
            add(f"| {r['pid']} | `[[{r['marker']}]]` | {r['verdict']} |")
    else:
        add("最终改写中无 `[[...]]` 引用标记。")
    add("")

    add("## 四、批准 RewriteMap（issue #37 回放面）")
    add("")
    if a["approved_map_rows"]:
        add("| 段落 | # | evidence_kind | bound | span（摘自原文） | 离线复核 |")
        add("|---|---|---|---|---|---|")
        for r in a["approved_map_rows"]:
            add(f"| {r['pid']} | {r['idx']} | {r['kind']} | `{_short(r['bound'], 30)}` "
                f"| {_short(r['span'], 50)} | {r['verdict']} |")
        add("")
        n_bad = sum(1 for r in a["approved_map_rows"] if r["verdict"] != "✓")
        add(f"批准 map 共 {len(a['approved_map_rows'])} 条 entry，离线复核异常 {n_bad} 条"
            "（✓ = span 唯一命中、绑定与标记一致、绑定 id 在本段 bundle 内）。")
    else:
        add("trace 中无 `approved_rewrite_maps` channel（无批准 map，或 trace 由旧版本管线产出）。")
    add("")

    add("## 五、内容层待复核清单（脚本标记，需语义复核）")
    add("")
    add("以下为脚本按规则标记的可疑项，**不一定是幻觉**；由 agent/人工逐项核实后写入结论。")
    add("")
    if a["suspicious"]:
        add("| 类型 | 段落 | 详情 |")
        add("|---|---|---|")
        for s in a["suspicious"]:
            add(f"| {s['kind']} | {s['pid']} | {_short(s['detail'], 150)} |")
    else:
        add("无可疑项。")
    add("")
    add("### 引用字面命中检查（issue #41：数字/书名/机构 vs 绑定来源文本）")
    add("")
    add("终稿每个 `[[id]]` 标记所在句中的阿拉伯数字、《书名》、机构名（就近归属到具体标记），"
        "须在绑定来源文本（title + summary/snippet，NFKC 归一化）中逐字查得到；查不到即列入。")
    add("已知边界：原文原有数字混入同句会造成噪声、来源中巧合子串会造成漏报、中文数字不识别。")
    add("")
    if a["literal_misses"]:
        add("| 段落 | 标记 | 未命中项 | 类别 | 绑定来源标题 |")
        add("|---|---|---|---|---|")
        for miss in a["literal_misses"]:
            add(f"| {miss['pid']} | `[[{miss['marker']}]]` | {_short(miss['item'], 60)} "
                f"| {miss['category']} | {_short(miss['source_title'], 40)} |")
    else:
        add("全部命中（或终稿无携带标记的断言）。")
    add("")

    add("## 六、内容层复核结论（agent 补写区）")
    add("")
    add("> 对第五节每一项给出 CONFIRMED / REFUTED 判定与证据（bundle 来源 URL/标题 vs 文档主体），")
    add("> 并按 planner → retrieval → credibility_judge → rewrite → 下游校验 的传播路径归因。")
    add("")

    add("---")
    add("")
    add("## 附录：全部改写点逐条明细")
    add("")
    add("| 段落 | # | 类别 | anchor（摘自原文） | plan 指令/查询 | judge 信号 | judge 质量 | judge 理由 / refined | 最终改写落实 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for pid, eps in pe.items():
        text = a["pmap"].get(pid, "")
        jud = {e.get("edit_point_index"): e for e in (cj.get(pid) or {}).get("edit_point_judgments") or []}
        rewritten = pr.get(pid)
        for i, ep in enumerate(eps):
            j = jud.get(i, {})
            anchor = ep.get("original_anchor")
            anchor_mark = "✓" if (anchor is None or (anchor.strip() and anchor in text)) else "✗"
            plan = ep.get("rewrite_instruction") or ep.get("retrieval_query") or "—"
            sig = j.get("rewrite_signal") or "—"
            qual = j.get("citation_quality") or "—"
            jcell = _short(j.get("rewrite_reason") or "", 70)
            if j.get("refined_rewrite_instruction"):
                jcell += " ⟹refined: " + _short(j["refined_rewrite_instruction"], 70)
            if sig == "REWRITE" and rewritten is not None:
                cited = CITATION_MARKER_RE.findall(rewritten)
                bad = [c for c in cited if c not in a["avail"].get(pid, set())]
                note = "已改写"
                if bad:
                    note += f"；⚠️幻觉引用 {bad}"
                elif cited:
                    note += f"；引用 {len(cited)} 处均真实"
            elif sig == "REWRITE":
                note = "REWRITE 信号但无最终文本"
            else:
                note = "未改写（KEEP）"
            add(f"| {pid} | {i} | {ep.get('edit_class')} | {_short(anchor or '—', 40)} {anchor_mark} "
                f"| {_short(plan, 60)} | {sig} | {qual} | {jcell} | {note} |")
    add("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 HypoArgus trace 分析报告")
    ap.add_argument("trace", type=Path, help="trace json 路径")
    ap.add_argument("-o", "--out", type=Path, default=None, help="输出 md 路径（默认 <trace>-report.md）")
    args = ap.parse_args()
    trace = load_trace(args.trace)
    out = args.out or args.trace.with_name(args.trace.stem + "-report.md")
    out.write_text(render(args.trace, trace, analyze(trace)), encoding="utf-8")
    print(f"报告已写入 {out}")


if __name__ == "__main__":
    main()

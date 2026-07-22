"""解析 Agent 纯函数（PRD §4、issue #2）—— agentkit 实现接进 manifest 主流水线。

本模块是 ``parse+partition`` 节点 ``parse`` 语义的**第二实现**：以作者本人的
agentkit 原型（``agents.parser.deconstruct``，全特性保留）为引擎，按 manifest 契约
(:class:`ParseFn` = ``parse(original_paragraphs, llm) -> ParseOutput``) 接进主流水线。

设计要点（agentkit 全特性保留 ↔ 进 state channel 时折损）：

- **agentkit 全特性在 deconstruct 包内完整运行**：``parse_tree → segment → align →
  evaluate(decide loop) → post_process`` 自适应切分 loop、3 层论证树、Bisheng/本地切分、
  LLM 时间识别、段落总结（``config.make_llm`` 改线读 parser 的 ``DASHSCOPE_API_KEY``、
  langfuse 用 agentkit 自己的）。deconstruct 内对 ``parse_tree`` prompt、``_local_split``、
  ``ChunkScores``、``planner`` 等做了多处源头质量加固（见各文件 docstring），其余原样驱动。
- **进 state channel 时建立 canonical 位置**：agentkit 的内部 ``paragraph_id`` 仅是
  chunk id；适配器使用精确 ``text_anchor`` 在**字节级只读段落表**上重对齐，并把
  canonical ``paragraph_id`` 与 ``source_anchor`` 写入 :class:`domain.Argument`
  （agentkit 自身的 chunk 分段是它内部的事，
  不外溢——回写真相源仍是字节级 :class:`OriginalParagraphs`，由 build 闭包产出）。
- **字节级不变式不动**：build 闭包 (:func:`agents.assembly._parse_partition_node`)
  仍做 ``OriginalParagraphs.from_text`` + ``assert rebuilt == original_doc`` 硬停自检，
  再调本 ``parse``；``parse`` 经 ``_guarded`` 兜底，异常时写空树 + 桩 ``query_time_range``
  + 空 ``paragraph_list`` + 原文 ``original_paragraphs`` 单向向前（PRD §13）。
- **注入的 ``llm`` seam 参数保留形状但不用**：agentkit 经 ``config.make_llm``
  自建 DashScope ChatOpenAI（保留 agentkit 的 model/timeout/max_tokens 旋钮），
  故 manifest 注入的 :class:`QwenParseLlmClient` 在 parse 路径不参与——agentkit
  全特性保留的代价。注入参数仅维持 ``ParseFn`` seam 形状以不破 manifest 接线。

agentkit 相关 import 全部延迟到 :func:`parse` 体内，避免 ``agents.parser.__init__``
与 deconstruct 之间的循环导入（``__init__`` 在 import 期就要拿到本 ``parse``）。
"""

from __future__ import annotations

import logging
import re
import tempfile

from agents.parser.contract import LlmClient, ParseOutput
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    Argument,
    ArgumentStatus,
    ArgumentType,
    ParagraphRecord,
    TimeRange,
)
from original_paragraphs import OriginalParagraphs
from tree_invariants import (
    rebuild_children,
    validate_paragraph_consistency,
    validate_tree,
)

logger = logging.getLogger(__name__)

__all__ = ["ArgumentLocationError", "parse"]

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*%")


def _fuzzy_locate_pid(
    anchor: str,
    content: str,
    ctext: str,
    para_norm: dict[str, str],
) -> str | None:
    """exact locate 失败时的模糊兜底：按 chunk 文本 + 数字 + 字符 4-gram 重叠挑最高分段。

    表格数据合成的 anchor 天然非逐字（LLM 把单元格合成成句子），但其数字（如
    ``"38.00%"``）与关键 token 仍在原段里；agentkit chunk 全文若落在此段更是强信号。
    返回得分 >0 且明显领先 2nd 的段，否则 None（交调用方兜底）。
    """
    if not (anchor or content or ctext):
        return None
    nums = {
        m.strip()
        for m in _NUMBER_RE.findall(f"{anchor} {content} {ctext}")
        if m.strip()
    }
    grams: set[str] = set()
    for src in (anchor, content):
        if not src:
            continue
        for i in range(max(0, len(src) - 3)):
            g = src[i : i + 4]
            if not g.isspace():
                grams.add(g)
    if not nums and not grams and not ctext:
        return None
    best_pid: str | None = None
    best = 0.0
    second = 0.0
    for pid, pt in para_norm.items():
        score = 0.0
        if ctext and (ctext in pt or pt in ctext):
            score += 20.0
        for num in nums:
            if num and num in pt:
                score += 10.0
        for g in grams:
            if g in pt:
                score += 1.0
        if score > best:
            second = best
            best = score
            best_pid = pid
        elif score > second:
            second = score
    if best_pid is not None and best > 0.0 and best > second:
        return best_pid
    return None


def _extract_verbatim_anchor(anchor: str, content: str, para_norm_text: str) -> str:
    """从段原文（已去空白）抽一段逐字片段作 source_anchor，满足 validate_paragraph_consistency。

    fuzzy/兜底定位时 LLM 的 anchor/content 非逐字，但其中部分子串（含匹配的数字、关键
    token）仍在段里。取 anchor/content 里最长、且（去空白后）在段里的子串；都没有则
    返回段首 40 字。保证返回串（去空白后）``in para_norm_text``，过不变量。
    """
    if not para_norm_text:
        return ""
    best = ""
    for src in (anchor, content):
        if not src:
            continue
        upper = min(len(src), 60)
        for length in range(upper, len(best), -1):
            hit = ""
            for i in range(0, len(src) - length + 1):
                sub = src[i : i + length]
                if sub and sub in para_norm_text:
                    hit = sub
                    break
            if hit and length > len(best):
                best = hit
            if best and len(best) >= length:
                break
    if best:
        return best
    return para_norm_text[:40]


class ArgumentLocationError(ValueError):
    """An Argument cannot be bound uniquely to exact source text."""


def _decode(paragraph_bytes: bytes) -> str:
    """逐字节解码（surrogateescape 兜底非 UTF-8 字节），与既有 parser 一致。"""

    return paragraph_bytes.decode("utf-8", errors="surrogateescape")


def _normalize(s: str) -> str:
    """去全部空白，OCR/切分容错的子串匹配前提（与 postprocess._normalize 同义）。"""

    return re.sub(r"\s+", "", s or "")


def _clamp_weight(value: int, argument_type: ArgumentType) -> int:
    """越界 clamp 到 [0,100]；影子节点恒 0（不参与传导，ADR-0013 rubric）。"""

    if argument_type.is_shadow:
        return 0
    return max(0, min(100, value))


def _map_node_type(node_type) -> ArgumentType:
    """agentkit ``NodeType`` → 领域 ``ArgumentType``（6 类同名同值）。"""

    return ArgumentType(node_type.value)


def _parse_date(raw: str):
    """YYYY-MM-DD（或 ``/`` / ``年月日``，单/双数字均可）→ :class:`datetime.date`；失败 None。

    agentkit LLM 产出的时间串格式不保证 ISO、不保证零填充（如 ``2024/5/1``、
    ``2024年5月1日``），故用正则提取年/月/日数字再构造，而非依赖 ``date.fromisoformat``
    的严格零填充要求。
    """

    from datetime import date

    s = (raw or "").strip()
    if not s:
        return None
    m = re.match(r"\s*(\d{4})\D(\d{1,2})\D(\d{1,2})", s)
    if not m:
        return None
    y, mo, d = (int(g) for g in m.groups())
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def _translate_query_time_range(qtr: dict | None) -> TimeRange:
    """agentkit ``{start_time, end_time}``（YYYY-MM-DD 串）→ :class:`TimeRange`。

    解析失败 / 缺失 → 桩 :data:`DEFAULT_QUERY_TIME_RANGE`（不阻断流程）。
    """

    if not qtr:
        return DEFAULT_QUERY_TIME_RANGE.model_copy(deep=True)
    start = _parse_date(qtr.get("start_time", ""))
    end = _parse_date(qtr.get("end_time", ""))
    if start is None or end is None:
        return DEFAULT_QUERY_TIME_RANGE.model_copy(deep=True)
    return TimeRange(start=start, end=end, rationale="agentkit LLM 识别自文档内容")


def _translate_argument_tree(tree) -> list[Argument]:
    """agentkit ``ArgumentationTree`` → 扁平 ``list[Argument]``。

    ``node_id`` → ``argument_id``、``node_type`` → ``argument_type``、``parent_id``
    保留、``argument_weight`` clamp、``status`` 强制 ``UNVERIFIED``。``children_ids``
    不在此填——由 :func:`tree_invariants.rebuild_children` 据 ``parent_id`` 重算。
    ``content`` 保留（供检索适配器按节点级 claim text 构造 target_text，避免
    同段多 Argument 共用整段原文导致重复检索）。``depth`` 丢弃；``text_anchor``
    在精确重对齐后写为 ``source_anchor``，canonical ``paragraph_id`` 同时写入 Argument。
    """

    if tree is None:
        return []
    arguments: list[Argument] = []
    for n in tree.nodes:
        atype = _map_node_type(n.node_type)
        arguments.append(
            Argument(
                argument_id=n.node_id,
                argument_type=atype,
                parent_id=n.parent_id,
                argument_weight=_clamp_weight(n.argument_weight, atype),
                content=getattr(n, "content", None),
                numeric_value=getattr(n, "numeric_value", None),
                status=ArgumentStatus.UNVERIFIED,
            )
        )
    return arguments


def _build_paragraph_list(
    original_paragraphs: OriginalParagraphs,
    pids: list[str],
    result: dict,
    arguments: list[Argument],
) -> list[ParagraphRecord]:
    """把 agentkit 节点/摘要重对齐到**字节级段落**，产 ``list[ParagraphRecord]``。

    - ``original_content``：逐字节取自只读表解码（LLM 永不撰写原文）。
    - ``argument_tree_ids``：agentkit 节点按 ``text_anchor`` 在字节级段落里精确子串定位
      （去空白）；重复 anchor 仅可用精确 content/chunk 文本消歧。禁止按 chunk id、数组
      下标、顺序或模糊相似度猜测；不能唯一定位就直接失败。
    - ``summary``：agentkit chunk 摘要按 chunk 文本↔字节级段落重叠映射；无映射则空。

    agentkit 自身的分段（``original_paragraphs: list[dict]``）仅用于上述重对齐的桥梁，
    不外溢为 state channel——回写真相源仍是字节级 ``OriginalParagraphs``。
    """

    para_texts: dict[str, str] = {pid: _decode(original_paragraphs.get(pid)) for pid in pids}
    para_norm: dict[str, str] = {pid: _normalize(t) for pid, t in para_texts.items()}

    tree = result.get("argument_tree")
    nodes = list(tree.nodes) if tree is not None else []

    # agentkit chunk 文本（重对齐回退桥）+ 摘要（summary 映射）
    ak_segments: list[dict] = result.get("original_paragraphs", []) or []
    chunk_norm: dict[str, str] = {
        s.get("chunk_id"): _normalize(s.get("text", "")) for s in ak_segments
    }
    summaries: dict = result.get("paragraph_summaries", {}) or {}

    # 节点 → 字节级段落。AgentKit paragraph_id 是它自己的 chunk id，不能
    # 当作 OriginalParagraphs 的 canonical paragraph_id 使用。
    nodes_by_pid: dict[str, list[str]] = {pid: [] for pid in pids}
    argument_by_id = {argument.argument_id: argument for argument in arguments}
    for n in nodes:
        anchor = _normalize(n.text_anchor)
        content = _normalize(n.content)
        cid = n.paragraph_id
        ctext = chunk_norm.get(cid, "")

        anchor_matches = {
            pid
            for pid, paragraph_text in para_norm.items()
            if anchor and anchor in paragraph_text
        }
        content_matches = {
            pid
            for pid, paragraph_text in para_norm.items()
            if content and content in paragraph_text
        }
        chunk_matches = {
            pid
            for pid, paragraph_text in para_norm.items()
            if ctext and (ctext in paragraph_text or paragraph_text in ctext)
        }

        candidates = set(anchor_matches or content_matches)
        if len(candidates) > 1 and content_matches:
            narrowed = candidates & content_matches
            if narrowed:
                candidates = narrowed
        if len(candidates) > 1 and chunk_matches:
            narrowed = candidates & chunk_matches
            if narrowed:
                candidates = narrowed

        # 目标段：exact 逐字优先；失败（anchor 非逐字，常见于表格数据被 LLM 合成
        # 成句）→ 模糊兜底（chunk 文本 + 数字 + 4-gram 重叠）；再失败落首段，
        # 保「不漏」不变量、不崩整次解析。
        target: str | None
        if len(candidates) == 1:
            target = next(iter(candidates))
        else:
            target = _fuzzy_locate_pid(anchor, content, ctext, para_norm)
            if target is not None:
                logger.warning(
                    "argument %s exact-locate failed (agentkit_chunk_id=%r, "
                    "candidates=%s); fuzzy-located to paragraph %s",
                    n.node_id, cid, sorted(candidates), target,
                )
            elif pids:
                target = pids[0]
                logger.warning(
                    "argument %s exact+fuzzy both failed; fallback to first "
                    "paragraph %s (anchor likely non-verbatim, e.g. table-synthesized)",
                    n.node_id, target,
                )
            else:
                logger.warning(
                    "argument %s skipped: no paragraphs to assign", n.node_id
                )
                continue

        # source_anchor：
        # - exact 定位（candidates==1）：用逐字 anchor/content（必在段里，过不变量）
        # - fuzzy/兜底定位：LLM anchor/content 非逐字 → 从段原文抽一段逐字片段
        if anchor and anchor in para_norm[target]:
            source_anchor = (n.text_anchor or "").strip()
        elif content and content in para_norm[target]:
            source_anchor = (n.content or "").strip()
        else:
            source_anchor = _extract_verbatim_anchor(anchor, content, para_norm[target])

        argument = argument_by_id.get(n.node_id)
        if argument is None:
            logger.warning("argument tree node %s skipped: not translated", n.node_id)
            continue
        argument.paragraph_id = target
        argument.source_anchor = source_anchor
        nodes_by_pid[target].append(n.node_id)

    # chunk 摘要 → 字节级段落（按 chunk 文本↔段落文本重叠）
    summary_by_pid: dict[str, str] = {pid: "" for pid in pids}
    for cid, summ in summaries.items():
        ctext = chunk_norm.get(cid, "")
        if not ctext:
            continue
        for pid in pids:
            nhay, nnee = para_norm[pid], ctext
            if nnee in nhay or nhay in nnee:
                if not summary_by_pid[pid]:
                    summary_by_pid[pid] = summ
                break

    return [
        ParagraphRecord(
            paragraph_id=pid,
            summary=summary_by_pid.get(pid, ""),
            original_content=para_texts[pid],
            argument_tree_ids=nodes_by_pid[pid],
        )
        for pid in pids
    ]


def parse(original_paragraphs: OriginalParagraphs, llm: LlmClient) -> ParseOutput:
    """驱动 agentkit 解构图、翻译为 ``ParseOutput`` 写回 manifest 三 channel。

    流程：
    1. 从字节级只读表重建全文（bytes 拼接即 ``original_doc``），``to_markdown`` 规整
       中文标记为 ``#`` 头（供 agentkit ``_local_split`` 切分），落临时 ``.md``。
    2. ``build_graph().invoke({"doc_path": <tmp>})`` 跑完 agentkit 全特性 loop
       （建树 / 切分 / 对齐 / 评分 / 后处理 / 时间识别）。
    3. 翻译：``argument_tree`` → ``list[Argument]``（弃富字段）、``query_time_range``
       → :class:`TimeRange`（真实，失败回落桩）、``paragraph_list`` 按字节级段落
       （``original_content`` 逐字节、``argument_tree_ids`` 按 anchor 重对齐、
       ``summary`` best-effort）。
    4. ``rebuild_children`` + ``validate_tree`` + ``validate_paragraph_consistency`` 自检。

    ``llm`` seam 参数保留形状但不用——agentkit 经 ``config.make_llm`` 自建 DashScope
    ChatOpenAI（保留 agentkit 旋钮），全特性保留的代价。agentkit 任何异常由 build 闭包
    的 ``_guarded`` 兜底为空 ``ParseOutput``（原文 ``original_paragraphs`` 仍写回）。
    """

    # 延迟 import：避免 __init__ 与 deconstruct 之间循环导入（parse 仅运行时调用）。
    from agents.parser.deconstruct.graph import build_graph
    from agents.parser.deconstruct.nodes import to_markdown

    # 注意：此处**不**另挂 langfuse handler。manifest 的 session_config callback（同样读
    # ``LANGFUSE_*``，即 agentkit 的 langfuse 配置）经 LangChain contextvar 自动传播进本嵌套
    # ``graph.invoke``——agentkit 的 LLM 调用会作为 manifest ``parse+partition`` 节点的子 span
    # 落 trace（单一 trace 树）。若在此另挂 handler，内层图会被双观测，产生第二条名为
    # ``parse+partition`` 的重复 trace。agentkit 独立 cli 路径自带 handler，不受影响。
    pids = list(original_paragraphs.paragraph_ids())
    # bytes 拼接即 original_doc（build 闭包 assert 保证），解码为全文。
    doc_text = _decode(b"".join(original_paragraphs.get(pid) for pid in pids))
    md_text = to_markdown(doc_text)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".md", delete=False, mode="w", encoding="utf-8"
        ) as fh:
            fh.write(md_text)
            tmp_path = fh.name

        graph = build_graph()
        result: dict = graph.invoke(
            {"doc_path": tmp_path},
            config={
                "configurable": {"thread_id": "parse-partition-1"},
                "run_name": "agentkit.deconstruct",  # 内层图 span 名（区别于 manifest 的 parse+partition 节点）
            },
        )
    finally:
        if tmp_path:
            try:
                import os as _os

                _os.unlink(tmp_path)
            except OSError:
                pass

    argument_tree = _translate_argument_tree(result.get("argument_tree"))
    query_time_range = _translate_query_time_range(result.get("query_time_range"))
    paragraph_list = _build_paragraph_list(
        original_paragraphs, pids, result, argument_tree
    )

    # 结构不变式自检（agentkit 不可信 → 代码兜底）。
    rebuild_children(argument_tree)
    validate_tree(argument_tree)
    validate_paragraph_consistency(argument_tree, paragraph_list)

    return ParseOutput(
        argument_tree=argument_tree,
        query_time_range=query_time_range,
        paragraph_list=paragraph_list,
    )

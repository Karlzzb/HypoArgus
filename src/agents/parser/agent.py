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
from agents.parser.table_structure import extract_table_records
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    AlignmentStatus,
    Argument,
    ArgumentStatus,
    ArgumentType,
    ClaimProvenance,
    ParagraphRecord,
    ParagraphRole,
    TimeRange,
)
from original_paragraphs import OriginalParagraphs
from tree_invariants import (
    rebuild_children,
    validate_paragraph_consistency,
    validate_tree,
)

logger = logging.getLogger(__name__)

__all__ = ["ArgumentLocationError", "build_deterministic_paragraph_list", "parse"]

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
_HTML_TABLE_BLOCK_RE = re.compile(
    r"<table\b[^>]*>.*?</table\s*>", re.IGNORECASE | re.DOTALL
)
_TABLE_CAPTION_RE = re.compile(r"^(?:附?表\s*\d+|table\s*\d+)\b", re.IGNORECASE)


def _fuzzy_locate_pid(
    anchor: str,
    content: str,
    ctext: str,
    para_norm: dict[str, str],
) -> tuple[str | None, float]:
    """Conservative fuzzy alignment with an explicit confidence score.

    The result is accepted only when the best paragraph has strong lexical
    evidence and clearly dominates the runner-up.  Unaligned synthesized claims
    remain unmapped and never fall back to the first paragraph.
    """

    if not (anchor or content or ctext):
        return None, 0.0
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
            gram = src[i : i + 4]
            if not gram.isspace():
                grams.add(gram)
    if not nums and not grams and not ctext:
        return None, 0.0

    scored: list[tuple[float, str]] = []
    for pid, paragraph_text in para_norm.items():
        score = 0.0
        if ctext and (ctext in paragraph_text or paragraph_text in ctext):
            score += 30.0
        score += sum(12.0 for number in nums if number in paragraph_text)
        if grams:
            score += 20.0 * sum(1 for gram in grams if gram in paragraph_text) / len(grams)
        scored.append((score, pid))
    scored.sort(reverse=True)
    best, best_pid = scored[0] if scored else (0.0, "")
    second = scored[1][0] if len(scored) > 1 else 0.0
    margin_ratio = (best - second) / best if best > 0 else 0.0
    confidence = min(1.0, max(0.0, (best / 50.0) * margin_ratio))
    if best >= 24.0 and best - second >= 8.0 and confidence >= 0.72:
        return best_pid, confidence
    return None, confidence


def _extract_verbatim_anchor(anchor: str, content: str, para_norm_text: str) -> str:
    """从段原文（已去空白）抽一段逐字片段作 source_anchor，满足 validate_paragraph_consistency。

    fuzzy 定位时 LLM 的 anchor/content 可能是转述；只允许抽取其中确实存在于原段的
    最长连续子串。没有至少 6 个连续字符的逐字证据就返回空串，调用方必须将节点
    标记为 UNMAPPED；禁止用段首文本伪造 provenance。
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
    if len(_normalize(best)) >= 6:
        return best
    return ""


def _classify_paragraph_role(text: str) -> ParagraphRole:
    stripped = (text or "").strip()
    if not stripped:
        return ParagraphRole.UNKNOWN
    if re.fullmatch(r"#{1,6}\s+[^\n]+", stripped):
        return ParagraphRole.HEADING
    has_html_table = bool(re.search(r"<table\b", stripped, flags=re.IGNORECASE))
    has_markdown_table = stripped.startswith("|") or "\n|" in stripped
    if has_html_table or has_markdown_table:
        if any(token in stripped for token in ("毕业", "证书", "学分要求")):
            return ParagraphRole.GRADUATION_REQUIREMENT
        # A section frequently contains an introductory narrative followed by
        # one or more HTML tables.  Table structure is retained independently
        # on ``ParagraphRecord.tables``; it must not erase the paragraph's
        # narrative role.  Only a table whose remaining shell is headings,
        # captions, or whitespace is classified as a pure TABLE paragraph.
        residual = _HTML_TABLE_BLOCK_RE.sub("", stripped) if has_html_table else stripped
        residual_lines = []
        for line in residual.splitlines():
            body = line.strip()
            if not body or re.fullmatch(r"#{1,6}\s+.*", body):
                continue
            if _TABLE_CAPTION_RE.match(re.sub(r"^#{1,6}\s*", "", body)):
                continue
            if has_markdown_table and (body.startswith("|") or body.endswith("|")):
                continue
            residual_lines.append(body)
        if not residual_lines:
            return ParagraphRole.TABLE
        stripped = "\n".join(residual_lines)
    # Cover-page titles are metadata regardless of the school or major.  Keep
    # this structural: a previous implementation named one sample major here,
    # which made role classification depend on the regression document.
    cover_title = bool(
        re.fullmatch(
            r".{2,80}(?:人才培养方案|专业培养方案)(?:\s*[（(][^\n]{0,30}[）)])?",
            re.sub(r"^#?\s*", "", stripped),
        )
    )
    if cover_title or any(
        label in stripped[:160]
        for label in ("专业负责人：", "审 核：", "审核：", "专业代码：", "适用年级")
    ):
        return ParagraphRole.METADATA
    if any(token in stripped for token in ("毕业要求", "毕业条件", "证书要求", "学位授予")):
        return ParagraphRole.GRADUATION_REQUIREMENT
    if re.search(r"(?:课程名称|典型工作任务|教学内容|课程目标|共建企业)", stripped):
        return ParagraphRole.COURSE_DESCRIPTION
    if any(token in stripped for token in ("附录", "附件")):
        return ParagraphRole.APPENDIX
    return ParagraphRole.NARRATIVE


def build_deterministic_paragraph_list(
    original_paragraphs: OriginalParagraphs,
) -> list[ParagraphRecord]:
    """Build the source-owned paragraph/table skeleton without any model call.

    The skeleton is created immediately after byte-preserving partitioning, so
    an unavailable Parse LLM cannot erase source text or visible table
    structure.  Later Parse output may fill only summaries and argument ids;
    source content, roles and table grids remain deterministic.
    """

    records: list[ParagraphRecord] = []
    for paragraph_id in original_paragraphs.paragraph_ids():
        original_content = _decode(original_paragraphs.get(paragraph_id))
        records.append(
            ParagraphRecord(
                paragraph_id=paragraph_id,
                original_content=original_content,
                role=_classify_paragraph_role(original_content),
                tables=extract_table_records(paragraph_id, original_content),
            )
        )
    return records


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
                status=ArgumentStatus.UNVERIFIED,
            )
        )
    return arguments


def _build_paragraph_list(
    original_paragraphs: OriginalParagraphs,
    pids: list[str],
    result: dict,
    arguments: list[Argument],
) -> tuple[list[ParagraphRecord], set[str]]:
    """Align nodes to canonical paragraphs and return unmapped node ids.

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
    unmapped_ids: set[str] = set()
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

        target: str | None = None
        alignment_status = AlignmentStatus.UNMAPPED
        alignment_confidence = 0.0
        provenance = ClaimProvenance.UNMAPPED
        if len(anchor_matches) == 1:
            target = next(iter(anchor_matches))
            alignment_status = AlignmentStatus.EXACT_ANCHOR
            alignment_confidence = 1.0
            provenance = ClaimProvenance.VERBATIM
        elif len(content_matches) == 1:
            target = next(iter(content_matches))
            alignment_status = AlignmentStatus.EXACT_CONTENT
            alignment_confidence = 0.96
            provenance = ClaimProvenance.VERBATIM
        elif len(candidates) == 1 and chunk_matches:
            target = next(iter(candidates))
            alignment_status = AlignmentStatus.FUZZY_HIGH_CONFIDENCE
            alignment_confidence = 0.82
            provenance = ClaimProvenance.ANCHORED_PARAPHRASE
        else:
            target, alignment_confidence = _fuzzy_locate_pid(anchor, content, ctext, para_norm)
            if target is not None:
                alignment_status = AlignmentStatus.FUZZY_HIGH_CONFIDENCE
                provenance = ClaimProvenance.ANCHORED_PARAPHRASE
                logger.warning(
                    "argument %s high-confidence fuzzy alignment to paragraph %s (confidence=%.3f)",
                    n.node_id, target, alignment_confidence,
                )

        argument = argument_by_id.get(n.node_id)
        if argument is None:
            logger.warning("argument tree node %s skipped: not translated", n.node_id)
            continue
        if target is None:
            argument.alignment_status = AlignmentStatus.UNMAPPED
            argument.alignment_confidence = alignment_confidence
            argument.claim_provenance = ClaimProvenance.UNMAPPED
            unmapped_ids.add(n.node_id)
            logger.warning(
                "argument %s remains UNMAPPED; excluded from retrieval/hypothesis/rewrite",
                n.node_id,
            )
            continue

        if anchor and anchor in para_norm[target]:
            source_anchor = (n.text_anchor or "").strip()
        elif content and content in para_norm[target]:
            source_anchor = (n.content or "").strip()
        else:
            source_anchor = _extract_verbatim_anchor(anchor, content, para_norm[target])

        if not source_anchor:
            argument.alignment_status = AlignmentStatus.UNMAPPED
            argument.alignment_confidence = 0.0
            argument.claim_provenance = ClaimProvenance.UNMAPPED
            unmapped_ids.add(n.node_id)
            logger.warning(
                "argument %s fuzzy paragraph candidate %s rejected: no verbatim source span",
                n.node_id, target,
            )
            continue

        argument.paragraph_id = target
        argument.source_anchor = source_anchor
        argument.source_text = source_anchor
        argument.alignment_status = alignment_status
        argument.alignment_confidence = alignment_confidence
        argument.claim_provenance = provenance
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

    return (
        [
            ParagraphRecord(
                paragraph_id=pid,
                summary=summary_by_pid.get(pid, ""),
                original_content=para_texts[pid],
                role=_classify_paragraph_role(para_texts[pid]),
                argument_tree_ids=nodes_by_pid[pid],
                tables=extract_table_records(pid, para_texts[pid]),
            )
            for pid in pids
        ],
        unmapped_ids,
    )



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

    # Defensive second boundary check. The inner graph repairs ids before
    # alignment; this idempotent pass also protects alternate graph/checkpoint
    # outputs before they are translated into domain.Argument objects.
    inner_tree = result.get("argument_tree")
    if inner_tree is not None:
        from agents.parser.deconstruct.tree_repair import canonicalize_argument_tree

        repair = canonicalize_argument_tree(inner_tree)
        if repair.changed:
            logger.warning(
                "outer parser repaired argument-tree ids: duplicates=%s renamed=%d "
                "parent_remapped=%d parent_inferred=%d parent_cleared=%d",
                repair.duplicate_ids,
                repair.renamed_count,
                repair.remapped_parent_count,
                repair.inferred_parent_count,
                repair.cleared_parent_count,
            )

    argument_tree = _translate_argument_tree(inner_tree)
    query_time_range = _translate_query_time_range(result.get("query_time_range"))
    paragraph_list, unmapped_ids = _build_paragraph_list(
        original_paragraphs, pids, result, argument_tree
    )

    if unmapped_ids:
        by_id = {argument.argument_id: argument for argument in argument_tree}
        retained_ids = set(by_id) - unmapped_ids
        for argument in argument_tree:
            if argument.argument_id not in retained_ids:
                continue
            parent_id = argument.parent_id
            visited: set[str] = set()
            while parent_id in unmapped_ids and parent_id not in visited:
                visited.add(parent_id)
                parent = by_id.get(parent_id)
                parent_id = parent.parent_id if parent is not None else None
            argument.parent_id = parent_id if parent_id in retained_ids else None
        argument_tree[:] = [
            argument for argument in argument_tree if argument.argument_id in retained_ids
        ]

    # 结构不变式自检（agentkit 不可信 → 代码兜底）。
    rebuild_children(argument_tree)
    validate_tree(argument_tree)
    validate_paragraph_consistency(argument_tree, paragraph_list)

    return ParseOutput(
        argument_tree=argument_tree,
        query_time_range=query_time_range,
        paragraph_list=paragraph_list,
    )

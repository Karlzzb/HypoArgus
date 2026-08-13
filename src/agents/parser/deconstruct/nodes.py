"""解构 Agent 的图节点与路由。

数据流（ADR-0014）：
  parse_tree → segment → align → evaluate ── decide ─→ segment(loop) / post_process → END

复用 final_v04.py 的 read_doc_text（docx/md/txt/pdf 提取）。新增：parse_tree（建树）、
align（回填 chunk_id）、score_chunks（一次 LLM 调用评完所有 chunk 的深度+重合度，
替代旧的逐段 N 次调用）、evaluate（纯代码跨父计数 + LLM 评分 + best-so-far）、
decide（达标早退/cap/墙钟）。
"""
from __future__ import annotations

import json
import re
import time

from .. import config
from .planner import INITIAL_PARAMS, is_good_enough, next_params, param_key
from .postprocess import postprocess
from .scoring import cross_parent_violations
from .state import (
    AlignmentResult,
    ArgumentationTree,
    ArgumentStatus,
    ChunkScores,
    NodeType,
    ParagraphSummaries,
    QueryTimeRange,
)
from .tree_repair import canonicalize_argument_tree

# 初始参数来自 planner.INITIAL_PARAMS；后续轮次由 evaluate→next_params 自适应规划。


def _invoke_validated_json(llm, model_type, prompt: str):
    """Use one raw JSON call and validate locally, without response_format.

    The configured OpenAI-compatible gateway accepts ``response_format`` but
    repeatedly records ``Postprocessor error`` before returning control. The
    parser prompts already require JSON, so a single ordinary call followed by
    strict local Pydantic validation is both quieter and cheaper than issuing a
    known-failing structured call first.
    """

    raw_response = llm.invoke(prompt)
    payload = _json_payload_from_response(raw_response)
    return model_type.model_validate(payload)


# ---------- 文档读取（移植自 final_v04.read_file_text，不经 OCR）----------
def read_doc_text(file_path: str) -> str:
    ext = file_path.rsplit(".", 1)[-1].lower()
    if ext in ("txt", "md"):
        with open(file_path, encoding="utf-8") as f:
            return f.read()
    if ext == "docx":
        import docx  # python-docx
        doc = docx.Document(file_path)
        return "\n\n".join(p.text for p in doc.paragraphs)
    if ext == "pdf":
        import fitz  # PyMuPDF
        doc = fitz.open(file_path)
        return "\n\n".join(page.get_text() for page in doc)
    raise ValueError(f"不支持的文件类型 .{ext}（仅 txt/md/docx/pdf）")


# ---------- 中文标记 → markdown 层级（用于 Bisheng # separator 三层切分）----------
_MD_L1 = re.compile(r"^[一二三四五六七八九十百]+[、．]")     # 一、 → # 一、
_MD_L2 = re.compile(r"^[（(][一二三四五六七八九十]+[)）]")     # （一）→ ## （一）
_MD_L3 = re.compile(r"^[（(]\d+[)）]")                        # （1）→ ### （1）


def to_markdown(text: str) -> str:
    """把中文标记行转成 markdown 层级头（一→#, （一）→##, （1）→###）。

    用于 Bisheng `["# ","## ","### "]` separator 做三层层级切分。
    已是 # 开头的行不重复加（安全）。
    """
    if not text:
        return text
    out = []
    for line in text.split("\n"):
        if line.startswith("#"):
            out.append(line)  # 已是 markdown 头，不重复
        elif _MD_L1.match(line):
            out.append("# " + line)
        elif _MD_L2.match(line):
            out.append("## " + line)
        elif _MD_L3.match(line):
            out.append("### " + line)
        else:
            out.append(line)
    return "\n".join(out)


# ============ 节点 1：parse_tree（建树，首轮一次，loop 内不再跑）============
def _json_payload_from_response(response) -> object:
    """从 ChatModel 响应中提取 JSON，兼容纯文本、代码块与 content parts。

    parse_tree 不再直接使用 ``with_structured_output(ArgumentationTree)``：部分
    OpenAI-compatible 模型会返回语义正确但顶层形状略有差异的 JSON（例如
    ``{"node_001": {...}}``），OpenAI SDK 会在业务代码拿到响应前就抛出
    Pydantic ValidationError，导致无法做兼容归一化。这里保留单次 LLM 调用，
    先取得 JSON，再由代码归一化为稳定的 ``{"nodes": [...]}`` 契约。
    """
    content = getattr(response, "content", response)
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                value = part.get("text") or part.get("content")
                if isinstance(value, str):
                    parts.append(value)
        content = "".join(parts)
    if not isinstance(content, str):
        raise TypeError(f"parse_tree LLM 返回了不支持的响应类型: {type(content).__name__}")

    raw = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start_obj, end_obj = raw.find("{"), raw.rfind("}")
        start_arr, end_arr = raw.find("["), raw.rfind("]")
        candidates: list[str] = []
        if 0 <= start_obj < end_obj:
            candidates.append(raw[start_obj : end_obj + 1])
        if 0 <= start_arr < end_arr:
            candidates.append(raw[start_arr : end_arr + 1])
        for candidate in candidates:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
        raise ValueError("parse_tree LLM 未返回可解析的 JSON") from None


def _normalize_argument_tree_payload(payload: object) -> dict:
    """兼容常见论证树 JSON 形状，并统一成 Pydantic 契约。

    支持：
    - ``{"nodes": [{...}]}``（标准）；
    - ``{"nodes": {"node_001": {...}}}``；
    - ``{"node_001": {...}, ...}``（本次 qwen-max 实际返回）；
    - ``[{...}]``。
    同时归一化少量稳定别名，如 ``type -> node_type``。
    """
    if isinstance(payload, list):
        nodes_raw: object = payload
    elif isinstance(payload, dict):
        if "nodes" in payload:
            nodes_raw = payload["nodes"]
        elif payload and all(re.fullmatch(r"node_\d+", str(key)) for key in payload):
            nodes_raw = payload
        else:
            raise ValueError("parse_tree JSON 顶层缺少 nodes，且不是 node_id 映射")
    else:
        raise TypeError(f"parse_tree JSON 顶层类型不支持: {type(payload).__name__}")

    normalized: list[dict] = []
    if isinstance(nodes_raw, dict):
        iterable = list(nodes_raw.items())
    elif isinstance(nodes_raw, list):
        iterable = [(None, item) for item in nodes_raw]
    else:
        raise TypeError("parse_tree JSON 的 nodes 必须是列表或 node_id 映射")

    aliases = {
        "id": "node_id",
        "type": "node_type",
        "anchor": "text_anchor",
        "source_text": "text_anchor",
        "parent": "parent_id",
        "children": "children_ids",
        "weight": "argument_weight",
    }
    for keyed_id, item in iterable:
        if not isinstance(item, dict):
            raise TypeError("parse_tree 每个节点都必须是 JSON 对象")
        node = dict(item)
        for old_name, new_name in aliases.items():
            if new_name not in node and old_name in node:
                node[new_name] = node.pop(old_name)
        if not node.get("node_id") and keyed_id is not None:
            node["node_id"] = str(keyed_id)
        normalized.append(node)

    if not normalized:
        raise ValueError("parse_tree LLM 返回了空节点集合")
    return {"nodes": normalized}


def _build_parse_tree_prompt(doc_text: str) -> str:
    """Build a domain-neutral parser prompt for the current source only."""

    return f"""你是论证结构解析智能体。把下面的文档解构为论证树，最多 3 层：
L1 主论点(main_claim) → L2 分论点(sub_claim) → L3 论据(evidence)。
限定条件(qualification)挂在论点上、不计层级；背景(background)/评价(evaluation)作为只读影子节点。

【严格限量——控输出 token，务必遵守】
- 全树**最多 {config.PARSE_MAX_NODES} 个节点**：1 主论点 + 2-3 分论点 + 每个分论点 2-3 条直接支撑论据。优先选有原文依据、层级清晰的；舍弃细枝末节、纯页码、表格残片。
- content：节点自身的简短概括，**不超过 50 字**；不得综合多个不相邻段落生成新结论。
- text_anchor：必须从原文中**连续逐字复制** 6-60 字，禁止改写、概括、拼接和补词。
  如果找不到可逐字复制的片段，就不要创建该节点；代码不会把找不到的节点回退到首段。
- argument_weight：0-100 整数，按以下 rubric 打分：
  - 90-100：带可核验的具体数据、统计或权威引源；具体值和来源必须逐字来自当前原文
  - 60-89：有原文直接事实、做法或因果依据，但没有可独立核验的量化值或引源
  - 30-59：泛泛断言、原则性口号或缺少下位支撑的目标陈述
  - 1-29：非常模糊、无实质内容
  - 0：影子节点（background/evaluation）必填 0

【论据有效性——禁止循环论证，最关键】
- evidence 必须是**支撑其父论点的具象材料**：具体数据/统计/权威引源/具体事例/原文中更下位的具体表述。**不得是父论点的复述、换皮或同义改写**。
- **严禁** evidence 的 content 或 text_anchor 与其 parent_id 节点相同或近似——那是用论点自己支撑自己，无效。
- evidence 的 text_anchor 必须指向与父节点**不同的原文逐字片段**（更具体、更下位），不得复用父节点 anchor。
- 每个节点的 text_anchor 必须能在原文中直接搜索到，且能唯一或高置信定位到该节点所属段落。
- 若某分论点在原文中找不到独立的具体论据，**宁可给 0 条 evidence，也不要用复述凑数**。

【示例】（仅示形状，非本文内容）
- node_001 [main_claim] depth=1 parent=null content="<主论点简短概括>" text_anchor="<当前原文中的连续片段A>" argument_weight=70
- node_002 [sub_claim] depth=2 parent=node_001 content="<分论点简短概括>" text_anchor="<当前原文中的连续片段B>" argument_weight=65
- node_003 [evidence] depth=3 parent=node_002 content="<具体证据简短概括>" text_anchor="<与父节点不同的连续证据片段C>" argument_weight=90

规则：
- node_id 形如 node_001、node_002…全局唯一且稳定。
- parent_id 指向上层论点；根为 null。
- depth ∈ {{1,2,3}}；qualification/background/evaluation 的 depth 按其所属论点。
- 不得为无论点的段落硬造论点（归为 background 影子节点）。

只输出 JSON。顶层必须是对象，且必须只有一个 ``nodes`` 数组字段；不要把 node_id 作为顶层键。
每个节点必须使用以下字段名：
- node_id
- node_type
- content
- text_anchor
- parent_id
- children_ids
- depth
- argument_weight

最小形状示例：
{{
  "nodes": [
    {{
      "node_id": "node_001",
      "node_type": "main_claim",
      "content": "简短概括",
      "text_anchor": "原文连续逐字片段",
      "parent_id": null,
      "children_ids": ["node_002"],
      "depth": 1,
      "argument_weight": 70
    }}
  ]
}}

原文：
{doc_text}"""


def parse_tree_node(state: dict) -> dict:
    print(f"🔍 [1] 解析论证树（LLM 建树，≤{config.PARSE_MAX_NODES} 节点）…", flush=True)
    doc_text = read_doc_text(state["doc_path"])
    llm = config.make_llm()
    prompt = _build_parse_tree_prompt(doc_text)
    response = llm.invoke(prompt)
    payload = _json_payload_from_response(response)
    normalized_payload = _normalize_argument_tree_payload(payload)
    tree = ArgumentationTree.model_validate(normalized_payload)

    # Structured output only validates field shapes; it does not guarantee that
    # node_id values are globally unique.  Canonicalize before anchor repair and
    # alignment so duplicate ids can never overwrite alignment-map entries.
    repair = canonicalize_argument_tree(tree)
    if repair.changed:
        duplicate_text = ",".join(repair.duplicate_ids) or "none"
        print(
            "     🛠️ 论证树ID修复："
            f"duplicates={duplicate_text}, renamed={repair.renamed_count}, "
            f"parent_remapped={repair.remapped_parent_count}, "
            f"parent_inferred={repair.inferred_parent_count}, "
            f"parent_cleared={repair.cleared_parent_count}",
            flush=True,
        )

    # status / paragraph_id 是代码管，LLM 无权填——强制覆盖
    for n in tree.nodes:
        n.status = ArgumentStatus.UNVERIFIED
        n.paragraph_id = None  # LLM 不该填，align 后才回填 chunk_id
        # argument_weight：clamp 到 [0,100]，影子节点恒 0（ADR-0013）
        if n.node_type in (NodeType.BACKGROUND, NodeType.EVALUATION):
            n.argument_weight = 0
        else:
            n.argument_weight = max(0, min(100, n.argument_weight))
    return {
        "argument_tree": tree,
        "doc_text": doc_text,
        "iter": 0,
        "params": dict(INITIAL_PARAMS),  # 第 1 轮用初始参数，后续由 evaluate 自适应
        "tried": [],  # 已试参数指纹，去重防震荡
        "started_at": time.time(),
        "status": "ok",
        "query_time_range": _extract_query_time_range(doc_text, llm),
    }


def _extract_query_time_range(doc_text: str, llm) -> dict:
    """从文档内容里提取论据/资料/事件提到的时间节点。

    start_time = 内容里最早的时间，end_time = 最晚的时间，格式 YYYY-MM-DD。
    提取失败或为空 → fall_back 用当前日期替换。
    """
    from datetime import date
    today = date.today().isoformat()  # YYYY-MM-DD

    # 截取前 5000 字（时间通常出现在开头/引用处）
    sample = doc_text[:5000]
    prompt = f"""请从以下文档内容中提取所有提到的具体日期（年月日），找出最早和最晚的。
日期可能出现在论据、引用资料、统计数据、事件描述中。只提取文档内容里提到的日期，不要提取文档制定时间。
如果没有明确日期，填空字符串。

输出要求：只输出 JSON 对象，不要输出解释、Markdown 或代码块。
JSON 字段必须为 start_time 和 end_time；日期格式为 YYYY-MM-DD（年月日用-分隔）。

文档内容：
{sample}"""
    try:
        fresh_llm = config.make_llm()  # 用全新 LLM（不继承 parse_tree 的 structured output）
        result = _invoke_validated_json(fresh_llm, QueryTimeRange, prompt)
        start = result.start_time.strip()
        end = result.end_time.strip()
        # 如果 LLM 返回空或无效 → fall_back 当前日期
        if not start:
            start = today
            print(f"     ⚠️ start_time 提取为空，fall_back 当前日期：{start}", flush=True)
        if not end:
            end = today
            print(f"     ⚠️ end_time 提取为空，fall_back 当前日期：{end}", flush=True)
        qtr = {"start_time": start, "end_time": end}
        print(f"     📅 时间范围：{qtr['start_time']} ~ {qtr['end_time']}", flush=True)
        return qtr
    except Exception as e:
        print(f"     ⚠️ 时间范围提取失败（{e}），fall_back 当前日期", flush=True)
        return {"start_time": today, "end_time": today}


# ============ 节点 2：segment（本地 # 层级切分，不依赖 Bisheng）============
_HEADER_RE = re.compile(r"^#{1,3}\s")
# 大节标题（仅 ##，不含 # 与 ###）——层级尊重：## 大节边界不并入上一段。
# # 是文档标题/前言（可并）、### 是子节（可并）、## 是真正的大节（强制起新 chunk）。
_MAJOR_HEADER_RE = re.compile(r"^##\s")
# ## 节内容少于此 → 视为微型节/裸标题，允许并入上一段（避免一堆碎 chunk）。
# 大节（如 ## 七、课程设置，内容多）仍起新段；微型节（如 ## 二、入学要求: 中职毕业生）
# 与裸标题（如 ## 五、职业面向，内容在子节里）并入——减少碎片。
_MIN_SECTION_CHARS = 300


def _is_major_header(segment_text: str) -> bool:
    """``##`` 大节且内容 substantial → 强制起新 chunk；``##`` 微型节/裸标题 → 允许并入。

    - ``##`` + 内容 > ``_MIN_SECTION_CHARS``（大节，如 ``## 七、课程设置``）→ 起新 chunk，
      不揉进上一段（保留「大节不混」）。
    - ``##`` + 内容 ≤ ``_MIN_SECTION_CHARS``（微型节/裸标题，如 ``## 二、入学要求``、
      ``## 五、职业面向``）→ 允许并入上一段，避免碎 chunk。
    - 非 ``##``（``#`` 标题/``###`` 子节）→ 一律可并。
    """

    s = segment_text.lstrip()
    if not _MAJOR_HEADER_RE.match(s):
        return False
    return len(s) > _MIN_SECTION_CHARS


def _local_split(md_text: str, chunk_size: int) -> list[dict]:
    """本地按 # / ## / ### 行切分（before rule：标题起新段，标题+内容同段）。

    纯代码、瞬完、不崩、无大小限制、无 cookie 依赖。
    三步：①按 # 标题切 → ②小段合并到 chunk_size → ③超长段再拆。
    """
    if not md_text:
        return []

    # 第 1 步：按 # / ## / ### 标题切（before rule）
    chunks_text: list[str] = []
    cur: list[str] = []
    for line in md_text.split("\n"):
        if _HEADER_RE.match(line) and cur:
            chunks_text.append("\n".join(cur))
            cur = [line]  # before：标题起新段
        else:
            cur.append(line)
    if cur:
        chunks_text.append("\n".join(cur))

    # 第 2 步：合并小段（相邻小段合并到 chunk_size 上限，减少段数）。
    # 层级尊重：以 # / ## 大节标题开头的段起新 chunk（不并入上一段），
    # 只允许 ### 子节 / 无标题段之间合并——避免把多个大节揉进一个 chunk。
    merged: list[str] = []
    for c in chunks_text:
        if (
            merged
            and len(merged[-1]) + len(c) + 1 <= chunk_size
            and not _is_major_header(c)
        ):
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)

    # 第 3 步：超长段按 chunk_size + \n\n 再拆
    final: list[str] = []
    for c in merged:
        if len(c) <= chunk_size:
            final.append(c)
        else:
            paras = c.split("\n\n")
            buf = ""
            for p in paras:
                if len(buf) + len(p) + 2 > chunk_size and buf:
                    final.append(buf)
                    buf = p
                else:
                    buf = buf + "\n\n" + p if buf else p
            if buf:
                final.append(buf)

    # 末尾滤掉空/纯空白 chunk（step 3 按 \n\n 切可能产空段），并重编 chunk_id 连续
    final = [c for c in final if c.strip()]
    return [{"chunk_id": str(i), "text": c} for i, c in enumerate(final)]


def segment_node(state: dict) -> dict:
    doc_text = state.get("doc_text", "")
    chunk_size = state["params"]["chunk_size"]
    chunks = _local_split(doc_text, chunk_size)
    print(f"📑 [2] 本地 # 切分 → {len(chunks)} 段（{len(doc_text)} 字，瞬完）…", flush=True)
    # 生成段落总结。ENABLE_PARAGRAPH_SUMMARIES=true 才走 LLM 分批生成（慢但质量好）；false 用代码兜底（快）
    if config.ENABLE_PARAGRAPH_SUMMARIES:
        paragraph_summaries = _generate_paragraph_summaries(chunks)
    else:
        paragraph_summaries = {c["chunk_id"]: _code_fallback_summary(c.get("text", "")) for c in chunks}
        print(f"     段落总结：{len(paragraph_summaries)} 段（代码兜底，ENABLE_PARAGRAPH_SUMMARIES=false）", flush=True)
    return {"chunks": chunks, "paragraph_summaries": paragraph_summaries}


def _generate_paragraph_summaries(chunks: list[dict]) -> dict[str, str]:
    """用 LLM 分批给每个 chunk 生成 ≤80 字的段落总结。

    策略：分批调用（每批 ≤15 段），全量覆盖（不再采样）。
    LLM 失败的 chunk 用代码兜底（取首句实质内容，跳过空行和标题行）。
    """
    if not chunks:
        return {}
    valid = [c for c in chunks if c.get("text", "").strip()]
    if not valid:
        return {}

    summaries: dict[str, str] = {}
    batch_size = 15  # 每批 15 段，分批调用 LLM
    total_batches = (len(valid) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        batch = valid[batch_idx * batch_size: (batch_idx + 1) * batch_size]
        body = "\n\n".join(f"[{c['chunk_id']}] {c['text'][:500]}" for c in batch)
        prompt = f"""请为以下每个切分段落写一句话总结（≤{config.SUMMARY_MAX_CHARS} 字），概括该段的主要内容。
要求：总结要包含关键信息，不要只写标题或空字符串。如果段落内容很少，也要总结。
只输出 JSON 对象，字段结构遵循 schema，不要输出解释、Markdown 或代码块。

段落：
{body}"""
        try:
            llm = config.make_llm()
            result = _invoke_validated_json(llm, ParagraphSummaries, prompt)
            for item in result.summaries:
                if item.summary.strip():
                    summaries[item.chunk_id] = item.summary.strip()
        except Exception as e:
            print(f"     ⚠️ 段落总结 batch {batch_idx + 1}/{total_batches} 失败（{e}），用代码兜底", flush=True)

    # 代码兜底：LLM 漏掉或失败的 chunk，取首句实质内容（跳过空行和 # 标题行）
    for c in chunks:
        cid = c["chunk_id"]
        if cid not in summaries:
            summaries[cid] = _code_fallback_summary(c.get("text", ""))

    print(f"     段落总结：{len(summaries)}/{len(chunks)} 段（{total_batches} 批 LLM + 代码兜底）", flush=True)
    return summaries


def _code_fallback_summary(text: str) -> str:
    """代码兜底总结：跳过空行和 # 标题行，取第一句实质内容（≤80 字）。"""
    if not text:
        return ""
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        return line[:config.SUMMARY_MAX_CHARS]
    # 全是标题或空行 → 用第一个标题行去 # 前缀
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("# ").strip()[:config.SUMMARY_MAX_CHARS]
    return text[:config.SUMMARY_MAX_CHARS]


# ============ 节点 3：align（LLM 一次性对齐 node_id → chunk_id）============
def _clean_chunk_id(v) -> str:
    """把畸形 chunk_id 值（如 '{"chunk_id": 0}' 或 {"chunk_id":0}）规整成纯字符串 id。"""
    if isinstance(v, (int, float)):
        return str(int(v))
    if not isinstance(v, str):
        return str(v)
    s = v.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and "chunk_id" in obj:
                return str(obj["chunk_id"])
        except Exception:
            pass
    return s


def _deterministic_anchor_alignment(
    tree: ArgumentationTree,
    chunks: list[dict],
) -> dict[str, str]:
    """Map only unique exact/normalized anchors when both LLM channels fail."""

    def compact(value: str) -> str:
        return re.sub(r"\s+", "", value or "")

    mapping: dict[str, str] = {}
    for node in tree.nodes:
        anchors = [
            value.strip()
            for value in (node.text_anchor, node.content)
            if value and value.strip()
        ]
        matches: list[str] = []
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id", ""))
            text = str(chunk.get("text", ""))
            if not chunk_id or not text:
                continue
            if any(anchor in text for anchor in anchors):
                matches.append(chunk_id)
        unique_matches = list(dict.fromkeys(matches))
        if len(unique_matches) == 1:
            mapping[node.node_id] = unique_matches[0]
            continue
        if unique_matches:
            continue
        normalized_matches = [
            str(chunk.get("chunk_id", ""))
            for chunk in chunks
            if str(chunk.get("chunk_id", ""))
            and any(
                compact(anchor) in compact(str(chunk.get("text", "")))
                for anchor in anchors
                if len(compact(anchor)) >= 4
            )
        ]
        normalized_matches = list(dict.fromkeys(normalized_matches))
        if len(normalized_matches) == 1:
            mapping[node.node_id] = normalized_matches[0]
    return mapping


def align_node(state: dict) -> dict:
    print("🔗 [3] 对齐 节点→chunk（LLM，一次性）…", flush=True)
    tree: ArgumentationTree = state["argument_tree"]
    # ① 防御：喂给对齐 LLM 前剔除空/纯空白 chunk（_local_split 已滤，此处兜底，
    #    防 chunks 来自别处时空段混入，导致 LLM 把节点分到空 chunk、下游定位失败）
    chunks = [c for c in state["chunks"] if c.get("text", "").strip()]
    llm = config.make_llm()
    nodes_desc = "\n".join(
        f"- {n.node_id}：anchor=「{n.text_anchor[:config.SUMMARY_MAX_CHARS]}」"
        for n in tree.nodes
    )
    chunks_desc = "\n".join(
        f"- chunk_id={c['chunk_id']}：{c.get('text', '')[:500]}"
        for c in chunks
    )
    example = '{"mapping": {"node_001": "0", "node_002": "3", "node_003": "1"}}'
    prompt = f"""你是节点-段落对齐智能体。任务：把每个论证节点归到它所属的那个 chunk。
依据：节点的 text_anchor（原文片段）出现在哪个 chunk 的文本里，就归那个 chunk_id。

【JSON 输出格式】只输出 JSON 对象，不要输出解释、Markdown 或代码块。mapping 是 node_id → chunk_id 的映射。chunk_id 必须直接填 chunk 清单里出现的那个 id 字符串本身（如 "0"、"3"），绝对不要包成对象（不要写 {{"chunk_id": 0}}）。
正确 JSON 示例：{example}

【要求】
- 每个节点都归到一个 chunk；只有 anchor 真的找不到对应 chunk 时才省略。
- 节点必须分布在多个不同 chunk 上，不要把所有节点都归到同一个 chunk。
- chunk_id 只能填下面 chunk 清单里出现过的 id。

节点清单（node_id + anchor）：
{nodes_desc}

chunk 清单（chunk_id + 文本前 500 字）：
{chunks_desc}"""
    try:
        response = _invoke_validated_json(llm, AlignmentResult, prompt)
        mapping = (
            response.mapping
            if isinstance(response, AlignmentResult)
            else AlignmentResult.model_validate(response).mapping
        )
    except Exception as error:  # noqa: BLE001
        mapping = _deterministic_anchor_alignment(tree, chunks)
        print(
            "     ⚠️ align 的结构化与文本 JSON 通道均失败"
            f"（{type(error).__name__}），使用唯一 anchor 本地对齐 {len(mapping)}/{len(tree.nodes)}",
            flush=True,
        )
    # 防御性清理：LLM 偶尔返回 {"chunk_id": 0} 这种对象串，提取出真 chunk_id
    mapping = {k: _clean_chunk_id(v) for k, v in mapping.items()}
    # 回填 paragraph_id 到每个节点（下游一步查原文）
    for node in tree.nodes:
        if node.node_id in mapping:
            node.paragraph_id = mapping[node.node_id]
    # 反转为 {chunk_id: [node_ids]}（paragraph_id 做主键，一个 chunk 对应多个节点）
    from collections import defaultdict
    inverted: dict[str, list[str]] = defaultdict(list)
    for nid, cid in mapping.items():
        inverted[cid].append(nid)
    # 诊断打印：看分布
    dist = {k: len(v) for k, v in inverted.items()}
    print(f"     对齐 {len(mapping)}/{len(tree.nodes)} 节点，{len(inverted)} 个 chunk，分布: {dist}", flush=True)
    return {"alignment": dict(inverted), "tree": tree}


# ============ 节点 4：evaluate（纯代码跨父 + LLM 深度/重复 + best-so-far）============
def score_chunks(chunks: list[dict], llm) -> tuple[list, list]:
    """一次 LLM 调用评【全部】chunk：每段深度分 + 每相邻段重合度分。

    - 默认评全部段（替代旧的只评前 5 段）。
    - 段数超过 SCORE_MAX_CHUNKS 时均匀采样，防爆输出 token（8192 截断）。
    - 只给分数、不解释，控输出量（评 124 段 ≈ 几千 token，装得下）。
    """
    valid = [c for c in chunks if c.get("text", "").strip()]
    if not valid:
        return [], []
    # 默认全部；超上限均匀采样
    if len(valid) > config.SCORE_MAX_CHUNKS:
        step = max(1, len(valid) // config.SCORE_MAX_CHUNKS)
        sampled = valid[::step]
        print(f"     段数 {len(valid)} > {config.SCORE_MAX_CHUNKS}，均匀采样 {len(sampled)} 段评分",
              flush=True)
        valid = sampled
    body = "\n\n".join(f"[{i}] {c['text'][:800]}" for i, c in enumerate(valid))
    prompt = f"""你是文档切分质量评分器。下面有 {len(valid)} 个连续切分段落。请：
1. 对每段打「语义深度」分（1-10）：
   - 1-3：信息单薄（纯页码 / 表格残片 / 孤立短语，无完整论点）
   - 4-6：中等（有论点或论据但不完整、缺上下文）
   - 7-10：信息密集、层次清晰、上下文完整
2. 对每对相邻段打「语义重合度」分（0-10）：0=完全不同，10=几乎相同。
depth 数组按段序（第 i 个 = 第 i 段分数，共 {len(valid)} 个）；overlap 数组按对序（第 i 个 = 第 i 与 i+1 段重合度，共 {len(valid) - 1} 个）。
只输出 JSON 对象并给出分数，不要输出解释、Markdown 或代码块。JSON 字段必须为 depth 和 overlap。

段落：
{body}"""
    try:
        result = _invoke_validated_json(llm, ChunkScores, prompt)
        return result.depth, result.overlap
    except Exception as e:
        print(f"     ⚠️ 评分调用失败: {e}", flush=True)
        return [], []


def evaluate_node(state: dict) -> dict:
    print("📊 [4] 评分（纯代码跨父 + LLM 深度/重复）…", flush=True)
    tree: ArgumentationTree = state["argument_tree"]
    alignment: dict = state["alignment"]
    chunks = state["chunks"]

    # 主判：纯代码跨父违规数
    violations = cross_parent_violations(tree, alignment)
    print(f"     跨父违规数 = {violations}", flush=True)

    # 辅：一次 LLM 调用评完所有 chunk（深度 + 重合度，单次替代 N 次）
    llm = config.make_llm()
    depth_items, overlap_items = score_chunks(chunks, llm)
    if depth_items:
        depth_avg = sum(depth_items) / len(depth_items)
    else:
        # LLM bail 返回空 → 回退中性 depth（=DEPTH_FLOOR），别让 0 假触发放大 + best 平局
        depth_avg = float(config.DEPTH_FLOOR)
        print(f"     ⚠️ depth 评分空（LLM bail），回退中性 {depth_avg}", flush=True)
    if overlap_items:
        overlap_avg = sum(overlap_items) / len(overlap_items)
    else:
        overlap_avg = 0.0  # 空 → 中性 0，不假触发降 overlap
    print(f"     depth_avg={depth_avg:.1f} overlap_avg={overlap_avg:.1f}", flush=True)

    score = {"violations": violations, "depth_avg": depth_avg, "overlap_avg": overlap_avg}
    cur_params = state["params"]
    candidate = {"chunks": chunks, "alignment": alignment, "score": score, "params": cur_params}
    # 自适应：联合 v/d/o + 上一轮 delta 规划下一轮参数；tried 去重防震荡
    prev_score = state.get("last_score")  # 上一轮 score（首轮 None）→ 供 next_params 算 delta
    nxt = next_params(cur_params, score, prev_score, state.get("tried", []))
    tried = list(state.get("tried", [])) + [param_key(cur_params)]
    print(
        f"     本轮 chunk_size={cur_params['chunk_size']} → "
        f"下轮 chunk_size={nxt['chunk_size']} sep={nxt['separator']}", flush=True
    )
    # best 经 keep_best reducer 取优；params 推进到下轮；iter 自增；last_score 供下轮 delta
    return {"best": candidate, "iter": state["iter"] + 1, "params": nxt, "tried": tried,
            "last_score": score}


# ============ 路由：decide（早退 / cap / 墙钟）============
def decide(state: dict) -> str:
    best = state.get("best", {}) or {}
    score = best.get("score", {}) or {}
    v = score.get("violations", 0)
    d = score.get("depth_avg", 0.0)
    o = score.get("overlap_avg", 0.0)
    if is_good_enough(score):
        print(f"✅ 达标（违规={v} 且 depth={d:.1f}≥{config.DEPTH_FLOOR}，overlap={o:.1f}）→ 早退", flush=True)
        return "post_process"
    if state.get("iter", 0) >= config.LOOP_MAX_ITERS:
        print(f"⏹ 轮数达上限 {config.LOOP_MAX_ITERS} → 进后处理", flush=True)
        return "post_process"
    if time.time() - state.get("started_at", time.time()) >= config.LOOP_WALL_SECONDS:
        print(f"⏹ 墙钟达 {config.LOOP_WALL_SECONDS}s → 进后处理", flush=True)
        return "post_process"
    print(f"↻ 违规={v} depth={d:.1f} overlap={o:.1f}，自适应调参重切", flush=True)
    return "segment"


# ============ 节点 5：post_process（纯代码兜底 + 诚实降级 + 回填 paragraph_id）============
def post_process_node(state: dict) -> dict:
    print("🧩 [5] 后处理（纯代码 merge/split）…", flush=True)
    best = state.get("best", {}) or {}
    tree: ArgumentationTree = state["argument_tree"]
    final_segments, final_alignment, warnings = postprocess(best, tree)
    status = state.get("status", "ok")
    if warnings:
        status = "capped"
    # 从节点的 paragraph_id 汇总 {paragraph_id: [node_ids]}（一个 paragraph 对应多个节点）
    from collections import defaultdict
    paragraph_map: dict[str, list[str]] = defaultdict(list)
    for node in tree.nodes:
        if node.paragraph_id is not None:
            paragraph_map[node.paragraph_id].append(node.node_id)
    return {
        "original_paragraphs": final_segments,
        "alignment": dict(paragraph_map),
        "status": status,
        "argument_tree": tree,
        "paragraph_index": dict(paragraph_map),  # 汇总映射（代码算，不进 LLM schema）
    }

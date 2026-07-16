"""rewrite_loop 段本地机械 linter（从 Writer ``style_linter.py`` 选择性移植）。

作用模式 = **重写保真**（非 Writer 的「从零生成强制 tier 结构」）：rewrite_loop 逐段改写
既有公文，一段一文，而非逐章从零展开。故 Writer linter 的**章结构级**规则
（table_required / required_terms / forbidden_terms / forbidden_subsection / avoid_title /
reference_present / dangling_hypothesis_id / marker_reference_list_mismatch /
malformed_citation_link / unmarked_derived_content[照抄型] / fabrication）在逐段场景或
N/A（reference_list 是下游职责、HypoArgus ``Source`` 无 ``verbatim_excerpt``/``link``）、
或需要整章上下文（四子节齐全等）一段满足不了 → 逐段假阳。本 linter 只移植**段本地**
机械规则子集：

- ``oral_blacklist``：禁讲客体/口语化（段本地、与 tier 无关）。
- ``numbering``：禁阿拉伯数字+顿号起手（段本地）。
- ``political_theory``：政治理论归位双向（逐字 / 归位 / 领域）。**重写保真适配**——仅当段内
  检出 ``## `` 章标题（整章段）时校验；子节/纯散文段（无 ``## ``）跳过归位（无章上下文时
  归位校验只会假阳，意识形态逐字由 prompt SYSTEM_INSTRUCTIONS + audit + rubric 兜底）。
- ``political_theory_partial``：引用 trigger（如「习近平」）却未逐字精确出全串（段本地、
  与章无关、tier 门控）。
- ``affective``：价值导向/情感语在位（章检出时才校验，``required_in`` = 培养目标与培养规格）。
- ``fabricated_citation_id``：正文 ``[[id]]`` 标记须在段聚合 ``Source.source_id`` 池内（标记纪律
  的机械保底；改写型「派生未标」由 audit LLM 把关）。

SSoT（词表 / 章型 / 意识形态 / 黑名单）仍读包内 ``style_guide.md`` 的 YAML 块，与 Writer 同源、
零漂移。``Violation`` 为本包内定义（不引 Writer ``state`` 类型——主仓无该模块）；citation 池
duck-typed（规则仅读 ``.id``，adapter 传 ``Source.source_id`` 映射对象）。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel

__all__ = ["Violation", "lint", "load_config", "load_prose", "STYLE_GUIDE_PATH"]

# 包内 style_guide 资产路径：adapter 从此加载（不经构造器传入 → runtime 注入点零改动）。
STYLE_GUIDE_PATH = Path(__file__).resolve().parent / "style_guide.md"


class Violation(BaseModel):
    """单条机械 lint 违规（与 Writer ``state.Violation`` 同形：rule/message/severity）。"""

    rule: str
    message: str
    severity: str = "error"


# 两个 CJK 字符之间的横向空白（PDF 抽取常见断词，如「新 时代」「职 业」）。
# 只压横向空白（空格/制表/全角空格），不吞换行——换行是标题/段落结构，不可丢。
_CJK_WS = re.compile(r"(?<=[一-鿿])[ \t　]+(?=[一-鿿])")
_CHINESE_NUMERAL_PREFIX = re.compile(r"^[一二三四五六七八九十百]+[、､]\s*")
_CITATION_MARKER = re.compile(r"\[\[([^\[\]]+)\]\]")


def normalize_cjk_ws(text: str) -> str:
    """抹去 CJK 字符之间的空白（PDF 抽取断词 artifact），反复直至稳定。

    语料经 PDF→md 抽取常在 CJK 词中插入空格（「习近平新 时代」「1+X 证 书」）。这些中断的词汇
    不是风格违规，不应原样传给规则比对——归一化后逐字串/术语的子串匹配才不被断词假性破坏。
    仅处理 CJK↔CJK 之间的空白，保留中英/中数之间的合法空格。
    """

    prev = text
    for _ in range(4):
        text = _CJK_WS.sub("", text)
        if text == prev:
            break
        prev = text
    return text


# 规则注册表：每条规则 (text, cfg, tier, template, domain, citations) -> list[Violation]。
_RULES: list[Callable[..., list[Violation]]] = []


def register(rule: Callable[..., list[Violation]]) -> Callable[..., list[Violation]]:
    _RULES.append(rule)
    return rule


def load_config(style_guide_path: str | Path) -> dict[str, Any]:
    """从 style_guide.md 解析 SSoT YAML 块（``<!-- ssot-config-begin ... -end -->`` 之间）。"""

    text = Path(style_guide_path).read_text(encoding="utf-8")
    m = re.search(r"ssot-config-begin\s*\n(.*?)\n\s*ssot-config-end", text, re.S)
    if not m:
        raise ValueError(f"style_guide 未找到 ssot-config 块：{style_guide_path}")
    return cast(dict[str, Any], yaml.safe_load(m.group(1)))


def load_prose(style_guide_path: str | Path) -> str:
    """读取 style_guide.md 散文部分，注入重写 system prompt 用（省 context，YAML 由 linter 独立解析）。"""

    text = Path(style_guide_path).read_text(encoding="utf-8")
    idx = text.find("<!-- ssot-config-begin")
    return text[:idx] if idx != -1 else text


def detect_chapter_template(text: str, cfg: dict[str, Any] | None = None) -> str | None:
    """从正文首个 ``## `` 标题行解析章型标题（去中文数字前缀）。

    标题形如 ``## 五、职业面向`` → ``职业面向``。逐段重写场景：整章段有 ``## `` → 检出；
    子节/纯散文段无 ``## `` → ``None``（归位类规则据此跳过，见各规则）。
    """

    for line in text.splitlines():
        if line.startswith("## ") and not line.startswith("### "):
            title = line[3:].strip()
            title = _CHINESE_NUMERAL_PREFIX.sub("", title).strip()
            return title or None
    return None


def resolve_ideology_chapter(cfg: dict[str, Any], title: str | None) -> str | None:
    """把章标题归并到意识形态归位的规范章名（SSoT ``ideology.chapter_groups``）。

    语料章标题变体分裂（「培养目标及规格」/「培养目标与四大培养规格」←「培养目标与培养规格」）。
    归位校验用规范名匹配，使变体章同样受双向校验——否则变体章把归位串误判为 out_of_place。
    """

    if not title:
        return title
    groups = (cfg.get("ideology") or {}).get("chapter_groups") or {}
    if title in groups:
        return title
    for canonical, variants in groups.items():
        if title in (variants or []):
            return cast(str, canonical)
    return title


@register
def _rule_oral_blacklist(
    text: str,
    cfg: dict[str, Any],
    tier: str,
    template: str | None,
    domain: str | None = None,
    citations: list[Any] | None = None,
) -> list[Violation]:
    """禁讲客体/口语化表达（黑名单来自 SSoT YAML）。"""

    out: list[Violation] = []
    for term in cfg.get("oral_blacklist", []):
        if term in text:
            out.append(
                Violation(
                    rule="oral_blacklist",
                    message=f"出现讲客体/口语化表达「{term}」，公文须用第三人称/无主语祈使。",
                )
            )
    return out


@register
def _rule_numbering(
    text: str,
    cfg: dict[str, Any],
    tier: str,
    template: str | None,
    domain: str | None = None,
    citations: list[Any] | None = None,
) -> list[Violation]:
    """编号合规：禁用 SSoT ``numbering_blacklist_patterns`` 命中的起手式（如 ``1、``）。"""

    out: list[Violation] = []
    for line in text.splitlines():
        for pat in cfg.get("numbering_blacklist_patterns", []):
            if re.match(pat, line):
                out.append(
                    Violation(
                        rule="numbering",
                        message=f"行起手「{line.strip()}」命中禁用编号式 {pat}，公文章节用中文数字。",
                    )
                )
    return out


@register
def _rule_political_theory(
    text: str,
    cfg: dict[str, Any],
    tier: str,
    template: str | None,
    domain: str | None = None,
    citations: list[Any] | None = None,
) -> list[Violation]:
    """(A) 政治理论表述双向校验：逐字串 + 归位(belongs_to/required_in) + 领域标签。

    **重写保真适配**：逐段场景下，子节/纯散文段无 ``## `` 章标题 → ``template is None`` → 直接
    返回（归位校验无章上下文只会假阳；意识形态逐字由 prompt SYSTEM_INSTRUCTIONS + audit +
    rubric 兜底）。整章段（检出章标题）则如 Writer 归位校验：
    - ``required_in`` 章内须逐字出现，缺则 ``political_theory_missing``。
    - ``belongs_to`` 外不得出现，出则 ``political_theory_out_of_place``。
    - 领域专属串（``domain`` 非空）出现在非该领域文本 → ``political_theory_wrong_domain``。
    """

    if not template:
        return []
    ideology = (cfg.get("ideology") or {}).get("political_theory") or []
    out: list[Violation] = []
    chap = resolve_ideology_chapter(cfg, template)
    for entry in ideology:
        verbatim = entry.get("verbatim", "")
        belongs_to = entry.get("belongs_to") or []
        required_in = entry.get("required_in") or []
        entry_domain = entry.get("domain")
        present = verbatim in text
        if entry_domain is not None and entry_domain != domain:
            if present:
                out.append(
                    Violation(
                        rule="political_theory_wrong_domain",
                        message=(
                            f"领域专属政治语「{verbatim}」不得出现在非「{entry_domain}」领域文档。"
                        ),
                    )
                )
            continue
        if tier not in (entry.get("tiers") or []):
            continue
        if chap in required_in and not present:
            out.append(
                Violation(
                    rule="political_theory_missing",
                    message=(
                        f"归位章「{template}」({tier}) 须逐字含「{verbatim}」，但未出现（不得改写或引错）。"
                    ),
                )
            )
        elif chap not in belongs_to and present:
            out.append(
                Violation(
                    rule="political_theory_out_of_place",
                    message=(
                        f"政治理论表述「{verbatim}」只应出现在归位章"
                        f"（{belongs_to}），不得注入「{template}」章。"
                    ),
                )
            )
    return out


@register
def _rule_affective(
    text: str,
    cfg: dict[str, Any],
    tier: str,
    template: str | None,
    domain: str | None = None,
    citations: list[Any] | None = None,
) -> list[Violation]:
    """(B) 价值导向/情感语在位校验（略松）。

    培养目标/规格章（``affective.required_in``）须含至少一条情感语正则
    （``affective.patterns``，如「工匠精神」「报国」「爱国」「强国志」）。
    章未检出（``template is None``）或非归位章 → 跳过（逐段重写保真）。
    """

    affective = (cfg.get("ideology") or {}).get("affective") or {}
    if not affective:
        return []
    if tier not in (affective.get("tiers") or []):
        return []
    chap = resolve_ideology_chapter(cfg, template)
    if chap not in (affective.get("required_in") or []):
        return []
    patterns = affective.get("patterns") or []
    if not any(re.search(p, text) for p in patterns):
        return [
            Violation(
                rule="affective_missing",
                message=(
                    f"归位章「{template}」({tier}) 须含价值导向/情感语"
                    f"（{patterns}），但均未出现。"
                ),
            )
        ]
    return []


@register
def _rule_political_theory_partial(
    text: str,
    cfg: dict[str, Any],
    tier: str,
    template: str | None,
    domain: str | None = None,
    citations: list[Any] | None = None,
) -> list[Violation]:
    """(A) 逐字精确复现：检测「引用了但未逐字」的部分提及，与 ``required_in`` 解耦。

    段本地、与章无关：若正文**引用了**该理论（命中 ``partial_trigger``，如「习近平」）却未逐字
    精确出现全串（常见删字/断词改写），须检出。tier 门控；归一化 CJK 断词后比对。
    """

    out: list[Violation] = []
    for entry in (cfg.get("ideology") or {}).get("political_theory") or []:
        trigger = entry.get("partial_trigger")
        if not trigger:
            continue
        if tier not in (entry.get("tiers") or []):
            continue
        ed = entry.get("domain")
        if ed is not None and ed != domain:
            continue
        verbatim = entry.get("verbatim", "")
        if verbatim in text:
            continue
        if trigger in text:
            out.append(
                Violation(
                    rule="political_theory_partial",
                    message=(
                        f"正文引用了「{trigger}」但未逐字精确出现「{verbatim}」，"
                        "政治理论表述须逐字精确复现，不得改写或引错。"
                    ),
                )
            )
    return out


@register
def _rule_no_fabricated_citation_id(
    text: str,
    cfg: dict[str, Any],
    tier: str,
    template: str | None,
    domain: str | None = None,
    citations: list[Any] | None = None,
) -> list[Violation]:
    """无杜撰 ID：正文中每个 ``[[id]]`` 标记的 id 须存在于 ``citations`` 池内。

    rewrite_loop 的标记纪律机械保底：仅可使用段聚合 ``Source.source_id`` 池内 id，禁止杜撰/篡改。
    ``citations`` 为空/None 则 no-op（无引用段不校验）。多标记叠加 ``[[id1]][[id2]]`` 与复用同 id
    由 ``finditer``+集合去重覆盖。citation 池 duck-typed——规则仅读 ``.id``，adapter 传
    ``Source.source_id`` 映射对象。
    """

    if not citations:
        return []
    pool_ids = {c.id for c in citations}
    out: list[Violation] = []
    seen: set[str] = set()
    for m in _CITATION_MARKER.finditer(text):
        cid = m.group(1)
        if cid in seen:
            continue
        seen.add(cid)
        if cid not in pool_ids:
            out.append(
                Violation(
                    rule="fabricated_citation_id",
                    message=(
                        f"正文标记 [[{cid}]] 不在引用池内（池：{sorted(pool_ids)}），"
                        "禁止杜撰/篡改引用来源，仅可使用池内 ID。"
                    ),
                )
            )
    return out


def lint(
    text: str,
    tier: str,
    style_guide_path: str | Path,
    *,
    domain: str | None = None,
    citations: list[Any] | None = None,
) -> list[Violation]:
    """对单段重写文本跑段本地机械规则子集，返回违规列表。

    逐段重写保真口径：仅跑段本地子集（oral_blacklist / numbering / political_theory /
    affective / political_theory_partial / fabricated_citation_id）；章结构级与
    reference_list 关联规则不适用（见模块 docstring）。``tier`` 经 ``original_content``
    启发式继承（本科/高职）；``citations`` 为段聚合 ``Source`` 的 ``.id`` 映射对象列表。
    """

    cfg = load_config(style_guide_path)
    text = normalize_cjk_ws(text)
    template = detect_chapter_template(text, cfg)
    violations: list[Violation] = []
    for rule in _RULES:
        violations.extend(
            rule(text, cfg, tier, template, domain, citations=citations)
        )
    return violations

"""证据覆盖判定：问题要素是否能在**同一条证据内**同时满足。

核心约束（不得退化）
--------------------
判定单元必须是单条证据，不能跨证据拼凑。反例：问「古诗词推荐资源」，
语料里 ``2.7 古诗文与现代文应试`` 满足主体、``2.11 语文资源避坑指南`` 满足属性，
把两条证据合起来看像是"全覆盖"，实际没有任何一条同时满足——正确答案是
"部分覆盖 + 声明缺口"。所以：

    satisfied(doc) = 所有 subject 命中 and 所有 attribute 命中

一旦改成"整题关键词命中率"之类的打分，就会重新出现"拿语文资源当古诗词资源"
的问题，本模块的意义也就没了。

匹配策略
--------
- 主体：字面 2-gram 覆盖率 ≥ ``gram_match``。这样“古诗词”与原文“古诗文”
  能判为同一主体（``{古诗,诗词}`` ∩ ``{古诗,诗文}`` = 1/2），不会因同义写法误报缺失。
  主体先看 ``section_title``，没命中再去**全文**找（主体词常写在正文而不是标题里）。
- 属性：显式词表，只在**标题 + 主题段**匹配。2-gram 对“资源推荐 vs 资源避坑指南”
  只能到 0.33，靠不住；而一旦放到全文，2.7 里偶现的“课程/机构”会把古诗词题顶成 full。
  词表归不了的属性（如“定义/路线”）不参与判定：确定不了就不声明缺口。
- 判定看的是“这一节在讲什么”，所以优先用 ``section_title``；没有分节标题的
  转写稿回退到正文。切片头（【章节】【上下文】）存在时属性只看头部，
  不看【正文】——正文里的“顺口一提”不算在讲那个方面。
"""

from __future__ import annotations

import os
import re

from kotaemon.base import BaseComponent

# 排查用：KH_SLOT_DEBUG=1 时逐条打印证据的槽位命中位图。
# 误判成 full 时先看是哪条证据“同时命中”——这比猜阈值快得多。
_SLOT_DEBUG = bool(os.environ.get("KH_SLOT_DEBUG"))

COVERAGE_FULL = "full"
COVERAGE_PARTIAL = "partial"
COVERAGE_NONE = "none"
COVERAGE_SKIPPED = "skipped"

# 属性族：族名 → 触发关键词。族名同时用于槽位抽取（slot planner），
# 两边共用一张表，避免"抽取用一套词、判定用另一套词"。
ATTRIBUTE_FAMILIES: dict[str, tuple[str, ...]] = {
    "资源推荐": (
        "资源",
        "书目",
        "书单",
        "读物",
        "图书",
        "书籍",
        "教材",
        "教辅",
        "练习册",
        "工具书",
        "课程",
        "机构",
        "品牌",
        "产品",
        "app",
        "网站",
        "平台",
    ),
    "方法策略": (
        "方法",
        "策略",
        "技巧",
        "步骤",
        "原则",
        "怎么",
        "如何",
        "训练",
        "培养",
        "规划",
    ),
    "费用预算": ("费用", "预算", "花费", "学费", "价格", "多少钱", "万元"),
    "政策升学": (
        "政策",
        "新课标",
        "大纲",
        "升学",
        "择校",
        "考核",
        "考试",
        "改革",
        "摇号",
    ),
    "时间安排": (
        "时间",
        "时长",
        "每天",
        "每周",
        "小时",
        "分钟",
        "几岁",
        "什么时候",
        "年龄",
        "年级",
    ),
    "背诵篇目": ("背诵", "篇目", "默写"),
    "排名评价": ("排名", "排行", "名次", "榜单", "口碑"),
}

# 这几族的关键词是具体名词（背诵/篇目/预算/排名），正文里出现就算在讲，
# 不会像“资源/课程/机构”那样在任何一节的经验贴里都乱入。
BODY_MATCH_FAMILIES = ("背诵篇目", "费用预算", "排名评价")

_HEAD_NOTE = re.compile(r"[（(]\s*视频[^）)]*[）)]")
_TITLE_INDEX = re.compile(r"^\s*\d+(?:\.\d+)*[\s、. ]+")
# 切片头：contextual.py 会给每块拼上【章节】【上下文】【正文】。
# 【正文】之后是整段原文，主体/属性只能看前面的章节名和上下文摘要，
# 否则“常见误区对比表里顺口提到古诗文”这种块会被当成在讲古诗文。
# 【上下文】是可选的：section_card 生成失败/为空时 contextual.py 只拼【章节】+【正文】，
# 强制要求【上下文】会让正则整条失配、属性窗口退回正文前 N 字——正是要防的“提到 ≠ 在讲”。
_CONTEXT_HEAD = re.compile(
    r"^【章节】(?P<chapter>.*?)(?:\n?【上下文】(?P<summary>.*?))?(?:\n?【正文】|$)",
    re.S,
)


def lead_scope(text: str, limit: int) -> str:
    """取证据的“主题段”：有切片头用【章节】+【上下文】，否则用正文前 limit 字。"""
    text = text or ""
    match = _CONTEXT_HEAD.match(text)
    if match:
        return f"{match.group('chapter')} {match.group('summary') or ''}"
    return text[:limit]

# 属性同义词归一：把用户/模型的说法归到族名，保证判定与声明用同一套词。
# 注意只用于“归一化”，不往 ATTRIBUTE_FAMILIES 里加——“推荐”若进关键词表，
# 正文里任何一句“家长推荐”都会让整节被当成资源节。
ATTRIBUTE_ALIASES: dict[str, str] = {
    "推荐": "资源推荐",
    "书目": "资源推荐",
    "书单": "资源推荐",
    "读物": "资源推荐",
    "教材": "资源推荐",
    "花费": "费用预算",
    "价格": "费用预算",
    "排名": "排名评价",
    "背诵": "背诵篇目",
    "篇目": "背诵篇目",
}

# 不是主体的连词/语气词。模型偶尔会把它们当槽位返回，不剔掉就会造出一个
# “资料里没有「分别」” 这种荒谬缺口。
JUNK_SLOTS = {
    "分别",
    "各自",
    "对比",
    "比较",
    "区别",
    "差异",
    "哪些",
    "什么",
    "怎么",
    "如何",
    "是否",
    "要不要",
    "适合",
    "人群",
    "程度",
}

# 描述性从句与疑问尾巴也不是知识主题：问“宝宝只粘妈妈、不让别人抱，这属于什么问题”
# 时，模型会把“不让别人抱”“这属于”抽成主体，于是凭空多出两个不存在的缺口。
_JUNK_CHARS = "不别只都很太吗呢吧啊"
_JUNK_SUFFIX = ("属于", "问题", "什么", "哪些", "怎么", "如何", "是否", "吗", "呢")

# 同义不同形的主体（“认字/识字”这种只差一个字、2-gram 完全不重叠的写法），
# 靠小词表补：任一写法命中即算覆盖。表里只放已经误报过的，不预先扩充。
SUBJECT_ALIASES: dict[str, tuple[str, ...]] = {
    "认字": ("识字", "认读"),
    "识字": ("认字",),
}


def is_junk_slot(item: str) -> bool:
    """不是知识主题的槽位（连词、描述性从句、疑问尾巴）。"""
    text = (item or "").strip()
    if not text or text in JUNK_SLOTS:
        return True
    if any(char in text for char in _JUNK_CHARS):
        return True
    return text.endswith(_JUNK_SUFFIX)


def normalize_attribute(value: str) -> str:
    """把属性词归到族名；归不了就原样返回。"""
    text = (value or "").strip()
    if not text:
        return text
    if text in ATTRIBUTE_FAMILIES:
        return text
    if text in ATTRIBUTE_ALIASES:
        return ATTRIBUTE_ALIASES[text]
    for family, keywords in ATTRIBUTE_FAMILIES.items():
        if any(keyword in text for keyword in keywords):
            return family
    return text


def _normalize(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def _grams(text: str, n: int = 2) -> set[str]:
    norm = _normalize(text)
    if not norm:
        return set()
    if len(norm) < n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _contained(probe: str, target: str) -> bool:
    """短词（“C++”→归一后只剩 c）走子串包含：2-gram 池里根本没有单字。"""
    norm_probe = _normalize(probe)
    return bool(norm_probe) and norm_probe in _normalize(target)


def _head_word(subject: str) -> str:
    """复合主体的中心词：取末尾两字，但通用限定词（能力/阶段/规划…）不算。"""
    norm = _normalize(subject)
    if len(norm) < 4:
        return ""
    head = norm[-2:]
    return "" if head in _GENERIC_TAILS else head


def clean_section_title(title: str) -> str:
    """去掉"（视频 05分17秒）"和"2.7 "这类前缀，只留可读的章节名。"""
    text = _HEAD_NOTE.sub("", title or "")
    text = _TITLE_INDEX.sub("", text)
    return text.strip()


def _attribute_keywords(attribute: str) -> tuple[str, ...]:
    """把槽位里的属性词扩成关键词集合：直接用族关键词，并保留原词本身。"""
    keywords: list[str] = [attribute]
    if attribute in ATTRIBUTE_FAMILIES:
        keywords.extend(ATTRIBUTE_FAMILIES[attribute])
    else:
        for family, family_keywords in ATTRIBUTE_FAMILIES.items():
            if attribute in family or family in attribute:
                keywords.extend(family_keywords)
    for family, family_keywords in ATTRIBUTE_FAMILIES.items():
        if any(keyword in attribute for keyword in family_keywords):
            keywords.extend(family_keywords)
    return tuple(dict.fromkeys(keywords))


class EvidenceCoverage(BaseComponent):
    """对一份 ``evidence_map`` 做三态覆盖判定（纯确定性，不调 LLM）。"""

    enabled: bool = True
    gram_match: float = 0.5
    # 属性只在“标题 + 主题段”这个窗口里匹配。
    # 用全文关键词计数会被整节扩展放得太松：2.7 古诗文应试里只是提到“课程/机构”
    # 之类一两次，就会被判成“也在讲资源”，于是古诗词题被误判为 full。
    attribute_window: int = 200

    # ── 单元匹配 ───────────────────────────────────────────────────────────
    def _subject_match(self, subject: str, title: str, text: str) -> bool:
        if not subject:
            return True
        # 同义不同形的写法先换一遍再审：“认字”与原文“识字”一条 2-gram 都不共享，
        # 光靠字面覆盖率会误判成“资料里没有认字”。
        for probe in (subject, *SUBJECT_ALIASES.get(subject, ())):
            if self._probe_match(probe, title, text):
                return True
        return False

    def _probe_match(self, probe: str, title: str, text: str) -> bool:
        if title and self._gram_cover(probe, title) >= self.gram_match:
            return True
        # 标题没写全时去正文找。这里不用切片头截断——“提到不算在讲”的风险由属性侧
        # 的标题/主题段口径卡住：跨节对比表能命中主体，但不会同时命中属性。
        if self._gram_cover(probe, text) >= self.gram_match:
            return True
        # 不做“中心词兜底”。曾经试过「复合主体取末两字，在就算命中」，但
        # “古诗词积累”→“积累”、“语文资源”→“资源”这种通用尾巴会在任意一节的
        # 正文里出现，主体约束被静默放弃（古诗词题直接被判 full）。宁可把复合主体
        # 判成缺口（误报），也不要把“完全没讲这个对象”的节说成覆盖了。
        return False

    def _gram_cover(self, probe: str, target: str) -> float:
        norm = _normalize(probe)
        if not norm or not target:
            return 0.0
        if len(norm) < 2:
            return 1.0 if _contained(probe, target) else 0.0
        grams = _grams(probe)
        pool = _grams(target)
        return len(grams & pool) / len(grams)

    def _attribute_match(self, attribute: str, title: str, text: str) -> bool:
        if not attribute:
            return True
        keywords = _attribute_keywords(attribute)
        if any(keyword in title for keyword in keywords):
            return True
        # 标题没写全时看主题段：章节开头通常是主题句
        head = lead_scope(text, self.attribute_window)
        if any(keyword in head for keyword in keywords):
            return True
        # 具体名词族（背诵/预算/排名…）放到全文也不含模糊词，放行
        if attribute in BODY_MATCH_FAMILIES:
            return any(keyword in (text or "") for keyword in keywords)
        return False

    # ── 汇总 ───────────────────────────────────────────────────────────────
    def run(self, slots: dict | None, evidence_map: dict | None) -> dict:
        slots = slots or {}
        evidence_map = evidence_map or {}
        subjects = [
            item
            for item in (slots.get("subject") or [])
            if item and not is_junk_slot(item) and len(item) >= 2
        ]
        # 属性只保判得动的：归到词表族的才参与判定。像“定义/要不要/路线”这类
        # 词表里没有的方面，确定不了“资料里到底有没有”，就不能据此声明缺口——
        # 误报一句“资料没有”比答得糙更伤人（R13 实测：不过滤会误报 67%）。
        attributes = [
            normalize_attribute(item)
            for item in (slots.get("attribute") or [])
            if item
        ]
        attributes = [item for item in attributes if item in ATTRIBUTE_FAMILIES]
        # 归一后可能重复（如“教材”与“资源推荐”），去重保序
        attributes = list(dict.fromkeys(attributes))

        if not self.enabled or not evidence_map or not (subjects or attributes):
            return {
                "status": COVERAGE_SKIPPED,
                "slots": slots,
                "per_slot": {},
                "missing": [],
                "full_tags": [],
                "usable_scope": [],
                "evidence_total": len(evidence_map),
            }

        per_slot: dict[str, dict[str, list[str]]] = {"subject": {}, "attribute": {}}
        per_slot["subject"] = {value: [] for value in subjects}
        per_slot["attribute"] = {value: [] for value in attributes}
        full_tags: list[str] = []
        # (tag, subject 命中位图, attribute 命中位图)，用于选锚点证据
        partial_info: list[tuple[str, list[bool], list[bool]]] = []

        for tag, doc in evidence_map.items():
            text = doc.get("text", "") or ""
            title = doc.get("section_title", "") or ""
            scope = title or text[:80]

            subject_ok = [
                self._subject_match(value, scope, text) for value in subjects
            ]
            attribute_ok = [
                self._attribute_match(value, title, text) for value in attributes
            ]

            for value, ok in zip(subjects, subject_ok):
                if ok:
                    per_slot["subject"][value].append(tag)
            for value, ok in zip(attributes, attribute_ok):
                if ok:
                    per_slot["attribute"][value].append(tag)

            if _SLOT_DEBUG:
                print(
                    f"[coverage] {tag} title={title!r} "
                    f"subject_ok={subject_ok} attribute_ok={attribute_ok} "
                    f"head={text[:80]!r}"
                )

            # 关键：同一条证据内联合满足，绝不跨证据拼凑
            if all(subject_ok) and all(attribute_ok):
                full_tags.append(tag)
            elif any(subject_ok) or any(attribute_ok):
                partial_info.append((tag, subject_ok, attribute_ok))

        if full_tags:
            return {
                "status": COVERAGE_FULL,
                "slots": slots,
                "per_slot": per_slot,
                "missing": [],
                "full_tags": full_tags,
                "usable_scope": [],
                "evidence_total": len(evidence_map),
            }

        # 锚点证据：声明句要贴着它写。**先看“属性全覆盖”**（这是还能给用户的
        # 实质内容），再比总命中、主体命中。顺序不能反：2 个主体 + 1 个属性时，
        # 一条“命中 2 个主体、0 个属性”的节总命中更高，会把没有资源的 2.7 当成
        # 可用范围推给用户。
        # 例：问“古诗词资源”，锚点是 2.11 语文资源——于是缺口写“古诗词”、
        # 可用范围写“语文资源”，而不是反过来夸成一个不存在的古诗词资源节。
        anchor: tuple[str, list[bool], list[bool]] | None = None
        if partial_info:
            anchor = max(
                partial_info,
                key=lambda item: (
                    bool(attributes) and all(item[2]),
                    sum(item[1]) + sum(item[2]),
                    sum(item[1]),
                ),
            )

        if anchor is not None:
            _, subject_ok, attribute_ok = anchor
            missing = [
                {"slot": "subject", "value": value}
                for value, ok in zip(subjects, subject_ok)
                if not ok
            ] + [
                {"slot": "attribute", "value": value}
                for value, ok in zip(attributes, attribute_ok)
                if not ok
            ]
            status = COVERAGE_PARTIAL
        else:
            # 一个槽位都没盖上：所有槽位都算缺口
            missing = [
                {"slot": "subject", "value": value} for value in subjects
            ] + [{"slot": "attribute", "value": value} for value in attributes]
            status = COVERAGE_NONE

        # 可用范围：锚点证据所在章节排第一（声明句只会用第一条），其余按序号补在后面
        usable_scope: list[str] = []
        ordered_tags = ([anchor[0]] if anchor is not None else []) + [
            tag for tag, _, _ in sorted(partial_info, key=lambda item: _tag_order(item[0]))
        ]
        for tag in ordered_tags:
            title = clean_section_title(evidence_map[tag].get("section_title", ""))
            if title and title not in usable_scope:
                usable_scope.append(title)

        return {
            "status": status,
            "slots": slots,
            "per_slot": per_slot,
            "missing": missing,
            "full_tags": full_tags,
            "usable_scope": usable_scope,
            "evidence_total": len(evidence_map),
        }


def _tag_order(tag: str) -> int:
    match = re.search(r"(\d+)", tag or "")
    return int(match.group(1)) if match else 0


# 模型已经自己说了缺口时不再程序插入（避免同一句话出现两遍）。
# 生产侧（simple.py 的声明抑制）与评测侧（run_answer_eval 的行为判定）共用这张表：
# 以前各写一份、各自漏词，会出现“生产重复插入、评测却认为已声明”的背离。
ABSENCE_MARKERS = (
    "没有专门",
    "没有针对",
    "未涵盖",
    "未涉及",
    "未提及",
    "没有相关",
    "不涉及",
)


def _absence_parts(verdict: dict) -> tuple[list[str], list[str], str]:
    """声明句要用的三个元素：缺失主体、缺失属性、可用范围。"""
    missing = verdict.get("missing") or []
    missing_subjects = [
        item.get("value", "")
        for item in missing
        if item.get("slot") == "subject" and item.get("value")
    ]
    missing_attributes = [
        item.get("value", "")
        for item in missing
        if item.get("slot") == "attribute" and item.get("value")
    ]
    if not missing_subjects:
        missing_subjects = list((verdict.get("slots") or {}).get("subject") or [])
    scope = (verdict.get("usable_scope") or [""])[0]
    return missing_subjects, missing_attributes, scope


def build_scope_note(verdict: dict) -> str:
    """生成前注入证据头部的范围说明，让模型自己把话说顺。"""
    subjects, attributes, scope = _absence_parts(verdict)
    if not subjects:
        return ""
    subject_text = "、".join(f"「{subject}」" for subject in subjects[:2])
    gap_text = subject_text
    if attributes:
        attribute_text = "、".join(f"「{item}」" for item in attributes[:2])
        gap_text += f"的{attribute_text}"
    scope_text = f"只覆盖「{scope}」层面的相关内容" if scope else "只覆盖相邻主题的内容"
    return (
        f"[范围说明] 以下证据没有覆盖{gap_text}这一方面，{scope_text}。"
        f"回答必须在开头用一句话说明这一点（资料中没有专门针对{gap_text}的内容），"
        f"再给出可用范围内的内容；不要把这些内容说成是{subject_text}的。"
    )


def build_absence_sentence(verdict: dict) -> str:
    """程序兜底的缺口声明句：模型没说，就由程序加到答案最前面。"""
    subjects, attributes, scope = _absence_parts(verdict)
    if not subjects:
        return ""
    subject_text = "、".join(f"「{subject}」" for subject in subjects[:2])
    gap_text = subject_text
    if attributes:
        attribute_text = "、".join(f"「{item}」" for item in attributes[:2])
        gap_text += f"的{attribute_text}"
    if scope:
        return f"资料中没有专门针对{gap_text}的内容；以下是「{scope}」的相关内容："
    return f"资料中没有专门针对{gap_text}的内容。"

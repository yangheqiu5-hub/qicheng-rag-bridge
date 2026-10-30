"""问题要素化：把用户问题拆成可判定的槽位（subject / attribute / constraint）。

为什么要调 LLM：判定本身（``reasoning/coverage.py``）必须是确定性的、可回归的；
但"问题在问哪个对象、哪个方面"是语义判断，规则做不准。所以这里只做一件事——
抽槽位，并且任何异常（超时、非 JSON、空结果）都回退到确定性抽取，绝不阻断问答，
与 ``multi_query.py`` 的失败策略一致。

设计约束：
- 主体必须是最细的那个对象。问"古诗词推荐的资源"，主体就是"古诗词"，
  不能抬成"语文"——抬上去判定就退化成学科级匹配，正是这次要修的问题。
- 属性用短词，且尽量与 ``coverage.ATTRIBUTE_FAMILIES`` 的族名对齐，
  方便显式词表匹配（2-gram 对"资源推荐 vs 资源避坑指南"只有 0.33，靠不住）。
"""

from __future__ import annotations

import json
import re

from kotaemon.base import BaseComponent, HumanMessage, Node, SystemMessage
from kotaemon.llms import ChatLLM

from ktem.llms.manager import llms

from ..coverage import (
    ATTRIBUTE_ALIASES,
    ATTRIBUTE_FAMILIES,
    is_junk_slot,
    normalize_attribute,
)

_SYSTEM_PROMPT = "你是问题要素抽取器。只输出 JSON，不要解释，不要回答问题。"

_USER_PROMPT = """把用户问题拆成三类要素，只输出 JSON：
{{"subject": [...], "attribute": [...], "constraint": [...]}}

定义：
- subject：问题在问的**具体对象**，必须是最细的知识主题。例：“古诗词推荐的资源” → ["古诗词"]，
  不能写 ["语文"]、["语文学科"] 这种上位概念；也不能写 ["教材"]、["书单"]、["推荐"]
  这种“方面词”（那是 attribute）。必须是名词或名词短语：描述性从句（“宝宝只粘妈妈”、
  “不让别人抱”）与疑问尾巴（“这属于”、“什么问题”）不是 subject。
- attribute：问的是对象的**哪个方面**，用 2-6 字短词。例：资源推荐、书目、教材、费用预算、
  政策升学、方法策略、时间安排、背诵篇目、排名评价。优先用下面的族名：{families}。
- constraint：限定条件（年龄、年级、预算、地区、数量）。没有就留空数组。

规则：
- 每类最多 {max_items} 项，能少不多；没有就给空数组。
- 不要输出问题里没有的信息，不要补充上位概念、不要补充同义词。
- 只输出 JSON。

用户问题：{question}
"""

# 确定性回退时要从问题里砍掉的功能词。"推荐"不是功能词——它是属性信号，
# 砍掉会让"有没有推荐"这种问题丢掉 attribute。
_STOPWORDS = (
    "请问",
    "想问",
    "帮我",
    "能不能",
    "可不可以",
    "有没有",
    "有哪些",
    "有什么",
    "是什么",
    "怎么样",
    "怎么",
    "如何",
    "要不要",
    "值不值得",
    "应该",
    "需要",
    "相关",
    "具体",
    "一下",
    "还有",
    "的话",
    "的时候",
    "以及",
    "开始",
    "孩子",
    "现在",
    "目前",
    "到底",
    "究竟",
    "一般",
    "什么",
    "哪个",
    "哪些",
    "多少",
    "用什么",
    "吗",
    "呢",
    "吧",
    "啊",
    "关于",
    "针对",
    "基于",
    "的",
    "了",
    "和",
    "与",
    "及",
)

# 年龄/年级/预算既不是主体也不是属性，属于 constraint，回退抽主体时先剪掉，
# 否则“三年级开始学奥数”会把“三年级”当成主体。
_CONSTRAINT_PATTERN = re.compile(
    r"(?:[一二三四五六七八九十两\d]+\s*(?:周?岁|年级|个月|位|个)|[\d一二三四五六七八九十]+\s*万元?)"
)

_MAX_ITEM_CHARS = 16


def _normalize(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def _mentions(item: str, question: str) -> bool:
    """主体是否真在问题里出现过（允许同义改写，如“古诗词”与“古诗文”）。"""
    probe, target = _normalize(item), _normalize(question)
    if not probe or not target:
        return False
    if probe in target:
        return True
    if len(probe) < 2:
        return False
    grams = {probe[i : i + 2] for i in range(len(probe) - 1)}
    pool = {target[i : i + 2] for i in range(len(target) - 1)}
    return len(grams & pool) / len(grams) >= 0.5

# 单字动词只能从片段开头剪：“学奥数” → “奥数”，但不能碰“数学”这种被嵌进名词的字。
_LEAD_VERBS = "用选学报挑该去"


def _clean_items(values, limit: int) -> list[str]:
    """把 LLM 返回的任意结构收敛成去重后的短字符串列表。"""
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return []

    result: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        item = value.strip().strip("，,。.、；;：:\"'「」《》")
        if not item or len(item) > _MAX_ITEM_CHARS:
            continue
        if item in result:
            continue
        result.append(item)
        if len(result) >= limit:
            break
    return result


# 同一个问题会在一批评测/AB 两组/追问里反复出现。抽取在固定抽取方式下是纯函数，
# 命中缓存直接返回，少一次 LLM 调用。
# key 必须带 use_llm：否则同进程先跑规则、再开开关时会拿到规则那次的结果
# （两条路径产出的主体/属性并不相同，缓存串了会让 A/B 看起来“没变化”）。
_CACHE: dict[tuple[str, int, bool], dict] = {}
_CACHE_MAX = 256


def _cached(key: tuple[str, int, bool]) -> dict | None:
    hit = _CACHE.get(key)
    if hit is None:
        return None
    return {name: list(value) for name, value in hit.items()}


def _remember(key: tuple[str, int, bool], slots: dict) -> dict:
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[key] = {name: list(value) for name, value in slots.items()}
    return slots


class SlotPlanner(BaseComponent):
    """把问题拆成 subject / attribute / constraint 三类槽位。"""

    llm: ChatLLM = Node(default_callback=lambda _: llms.get_default())
    enabled: bool = True
    use_llm: bool = True
    max_items: int = 3

    def _fallback(self, question: str) -> dict:
        """确定性抽取：先认属性族，再把剩余片段里最长的当主体。

        只在 LLM 不可用/返回不合法时使用，宁可判得粗也不要让判定彻底失效。
        """
        text = question or ""
        attribute: list[str] = []
        for family, keywords in ATTRIBUTE_FAMILIES.items():
            if any(keyword in text for keyword in keywords):
                attribute = [family]
                break
        if not attribute:
            for alias, family in ATTRIBUTE_ALIASES.items():
                if alias in text:
                    attribute = [family]
                    break

        cleaned = _CONSTRAINT_PATTERN.sub(" ", text)
        tokens = (
            list(_STOPWORDS)
            + [keyword for keywords in ATTRIBUTE_FAMILIES.values() for keyword in keywords]
            + list(ATTRIBUTE_ALIASES)
        )
        for token in sorted(set(tokens), key=len, reverse=True):
            cleaned = cleaned.replace(token, " ")
        parts = [
            part.strip().lstrip(_LEAD_VERBS)
            for part in re.split(r"[\s，。？！、,.?!:：;；（）()\[\]【】]+", cleaned)
            if part.strip()
        ]
        parts.sort(key=len, reverse=True)
        return {
            "subject": [part for part in parts if len(part) >= 2][: self.max_items],
            "attribute": attribute,
            "constraint": [],
        }

    def _rebalance(self, slots: dict, question: str) -> dict:
        """把“教材/书单/推荐”这类方面词从 subject 挪回 attribute。

        模型偶尔会把“用什么教材”抽成 subject=["教材"]，一旦如此，声明句就会写成
        “没有「教材」相关内容”，主体全丢。短词（≤4 字）且能归到属性族时才挪，
        避免把“古诗文背诵”这种真主体也挪走。
        """
        subjects = list(slots.get("subject") or [])
        kept: list[str] = []
        moved: list[str] = []
        for item in subjects:
            family = normalize_attribute(item)
            if family != item and len(item) <= 4:
                if family not in moved:
                    moved.append(family)
                continue
            kept.append(item)
        if moved:
            # 问题里明说出来的方面词，比模型推测的方面更可信
            slots["attribute"] = moved[: self.max_items]
        if not kept:
            # 主体被挪空了：用确定性回退补一个主体，宁可粗也不要空
            kept = [item for item in self._fallback(question)["subject"] if item]
        if not kept and not (slots.get("attribute") or []):
            # 问题本身自足不了（无主体也无方面，如“那自然拼读呢”“什么样的孩子适合学”），
            # 槽位为空就返回空，让覆盖判定直接 skipped——不拿空槽位去猜缺口。
            return {"subject": [], "attribute": [], "constraint": []}
        slots["subject"] = kept[: self.max_items]
        return slots

    def _parse(self, raw: str, question: str) -> dict:
        text = (raw or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            data = json.loads(text[start : end + 1])
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}

        slots = {
            "subject": _clean_items(data.get("subject"), self.max_items),
            "attribute": _clean_items(data.get("attribute"), self.max_items),
            "constraint": _clean_items(data.get("constraint"), self.max_items),
        }
        # 主体必须在问题里出现过：模型偶尔会根据“常识”虚构主体，
        # 例如问“什么样的孩子适合学”，它补出“小学数学”，于是凭空声明一个不存在的缺口。
        # 照抄整句也等于没抽，一并剔掉。
        asked = question
        slots["subject"] = [
            item
            for item in slots["subject"]
            if item != question.strip() and _mentions(item, asked) and not is_junk_slot(item)
        ]
        return slots

    def run(self, question: str) -> dict:
        original = (question or "").strip()
        empty = {"subject": [], "attribute": [], "constraint": []}
        if not original or not self.enabled:
            return empty

        key = (original, self.max_items, self.use_llm)
        hit = _cached(key)
        if hit is not None:
            return hit

        if self.use_llm:
            try:
                response = self.llm(
                    [
                        SystemMessage(content=_SYSTEM_PROMPT),
                        HumanMessage(
                            content=_USER_PROMPT.format(
                                families="/".join(ATTRIBUTE_FAMILIES.keys()),
                                max_items=max(1, self.max_items),
                                question=original,
                            )
                        ),
                    ]
                )
                slots = self._parse(getattr(response, "text", ""), original)
                if slots and (slots["subject"] or slots["attribute"]):
                    return _remember(key, self._rebalance(slots, original))
            except Exception as exc:  # noqa: BLE001 - 抽取失败必须回退
                print(f"[slot] planner failed, fallback to rules: {exc}")

        return _remember(key, self._fallback(original))

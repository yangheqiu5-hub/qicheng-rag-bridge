"""LLM 查询规划：把用户问题拆成 1~N 条检索子查询。

设计目标：
- 单一事实题不拆，直接返回原问题；
- 多实体 / 对比 / “分别”类问题，拆成每个实体一条，并保留原问题；
- 任何解析失败、LLM 超时、返回空，都回退成 [原问题]，绝不阻断问答。

这里不做 function calling，因为不同 OpenAI 兼容后端对 tool_calls 的支持不一致；
用 JSON 数组 + 行解析双回退，GLM-4-Flash 这类模型更稳。
"""

from __future__ import annotations

import difflib
import json
import re

from kotaemon.base import BaseComponent, HumanMessage, Node, SystemMessage
from kotaemon.llms import ChatLLM

from ktem.llms.manager import llms

_SYSTEM_PROMPT = (
    "你是检索查询规划器。你的输出只用于知识库检索，不要回答问题。"
    "必须只输出 JSON 数组，不要解释、不要 markdown 代码块。"
)

_USER_PROMPT = """把下面的问题拆成最多 {max_sub_queries} 条“检索子查询”。

先判断：这个问题是不是在问**同一个概念内部的几个要点**？
- “3-6岁的核心发展任务是什么” → 返回 []
- “1-2年级的四大基石分别是什么” → 返回 []（四大基石是同一节里的要点，不是多个检索对象）
- “语文、数学、英语在1-2年级的规划重点分别是什么” → 返回 3 条，每个学科一条
- “对比大语文和英语的启蒙重点” → 返回 2 条，每边一条

规则：
- 单一事实题、定义题、是非题：返回 []，不要拆。
- “分别/各/四大基石/五维”如果指的是同一节内部的几个要点：返回 []。
- 只有包含多个**不同的检索对象**（不同学科、不同年龄段、不同文档主题）时才拆。
- 子查询必须独立可检索，补全代词和省略的主语/年龄段。
- 不要输出原问题，原问题会由程序单独保留。
- 只输出 JSON 数组。

用户问题：{question}
"""

_SPLIT_MARKERS = (
    "、",
    "和",
    "与",
    "对比",
    "比较",
    "各",
    "分别",
    "区别",
    "不同",
    "还是",
    " vs ",
    "VS",
)


def _norm(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text or "").lower()


def _has_split_signal(question: str) -> bool:
    """没有多实体/对比信号的问题，不值得调 LLM 规划。"""
    return any(marker in question for marker in _SPLIT_MARKERS)


def _is_redundant(original: str, candidate: str) -> bool:
    """过滤“原问题换个说法”和“四大基石之一/之二”这类无效子查询。"""
    if not candidate or candidate == original:
        return True
    if any(tag in candidate for tag in ("之一", "之二", "之三", "之四")):
        return True
    norm_o, norm_c = _norm(original), _norm(candidate)
    if not norm_c:
        return True
    # 不再用“子串包含”做过滤：多实体子查询（如“英语在1-2年级的规划重点”）
    # 本来就是原问题的一部分，过滤掉会漏掉最后一个实体。
    return difflib.SequenceMatcher(None, norm_o, norm_c).ratio() >= 0.92


class MultiQueryPlanner(BaseComponent):
    """Generate retrieval sub-queries for a user question."""

    llm: ChatLLM = Node(default_callback=lambda _: llms.get_default())
    enabled: bool = True
    max_sub_queries: int = 3
    min_chars: int = 8

    def _parse(self, text: str) -> list[str]:
        raw = (text or "").strip()
        if not raw:
            return []

        # 去掉 markdown 代码块
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)

        # 优先解析 JSON 数组。注意 GLM 有时会返回嵌套数组：
        # [["语文..."], ["数学..."]]，这里递归摊平。
        start, end = raw.find("["), raw.rfind("]")
        if start >= 0 and end > start:
            try:
                data = json.loads(raw[start : end + 1])

                def flatten(items) -> list[str]:
                    result = []
                    for item in items:
                        if isinstance(item, str) and item.strip():
                            result.append(item.strip())
                        elif isinstance(item, list):
                            result.extend(flatten(item))
                        elif isinstance(item, dict):
                            for key in ("query", "sub_query", "subquery"):
                                value = item.get(key)
                                if isinstance(value, str) and value.strip():
                                    result.append(value.strip())
                                    break
                    return result

                if isinstance(data, list):
                    result = flatten(data)
                    if result:
                        return result
            except Exception:
                pass

        # 回退：逐行解析 `- xxx` / `1. xxx` / `"xxx"`
        result = []
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith(("```", "{", "}", "[", "]")):
                continue
            line = re.sub(r"^\s*(?:[-*]|\d+[.)、])\s*", "", line)
            line = line.strip().strip(",").strip().strip('"').strip("'").strip()
            if len(line) >= 2:
                result.append(line)
        return result

    def run(self, question: str) -> list[str]:
        original = (question or "").strip()
        if not original:
            return []
        if not self.enabled or len(original) < self.min_chars:
            return [original]
        # 没有“多实体/对比”信号时，不调 LLM，直接单查询。
        if not _has_split_signal(original):
            return [original]

        try:
            response = self.llm(
                [
                    SystemMessage(content=_SYSTEM_PROMPT),
                    HumanMessage(
                        content=_USER_PROMPT.format(
                            max_sub_queries=max(1, self.max_sub_queries),
                            question=original,
                        )
                    ),
                ]
            )
            candidates = self._parse(response.text)
        except Exception as exc:  # noqa: BLE001 - 规划失败必须回退
            print(f"[multi-query] planner failed, fallback to original: {exc}")
            candidates = []

        result: list[str] = []
        seen = set()
        for item in [original] + candidates:
            item = (item or "").strip()
            if not item or item in seen:
                continue
            if item != original and _is_redundant(original, item):
                continue
            seen.add(item)
            result.append(item)

        # 原问题 + 最多 N 条子查询
        return result[: 1 + max(1, self.max_sub_queries)]

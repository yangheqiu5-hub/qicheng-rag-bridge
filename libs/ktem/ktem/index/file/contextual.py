"""Index-time contextual enrichment（本地复刻“上下文增强”）。

智谱知识库的 Contextual 功能没有公开 API，这里在本地实现同一思路：

1. 每份文档先让 LLM 生成一张文档摘要卡片；
2. 文档里有明确章节标题时，再为每个章节生成一张上下文卡片；
3. 每个 chunk 在入库前拼上「所属章节 + 上下文卡片」，再一起写进
   向量库和 LanceDB 全文索引。

这样即使检索只命中一个中间切片（例如“基石一「学习习惯养成」”），
切片本身也带着“这是《总结-规划营6.0》1.3 1-2 年级规划总览、讲四大基石”
的信息，不会因为 512 token 的切块丢掉上下文。

成本控制：
- 只为「文档 + 章节」调用 LLM（当前语料约 200 次），不按 chunk 数量调用；
- 卡片缓存在 `ktem_app_data/contextual_cache.json`，重建索引不会重复计费；
- LLM 失败时退化为纯结构卡片（文档名 + 章节标题），不阻断建库。
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from theflow.settings import settings as flowsettings

from ktem.llms.manager import llms
from kotaemon.base import BaseComponent, Document, HumanMessage, Node, SystemMessage
from kotaemon.llms import ChatLLM

# 章节标题：markdown 标题、第N章/节/部分、1.1 / 2.3 这种编号标题。
# 编号标题限制在一行 80 字以内，避免把正文里以数字开头的句子误判成标题。
_HEADING_PATTERNS = (
    re.compile(r"^\s{0,3}#{1,6}\s+\S.*$", re.MULTILINE),
    re.compile(r"^\s*第[0-9一二三四五六七八九十百]+[章节部分].{0,80}$", re.MULTILINE),
    re.compile(r"^\s*\d+(?:\.\d+)*[\s、.]+.{0,80}$", re.MULTILINE),
)

_SYSTEM_PROMPT = (
    "你是知识库索引助手。输出会作为检索用的上下文卡片，"
    "必须简洁、准确、忠于原文，不要编造原文没有的信息。"
)

_DOC_PROMPT = (
    "请用不超过 60 个汉字概括这份文档的主题、适用对象和主要内容结构。"
    "只输出摘要本身，不要前缀。\n\n"
    "文档名：{file_name}\n"
    "内容节选：\n{text}"
)

_SECTION_PROMPT = (
    "下面是一份文档的摘要和其中一个章节。请写一张不超过 80 个汉字的上下文卡片，"
    "说明这一章在整份文档中的位置、它回答什么问题、涉及的关键实体"
    "（年龄段、学科、政策名等）。不要复述原文。\n\n"
    "文档名：{file_name}\n"
    "文档摘要：{doc_card}\n"
    "章节标题：{title}\n"
    "章节内容节选：\n{text}"
)

_cache: dict[str, str] = {}
_cache_lock = threading.Lock()
_cache_loaded = False

# theflow 的组件调用会在进程内维护一个 context 栈；同一个 ChatLLM 实例
# 被多个线程同时调用时会报 “Context ... already exists”。卡片生成量不大
# （当前语料约 200 次），这里直接串行化 LLM 调用，换取稳定。
_llm_lock = threading.Lock()


def _cache_path() -> Path:
    app_data = getattr(flowsettings, "KH_APP_DATA_DIR", None)
    if app_data is None:
        return Path("contextual_cache.json")
    return Path(app_data) / "contextual_cache.json"


def _load_cache() -> None:
    global _cache_loaded
    if _cache_loaded:
        return
    with _cache_lock:
        if _cache_loaded:
            return
        path = _cache_path()
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                # 空卡片通常是上次 LLM 调用失败留下的，不读进来，下次重试。
                _cache.update({k: v for k, v in data.items() if v})
            except Exception as exc:  # noqa: BLE001 - 缓存坏了不该挡住建库
                print(f"[contextual] 读取缓存失败，忽略：{exc}")
        _cache_loaded = True


def _save_cache() -> None:
    path = _cache_path()
    try:
        with _cache_lock:
            payload = dict(_cache)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        tmp.replace(path)
    except Exception as exc:  # noqa: BLE001
        print(f"[contextual] 写入缓存失败：{exc}")


def _make_key(kind: str, file_name: str, title: str, text: str) -> str:
    raw = f"{kind}|{file_name}|{title}|{text}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _headings(text: str) -> list[tuple[int, str]]:
    """返回 [(字符起点, 标题)]，按位置排序并去重。"""
    found: dict[int, str] = {}
    for pattern in _HEADING_PATTERNS:
        for match in pattern.finditer(text):
            line = match.group(0).strip()
            title = line.lstrip("#").strip() if line.startswith("#") else line
            if title:
                found.setdefault(match.start(), title)
    return sorted(found.items())


def _sections(text: str) -> list[tuple[int, int, str]]:
    """把文档切成 [(start, end, title)]；没有章节时返回空列表。"""
    headings = _headings(text)
    if len(headings) < 2:
        # 只有文档标题（转写稿的典型情况）时，不生成章节卡片，
        # 只用文档级摘要，避免把整篇文档当成一个“章节”再调一次 LLM。
        return []
    sections = []
    for idx, (start, title) in enumerate(headings):
        end = headings[idx + 1][0] if idx + 1 < len(headings) else len(text)
        sections.append((start, end, title))
    return sections


def _clean(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = re.sub(r"^(上下文卡片|摘要)\s*[:：]\s*", "", text)
    return text[:limit]


class ContextualChunker(BaseComponent):
    """给切好的 chunk 补上下文卡片（文档摘要 + 章节摘要）。"""

    llm: ChatLLM = Node(default_callback=lambda _: llms.get_default())
    max_workers: int = 4
    max_doc_chars: int = 6000
    max_section_chars: int = 2500

    def _call_llm(self, prompt: str) -> str:
        try:
            with _llm_lock:
                response = self.llm(
                    [
                        SystemMessage(content=_SYSTEM_PROMPT),
                        HumanMessage(content=prompt),
                    ]
                )
            return _clean(response.text)
        except Exception as exc:  # noqa: BLE001 - 单张卡片失败不影响整库
            print(f"[contextual] LLM 调用失败：{exc}")
            return ""

    def _get_or_make(self, key: str, factory) -> str:
        with _cache_lock:
            if key in _cache:
                return _cache[key]
        value = factory()
        if value:  # 失败时的空串不缓存，下次重建会重试
            with _cache_lock:
                _cache[key] = value
        return value

    def _doc_card(self, file_name: str, full_text: str) -> str:
        key = _make_key("doc", file_name, "", full_text[: self.max_doc_chars])
        card = self._get_or_make(
            key,
            lambda: self._call_llm(
                _DOC_PROMPT.format(
                    file_name=file_name,
                    text=full_text[: self.max_doc_chars],
                )
            ),
        )
        if card:
            return card
        headings = _headings(full_text)
        fallback = headings[0][1] if headings else file_name
        return f"《{file_name}》：{fallback}"

    def _section_card(
        self, file_name: str, doc_card: str, title: str, body: str
    ) -> str:
        key = _make_key(
            "sec", file_name, title, body[: self.max_section_chars]
        )
        return self._get_or_make(
            key,
            lambda: self._call_llm(
                _SECTION_PROMPT.format(
                    file_name=file_name,
                    doc_card=doc_card,
                    title=title,
                    text=body[: self.max_section_chars],
                )
            ),
        )

    @staticmethod
    def _locate(chunk: Document, full_text: str, cursor: int) -> int:
        start = getattr(chunk, "start_char_idx", None)
        if start is not None:
            return max(0, min(int(start), len(full_text)))

        text = chunk.text or ""
        for size in (60, 40, 20):
            probe = text[:size]
            if not probe:
                continue
            pos = full_text.find(probe, cursor)
            if pos < 0:
                pos = full_text.find(probe)
            if pos >= 0:
                return pos
        return cursor

    def run(
        self, chunks: list[Document], full_text: str, file_name: str
    ) -> list[Document]:
        """为一批 chunk 补上下文，返回同一个列表（原地修改 text）。"""
        if not chunks:
            return chunks

        _load_cache()
        doc_card = self._doc_card(file_name, full_text)
        sections = _sections(full_text)

        section_cards: dict[str, str] = {}
        if sections:
            unique: dict[str, tuple[str, str]] = {}
            for start, end, title in sections:
                body = full_text[start:end]
                key = _make_key(
                    "sec", file_name, title, body[: self.max_section_chars]
                )
                unique.setdefault(key, (title, body))

            def make(item):
                key, (title, body) = item
                return key, self._section_card(file_name, doc_card, title, body)

            with ThreadPoolExecutor(max_workers=max(1, self.max_workers)) as pool:
                for key, card in pool.map(make, list(unique.items())):
                    section_cards[key] = card

        starts = [start for start, _, _ in sections]
        cursor = 0
        for chunk in chunks:
            pos = self._locate(chunk, full_text, cursor)
            cursor = max(cursor, pos)

            title = ""
            section_card = ""
            if sections:
                idx = max(bisect.bisect_right(starts, pos) - 1, 0)
                start, end, title = sections[idx]
                body = full_text[start:end]
                key = _make_key(
                    "sec", file_name, title, body[: self.max_section_chars]
                )
                section_card = section_cards.get(key, "")
                # 章节扩展用：记下这一块属于哪一节以及整节在原文里的字符区间，
                # 建库时据此生成“整节原文”文档（见 pipelines.handle_docs）。
                chunk.metadata["section_title"] = title
                chunk.metadata["section_start"] = start
                chunk.metadata["section_end"] = end

            body = chunk.text or ""
            if sections:
                header = f"【章节】{title}"
                if section_card:
                    header += f"\n【上下文】{section_card}"
            else:
                header = f"【文档】{doc_card}"
            chunk.text = f"{header}\n【正文】{body}"

        print(
            f"[contextual] {file_name}: {len(chunks)} chunks, "
            f"{len(sections)} sections, doc_card={'yes' if doc_card else 'no'}"
        )
        _save_cache()
        return chunks

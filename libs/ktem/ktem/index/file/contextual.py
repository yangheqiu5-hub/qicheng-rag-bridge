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
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Optional

from theflow.settings import settings as flowsettings

from ktem.llms.manager import llms
from kotaemon.base import BaseComponent, Document, HumanMessage, Node, SystemMessage
from kotaemon.llms import ChatLLM

# ---------------------------------------------------------------------------
# 章节标题识别
#
# 两套信号：
#   A. markdown 标题（# / ## / ###）—— 经过结构化整理的文档
#   B. 纯文本编号行（"6.2.2 三大主流国际教育体系"、"第3章 …"）—— 转写稿
#
# 2026-11-02 实测的问题：蓝皮书正文里的列表项 `1. 语文核心素养并不直接决定成绩`
# 会被 B 的数字正则当成标题。828 个真标题之外多抓 580 个假标题，把 8.2 整节
# 4165 字切成 19 字。
#
# 所以 A/B 不能无条件同时生效，要按文档形态二选一：
#   有 markdown 骨架（>= _MD_SKELETON_MIN 个标题且最高层级 >= 2）→ 只认 A
#   否则 → A+B 全上（转写稿的章节标题本来就是纯文本行，没有 # 可用）
# 这也是 `KH_HEADING_MODE` 开关的意义：auto 按上述判据，markdown/numeric 强制单一路径。
# ---------------------------------------------------------------------------
_RE_MD = re.compile(r"^(#{1,6})[ \t]+(\S.*)$", re.MULTILINE)
_RE_CHAPTER = re.compile(
    r"^[ \t]*(第[0-9一二三四五六七八九十百]+[章节部分][^\n]{0,80})$", re.MULTILINE
)
_RE_NUMBERED = re.compile(
    r"^[ \t]*(\d+(?:\.\d+)*)[ \t、.]+([^\n]{1,80})$", re.MULTILINE
)

# 兼容旧引用点；实际识别走 _headings() 的分层判据。
_HEADING_PATTERNS = (_RE_MD, _RE_CHAPTER, _RE_NUMBERED)

_MD_SKELETON_MIN = 20       # markdown 标题数达到这个量级才认作"主骨架"
_SECTION_TARGET_MAX = 2500  # 选节粒度：中位节长不超过该值的最浅层级
_EMPTY_SECTION_CHARS = 100  # 低于这个长度视为"只有标题行"的空壳节
_EMPTY_SECTION_RATIO = 0.3  # 空壳节占比超过该值，说明这层不适合当节粒度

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


@lru_cache(maxsize=1)
def _card_model_tag() -> str:
    """卡片缓存要用到的模型标识。

    缓存 key 必须带上它：换了模型（例如 glm-4-flash → agnes-3.0-flash）
    之后，旧模型写的摘要不应该被新模型复用——摘要内容会随模型变，
    混用会让"同一份库是哪个模型生成的"这件事变得不可复现。

    `KH_CARD_MODEL_TAG=false` 可临时关掉（返回空标识），
    用于只想验证切分结构、不想重新烧一遍 LLM 的场景。
    """
    if not getattr(flowsettings, "KH_CARD_MODEL_TAG", True):
        return ""
    try:
        from ktem.llms.manager import llms

        return str(getattr(llms.get_default(), "model", "") or "")
    except Exception:  # noqa: BLE001 - 取不到就退回空标识，不影响建库
        return ""


def _make_key(kind: str, file_name: str, title: str, text: str) -> str:
    raw = f"{kind}|{_card_model_tag()}|{file_name}|{title}|{text}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _num_level(num: str) -> int:
    """编号段数 → 层级：1 / 1.1 → 2，6.2.2 → 3，6.2.2.1 → 4。

    单段编号（`4. <3-6年级>规划总览`）与两段编号（`1.1 …`、`6.2 …`）
    在转写稿里是同一层，所以最低层级压到 2，避免和文档标题平级。
    """
    return max(2, num.count(".") + 1)


def _doc_skeleton(text: str) -> str:
    """判断文档骨架类型：'markdown' 或 'numeric'。"""
    md_count = 0
    max_level = 0
    for match in _RE_MD.finditer(text):
        md_count += 1
        level = len(match.group(1))
        if level > max_level:
            max_level = level
    if md_count >= _MD_SKELETON_MIN and max_level >= 2:
        return "markdown"
    return "numeric"


def _heading_mode() -> str:
    mode = str(getattr(flowsettings, "KH_HEADING_MODE", "") or "auto").strip().lower()
    return mode if mode in ("auto", "markdown", "numeric") else "auto"


def _headings(text: str) -> list[tuple[int, str, int]]:
    """返回 [(字符起点, 标题, 层级)]，按位置排序。

    层级：markdown 取 # 的个数；"第X章"记 2；编号标题按段数（1.1→2，6.2.2→3）。
    """
    md: dict[int, tuple[str, int]] = {}
    for match in _RE_MD.finditer(text):
        title = match.group(2).strip()
        if title:
            md[match.start()] = (title, len(match.group(1)))

    mode = _heading_mode()
    if mode == "numeric":
        use_md_only = False
    elif mode == "markdown":
        use_md_only = True
    else:
        use_md_only = _doc_skeleton(text) == "markdown"

    found: dict[int, tuple[str, int]] = dict(md)
    if not use_md_only:
        for match in _RE_CHAPTER.finditer(text):
            title = match.group(1).strip()
            if title:
                found.setdefault(match.start(), (title, 2))
        for match in _RE_NUMBERED.finditer(text):
            # 标题保留原始行文本（含 "1." 里的点），否则 section_title 与正文
            # 首行会差一个字符，建库自检的"标题与正文对不上"检查会误报。
            title = match.group(0).strip()
            if not title:
                continue
            found.setdefault(match.start(), (title, _num_level(match.group(1))))

    return sorted((pos, title, level) for pos, (title, level) in found.items())


def _choose_section_level(
    headings: list[tuple[int, str, int]], text: str, coarse: bool
) -> int:
    """选节粒度，返回层级号。

    合格条件两条，缺一不可：
      1. 空壳节（< _EMPTY_SECTION_CHARS 字，实质只有标题行）占比 <= _EMPTY_SECTION_RATIO
      2. 中位节长 <= _SECTION_TARGET_MAX

    在合格层里怎么挑，取决于骨架类型（`coarse`）：
      markdown 骨架 → 取最浅的合格层。作者用 `##` 表达"一个主题"、
                     用 `###` 表达"该主题的一个方面"，合并回主题才是正确粒度。
                     蓝皮书 L2 中位 2462、空壳约 10% → 选 2，8.2 整节 4166 字。
      编号骨架     → 取最深的合格层。转写稿的 X.Y.Z 编号本身就是作者标注的
                     知识点层级，越细越精确；6.2 若整块召回（5024 字）会把
                     6.2.7 本科路线一起带进来，正是用户说的"答偏了"。
                     6.0 总结 L3 中位 648 → 选 3，6.2.2 独立成节 702 字。
    """
    levels = sorted({level for _, _, level in headings})
    if not levels:
        return 2
    candidates: list[int] = []
    for level in [lv for lv in levels if lv >= 2]:
        sizes = []
        for idx, (start, _, lv) in enumerate(headings):
            if lv != level:
                continue
            end = len(text)
            for j in range(idx + 1, len(headings)):
                if headings[j][2] <= level:
                    end = headings[j][0]
                    break
            sizes.append(end - start)
        if not sizes:
            continue
        empty_ratio = sum(1 for s in sizes if s < _EMPTY_SECTION_CHARS) / len(sizes)
        if empty_ratio > _EMPTY_SECTION_RATIO:
            continue
        if sorted(sizes)[len(sizes) // 2] <= _SECTION_TARGET_MAX:
            candidates.append(level)

    if candidates:
        return min(candidates) if coarse else max(candidates)
    return max(levels)


def _sections(text: str) -> list[tuple[int, int, str, int, str]]:
    """把文档切成 [(start, end, title, level, path)]；没有章节时返回空列表。

    两条关键规则：
    1. end 取"下一个同级或更高级标题"的位置。旧实现取的是下一个任意标题，
       父节因此只剩标题行本身——蓝皮书 8.2 就是这样从 4165 字变成 19 字的。
    2. 比节粒度更浅、且其下没有子节的标题（如 6.0 里没有三级编号的 1.1）
       自己成为节，否则它的正文没有任何归属。
    """
    headings = _headings(text)
    if len(headings) < 2:
        # 只有文档标题（转写稿的典型情况）时，不生成章节卡片，
        # 只用文档级摘要，避免把整篇文档当成一个“章节”再调一次 LLM。
        return []

    chosen = _choose_section_level(
        headings, text, coarse=_doc_skeleton(text) == "markdown"
    )
    sections: list[tuple[int, int, str, int, str]] = []
    stack: dict[int, str] = {}

    for idx, (start, title, level) in enumerate(headings):
        stack[level] = title
        for deeper in [lv for lv in stack if lv > level]:
            del stack[deeper]

        if level > chosen:
            continue
        if level < chosen:
            has_child_at_chosen = False
            for j in range(idx + 1, len(headings)):
                next_level = headings[j][2]
                if next_level <= level:
                    break
                if next_level == chosen:
                    has_child_at_chosen = True
                    break
            if has_child_at_chosen:
                continue

        end = len(text)
        for j in range(idx + 1, len(headings)):
            if headings[j][2] <= level:
                end = headings[j][0]
                break

        path = " > ".join(stack[lv] for lv in sorted(stack))
        sections.append((start, end, title, level, path))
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
        # 只想验证切分结构、不想烧 LLM 时用 KH_CONTEXTUAL_CARDS=false：
        # 卡片退化为结构兜底（文档名 + 首标题），章节元数据照常写入，
        # 章节级指标完全可比，只有需要语义摘要的指标会偏低。
        if not getattr(flowsettings, "KH_CONTEXTUAL_CARDS", True):
            return ""

        # 重试次数按供应商的稳定性给。超时 / 连接重置是**可恢复**错误，
        # 直接放弃会把这张卡片的语义信息永久丢掉（缓存里还会留空位），
        # 表现为建库里零星 "LLM 调用失败" 而其它卡片正常，很难发现。
        retries = int(getattr(flowsettings, "KH_CARD_RETRIES", 2))
        last_error = ""
        for attempt in range(retries + 1):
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
                last_error = str(exc)
                if attempt >= retries:
                    break
                delay = 2.0 * (attempt + 1)
                print(
                    f"[contextual] LLM 调用失败（第 {attempt + 1}/{retries + 1} 次）："
                    f"{exc}，{delay:.0f}s 后重试"
                )
                time.sleep(delay)

        print(f"[contextual] LLM 调用失败，已重试 {retries} 次：{last_error}")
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

    @staticmethod
    def _locate_end(text: str, full_text: str, start: int) -> int:
        """块在原文里的结束偏移。

        整节补全（pipelines._write_section_docs）要按块的**真实覆盖区间**取原文：
        切块器按 token 切，不看章节边界，一块经常越过所属章节的终点，尾巴里带着
        下一节的内容。2026-12-14 实测：学科卡的「学科说明」块尾巴带着 A+/A/A- 三档
        高校名单，整节替换后名单整段消失（家长问「哪些大学的临床医学是A+」答不出校名）。

        切块器不改写正文时是精确子串；否则退到尾串定位，再不行按长度外推——
        宁可多带一点后文，也不丢内容。
        """
        if not text:
            return start
        at = full_text.find(text, start)
        if at < 0:
            at = full_text.find(text)
        if at >= 0:
            return at + len(text)
        for size in (60, 40, 20):
            tail = text[-size:]
            if not tail:
                continue
            at = full_text.find(tail, start)
            if at < 0:
                at = full_text.rfind(tail)
            if at >= 0:
                return at + len(tail)
        return min(len(full_text), start + len(text))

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
            for start, end, title, _level, _path in sections:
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

        starts = [start for start, _, _, _, _ in sections]
        cursor = 0
        for chunk in chunks:
            pos = self._locate(chunk, full_text, cursor)
            cursor = max(cursor, pos)

            title = ""
            section_card = ""
            if sections:
                idx = max(bisect.bisect_right(starts, pos) - 1, 0)
                start, end, title, level, path = sections[idx]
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
                # 层级与路径：让检索侧能做"父子节"判断，也让引用面板显示所处位置。
                chunk.metadata["section_level"] = level
                chunk.metadata["section_path"] = path

            body = chunk.text or ""
            # 块的真实覆盖区间：整节补全据此取原文，块尾越过章节终点时不丢内容。
            chunk.metadata["chunk_start"] = pos
            chunk.metadata["chunk_end"] = self._locate_end(body, full_text, pos)
            # chunk 级类型标签（chunk-types 计划 M1）：纯规则、多值、入库零额外耗时。
            # 只用正文判定，不能把下面拼的【章节】/【上下文】卡片头算进去，
            # 否则每块都会因为卡片里出现政策词而被判成「依据」。
            # 注意：upload_kotaemon.py 的 sys.path 把本仓 libs 排在 editable 映射前面，
            # 入库进程实际用本文件——与 D:\项目\问答机器人 那份必须同步维护（见 AGENTS.md）。
            types = []
            table_rows = sum(1 for line in body.splitlines()
                             if line.strip().startswith("|"))
            digit_ratio = sum(c.isdigit() for c in body) / max(1, len(body))
            if table_rows >= 3 or digit_ratio >= 0.12:
                types.append("数据")
            if re.search(
                r"是指|指的是|定义为|含义是|即所谓|全称为"
                # 中文定性句式（M1 实测旧 cue 在解读型语料只有 10 个命中）：
                # 「"选科"是新高考综合改革中的核心环节」/「北京市实行 3+3 模式」
                r'|["\u201c「『][^"\u201d」』]{1,12}["\u201d」』]是'
                r"|，指(?![导定挥标向望社示])"
                r"|实行[^。]{0,10}模式",
                body,
            ):
                types.append("定义")
            if re.search(r"[〔\[（(]\s*20\d{2}\s*[〕\]）)]\s*\d+\s*号|第\s*\d+\s*号", body) or (
                re.search(r"教育部|国务院|北京市教育委员会|北京教育考试院|市教委", body[:200])
                and re.search(r"通知|办法|规定|意见|纲要|指引|实施方案|细则", body[:200])
            ):
                types.append("依据")
            # llama_index 节点 metadata 只收 str/int/float/None，list 会在建节点时
            # 抛 ValueError——所以存逗号分隔串（四个标签值都不含逗号），
            # 桥接侧 rag_bridge.py 读回时 split(",") 还原成列表。
            chunk.metadata["chunk_types"] = ",".join(types) or "其他"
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

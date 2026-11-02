import html
import logging
import re
import threading
import time
from textwrap import dedent
from typing import Any, Generator

from decouple import config
from ktem.embeddings.manager import embedding_models_manager as embeddings
from ktem.llms.manager import llms
from ktem.reasoning.prompt_optimization import (
    DecomposeQuestionPipeline,
    RewriteQuestionPipeline,
)
from ktem.reasoning.prompt_optimization.multi_query import MultiQueryPlanner
from ktem.reasoning.prompt_optimization.slots import SlotPlanner
from ktem.utils.render import Render
from ktem.utils.visualize_cited import CreateCitationVizPipeline
from plotly.io import to_json
from theflow.settings import settings as flowsettings

from kotaemon.base import (
    AIMessage,
    BaseComponent,
    Document,
    HumanMessage,
    Node,
    RetrievedDocument,
    SystemMessage,
)
from kotaemon.indices.qa.citation_qa import (
    CONTEXT_RELEVANT_WARNING_SCORE,
    DEFAULT_QA_TEXT_PROMPT,
    AnswerWithContextPipeline,
)
from kotaemon.indices.qa.citation_qa_inline import AnswerWithInlineCitation
from kotaemon.indices.qa.format_context import PrepareEvidencePipeline, format_scope_note
from kotaemon.indices.qa.utils import replace_think_tag_with_details
from kotaemon.indices.qa.verification import AnswerCitationVerifier
from kotaemon.llms import ChatLLM

from ..utils import SUPPORTED_LANGUAGE_MAP
from .base import BaseReasoning
from .coverage import (
    ABSENCE_MARKERS,
    COVERAGE_PARTIAL,
    EvidenceCoverage,
    build_absence_sentence,
    build_scope_note,
)

logger = logging.getLogger(__name__)

# 模型已经自己说了缺口时不再程序插入，避免同一句话出现两遍。
# 词表只有一处：coverage.ABSENCE_MARKERS（评测侧的行为判定也用同一张表）。
# 只看答案开头这一段：声明句是开头语，全文搜会把中间“没有相关数据”这种
# 正常结论也当成已声明，直接吃掉兜底保险。
_DECLARATION_SCAN_CHARS = 200


# ── 学科过滤：从章节标题判定学科，杜绝跨学科串料 ─────────────────────────
# 每个学科一组同义关键词（出现在章节标题里即认定该节属于此学科）。
# 只用于"丢弃明确属于别的学科"，判不准就保留（fail-open），绝不误伤。
_DISCIPLINE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "语文": ("语文", "大语文"),
    "英语": ("英语", "英文", "外语", "二外"),
    "数学": ("数学", "奥数"),
    "艺术": ("艺术",),
    "体育": ("体育",),
    "科技": ("科技",),
    "物理": ("物理",),
    "化学": ("化学",),
    "生物": ("生物",),
    "历史": ("历史",),
    "地理": ("地理",),
    "政治": ("政治", "道法", "道德与法治"),
}


def _disciplines_in(text: str) -> set[str]:
    """返回给定文本里出现的学科集合（可能为多个，如对比章节）。"""
    if not text:
        return set()
    return {
        name
        for name, kws in _DISCIPLINE_KEYWORDS.items()
        if any(kw in text for kw in kws)
    }


def _doc_discipline(doc) -> set[str]:
    """判定一条检索证据属于哪个学科：优先看章节标题 metadata，回退正文前缀。"""
    md = getattr(doc, "metadata", None) or {}
    title = md.get("section_title") or ""
    found = _disciplines_in(title)
    if found:
        return found
    # 分块正文形如 "【章节】2.11 语文资源避坑指南…"；整节文档正文首行也是标题
    return _disciplines_in((getattr(doc, "text", "") or "")[:80])



class AddQueryContextPipeline(BaseComponent):

    n_last_interactions: int = 5
    llm: ChatLLM = Node(default_callback=lambda _: llms.get_default())

    def run(self, question: str, history: list) -> Document:
        messages = [
            SystemMessage(
                content="Below is a history of the conversation so far, and a new "
                "question asked by the user that needs to be answered by searching "
                "in a knowledge base.\nYou have access to a Search index "
                "with 100's of documents.\nGenerate a search query based on the "
                "conversation and the new question.\nDo not include cited source "
                "filenames and document names e.g info.txt or doc.pdf in the search "
                "query terms.\nDo not include any text inside [] or <<>> in the "
                "search query terms.\nDo not include any special characters like "
                "'+'.\nIf the question is not in English, rewrite the query in "
                "the language used in the question.\n If the question contains enough "
                "information, return just the number 1\n If it's unnecessary to do "
                "the searching, return just the number 0."
            ),
            HumanMessage(content="How did crypto do last year?"),
            AIMessage(
                content="Summarize Cryptocurrency Market Dynamics from last year"
            ),
            HumanMessage(content="What are my health plans?"),
            AIMessage(content="Show available health plans"),
        ]
        for human, ai in history[-self.n_last_interactions :]:
            messages.append(HumanMessage(content=human))
            messages.append(AIMessage(content=ai))

        messages.append(HumanMessage(content=f"Generate search query for: {question}"))

        resp = self.llm(messages).text
        if resp == "0":
            return Document(content="")

        if resp == "1":
            return Document(content=question)

        return Document(content=resp)


class FullQAPipeline(BaseReasoning):
    """Question answering pipeline. Handle from question to answer"""

    class Config:
        allow_extra = True

    # configuration parameters
    trigger_context: int = 150
    use_rewrite: bool = False

    # 多查询检索：开关和预算都从 flowsettings 读，避免新增 Settings 键
    query_planner: MultiQueryPlanner | None = None
    use_multi_query: bool = False
    min_docs_per_subquery: int = 1
    max_total_docs: int = 12

    # 有据回答：程序校验每条结论是否锚到证据原文（开关在 flowsettings）
    answer_verifier: Any = None
    verify_answers: bool = False

    # 要素覆盖判定：问题要素是否被单条证据同时满足（full/partial/none）
    slot_planner: Any = None
    coverage_judge: Any = None
    check_slots: bool = False
    declare_absence: bool = False

    retrievers: list[BaseComponent]

    evidence_pipeline: PrepareEvidencePipeline = PrepareEvidencePipeline.withx()
    answering_pipeline: AnswerWithContextPipeline
    rewrite_pipeline: RewriteQuestionPipeline | None = None
    create_citation_viz_pipeline: CreateCitationVizPipeline = Node(
        default_callback=lambda _: CreateCitationVizPipeline(
            embedding=embeddings.get_default()
        )
    )
    add_query_context: AddQueryContextPipeline = AddQueryContextPipeline.withx()

    def _filter_cross_discipline(
        self, message: str, docs: list[RetrievedDocument]
    ) -> list[RetrievedDocument]:
        """问题点名学科时，丢弃"章节明确属于另一个学科"的证据，从源头杜绝串料。

        - 问题里没有任何学科词 → 原样返回（对比/综合类问题不受影响）。
        - 只丢"明确且完全属于另一个学科"的证据；中性章节（分龄/总论/无学科词）保留。
        - 全被丢光则回退原列表，绝不产生空证据。
        """
        if not getattr(flowsettings, "KH_DISCIPLINE_FILTER", True) or not docs:
            return docs
        asked = _disciplines_in(message)
        if not asked:
            return docs

        def keep(doc) -> bool:
            dd = _doc_discipline(doc)
            return (not dd) or bool(dd & asked)

        kept = [doc for doc in docs if keep(doc)]
        dropped = len(docs) - len(kept)
        if dropped and kept:
            print(f"[discipline] asked={asked} dropped {dropped} off-subject doc(s)")
            return kept
        return docs

    def _judge_coverage(
        self, message: str, evidence_map: dict, slots: dict | None = None
    ) -> dict:
        """问题要素 → 单条证据内联合满足 → full/partial/none。

        只做判定，不改答案：判定结果写 metadata + 日志。任何异常都只打一行
        日志并返回空结果，绝不阻断回答（与多查询/引用校验的失败策略一致）。
        ``slots`` 传入时直接用（与检索并行抽好的槽位），不再重复调 LLM。
        """
        if not self.check_slots or self.coverage_judge is None or not evidence_map:
            return {}
        # 槽位没抽出来（超时/失败/开关关闭）就当作空槽位，判定结果为 skipped。
        # 绝不在主线程里补抽一次：那只是把超时从“并行窗口”挪到“首字前”，
        # 依旧会挂住整条回答（见 _start_slot_planning 的超时说明）。
        slots = slots or {}
        try:
            verdict = self.coverage_judge(slots, evidence_map) or {}
        except Exception as exc:  # noqa: BLE001 - 判定失败必须回退原行为
            print(f"[slot] coverage judge failed, skip: {exc}")
            return {}
        logger.debug(
            "[slot] slots=%s status=%s missing=%s scope=%s",
            verdict.get("slots"),
            verdict.get("status"),
            verdict.get("missing"),
            verdict.get("usable_scope"),
        )
        return verdict

    def _start_slot_planning(self, message: str):
        """把槽位抽取放到检索的同一个时间窗里跑。

        抽取要多一次 LLM 调用，串行排队会直接加在首字延迟上（实测 +4.2s，
        超过 1.5s 预算）；而检索本身要几秒，两边并行后增量基本被吃掉。
        返回一个 ``(thread, holder)``，调用方 ``join`` 后取 ``holder["slots"]``。
        """
        if not self.check_slots or self.slot_planner is None:
            return None, {}
        holder: dict = {}

        def run() -> None:
            # 记下抽取自己的耗时：增量 = max(0, 抽取 - 检索)，没这两项就只剩
            # “整批 A/B 差”可看，而端到端时延的噪声比增量本身还大。
            started = time.time()
            try:
                holder["slots"] = self.slot_planner(message)
            except Exception as exc:  # noqa: BLE001 - 抽取失败只是不判定
                print(f"[slot] planner failed, skip: {exc}")
            finally:
                holder["duration"] = time.time() - started

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, holder

    def _declaration_for(self, verdict: dict, answer_text: str) -> str:
        """缺口语义已由模型自己表达时不重复插入，否则返回程序拼装好的声明句。"""
        if not verdict or verdict.get("status") != COVERAGE_PARTIAL:
            return ""
        if not self.declare_absence:
            return ""
        text = (answer_text or "")[:_DECLARATION_SCAN_CHARS]
        if any(marker in text for marker in ABSENCE_MARKERS):
            return ""
        return build_absence_sentence(verdict)

    def retrieve(
        self, message: str, history: list
    ) -> tuple[list[RetrievedDocument], list[Document]]:
        """Retrieve the documents based on the message"""
        # if len(message) < self.trigger_context:
        #     # prefer adding context for short user questions, avoid adding context for
        #     # long questions, as they are likely to contain enough information
        #     # plus, avoid the situation where the original message is already too long
        #     # for the model to handle
        #     query = self.add_query_context(message, history).content
        # else:
        #     query = message
        # print(f"Rewritten query: {query}")
        query = None
        if not query:
            # TODO: previously return [], [] because we think this message as something
            # like "Hello", "I need help"...
            query = message

        docs, doc_ids = [], []
        plot_docs = []

        for idx, retriever in enumerate(self.retrievers):
            retriever_node = self._prepare_child(retriever, f"retriever_{idx}")
            retriever_docs = retriever_node(text=query)

            retriever_docs_text = []
            retriever_docs_plot = []

            for doc in retriever_docs:
                if doc.metadata.get("type", "") == "plot":
                    retriever_docs_plot.append(doc)
                else:
                    retriever_docs_text.append(doc)

            for doc in retriever_docs_text:
                if doc.doc_id not in doc_ids:
                    docs.append(doc)
                    doc_ids.append(doc.doc_id)

            plot_docs.extend(retriever_docs_plot)

        docs = self._filter_cross_discipline(message, docs)
        info = [
            Document(
                channel="info",
                content=Render.collapsible_with_header(doc, open_collapsible=True),
            )
            for doc in docs
        ] + [
            Document(
                channel="plot",
                content=doc.metadata.get("data", ""),
            )
            for doc in plot_docs
        ]

        return docs, info

    def retrieve_multi(
        self, message: str, history: list
    ) -> tuple[list[RetrievedDocument], list[Document]]:
        """多查询检索：原问题 + LLM 子查询，合并去重后返回一份 docs。

        与 ``retrieve`` 的区别只在“检索哪些 query、怎么合并”；
        返回结构、info 通道、后续 evidence/citation 完全一致。
        """
        queries = [message]
        if self.query_planner is not None:
            planned = self.query_planner(message)
            if planned:
                queries = planned
        if queries and queries[0] != message:
            queries = [message] + [q for q in queries if q != message]

        retriever_nodes = [
            self._prepare_child(retriever, f"retriever_{idx}")
            for idx, retriever in enumerate(self.retrievers)
        ]

        per_query: dict[str, list[RetrievedDocument]] = {}
        plot_docs: list[Document] = []
        for query in queries:
            query_docs: list[RetrievedDocument] = []
            seen_ids = set()
            for node in retriever_nodes:
                for doc in node(text=query):
                    if doc.metadata.get("type", "") == "plot":
                        plot_docs.append(doc)
                        continue
                    if doc.doc_id in seen_ids:
                        continue
                    seen_ids.add(doc.doc_id)
                    query_docs.append(doc)
            per_query[query] = query_docs

        # 跨 query 用 RRF 融合；同一 query 内按 retriever 顺序排名。
        rrf: dict[str, dict] = {}
        for query in queries:
            for rank, doc in enumerate(per_query.get(query, []), start=1):
                entry = rrf.setdefault(
                    doc.doc_id, {"doc": doc, "score": 0.0, "queries": set()}
                )
                entry["score"] += 1.0 / (60 + rank)
                entry["queries"].add(query)

        budget = max(1, self.max_total_docs)
        selected_ids: list[str] = []
        selected_set: set[str] = set()
        selected_files: set[str] = set()

        def take(doc) -> bool:
            if doc.doc_id in selected_set or len(selected_ids) >= budget:
                return False
            selected_set.add(doc.doc_id)
            selected_ids.append(doc.doc_id)
            selected_files.add((doc.metadata or {}).get("file_name", ""))
            return True

        # 原问题结果优先，保证上下文截断时主查询不被挤掉。
        for doc in per_query.get(queries[0], [])[:budget]:
            take(doc)

        # 每个子查询至少保留 min_docs_per_subquery 条，并优先选“还没出现过的文件”，
        # 解决“三科里只召回了语文和数学”这种覆盖偏差。
        missing_queries = []
        for query in queries[1:]:
            picked = 0
            quota = max(1, self.min_docs_per_subquery)
            for doc in per_query.get(query, []):
                if picked >= quota:
                    break
                file_name = (doc.metadata or {}).get("file_name", "")
                if file_name in selected_files:
                    continue
                if take(doc):
                    picked += 1
            # 第二轮：如果所有候选文件都已经被别的子查询占了，就按原顺序补足配额
            if picked < quota:
                for doc in per_query.get(query, []):
                    if picked >= quota:
                        break
                    if take(doc):
                        picked += 1
            if picked == 0:
                missing_queries.append(query)

        # 剩余名额按 RRF 分数补满。
        for entry in sorted(rrf.values(), key=lambda item: item["score"], reverse=True):
            take(entry["doc"])

        docs = [rrf[doc_id]["doc"] for doc_id in selected_ids]
        docs = self._filter_cross_discipline(message, docs)
        info = [
            Document(
                channel="info",
                content=Render.collapsible_with_header(doc, open_collapsible=True),
            )
            for doc in docs
        ] + [
            Document(channel="plot", content=doc.metadata.get("data", ""))
            for doc in plot_docs
        ]

        print(f"[multi-query] queries={queries}")
        print(f"[multi-query] selected={len(docs)} missing={missing_queries}")
        return docs, info

    def prepare_mindmap(self, answer) -> Document | None:
        mindmap = answer.metadata["mindmap"]
        if mindmap:
            mindmap_text = mindmap.text
            mindmap_svg = dedent(
                """
                <div class="markmap">
                <script type="text/template">
                ---
                markmap:
                    colorFreezeLevel: 2
                    activeNode:
                        placement: center
                    initialExpandLevel: 4
                    maxWidth: 200
                ---
                {}
                </script>
                </div>
                """
            ).format(mindmap_text)

            mindmap_content = Document(
                channel="info",
                content=Render.collapsible(
                    header="""
                    <i>Mindmap</i>
                    <a href="#" id='mindmap-toggle'>
                        [Expand]</a>
                    <a href="#" id='mindmap-export'>
                        [Export]</a>""",
                    content=mindmap_svg,
                    open=True,
                ),
            )
        else:
            mindmap_content = None

        return mindmap_content

    def prepare_citation_viz(self, answer, question, docs) -> Document | None:
        doc_texts = [doc.text for doc in docs]
        citation_plot = None
        plot_content = None

        if answer.metadata["citation_viz"] and len(docs) > 1:
            try:
                citation_plot = self.create_citation_viz_pipeline(doc_texts, question)
            except Exception as e:
                print("Failed to create citation plot:", e)

            if citation_plot:
                plot = to_json(citation_plot)
                plot_content = Document(channel="plot", content=plot)

        return plot_content

    @staticmethod
    def _verification_html(stats: dict) -> str:
        if not stats or stats.get("skipped"):
            return ""
        total = stats.get("total_claims", 0)
        verified = stats.get("verified_claims", 0)
        rate = stats.get("verified_rate")
        method = stats.get("verification_method", "deterministic")
        method_label = "n-gram 覆盖率" if method == "deterministic" else "结论抽取"
        lines = [f"<h5><b>引用校验</b>（{method_label}）</h5>"]
        if total:
            lines.append(f"<p>{verified}/{total} 条结论能在证据原文中对应（{rate:.0%}）。</p>")
        else:
            lines.append("<p>没有可校验的结论。</p>")
        unverified = stats.get("unverified") or []
        if unverified:
            lines.append("<p>未在证据中找到对应表述：</p><ul>")
            for claim in unverified[:5]:
                lines.append(f"<li>{claim}</li>")
            lines.append("</ul>")
        return "".join(lines)

    @staticmethod
    def _evidence_index_html(answer_text: str, evidence_map: dict) -> str:
        """把"发给模型的全部证据块"原样列进 Info 面板，每块带 [E#] 编号。

        存在理由（失效模式 M5）：`prepare_citations` 靠"答案句子 ↔ 原文句子"
        匹配来决定哪块证据进面板。模型只要改写过句子就匹配不上，这块证据会被
        归进 not_detected 组：面板上看不到它，正文却仍挂着 [E2]，用户根本无法
        核对，只能怀疑是编的（2026-11 第一版三个错答里，第一个问题就是这么来的）。

        这里不做任何文本匹配：`evidence_map` 是 PrepareEvidencePipeline 生成的
        权威清单，模型看到过几块就列几块。匹配结果只用来**标注**正文有没有引用，
        不再决定"是否显示"。
        """
        if not evidence_map or not getattr(
            flowsettings, "KH_EVIDENCE_INDEX", True
        ):
            return ""

        def _order(tag: str) -> int:
            tail = tag[1:] if tag[:1] in "Ee" else tag
            return int(tail) if tail.isdigit() else 0

        tags = sorted(evidence_map, key=_order)
        cited = {f"E{n}" for n in re.findall(r"\[E(\d+)\]", answer_text or "")}
        known = set(tags)
        missing = sorted(cited - known, key=lambda t: int(t[1:]))
        hit = len(cited & known)

        # 时长后缀是给课程用的元信息，面板上占位置，去掉再看更清楚
        def _title(item: dict) -> str:
            raw = (item.get("section_title") or "").strip()
            return re.sub(r"\s*[（(]视频[^）)]*[）)]\s*$", "", raw)

        parts = [
            f"<h5><b>证据清单</b>（共 {len(tags)} 块，本次回答引用 {hit} 块）</h5>"
            "<p>正文里的 <b>[E#]</b> 与下面编号一一对应。"
            "本清单不依赖句子匹配，模型看过几块就列几块，因此不会漏块。</p>"
        ]
        if missing:
            parts.append(
                "<p><b>注意：</b>正文引用了不存在的证据编号 "
                f"{'、'.join('[' + t + ']' for t in missing)}，"
                "该处内容没有对应的召回证据，请重点核对。</p>"
            )
        if tags and not hit:
            parts.append(
                "<p><b>注意：</b>正文没有标注任何 [E#]，无法判断哪句话来自哪块证据。</p>"
            )

        parts.append('<div style="display:flex;flex-direction:column;gap:6px;">')
        for tag in tags:
            item = evidence_map.get(tag) or {}
            file_name = html.escape(str(item.get("file_name") or "-"))
            title = html.escape(_title(item))
            body = (item.get("text") or "").strip()
            if len(body) > 260:
                body = body[:260] + "…"
            mark = (
                '<span style="background:#e8f5e9;color:#1b5e20;border-radius:4px;'
                'padding:0 4px;">已引用</span>'
                if tag in cited
                else '<span style="color:#8a8a8a;">未引用</span>'
            )
            head = f"<b>[{tag}]</b> {mark}　{file_name}"
            if title:
                head += f"　›　{title}"
            parts.append(
                '<div style="border-left:3px solid #d0d0d0;padding:2px 0 2px 8px;">'
                f'<div style="font-size:0.92em;">{head}</div>'
                f'<div style="color:#555;font-size:0.86em;line-height:1.45;">'
                f"{html.escape(body)}</div></div>"
            )
        parts.append("</div>")
        return "".join(parts)

    def show_citations_and_addons(self, answer, docs, question):
        # show the evidence
        with_citation, without_citation = self.answering_pipeline.prepare_citations(
            answer, docs
        )
        mindmap_output = self.prepare_mindmap(answer)
        citation_plot_output = self.prepare_citation_viz(answer, question, docs)
        # 证据清单先算好：句子匹配失败时（with_citation 全空）也要照常显示，
        # 否则正好落在"正文挂了 [E2]、面板什么都没有"这个最需要它的场景外。
        evidence_index = self._evidence_index_html(
            answer.text or "", answer.metadata.get("evidence_map", {}) or {}
        )

        if not with_citation and not without_citation:
            yield Document(channel="info", content="<h5><b>No evidence found.</b></h5>")
            if evidence_index:
                yield Document(channel="info", content=evidence_index)
        else:
            # clear the Info panel
            max_llm_rerank_score = max(
                doc.metadata.get("llm_trulens_score", 0.0) for doc in docs
            )
            has_llm_score = any("llm_trulens_score" in doc.metadata for doc in docs)
            # clear previous info
            yield Document(channel="info", content=None)

            # yield mindmap output
            if mindmap_output:
                yield mindmap_output

            # yield citation plot output
            if citation_plot_output:
                yield citation_plot_output

            # yield warning message
            if has_llm_score and max_llm_rerank_score < CONTEXT_RELEVANT_WARNING_SCORE:
                yield Document(
                    channel="info",
                    content=(
                        "<h5>WARNING! Context relevance score is low. "
                        "Double check the model answer for correctness.</h5>"
                    ),
                )

            # show QA score
            qa_score = (
                round(answer.metadata["qa_score"], 2)
                if answer.metadata.get("qa_score")
                else None
            )
            if qa_score:
                yield Document(
                    channel="info",
                    content=f"<h5>Answer confidence: {qa_score}</h5>",
                )

            yield from with_citation
            if without_citation:
                yield from without_citation

            # 证据清单：不依赖句子匹配，保证正文 [E#] 一定有对应卡片（治 M5）
            if evidence_index:
                yield Document(channel="info", content=evidence_index)

            # 有据回答：程序校验每条结论是否真的锚到证据原文
            if self.verify_answers and self.answer_verifier is not None:
                evidence_map = answer.metadata.get("evidence_map", {})
                stats = self.answer_verifier(answer.text or "", evidence_map)
                yield Document(
                    channel="info",
                    content=self._verification_html(stats),
                )

    async def ainvoke(  # type: ignore
        self, message: str, conv_id: str, history: list, **kwargs  # type: ignore
    ) -> Document:  # type: ignore
        raise NotImplementedError

    def stream(  # type: ignore
        self, message: str, conv_id: str, history: list, **kwargs  # type: ignore
    ) -> Generator[Document, None, Document]:
        if self.use_rewrite and self.rewrite_pipeline:
            print("Chosen rewrite pipeline", self.rewrite_pipeline)
            message = self.rewrite_pipeline(question=message).text
            print("Rewrite result", message)

        print(f"Retrievers {self.retrievers}")
        # 槽位抽取与检索并行：见 _start_slot_planning 里的时延说明
        slot_thread, slot_holder = self._start_slot_planning(message)
        search_started = time.time()
        # should populate the context
        if self.use_multi_query and self.query_planner is not None:
            docs, infos = self.retrieve_multi(message, history)
        else:
            docs, infos = self.retrieve(message, history)
        # 检索耗时要在 join 之前取：join 之后取会把“等槽位”的时间也算进检索。
        search_cost = time.time() - search_started
        print(f"Got {len(docs)} retrieved documents")
        yield from infos

        evidence_doc = self.evidence_pipeline(docs)
        evidence_mode, evidence, images = evidence_doc.content
        evidence_map = (evidence_doc.metadata or {}).get("evidence_map", {})

        # 要素覆盖判定：问题要素是否被单条证据同时满足。
        # partial 时在证据头部注入范围说明，让模型自己把“资料里没有专门的 X”说出来。
        # join 必须带超时：LLM 端点半开/限流不返时，无超时的 join 会把整条回答
        # （首字、检索结果）一起挂住，而 R12 是“检索完就开始生成”。
        slots: dict = {}
        if slot_thread is not None:
            slot_thread.join(timeout=float(getattr(flowsettings, "KH_SLOT_TIMEOUT", 6)))
            if slot_thread.is_alive():
                print("[slot] planner timeout, skip coverage judge")
            slots = slot_holder.get("slots") or {}
            plan_cost = float(slot_holder.get("duration") or 0.0)
            print(
                f"[slot] plan {plan_cost:.1f}s / search {search_cost:.1f}s"
                f" / net {max(0.0, plan_cost - search_cost):.1f}s"
            )
        verdict = self._judge_coverage(message, evidence_map, slots)
        if (
            verdict.get("status") == COVERAGE_PARTIAL
            and self.declare_absence
            and evidence
        ):
            scope_note = build_scope_note(verdict)
            if scope_note:
                evidence = f"{format_scope_note(scope_note)}{evidence}"

        def generate_relevant_scores():
            nonlocal docs
            docs = self.retrievers[0].generate_relevant_scores(message, docs)

        # generate relevant score using
        if evidence and self.retrievers:
            scoring_thread = threading.Thread(target=generate_relevant_scores)
            scoring_thread.start()
        else:
            scoring_thread = None

        answer = yield from self.answering_pipeline.stream(
            question=message,
            history=history,
            evidence=evidence,
            evidence_mode=evidence_mode,
            images=images,
            conv_id=conv_id,
            evidence_map=evidence_map,
            **kwargs,
        )

        # 缺口声明兜底：模型没自己说，就由程序加在答案最前面。
        # 必须在 replace_think_tag 和引用校验之前拼，保证界面、校验、报告看到同一份文本。
        streamed_text = answer.text or ""
        declaration = self._declaration_for(verdict, streamed_text)
        if declaration:
            answer.text = f"{declaration}\n\n{streamed_text}"
        if answer.metadata is None:
            answer.metadata = {}
        answer.metadata["coverage"] = verdict or {}
        answer.metadata["absence_declared"] = bool(declaration)

        # check <think> tag from reasoning models
        processed_answer = replace_think_tag_with_details(answer.text)
        if processed_answer != streamed_text:
            # clear the chat message and render again
            yield Document(channel="chat", content=None)
            yield Document(channel="chat", content=processed_answer)

        # show the evidence
        if scoring_thread:
            scoring_thread.join()

        yield from self.show_citations_and_addons(answer, docs, message)

        return answer

    @classmethod
    def prepare_pipeline_instance(cls, settings, retrievers):
        return cls(
            retrievers=retrievers,
            rewrite_pipeline=None,
        )

    @classmethod
    def get_pipeline(cls, settings, states, retrievers):
        """Get the reasoning pipeline

        Args:
            settings: the settings for the pipeline
            retrievers: the retrievers to use
        """
        max_context_length_setting = settings.get("reasoning.max_context_length", 32000)

        pipeline = cls.prepare_pipeline_instance(settings, retrievers)

        prefix = f"reasoning.options.{cls.get_info()['id']}"
        llm_name = settings.get(f"{prefix}.llm", None)
        llm = llms.get(llm_name, llms.get_default())

        # 多查询检索：机制在 reasoning 层，LLM 复用回答模型；开关走 flowsettings
        use_multi_query = getattr(flowsettings, "KH_MULTI_QUERY", True)
        pipeline.use_multi_query = use_multi_query
        pipeline.max_total_docs = int(getattr(flowsettings, "KH_MAX_TOTAL_DOCS", 12))
        pipeline.min_docs_per_subquery = int(
            getattr(flowsettings, "KH_MIN_DOCS_PER_SUBQUERY", 1)
        )
        planner = MultiQueryPlanner(
            enabled=use_multi_query,
            max_sub_queries=int(getattr(flowsettings, "KH_MAX_SUB_QUERIES", 3)),
        )
        planner.llm = llm
        pipeline.query_planner = planner

        # 有据回答：提示模型把结论锚到 [E#]，并准备校验器
        verify_answers = getattr(flowsettings, "KH_ANSWER_VERIFY", True)
        pipeline.verify_answers = verify_answers
        verifier = AnswerCitationVerifier(enabled=verify_answers)
        verifier.llm = llm
        pipeline.answer_verifier = verifier

        # 要素覆盖：问题要素 → 单条证据内联合满足 → full/partial/none
        check_slots = bool(getattr(flowsettings, "KH_SLOT_CHECK", True))
        slot_planner = SlotPlanner(
            enabled=check_slots,
            use_llm=bool(getattr(flowsettings, "KH_SLOT_USE_LLM", True)),
            max_items=int(getattr(flowsettings, "KH_SLOT_MAX_SUBJECTS", 3)),
        )
        slot_planner.llm = llm
        pipeline.slot_planner = slot_planner
        pipeline.coverage_judge = EvidenceCoverage(
            enabled=check_slots,
            gram_match=float(getattr(flowsettings, "KH_SLOT_GRAM_MATCH", 0.5)),
        )
        pipeline.check_slots = check_slots
        pipeline.declare_absence = bool(
            getattr(flowsettings, "KH_ABSENCE_DECLARE", True)
        )

        # prepare evidence pipeline configuration
        evidence_pipeline = pipeline.evidence_pipeline
        evidence_pipeline.max_context_length = max_context_length_setting

        # answering pipeline configuration
        use_inline_citation = settings[f"{prefix}.highlight_citation"] == "inline"

        if use_inline_citation:
            answer_pipeline = pipeline.answering_pipeline = AnswerWithInlineCitation()
        else:
            answer_pipeline = pipeline.answering_pipeline = AnswerWithContextPipeline()

        answer_pipeline.llm = llm
        answer_pipeline.citation_pipeline.llm = llm
        answer_pipeline.n_last_interactions = settings[f"{prefix}.n_last_interactions"]
        answer_pipeline.enable_citation = (
            settings[f"{prefix}.highlight_citation"] != "off"
        )
        answer_pipeline.enable_mindmap = settings[f"{prefix}.create_mindmap"]
        answer_pipeline.enable_citation_viz = settings[f"{prefix}.create_citation_viz"]
        answer_pipeline.use_multimodal = settings[f"{prefix}.use_multimodal"]
        answer_pipeline.system_prompt = settings[f"{prefix}.system_prompt"]
        answer_pipeline.qa_template = settings[f"{prefix}.qa_prompt"]
        answer_pipeline.lang = SUPPORTED_LANGUAGE_MAP.get(
            settings["reasoning.lang"], "English"
        )
        answer_pipeline.strict_grounding = verify_answers

        pipeline.add_query_context.llm = llm
        pipeline.add_query_context.n_last_interactions = settings[
            f"{prefix}.n_last_interactions"
        ]

        pipeline.trigger_context = settings[f"{prefix}.trigger_context"]
        pipeline.use_rewrite = states.get("app", {}).get("regen", False)
        if pipeline.rewrite_pipeline:
            pipeline.rewrite_pipeline.llm = llm
            pipeline.rewrite_pipeline.lang = SUPPORTED_LANGUAGE_MAP.get(
                settings["reasoning.lang"], "English"
            )
        return pipeline

    @classmethod
    def get_user_settings(cls) -> dict:
        from ktem.llms.manager import llms

        llm = ""
        choices = [("(default)", "")]
        try:
            choices += [(_, _) for _ in llms.options().keys()]
        except Exception as e:
            logger.exception(f"Failed to get LLM options: {e}")

        return {
            "llm": {
                "name": "Language model",
                "value": llm,
                "component": "dropdown",
                "choices": choices,
                "special_type": "llm",
                "info": (
                    "The language model to use for generating the answer. If None, "
                    "the application default language model will be used."
                ),
            },
            "highlight_citation": {
                "name": "Citation style",
                "value": (
                    "highlight"
                    if not config("USE_LOW_LLM_REQUESTS", default=False, cast=bool)
                    else "off"
                ),
                "component": "radio",
                "choices": [
                    ("citation: highlight", "highlight"),
                    ("citation: inline", "inline"),
                    ("no citation", "off"),
                ],
            },
            "create_mindmap": {
                "name": "Create Mindmap",
                "value": False,
                "component": "checkbox",
            },
            "create_citation_viz": {
                "name": "Create Embeddings Visualization",
                "value": False,
                "component": "checkbox",
            },
            "use_multimodal": {
                "name": "Use Multimodal Input",
                "value": False,
                "component": "checkbox",
            },
            "system_prompt": {
                "name": "System Prompt",
                "value": ("This is a question answering system."),
            },
            "qa_prompt": {
                "name": "QA Prompt (contains {context}, {question}, {lang})",
                "value": DEFAULT_QA_TEXT_PROMPT,
            },
            "n_last_interactions": {
                "name": "Number of interactions to include",
                "value": 5,
                "component": "number",
                "info": "The maximum number of chat interactions to include in the LLM",
            },
            "trigger_context": {
                "name": "Maximum message length for context rewriting",
                "value": 150,
                "component": "number",
                "info": (
                    "The maximum length of the message to trigger context addition. "
                    "Exceeding this length, the message will be used as is."
                ),
            },
        }

    @classmethod
    def get_info(cls) -> dict:
        return {
            "id": "simple",
            "name": "Simple QA",
            "description": (
                "Simple RAG-based question answering pipeline. This pipeline can "
                "perform both keyword search and similarity search to retrieve the "
                "context. After that it includes that context to generate the answer."
            ),
        }


class FullDecomposeQAPipeline(FullQAPipeline):
    def answer_sub_questions(
        self, messages: list, conv_id: str, history: list, **kwargs
    ):
        output_str = ""
        for idx, message in enumerate(messages):
            yield Document(
                channel="chat",
                content=f"<br><b>Sub-question {idx + 1}</b>"
                f"<br>{message}<br><b>Answer</b><br>",
            )
            # should populate the context
            docs, infos = self.retrieve(message, history)
            print(f"Got {len(docs)} retrieved documents")

            yield from infos

            evidence_mode, evidence, images = self.evidence_pipeline(docs).content
            answer = yield from self.answering_pipeline.stream(
                question=message,
                history=history,
                evidence=evidence,
                evidence_mode=evidence_mode,
                images=images,
                conv_id=conv_id,
                **kwargs,
            )

            output_str += (
                f"Sub-question {idx + 1}-th: '{message}'\nAnswer: '{answer.text}'\n\n"
            )

        return output_str

    def stream(  # type: ignore
        self, message: str, conv_id: str, history: list, **kwargs  # type: ignore
    ) -> Generator[Document, None, Document]:
        sub_question_answer_output = ""
        if self.rewrite_pipeline:
            print("Chosen rewrite pipeline", self.rewrite_pipeline)
            result = self.rewrite_pipeline(question=message)
            print("Rewrite result", result)
            if isinstance(result, Document):
                message = result.text
            elif (
                isinstance(result, list)
                and len(result) > 0
                and isinstance(result[0], Document)
            ):
                yield Document(
                    channel="chat",
                    content="<h4>Sub questions and their answers</h4>",
                )
                sub_question_answer_output = yield from self.answer_sub_questions(
                    [r.text for r in result], conv_id, history, **kwargs
                )

        yield Document(
            channel="chat",
            content=f"<h4>Main question</h4>{message}<br><b>Answer</b><br>",
        )

        # should populate the context
        docs, infos = self.retrieve(message, history)
        print(f"Got {len(docs)} retrieved documents")
        yield from infos

        evidence_mode, evidence, images = self.evidence_pipeline(docs).content
        answer = yield from self.answering_pipeline.stream(
            question=message,
            history=history,
            evidence=evidence + "\n" + sub_question_answer_output,
            evidence_mode=evidence_mode,
            images=images,
            conv_id=conv_id,
            **kwargs,
        )

        # show the evidence
        with_citation, without_citation = self.answering_pipeline.prepare_citations(
            answer, docs
        )
        if not with_citation and not without_citation:
            yield Document(channel="info", content="<h5><b>No evidence found.</b></h5>")
        else:
            yield Document(channel="info", content=None)
            yield from with_citation
            yield from without_citation

        return answer

    @classmethod
    def get_user_settings(cls) -> dict:
        user_settings = super().get_user_settings()
        user_settings["decompose_prompt"] = {
            "name": "Decompose Prompt",
            "value": DecomposeQuestionPipeline.DECOMPOSE_SYSTEM_PROMPT_TEMPLATE,
        }
        return user_settings

    @classmethod
    def prepare_pipeline_instance(cls, settings, retrievers):
        prefix = f"reasoning.options.{cls.get_info()['id']}"
        pipeline = cls(
            retrievers=retrievers,
            rewrite_pipeline=DecomposeQuestionPipeline(
                prompt_template=settings.get(f"{prefix}.decompose_prompt")
            ),
        )
        return pipeline

    @classmethod
    def get_info(cls) -> dict:
        return {
            "id": "complex",
            "name": "Complex QA",
            "description": (
                "Use multi-step reasoning to decompose a complex question into "
                "multiple sub-questions. This pipeline can "
                "perform both keyword search and similarity search to retrieve the "
                "context. After that it includes that context to generate the answer."
            ),
        }

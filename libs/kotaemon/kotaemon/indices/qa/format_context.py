import html
import re
from functools import partial

import tiktoken
from theflow.settings import settings as flowsettings

from kotaemon.base import BaseComponent, Document, RetrievedDocument
from kotaemon.indices.splitters import TokenSplitter

EVIDENCE_MODE_TEXT = 0
EVIDENCE_MODE_TABLE = 1
EVIDENCE_MODE_CHATBOT = 2
EVIDENCE_MODE_FIGURE = 3


class PrepareEvidencePipeline(BaseComponent):
    """Prepare the evidence text from the list of retrieved documents

    This step usually happens after `DocumentRetrievalPipeline`.

    Args:
        trim_func: a callback function or a BaseComponent, that splits a large
            chunk of text into smaller ones. The first one will be retained.
    """

    max_context_length: int = 32000
    trim_func: TokenSplitter | None = None

    def run(self, docs: list[RetrievedDocument]) -> Document:
        evidence = ""
        images = []
        table_found = 0
        evidence_modes = []
        evidence_map: dict[str, dict] = {}
        seen_content: set[str] = set()
        eid = 0

        def add_block(text: str, doc, source: str, kind: str) -> bool:
            """Append one evidence block with a stable [E#] id; skip exact duplicates."""
            nonlocal evidence, eid
            text = (text or "").replace("\n", " ").strip()
            if not text or text in seen_content:
                return False
            seen_content.add(text)
            eid += 1
            tag = f"E{eid}"
            # 章节标题进块头：模型据此判断"这块证据属于哪一节"，
            # 是"问题主体 vs 证据主体"对齐判定的唯一依据（见 reasoning/coverage.py）。
            # 转写稿没有分节标题时留空，块头回落成原来的格式。
            # 开关：这块头会改变发给模型的 prompt，出问题时能单独关掉（与 R12 对齐）。
            section_title = (doc.metadata or {}).get("section_title", "") or ""
            show_section = bool(section_title) and bool(
                getattr(flowsettings, "KH_EVIDENCE_SECTION_HEADER", True)
            )
            evidence_map[tag] = {
                "doc_id": doc.doc_id,
                "file_name": doc.metadata.get("file_name", ""),
                "text": text,
                "section_title": section_title,
            }
            header = f"[{tag}] {kind}"
            if show_section:
                header += f"｜章节：{section_title}"
            evidence += f"<br><b>{header} from {source}: </b> {text} \n<br>"
            return True

        evidence_trim_func = (
            self.trim_func
            if self.trim_func
            else TokenSplitter(
                chunk_size=self.max_context_length,
                chunk_overlap=0,
                separator=" ",
                tokenizer=partial(
                    tiktoken.encoding_for_model("gpt-3.5-turbo").encode,
                    allowed_special=set(),
                    disallowed_special="all",
                ),
            )
        )

        for _, retrieved_item in enumerate(docs):
            retrieved_content = ""
            page = retrieved_item.metadata.get("page_label", None)
            source = filename = retrieved_item.metadata.get("file_name", "-")
            if page:
                source += f" (Page {page})"
            if retrieved_item.metadata.get("type", "") == "table":
                evidence_modes.append(EVIDENCE_MODE_TABLE)
                if table_found < 5:
                    retrieved_content = retrieved_item.metadata.get(
                        "table_origin", retrieved_item.text
                    )
                    if add_block(retrieved_content, retrieved_item, source, "Table"):
                        table_found += 1
            elif retrieved_item.metadata.get("type", "") == "chatbot":
                evidence_modes.append(EVIDENCE_MODE_CHATBOT)
                retrieved_content = retrieved_item.metadata["window"]
                add_block(
                    retrieved_content,
                    retrieved_item,
                    f"{filename} (Row {page})",
                    "Chatbot scenario",
                )
            elif retrieved_item.metadata.get("type", "") == "image":
                evidence_modes.append(EVIDENCE_MODE_FIGURE)
                retrieved_content = retrieved_item.metadata.get("image_origin", "")
                retrieved_caption = html.escape(retrieved_item.get_content())
                evidence += (
                    f"<br><b>Figure from {source}</b>\n"
                    + "<img width='85%' src='<src>' "
                    + f"alt='{retrieved_caption}'/>"
                    + "\n<br>"
                )
                images.append(retrieved_content)
            else:
                if "window" in retrieved_item.metadata:
                    retrieved_content = retrieved_item.metadata["window"]
                else:
                    retrieved_content = retrieved_item.text
                add_block(retrieved_content, retrieved_item, source, "Content")

        # resolve evidence mode
        evidence_mode = EVIDENCE_MODE_TEXT
        if EVIDENCE_MODE_FIGURE in evidence_modes:
            evidence_mode = EVIDENCE_MODE_FIGURE
        elif EVIDENCE_MODE_TABLE in evidence_modes:
            evidence_mode = EVIDENCE_MODE_TABLE

        # trim context by trim_len
        print("len (original)", len(evidence))
        if evidence:
            texts = evidence_trim_func([Document(text=evidence)])
            evidence = texts[0].text
            print("len (trimmed)", len(evidence))
            # 截断后把证据映射收窄到仍可见的 [E#]，否则引用校验会拿不存在的证据
            visible = {f"E{n}" for n in re.findall(r"\[E(\d+)\]", evidence)}
            evidence_map = {
                tag: value for tag, value in evidence_map.items() if tag in visible
            }

        # 范围说明必须放在截断之后：它是程序生成的约束，不能被 trim 掉。
        # 注入由调用方（reasoning/simple.py）负责，这里只留组件本身一个出口，
        # 避免两处各注入一次导致重复。
        return Document(
            content=(evidence_mode, evidence, images),
            metadata={"evidence_map": evidence_map},
        )


def format_scope_note(note: str) -> str:
    """把“证据只覆盖了一部分”的范围说明渲染成与证据块同构的头部。

    渲染成同样的 ``<br><b>…</b>`` 形式，模型不会把它当成一条 [E#] 证据，
    人看界面也能一眼分清哪句是程序说的、哪句是资料原文。
    空说明返回空串，不改变任何既有格式。
    """
    text = (note or "").strip()
    if not text:
        return ""
    return f"<br><b>{html.escape(text)}</b><br>"


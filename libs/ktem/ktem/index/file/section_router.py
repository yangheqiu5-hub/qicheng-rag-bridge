"""章节级候选定位（节级路由）。

为什么需要它：现有检索按 512-token 切块做向量召回，一个问题的答案往往集中在
某一节里，但"表达能力不好怎么办"这类口语提问会被听力/阅读/写作等相邻章节的
分块稀释——目标节的正文甚至进不了 top-k。离线验证（eval/_route_probe.py）
显示：在**同一份文档内部**按「章节全文向量余弦 + IDF 加权 2-gram」逐节打分，
28 条题能选对 26 条；而跨文档选文件只有 0.688，所以这里**不做文档级路由**，
只对已经检索到的文件做节级定位。

安全阀：只有 best 分数过 MIN、与第二名差距过 MARGIN、正文不超长时才补一节；
任何一条不满足就完全不干预（fail-open），等价于原来的检索行为。
"""

from __future__ import annotations

import math
import threading
from collections import Counter
from dataclasses import dataclass, field

from kotaemon.base import RetrievedDocument
from sqlalchemy import select
from sqlalchemy.orm import Session
from theflow.settings import settings

from ktem.db.models import engine

from .pipelines import _title_grams


@dataclass
class _FileSections:
    """一份文件的章节清单：原文、归一化向量、按文件内章节统计的 IDF。"""

    ids_key: tuple[str, ...]
    texts: list[str] = field(default_factory=list)
    vectors: list = field(default_factory=list)
    idf: dict[str, float] = field(default_factory=dict)
    metas: list[dict] = field(default_factory=list)
    gram_sets: list[set[str]] = field(default_factory=list)


class SectionRouter:
    """给检索到的文件里的每一节打分，选出最确定的一节整节补进证据。"""

    def __init__(self, embedding, doc_store, index_model):
        self._embedding = embedding
        self._ds = doc_store
        self._Index = index_model
        self._cache: dict[str, _FileSections] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 内部
    def _embed(self, texts: list[str]) -> list:
        if not texts:
            return []
        vectors = []
        for doc in self._embedding(texts):
            vector = doc.embedding
            norm = float(sum(v * v for v in vector) ** 0.5) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors

    def _section_ids(self, file_id: str) -> list[str]:
        with Session(engine) as session:
            stmt = select(self._Index.target_id).where(
                self._Index.relation_type == "section",
                self._Index.source_id == file_id,
            )
            return [_[0] for _ in session.execute(stmt)]

    def _load(self, file_id: str) -> _FileSections | None:
        ids = self._section_ids(file_id)
        if not ids:
            return None
        ids_key = tuple(sorted(ids))
        with self._lock:
            cached = self._cache.get(file_id)
            if cached is not None and cached.ids_key == ids_key:
                return cached

        try:
            docs = self._ds.get(ids)
        except Exception as exc:  # noqa: BLE001 - 取不到就放弃，不影响检索
            print(f"[route] docstore fetch failed for {file_id}: {exc}")
            return None

        # docstore 不保证返回顺序，按 section_start 排序保证结果可复现
        docs = sorted(
            docs,
            key=lambda d: (d.metadata or {}).get("section_start", 0),
        )
        texts, metas, vectors = [], [], []
        for doc in docs:
            md = dict(doc.metadata or {})
            text = (doc.text or "").strip()
            if not text or not md.get("section_title"):
                continue
            texts.append(text)
            metas.append(md)
            # 路由向量与离线验证口径一致：路径 + 正文前 300 字。
            # 用整节正文会把长节稀释、把短节拉平，实测区分度反而下降。
            vectors.append(f"{md.get('section_path', '')}\n{text[:300]}")
        if not texts:
            return None

        vectors = self._embed(vectors)
        gram_sets = [_title_grams(t) for t in texts]
        df: Counter[str] = Counter()
        for grams in gram_sets:
            df.update(grams)
        total = len(texts)
        idf = {g: math.log((total + 1) / (c + 1)) for g, c in df.items()}

        entry = _FileSections(
            ids_key=ids_key,
            texts=texts,
            vectors=vectors,
            idf=idf,
            metas=metas,
            gram_sets=gram_sets,
        )
        with self._lock:
            self._cache[file_id] = entry
        return entry

    @staticmethod
    def _weighted_coverage(
        query_grams: set[str], doc_grams: set[str], idf: dict[str, float]
    ) -> float:
        """query 的 2-gram 有多少权重被该节覆盖（0~1）。

        与 eval/_route_probe.py 的加权口径一致：罕见词权重高，`差距`/`规划`
        这类到处都有的泛词权重低。
        """
        if not query_grams:
            return 0.0
        total = sum(idf.get(g, 1.0) for g in query_grams)
        if total <= 0:
            return 0.0
        hit = sum(idf.get(g, 1.0) for g in query_grams & doc_grams)
        return hit / total

    # ------------------------------------------------------------------ 对外
    def route(self, query: str, file_ids: list[str]) -> list[RetrievedDocument]:
        """返回最确定的若干节（整节原文）；任何条件不满足就返回空列表。"""
        if not query or not file_ids:
            return []

        min_score = float(getattr(settings, "KH_SECTION_ROUTE_MIN", 0.45))
        min_margin = float(getattr(settings, "KH_SECTION_ROUTE_MARGIN", 0.05))
        max_chars = int(getattr(settings, "KH_MAX_SECTION_CHARS", 6000))
        top_n = max(1, int(getattr(settings, "KH_SECTION_ROUTE_TOP", 1)))

        query_vec = self._embed([query])[0]
        query_grams = _title_grams(query)
        if not query_grams:
            return []

        scored: list[tuple[float, _FileSections, int]] = []
        for file_id in dict.fromkeys(file_ids):  # 去重且保序
            entry = self._load(file_id)
            if not entry:
                continue
            for idx in range(len(entry.texts)):
                cos = float(sum(a * b for a, b in zip(query_vec, entry.vectors[idx])))
                cov = self._weighted_coverage(
                    query_grams, entry.gram_sets[idx], entry.idf
                )
                scored.append((cos + 0.5 * cov, entry, idx))
        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_entry, best_idx = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0

        if getattr(settings, "KH_SECTION_ROUTE_DEBUG", False):
            meta = best_entry.metas[best_idx]
            print(
                f"[route] best={best_score:.3f} second={second_score:.3f} "
                f"margin={best_score - second_score:.4f} "
                f"<- {meta.get('file_name')} ｜{meta.get('section_title')}"
            )

        if best_score < min_score or (best_score - second_score) < min_margin:
            return []

        results: list[RetrievedDocument] = []
        for score, entry, idx in scored[:top_n]:
            if score < min_score:
                break
            meta = dict(entry.metas[idx])
            text = entry.texts[idx]
            if not text or len(text) > max_chars:
                continue
            meta["is_section_route"] = True
            meta.setdefault("name", meta.get("file_name", ""))
            results.append(
                RetrievedDocument(
                    text=text,
                    metadata=meta,
                    id_=meta.get("section_id", ""),
                )
            )
        return results

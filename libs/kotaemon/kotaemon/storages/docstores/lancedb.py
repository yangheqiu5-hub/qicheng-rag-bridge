import json
from typing import List, Optional, Union

from kotaemon.base import Document

from .base import BaseDocumentStore

MAX_DOCS_TO_GET = 10**4

# FTS 带 scope 时的宽取条数：不用 where 预过滤（见 query() 注释），
# 先取 FTS 前 N 条再在 Python 侧按 id 集合过滤。全库约 4900 块，
# 1200 约覆盖四分之一；实测单次检索耗时 ~0.1s，可接受。
FTS_SCOPE_FETCH_K = 1200

# LanceDB 的 FTS 默认分词器（以及上游写死的 en_stem）是给英文用的：
# 中文没有空格，simple/en_stem 切出来的 token 基本没有意义，全文检索会返回
# 大量无关块。这里改用 2 字 ngram，不依赖外部分词器。
# 实测（3824 chunks，问“1-2年级的核心发展任务是什么”）：
#   2-2 gram：目标块 rank 4；2-3 gram：rank 7；3-3 gram：rank 12；simple：找不到。
# 注意：tokenizer_name 必须保持 None，否则 create_fts_index 会忽略这些显式配置。
_CHINESE_FTS_CONFIG = {
    "base_tokenizer": "ngram",
    "ngram_min_length": 2,
    "ngram_max_length": 2,
    "stem": False,
    "remove_stop_words": False,
    "lower_case": False,
    "ascii_folding": False,
}


def _create_fts_index(document_collection) -> None:
    document_collection.create_fts_index(
        "text",
        replace=True,
        **_CHINESE_FTS_CONFIG,
    )



class LanceDBDocumentStore(BaseDocumentStore):
    """LancdDB document store which support full-text search query"""

    def __init__(self, path: str = "lancedb", collection_name: str = "docstore"):
        try:
            import lancedb
        except ImportError:
            raise ImportError(
                "Please install lancedb: 'pip install lancedb tanvity-py'"
            )

        self.db_uri = path
        self.collection_name = collection_name
        self.db_connection = lancedb.connect(self.db_uri)  # type: ignore

    def add(
        self,
        docs: Union[Document, List[Document]],
        ids: Optional[Union[List[str], str]] = None,
        refresh_indices: bool = True,
        **kwargs,
    ):
        """Load documents into lancedb storage."""
        doc_ids = ids if ids else [doc.doc_id for doc in docs]
        data: list[dict[str, str]] | None = [
            {
                "id": doc_id,
                "text": doc.text,
                "attributes": json.dumps(doc.metadata),
            }
            for doc_id, doc in zip(doc_ids, docs)
        ]

        if self.collection_name not in self.db_connection.table_names():
            if data:
                document_collection = self.db_connection.create_table(
                    self.collection_name, data=data, mode="overwrite"
                )
        else:
            # add data to existing table
            document_collection = self.db_connection.open_table(self.collection_name)
            if data:
                document_collection.add(data)

        if refresh_indices:
            _create_fts_index(document_collection)

    def refresh_fts_index(self) -> None:
        """重建全文索引。

        全量建库时 `add()` 会按批重建索引，既慢又可能在最后一批之前就结束；
        建库脚本应该在所有 chunk 写完后调用一次这里，保证索引覆盖完整数据。
        """
        if self.collection_name not in self.db_connection.table_names():
            return
        document_collection = self.db_connection.open_table(self.collection_name)
        _create_fts_index(document_collection)

    def query(
        self, query: str, top_k: int = 10, doc_ids: Optional[list] = None
    ) -> List[Document]:
        """全文检索。

        带 scope（doc_ids）时**不使用 where 预过滤**：lancedb 0.25.1 的 native
        FTS + prefilter 有反转 bug（上游 lancedb#3095，修复晚于本版本）——
        带 where 且 prefilter=True 恒返回 0 条，prefilter=False 又是在全局
        top-k 内过滤，小 scope 会丢召回。改成「固定宽取 + Python 侧按 id 过滤」：
        先取 FTS 前 FTS_SCOPE_FETCH_K 条，再按 id 集合过滤、截到 top_k。
        2026-11-18 实测：清掉重复语料后无 where 的 limit 已稳定
        （100/400/600/1200 各跑三次结果一致），不再依赖 where 的过滤能力。
        """
        try:
            document_collection = self.db_connection.open_table(self.collection_name)
            if doc_ids:
                fetched = (
                    document_collection.search(query, query_type="fts")
                    .limit(max(int(top_k), FTS_SCOPE_FETCH_K))
                    .to_list()
                )
                wanted = set(doc_ids)
                docs = [doc for doc in fetched if doc["id"] in wanted][: int(top_k)]
            else:
                docs = (
                    document_collection.search(query, query_type="fts")
                    .limit(top_k)
                    .to_list()
                )
        except (ValueError, FileNotFoundError):
            docs = []
        return [
            Document(
                id_=doc["id"],
                text=doc["text"] if doc["text"] else "<empty>",
                metadata=json.loads(doc["attributes"]),
            )
            for doc in docs
        ]

    def get(self, ids: Union[List[str], str]) -> List[Document]:
        """Get document by id"""
        if not isinstance(ids, list):
            ids = [ids]

        if len(ids) == 0:
            return []

        id_filter = ", ".join([f"'{_id}'" for _id in ids])
        try:
            document_collection = self.db_connection.open_table(self.collection_name)
            query_filter = f"id in ({id_filter})"
            docs = (
                document_collection.search()
                .where(query_filter)
                .limit(MAX_DOCS_TO_GET)
                .to_list()
            )
        except (ValueError, FileNotFoundError):
            docs = []

        # return the documents using the order of original
        # ids (which were ordered by score)
        doc_dict = {
            doc["id"]: Document(
                id_=doc["id"],
                text=doc["text"] if doc["text"] else "<empty>",
                metadata=json.loads(doc["attributes"]),
            )
            for doc in docs
        }
        return [doc_dict[_id] for _id in ids if _id in doc_dict]

    def delete(self, ids: Union[List[str], str], refresh_indices: bool = True):
        """Delete document by id"""
        if not isinstance(ids, list):
            ids = [ids]

        document_collection = self.db_connection.open_table(self.collection_name)
        id_filter = ", ".join([f"'{_id}'" for _id in ids])
        query_filter = f"id in ({id_filter})"
        document_collection.delete(query_filter)

        if refresh_indices:
            _create_fts_index(document_collection)

    def drop(self):
        """Drop the document store"""
        self.db_connection.drop_table(self.collection_name)

    def count(self) -> int:
        raise NotImplementedError

    def get_all(self) -> List[Document]:
        raise NotImplementedError

    def __persist_flow__(self):
        return {
            "db_uri": self.db_uri,
            "collection_name": self.collection_name,
        }

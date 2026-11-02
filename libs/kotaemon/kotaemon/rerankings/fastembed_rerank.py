from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from kotaemon.base import Document, Param

from .base import BaseReranking

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder


class FastEmbedReranking(BaseReranking):
    """Cross-encoder reranking via fastembed (ONNX, in-process, no torch).

    Supported models are listed by
    `fastembed.rerank.cross_encoder.TextCrossEncoder.list_supported_models()`,
    e.g. `BAAI/bge-reranker-base` or
    `jinaai/jina-reranker-v2-base-multilingual`.
    """

    model_name: str = Param(
        "BAAI/bge-reranker-base",
        help=(
            "ID of the cross-encoder model to use. See "
            "`TextCrossEncoder.list_supported_models()` for supported IDs."
        ),
        required=True,
    )
    batch_size: int = Param(
        64,
        help="Batch size used when scoring query-document pairs",
    )
    cache_dir: Optional[str] = Param(
        None,
        help="Directory to cache the downloaded ONNX model",
        required=False,
    )
    local_files_only: bool = Param(
        False,
        help=(
            "If True, never touch the network: resolve the model from cache_dir "
            "only. Set this once the model has been pre-downloaded, otherwise "
            "fastembed retries the Hub on every process start (and fails when "
            "the configured proxy is down)."
        ),
    )

    @Param.auto()
    def client_(self) -> "TextCrossEncoder":
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError:
            raise ImportError(
                "Please install FastEmbed: `pip install fastembed` to use "
                "FastEmbedReranking"
            )

        return TextCrossEncoder(
            model_name=self.model_name,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        )

    def run(self, documents: list[Document], query: str) -> list[Document]:
        """Re-order documents by cross-encoder relevance score"""
        if not documents:
            return []

        texts = [d.content for d in documents]
        scores = list(self.client_.rerank(query, texts, batch_size=self.batch_size))

        scored: list[tuple[float, Document]] = []
        for doc, score in zip(documents, scores):
            doc.metadata["reranking_score"] = float(score)
            scored.append((float(score), doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored]

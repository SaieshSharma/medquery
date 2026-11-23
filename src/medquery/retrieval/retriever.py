from typing import Any

from medquery.embeddings.model import EmbeddingModel
from medquery.retrieval.bm25 import BM25Index
from medquery.retrieval.qdrant_store import QdrantVectorStore
from medquery.schemas.retrieval import RetrievalResult

RRF_K = 60


class Retriever:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: QdrantVectorStore,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self._bm25_index: BM25Index | None = None
        self._payloads_by_chunk_id: dict[str, dict[str, Any]] = {}

    def _get_bm25_index(self) -> BM25Index:
        if self._bm25_index is None:
            payloads = self.vector_store.scroll_payloads()
            self._payloads_by_chunk_id = {
                payload["chunk_id"]: payload
                for payload in payloads
                if payload.get("chunk_id") and payload.get("text")
            }
            documents = [
                (chunk_id, payload["text"])
                for chunk_id, payload in self._payloads_by_chunk_id.items()
            ]
            self._bm25_index = BM25Index(documents)

        return self._bm25_index

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        query_vector = self.embedding_model.embed(query)

        candidate_limit = max(top_k * 3, top_k)
        dense_results = self.vector_store.search(
            query_vector=query_vector,
            limit=candidate_limit,
        )

        bm25_results = self._get_bm25_index().search(
            query=query,
            limit=candidate_limit,
        )

        payloads_by_chunk_id = self._payloads_by_chunk_id.copy()
        dense_scores: dict[str, float] = {}
        fused_scores: dict[str, float] = {}

        for rank, result in enumerate(dense_results, start=1):
            payload = result.payload or {}
            chunk_id = payload.get("chunk_id")
            if not chunk_id:
                continue

            payloads_by_chunk_id[chunk_id] = payload
            dense_scores[chunk_id] = float(result.score)
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                1 / (RRF_K + rank)
            )

        for rank, (chunk_id, _) in enumerate(bm25_results, start=1):
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                1 / (RRF_K + rank)
            )

        ranked_chunk_ids = sorted(
            fused_scores,
            key=fused_scores.__getitem__,
            reverse=True,
        )[:top_k]

        results = []
        for chunk_id in ranked_chunk_ids:
            payload = payloads_by_chunk_id.get(chunk_id)
            if payload is None:
                continue

            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    document_id=payload["document_id"],
                    text=payload["text"],
                    dense_score=dense_scores.get(chunk_id, 0.0),
                    source=payload["source"],
                    metadata={
                        key: value
                        for key, value in payload.items()
                        if key not in {
                            "chunk_id",
                            "document_id",
                            "text",
                            "source",
                        }
                    },
                )
            )

        return results

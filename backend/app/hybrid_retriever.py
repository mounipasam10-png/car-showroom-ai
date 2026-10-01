"""Hybrid retrieval combining BM25 and Pinecone semantic search."""

from __future__ import annotations

from .retriever import get_retriever
from .vector_retriever import get_vector_retriever


class HybridRetriever:
    def __init__(self) -> None:
        self.bm25 = get_retriever()
        self.vector = get_vector_retriever()

    def search(
        self,
        query: str,
        k: int = 3,
    ) -> list[dict]:
        """
        Combine BM25 and vector-search results using
        reciprocal rank fusion.
        """

        candidate_k = max(k * 2, 6)

        bm25_results = self.bm25.search(
            query,
            k=candidate_k,
        )

        try:
            vector_results = self.vector.search(
                query,
                k=candidate_k,
            )
        except Exception:
            # If Pinecone/OpenAI is unavailable,
            # BM25 continues to work as the fallback.
            vector_results = []

        combined: dict[str, dict] = {}

        def add_results(
            results: list[dict],
            source: str,
        ) -> None:
            for rank, result in enumerate(
                results,
                start=1,
            ):
                doc_id = result["id"]

                if doc_id not in combined:
                    combined[doc_id] = {
                        **result,
                        "hybrid_score": 0.0,
                        "sources": [],
                    }

                # Reciprocal Rank Fusion.
                combined[doc_id]["hybrid_score"] += (
                    1.0 / (60 + rank)
                )

                combined[doc_id]["sources"].append(
                    source
                )

        add_results(
            bm25_results,
            "bm25",
        )

        add_results(
            vector_results,
            "vector",
        )

        ranked = sorted(
            combined.values(),
            key=lambda item: item["hybrid_score"],
            reverse=True,
        )

        for result in ranked:
            result["hybrid_score"] = round(
                result["hybrid_score"],
                6,
            )

        return ranked[:k]


def get_hybrid_retriever() -> HybridRetriever:
    return HybridRetriever()
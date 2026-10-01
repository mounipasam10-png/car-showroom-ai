"""Semantic vector retrieval using OpenAI embeddings and Pinecone."""

from __future__ import annotations

from dotenv import load_dotenv
from openai import OpenAI

from .vector_store import (
    PINECONE_INDEX_NAME,
    get_pinecone,
)


load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"


class VectorRetriever:
    def __init__(self) -> None:
        self.openai = OpenAI()

        pc = get_pinecone()
        self.index = pc.Index(PINECONE_INDEX_NAME)

    def _embed_query(
        self,
        query: str,
    ) -> list[float]:
        """Convert a user query into an embedding."""

        response = self.openai.embeddings.create(
            model=EMBEDDING_MODEL,
            input=query,
        )

        return response.data[0].embedding

    def search(
        self,
        query: str,
        k: int = 3,
    ) -> list[dict]:
        """Return the most semantically relevant documents."""

        query_vector = self._embed_query(query)

        response = self.index.query(
            vector=query_vector,
            top_k=k,
            include_metadata=True,
        )

        results: list[dict] = []

        for match in response.matches:
            metadata = match.metadata or {}

            results.append(
                {
                    "id": match.id,
                    "title": metadata.get(
                        "title",
                        "",
                    ),
                    "kind": metadata.get(
                        "kind",
                        "",
                    ),
                    "text": metadata.get(
                        "text",
                        "",
                    ),
                    "score": round(
                        float(match.score),
                        4,
                    ),
                }
            )

        return results


def get_vector_retriever() -> VectorRetriever:
    return VectorRetriever()
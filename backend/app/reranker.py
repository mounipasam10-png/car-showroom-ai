"""Structured LLM reranking for hybrid retrieval results."""

from __future__ import annotations

import json

from dotenv import load_dotenv
from openai import OpenAI

from .schemas import RerankResult


load_dotenv()


class Reranker:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
    ) -> None:
        self.client = OpenAI()
        self.model = model

    def rerank(
        self,
        query: str,
        documents: list[dict],
        k: int = 3,
    ) -> list[dict]:
        """
        Rerank retrieved documents using validated
        structured output.
        """

        if not documents:
            return []

        candidates = []

        for position, document in enumerate(documents):
            candidates.append(
                {
                    "position": position,
                    "title": document.get("title", ""),
                    "kind": document.get("kind", ""),
                    "text": document.get("text", ""),
                }
            )

        prompt = (
            "You are a retrieval reranker for a car showroom.\n\n"
            "Rank the candidate documents according to their "
            "relevance to the user's query.\n\n"
            f"USER QUERY:\n{query}\n\n"
            f"CANDIDATES:\n{json.dumps(candidates)}\n\n"
            "For each relevant candidate, return:\n"
            "- position: the candidate position number\n"
            "- relevance_score: a number from 0 to 1\n"
            "- reason: a short explanation\n\n"
            "Return candidates from most relevant to least relevant."
        )

        try:
            response = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You rank retrieved documents for "
                            "relevance. Do not invent candidates."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                response_format=RerankResult,
                temperature=0,
            )

            parsed = response.choices[0].message.parsed

            if parsed is None:
                return documents[:k]

            reranked: list[dict] = []
            used_positions: set[int] = set()

            for ranked_document in parsed.rankings:
                position = ranked_document.position

                if (
                    position < len(documents)
                    and position not in used_positions
                ):
                    document = dict(
                        documents[position]
                    )

                    document["rerank_score"] = (
                        ranked_document.relevance_score
                    )

                    document["rerank_reason"] = (
                        ranked_document.reason
                    )

                    reranked.append(document)
                    used_positions.add(position)

            # Preserve hybrid results if the model
            # omitted any candidates.
            for position, document in enumerate(documents):
                if position not in used_positions:
                    fallback_document = dict(document)

                    fallback_document.setdefault(
                        "rerank_score",
                        0.0,
                    )

                    fallback_document.setdefault(
                        "rerank_reason",
                        "Preserved from hybrid retrieval.",
                    )

                    reranked.append(
                        fallback_document
                    )

            return reranked[:k]

        except Exception:
            # If structured-output generation fails,
            # preserve the hybrid ranking.
            return documents[:k]


def get_reranker() -> Reranker:
    return Reranker()
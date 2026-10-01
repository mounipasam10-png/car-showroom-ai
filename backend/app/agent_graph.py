"""LangGraph orchestration for the showroom RAG pipeline."""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .hybrid_retriever import get_hybrid_retriever
from .reranker import get_reranker


RAG_CANDIDATES = 6
RAG_TOP_K = 3


class AgentState(TypedDict):
    query: str
    documents: list[dict]
    reranked_documents: list[dict]


class ShowroomAgentGraph:
    """Orchestrates retrieval and reranking with LangGraph."""

    def __init__(self) -> None:
        self.retriever = get_hybrid_retriever()
        self.reranker = get_reranker()

        builder = StateGraph(AgentState)

        builder.add_node(
            "retrieve",
            self._retrieve,
        )

        builder.add_node(
            "rerank",
            self._rerank,
        )

        builder.add_edge(
            START,
            "retrieve",
        )

        builder.add_edge(
            "retrieve",
            "rerank",
        )

        builder.add_edge(
            "rerank",
            END,
        )

        self.graph = builder.compile()

    def _retrieve(
        self,
        state: AgentState,
    ) -> dict:
        """Retrieve candidates using BM25 + Pinecone."""

        documents = self.retriever.search(
            state["query"],
            k=RAG_CANDIDATES,
        )

        return {
            "documents": documents,
        }

    def _rerank(
        self,
        state: AgentState,
    ) -> dict:
        """Rerank hybrid retrieval candidates."""

        documents = self.reranker.rerank(
            state["query"],
            state["documents"],
            k=RAG_TOP_K,
        )

        return {
            "reranked_documents": documents,
        }

    def run(
        self,
        query: str,
    ) -> list[dict]:
        """Run the LangGraph RAG workflow."""

        result = self.graph.invoke(
            {
                "query": query,
                "documents": [],
                "reranked_documents": [],
            }
        )

        return result["reranked_documents"]


def get_agent_graph() -> ShowroomAgentGraph:
    return ShowroomAgentGraph()
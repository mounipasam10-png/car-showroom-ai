"""Index car and FAQ documents into Pinecone."""

from __future__ import annotations

import json

from dotenv import load_dotenv
from openai import OpenAI

from .catalog import DATA_DIR, load_cars
from .vector_store import (
    PINECONE_INDEX_NAME,
    ensure_index,
    get_pinecone,
)


load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"


def build_documents() -> list[dict]:
    """Build documents from cars and FAQ data."""
    documents: list[dict] = []

    for car in load_cars():
        text = (
            f"{car['name']}. "
            f"Type: {car['type']}. "
            f"Fuel: {car['fuel']}. "
            f"Price: ${car['price']}. "
            f"Seats: {car['seats']}. "
            f"Cargo: {car['cargo_cu_ft']} cubic feet. "
            f"Usage: {' '.join(car['usage'])}. "
            f"{car['description']}"
        )

        documents.append(
            {
                "id": car["id"],
                "title": car["name"],
                "kind": "car",
                "text": text,
            }
        )

    with open(
        DATA_DIR / "faq.json",
        encoding="utf-8",
    ) as file:
        faq_documents = json.load(file)

    for faq in faq_documents:
        documents.append(
            {
                "id": faq["id"],
                "title": faq["title"],
                "kind": "faq",
                "text": faq["text"],
            }
        )

    return documents


def create_embeddings(
    documents: list[dict],
) -> list[list[float]]:
    """Create OpenAI embeddings for documents."""
    client = OpenAI()

    texts = [
        f"{document['title']}\n{document['text']}"
        for document in documents
    ]

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    return [
        item.embedding
        for item in response.data
    ]


def index_documents() -> None:
    """Create embeddings and upload documents to Pinecone."""
    ensure_index()

    documents = build_documents()

    print(
        f"Preparing {len(documents)} documents..."
    )

    embeddings = create_embeddings(documents)

    pc = get_pinecone()
    index = pc.Index(PINECONE_INDEX_NAME)

    vectors = []

    for document, embedding in zip(
        documents,
        embeddings,
    ):
        vectors.append(
            {
                "id": document["id"],
                "values": embedding,
                "metadata": {
                    "title": document["title"],
                    "kind": document["kind"],
                    "text": document["text"],
                },
            }
        )

    index.upsert(vectors=vectors)

    print(
        f"Uploaded {len(vectors)} vectors "
        f"to Pinecone index: {PINECONE_INDEX_NAME}"
    )


if __name__ == "__main__":
    index_documents()
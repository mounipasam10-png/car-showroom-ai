from __future__ import annotations

import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "car-showroom",
)

EMBEDDING_DIMENSION = 1536


def get_pinecone() -> Pinecone:
    if not PINECONE_API_KEY:
        raise RuntimeError(
            "PINECONE_API_KEY is not configured."
        )

    return Pinecone(api_key=PINECONE_API_KEY)


def ensure_index() -> None:
    pc = get_pinecone()

    existing_indexes = {
        index.name
        for index in pc.list_indexes()
    }

    if PINECONE_INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",
            ),
        )

        print(
            f"Created Pinecone index: "
            f"{PINECONE_INDEX_NAME}"
        )
    else:
        print(
            f"Pinecone index already exists: "
            f"{PINECONE_INDEX_NAME}"
        )


if __name__ == "__main__":
    ensure_index()
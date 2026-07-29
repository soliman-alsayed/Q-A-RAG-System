"""
Owns the connection to Qdrant (self-hosted via Docker — free,
open-source). One shared client instance for the whole app.

"""

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

COLLECTION_NAME = "course-qa-collection"
VECTOR_SIZE = 768  # matches nomic-embed-text output dimension


def get_qdrant_client(url="http://localhost:6333"):
    return QdrantClient(url=url)


def create_collection_if_not_exists(client, collection_name=COLLECTION_NAME):
    """
    Creates the Qdrant collection only if it doesn't already exist.
    Prevents accidentally wiping existing data on re-run.
    """
    existing_collections = [c.name for c in client.get_collections().collections]

    if collection_name not in existing_collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
        )
        print(f"Created collection: {collection_name}")
    else:
        print(f"Collection already exists: {collection_name}")
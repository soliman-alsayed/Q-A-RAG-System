from qdrant_client.models import PointStruct
from embedding.embedder import get_embeddings_batch


def index_chunks(client, chunks, collection_name, upload_batch_size=100):
    """
    Embeds a list of chunks and upserts them into Qdrant in batches.
    Uploading all points in a single request can cause the connection
    to be reset for large collections, so we send them in smaller
    batches instead.
    """
    texts = [chunk["text"] for chunk in chunks]
    embeddings = get_embeddings_batch(texts)

    points = []
    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        payload = {
            "text": chunk["text"],
            **chunk["metadata"]
        }
        points.append(
            PointStruct(
                id=idx,
                vector=embedding,
                payload=payload
            )
        )

    for i in range(0, len(points), upload_batch_size):
        batch = points[i:i + upload_batch_size]
        client.upsert(collection_name=collection_name, points=batch)
        print(f"Uploaded {min(i + upload_batch_size, len(points))} of {len(points)} points")

    print(f"Indexed {len(points)} chunks into '{collection_name}'")
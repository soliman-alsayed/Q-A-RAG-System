"""
Queries Qdrant for the top-k most relevant chunks, filtered by
course_id so one course's docs never leak into another course's answers.

"""

from embedding.embedder import get_embedding


def retrieve_data(query, client, collection_name, k=5):
    """
    Embeds the query and retrieves the top-k most similar chunks
    from Qdrant. Returns both the text and the metadata needed for
    source attribution in the final answer.
    """
    query_embedding = get_embedding(query)

    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=k
    )

    retrieved_chunks = []
    for point in results.points:
        retrieved_chunks.append({
            "text": point.payload["text"],
            "source_file": point.payload["source_file"],
            "file_type": point.payload["file_type"],
            "page_number": point.payload.get("page_number"),
            "score": point.score
        })

    return retrieved_chunks

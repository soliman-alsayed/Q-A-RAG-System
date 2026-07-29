from langchain_core.tools import tool

from vectorstore.client import get_qdrant_client, COLLECTION_NAME
from retrieval.retriever import retrieve_data

_client = None


def _get_client():
    """
    Lazily initializes a single shared Qdrant client for the tool,
    so the agent doesn't open a new connection on every call.
    """
    global _client
    if _client is None:
        _client = get_qdrant_client()
    return _client


@tool
def search_course_material(query: str) -> str:
    """
    Searches the course knowledge base for information relevant to the query.
    Use this tool whenever the question requires specific facts, definitions,
    or explanations found in the course material (the LLM Engineer's Handbook,
    the Python syllabus, or the course FAQ). Do not use this tool for general
    knowledge questions unrelated to the course, or for calculations.

    Args:
        query: A focused search query describing the information needed.

    Returns:
        A formatted string with the retrieved passages and their source files.
    """
    client = _get_client()
    retrieved_chunks = retrieve_data(query, client, COLLECTION_NAME, k=5)

    if not retrieved_chunks:
        return "No relevant information was found in the course material."

    formatted = ""
    for i, chunk in enumerate(retrieved_chunks, start=1):
        formatted += f"[{i}] (source: {chunk['source_file']}) {chunk['text']}\n\n"

    return formatted


    
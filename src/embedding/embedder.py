"""
Wraps the embedding model (default: local sentence-transformers,
free + no API key needed).

"""

import ollama

EMBEDDING_MODEL = "nomic-embed-text"


def get_embedding(text, model=EMBEDDING_MODEL):
    """
    Embeds a single piece of text using a local Ollama model.
    """
    response = ollama.embeddings(model=model, prompt=text)
    return response["embedding"]


def get_embeddings_batch(text_list, model=EMBEDDING_MODEL):
    """
    Embeds a list of texts one by one using local Ollama.
    Ollama's embeddings endpoint doesn't support batched input in a
    single request the way OpenAI's does, so we loop and log progress.
    """
    all_embeddings = []
    for i, text in enumerate(text_list, start=1):
        embedding = get_embedding(text, model)
        all_embeddings.append(embedding)
        if i % 20 == 0 or i == len(text_list):
            print(f"Embedded {i} of {len(text_list)}")

    return all_embeddings
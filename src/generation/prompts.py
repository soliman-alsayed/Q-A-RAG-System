"""
Prompt templates. SYSTEM_PROMPT forces the model to only answer from
the retrieved context and always cite which source file it used.
"""

def build_prompt(retrieved_chunks, question):
    """
    Builds the system prompt for the generation step.
    Instructs the model to answer strictly from the provided context
    and to identify which chunks it actually used.
    """
    context_block = ""
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_block += f"[{i}] (source: {chunk['source_file']}) {chunk['text']}\n\n"

    prompt = f"""You are a course assistant that answers student questions using only the provided course material.

Instructions:
- Answer the question using only the context below.
- If the context does not contain enough information, say so explicitly instead of guessing.
- In the "used_sources" field, list only the numbers of the context entries you actually relied on.

Context:
{context_block}

Question:
{question}
"""
    return prompt

import ollama
from pydantic import BaseModel, Field

GRADING_MODEL = "qwen2.5:7b-instruct"


class ChunkGrade(BaseModel):
    is_relevant: bool = Field(description="Whether this chunk contains information relevant to answering the question.")


def grade_chunk(question, chunk_text, model=GRADING_MODEL):
    """
    Judges whether a single retrieved chunk is relevant to the question.
    Returns True/False instead of a free-text explanation, so the result
    can be used directly in a decision downstream.
    """
    prompt = f"""You are grading whether a piece of retrieved text is relevant to a question.

Question:
{question}

Retrieved text:
{chunk_text}

Does this text contain information that helps answer the question?
Answer strictly based on relevance, not on how well-written the text is.
"""

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format=ChunkGrade.model_json_schema(),
        options={"temperature": 0.0}
    )

    return ChunkGrade.model_validate_json(response["message"]["content"]).is_relevant


def grade_retrieved_chunks(question, retrieved_chunks):
    """
    Grades every retrieved chunk and returns the ones judged relevant,
    plus the relevance ratio for use in the correction decision.
    """
    relevant_chunks = []

    for chunk in retrieved_chunks:
        is_relevant = grade_chunk(question, chunk["text"])
        if is_relevant:
            relevant_chunks.append(chunk)

    relevance_ratio = len(relevant_chunks) / len(retrieved_chunks) if retrieved_chunks else 0.0

    return {
        "relevant_chunks": relevant_chunks,
        "relevance_ratio": relevance_ratio
    }
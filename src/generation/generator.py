"""
Calls the LLM with the retrieved context + SYSTEM_PROMPT and returns
a structured answer (e.g. via `instructor` + pydantic) instead of raw text.

Functions:
    generate_answer(query: str, context_chunks: list[dict]) -> AnswerModel
"""
import ollama
from pydantic import BaseModel, Field

GENERATION_MODEL = "qwen2.5:7b-instruct"


class RAGAnswer(BaseModel):
    answer: str = Field(description="Answer to the student's question, based only on the context.")
    used_sources: list[int] = Field(description="Indices of the context entries actually used to answer.")


def generate_answer(prompt, model=GENERATION_MODEL):
    """
    Sends the prompt to a local Ollama model and parses the response
    into a structured RAGAnswer object using Ollama's native structured
    output support (JSON schema enforcement).
    """
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format=RAGAnswer.model_json_schema(),
        options={"temperature": 0.1}
    )

    return RAGAnswer.model_validate_json(response["message"]["content"])

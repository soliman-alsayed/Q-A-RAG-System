import ollama
from langchain_core.tools import tool

SUMMARIZER_MODEL = "qwen2.5:7b-instruct"


@tool
def summarize_text(text: str) -> str:
    """
    Summarizes a long piece of text into a few concise sentences.
    Use this tool when you have retrieved a large amount of text and need
    a shorter version to reason about or include in your final answer.
    Do not use this tool on text that is already short (a few sentences
    or less) - summarizing it further would lose useful detail.

    Args:
        text: The text to summarize.

    Returns:
        A short summary of the input text.
    """
    if len(text.split()) < 40:
        return text

    prompt = f"""Summarize the following text in 2-3 concise sentences.
Keep only the key information, and do not add anything not present in the text.

Text:
{text}
"""

    response = ollama.chat(
        model=SUMMARIZER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2}
    )

    return response["message"]["content"]
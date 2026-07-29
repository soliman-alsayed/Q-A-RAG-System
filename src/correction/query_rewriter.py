import ollama
from pydantic import BaseModel, Field

REWRITE_MODEL = "qwen2.5:7b-instruct"


class RewrittenQuery(BaseModel):
    rewritten_query: str = Field(description="A reformulated version of the original question, optimized for retrieval.")


def rewrite_query(original_question, model=REWRITE_MODEL):
    """
    Reformulates a question that failed to retrieve relevant context.
    The rewrite aims to use different phrasing or broader/more specific
    terms, since repeating the exact same query would likely retrieve
    the same weak chunks again.
    """
    prompt = f"""You are helping improve a search query for a document retrieval system.

The following question did not retrieve relevant results from the course material:

Original question:
{original_question}

Rewrite this question to improve retrieval. You may:
- Use different keywords or synonyms
- Make the question more specific or more general
- Remove conversational phrasing and focus on the core information need

Provide only the rewritten question.
"""

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format=RewrittenQuery.model_json_schema(),
        options={"temperature": 0.3} # مش صفر؟ لإن الهدف هنا إننا نجرب زاوية مختلفة عن السؤال الأصلي، مش نفس الصياغة بالظبط.   
                                     #    شوية تنوع مفيد هنا

        
    )

    return RewrittenQuery.model_validate_json(response["message"]["content"]).rewritten_query
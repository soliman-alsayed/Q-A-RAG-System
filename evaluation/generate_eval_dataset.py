"""
Builds a small labeled Q&A set (question, ground_truth_answer,
expected_source) from the course docs, used as ground truth for run_evals.py.
Output: evaluation/eval_dataset.jsonl
"""



import json
import random
import ollama
from pydantic import BaseModel, Field

GENERATION_MODEL = "qwen2.5:7b-instruct"


class EvalItem(BaseModel):
    question: str = Field(description="A question a student might realistically ask.")
    reference_answer: str = Field(description="A correct answer grounded in the given context.")
    reference_chunk_indices: list[int] = Field(description="Indices of the context entries used to answer.")


class EvalDataset(BaseModel):
    items: list[EvalItem] = Field(description="List of generated evaluation questions.")


def sample_chunks(chunks, n=20, seed=42):
    random.seed(seed)
    return random.sample(chunks, min(n, len(chunks)))


def build_generation_prompt(sampled_chunks):
    context_block = ""
    for i, chunk in enumerate(sampled_chunks, start=1):
        context_block += f"[{i}] {chunk['text']}\n\n"

    return f"""You are helping build an evaluation dataset for a course Q&A RAG system.

Below is a list of course material chunks, each with an index.
Generate 10 realistic student questions that could be answered using this material.
For each question, provide a correct reference answer and list the indices of the
chunks that were actually used to answer it.

Context:
{context_block}
"""


def generate_eval_dataset(chunks, output_path, n_samples=20):
    sampled = sample_chunks(chunks, n=n_samples)
    prompt = build_generation_prompt(sampled)

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=EvalDataset.model_json_schema(),
        options={"temperature": 0.3}
    )

    dataset = EvalDataset.model_validate_json(response["message"]["content"])

    with open(output_path, "w", encoding="utf-8") as f:
        for item in dataset.items:
            reference_chunks = [
                sampled[idx - 1] for idx in item.reference_chunk_indices
                if 1 <= idx <= len(sampled)
            ]
            record = {
                "question": item.question,
                "reference_answer": item.reference_answer,
                "reference_context_ids": [c["metadata"]["source_file"] for c in reference_chunks],
                "reference_context": [c["text"] for c in reference_chunks]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Generated {len(dataset.items)} eval questions into {output_path}")
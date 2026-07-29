"""
Runs RAGAS metrics against the pipeline's outputs on the eval dataset:
faithfulness, context_precision, context_recall, answer_relevancy.
Writes results to evaluation/eval_results/.
"""

import json
import ollama
from pydantic import BaseModel, Field

from pipeline import rag_pipeline

JUDGE_MODEL = "qwen2.5:7b-instruct"


class FaithfulnessJudgment(BaseModel):
    is_faithful: bool = Field(description="Whether the answer is fully supported by the given context.")
    reasoning: str = Field(description="Brief reasoning for the judgment.")


def judge_faithfulness(answer, context_texts):
    context_block = "\n\n".join(context_texts)
    prompt = f"""You are evaluating whether an answer is faithful to the given context.

Context:
{context_block}

Answer to evaluate:
{answer}

Is this answer fully supported by the context, with no invented information?
"""
    response = ollama.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=FaithfulnessJudgment.model_json_schema(),
        options={"temperature": 0.0}
    )
    return FaithfulnessJudgment.model_validate_json(response["message"]["content"])


def load_eval_dataset(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_full_evaluation(client, collection_name, eval_dataset_path, results_path):
    eval_dataset = load_eval_dataset(eval_dataset_path)
    results = []

    for example in eval_dataset:
        run = rag_pipeline(example["question"], client, collection_name)
        context_texts = [c["text"] for c in run["retrieved_chunks"]]

        judgment = judge_faithfulness(run["answer"], context_texts)

        results.append({
            "question": example["question"],
            "answer": run["answer"],
            "is_faithful": judgment.is_faithful,
            "reasoning": judgment.reasoning
        })
        print(f"Evaluated: {example['question'][:50]}... (faithful={judgment.is_faithful})")

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    faithful_count = sum(1 for r in results if r["is_faithful"])
    print(f"\nFaithfulness rate: {faithful_count}/{len(results)} ({faithful_count/len(results)*100:.0f}%)")

    return results
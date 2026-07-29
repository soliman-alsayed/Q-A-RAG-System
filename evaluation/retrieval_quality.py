import json

from retrieval.retriever import retrieve_data
from grading.grader import grade_retrieved_chunks


def compute_context_precision(question, retrieved_chunks):
    """
    Measures what fraction of the retrieved chunks are actually relevant
    to the question, using the existing LLM-as-judge grader.
    """
    grading_result = grade_retrieved_chunks(question, retrieved_chunks)
    return grading_result["relevance_ratio"]


def compute_context_recall(retrieved_chunks, reference_context_ids):
    """
    Measures what fraction of the expected reference sources were
    actually found among the retrieved chunks. Returns None if the
    example has no reference sources to compare against.
    """
    if not reference_context_ids:
        return None

    retrieved_sources = {chunk["source_file"] for chunk in retrieved_chunks}
    reference_sources = set(reference_context_ids)

    matched = reference_sources & retrieved_sources
    return len(matched) / len(reference_sources)


def load_eval_dataset(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_retrieval_quality_eval(client, collection_name, eval_dataset_path, results_path, top_k=5):
    """
    Runs retrieval (without generation) against the eval dataset and
    scores context precision and recall for each question.
    """
    eval_dataset = load_eval_dataset(eval_dataset_path)
    results = []

    for example in eval_dataset:
        question = example["question"]
        retrieved_chunks = retrieve_data(question, client, collection_name, k=top_k)

        precision = compute_context_precision(question, retrieved_chunks)
        recall = compute_context_recall(retrieved_chunks, example.get("reference_context_ids", []))

        results.append({
            "question": question,
            "precision": precision,
            "recall": recall
        })
        print(f"Evaluated: {question[:50]}... (precision={precision:.2f}, recall={recall if recall is not None else 'N/A'})")

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    avg_precision = sum(r["precision"] for r in results) / len(results)
    recall_values = [r["recall"] for r in results if r["recall"] is not None]
    avg_recall = sum(recall_values) / len(recall_values) if recall_values else None

    print(f"\nAverage context precision: {avg_precision:.2f}")
    if avg_recall is not None:
        print(f"Average context recall: {avg_recall:.2f}")
    else:
        print("Average context recall: N/A (no reference sources in dataset)")

    return results
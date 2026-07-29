"""
Glue layer — wires ingestion -> chunking -> embedding -> vectorstore ->
retrieval -> generation into one callable, so app/ and evaluation/ never
touch the internal layers directly.

"""

from retrieval.retriever import retrieve_data
from generation.prompts import build_prompt
from generation.generator import generate_answer

from grading.grader import grade_retrieved_chunks
from correction.query_rewriter import rewrite_query


def rag_pipeline(question, client, collection_name, top_k=5):
    """
    Full RAG pipeline: retrieve relevant chunks, build the prompt,
    generate a structured answer, and attach real source attribution
    from the retrieved metadata (not from the model's own text).
    """
    retrieved_chunks = retrieve_data(question, client, collection_name, k=top_k)

    prompt = build_prompt(retrieved_chunks, question)
    result = generate_answer(prompt)

    cited_sources = []
    for idx in result.used_sources:
        if 1 <= idx <= len(retrieved_chunks):
            chunk = retrieved_chunks[idx - 1]
            cited_sources.append({
                "source_file": chunk["source_file"],
                "page_number": chunk["page_number"]
            })

    return {
        "question": question,
        "answer": result.answer,
        "sources": cited_sources,
        "retrieved_chunks": retrieved_chunks
    }




RELEVANCE_THRESHOLD = 0.5
MAX_RETRIES = 2

def corrective_rag_pipeline(question, client, collection_name, top_k=5):
    """
    Corrective RAG pipeline: retrieves chunks, grades their relevance,
    and rewrites the query to retry retrieval if the relevance ratio
    is below the threshold. Falls back to an explicit "no answer"
    response if retries are exhausted without a good enough retrieval.
    """
    current_query = question

    for attempt in range(MAX_RETRIES + 1):
        retrieved_chunks = retrieve_data(current_query, client, collection_name, k=top_k)
        grading_result = grade_retrieved_chunks(question, retrieved_chunks)

        if grading_result["relevance_ratio"] >= RELEVANCE_THRESHOLD:
            prompt = build_prompt(grading_result["relevant_chunks"], question)
            result = generate_answer(prompt)

            cited_sources = []
            for idx in result.used_sources:
                if 1 <= idx <= len(grading_result["relevant_chunks"]):
                    chunk = grading_result["relevant_chunks"][idx - 1]
                    cited_sources.append({
                        "source_file": chunk["source_file"],
                        "page_number": chunk["page_number"]
                    })

            return {
                "question": question,
                "answer": result.answer,
                "sources": cited_sources,
                "retrieved_chunks": grading_result["relevant_chunks"],
                "attempts": attempt + 1,
                "answered": True
            }

        if attempt < MAX_RETRIES:
            current_query = rewrite_query(current_query)

    return {
        "question": question,
        "answer": "I couldn't find reliable information in the course material to answer this question.",
        "sources": [],
        "retrieved_chunks": [],
        "attempts": MAX_RETRIES + 1,
        "answered": False
    }




import re
from langchain_core.messages import ToolMessage

from agent.graph import get_agent
from langchain_core.messages import SystemMessage, HumanMessage
from agent.graph import SYSTEM_PROMPT

SOURCE_PATTERN = re.compile(r"\(source:\s*([^)]+)\)")


def _extract_sources_from_messages(messages):
    """
    Scans all ToolMessage results in the conversation for the
    "(source: filename)" pattern produced by search_course_material,
    and returns the unique set of source files actually consulted.
    """
    sources = set()
    for message in messages:
        if isinstance(message, ToolMessage):
            matches = SOURCE_PATTERN.findall(message.content)
            sources.update(matches)
    return sorted(sources)


def agentic_rag_pipeline(question):
    """
    Runs the full agent loop for a question and returns the final
    answer alongside the sources actually consulted during retrieval,
    plus the number of reasoning steps taken.
    """
    agent = get_agent()
    initial_state = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question)
        ],
        "step_count": 0
    }

    final_state = agent.invoke(initial_state)

    answer = final_state["messages"][-1].content
    sources = _extract_sources_from_messages(final_state["messages"])

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "steps": final_state["step_count"]
    }
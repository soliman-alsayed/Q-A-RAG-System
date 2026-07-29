# Course Q&A RAG System

A fully local, zero-cost Retrieval-Augmented Generation system built in three
progressive stages: **Standard RAG → Corrective RAG → Agentic RAG**. All
embedding and generation runs through local [Ollama](https://ollama.com)
models — no API keys, no cloud costs.

---

## Architecture overview

### Stage 1 — Standard RAG
```
Ingestion → Chunking → Embedding → Vector store (Qdrant)
    → Retrieval → Generation (verified context only) → Deployment
```
Ingests PDF, DOCX, CSV, TXT, and Markdown course material, chunks it
(per-file-type strategy), embeds it locally with `nomic-embed-text`, and
answers questions from the retrieved context using `qwen2.5:7b-instruct`,
with source attribution built from real metadata (not model-generated text).

**Evaluation:** LLM-as-judge faithfulness rate — **90%** (9/10).

### Stage 2 — Corrective RAG
```
Retrieve → Grade relevance → Relevant enough?
    → Yes: Generate answer (verified context only)
    → No:  Rewrite query → retry (up to 2 attempts) → fallback if still weak
```
Adds an LLM-based relevance grader for every retrieved chunk, and a query
rewriting loop that retries retrieval with a reformulated question when
relevance is below threshold. Falls back to an explicit "I don't know"
response instead of hallucinating when no reliable context is found after
retries.

### Stage 3 — Agentic RAG
```
Agent (reasoning node, LangGraph) → decides: search / calculate / summarize / answer
    → loops back to the agent after each tool call
    → generates a final sourced answer once enough information is gathered
```
Replaces the fixed pipeline with a [LangGraph](https://langchain-ai.github.io/langgraph/)
ReAct loop. The model itself decides, at each step, whether to search the
knowledge base, run a calculation, summarize retrieved text, or answer
directly — supporting multi-step questions that combine retrieval and
reasoning (e.g. "if fine-tuning improved the score by 12 points over a
baseline of 68, what's the new score?").

---

## Project structure

```
course-qa-rag-system/
├── data/
│   └── course/                      # Source documents (PDF, MD, CSV)
│
├── src/
│   ├── ingestion/                   # File loaders (pdf, csv, docx, txt, md)
│   ├── processing/                  # Chunking (per file-type strategy)
│   ├── embedding/                   # Ollama embeddings (nomic-embed-text)
│   ├── vectorstore/                 # Qdrant client + indexing
│   ├── retrieval/                   # retrieve_data()
│   ├── grading/                     # Corrective RAG — chunk relevance grader
│   ├── correction/                  # Corrective RAG — query rewriter
│   ├── generation/                  # Prompt building + structured generation
│   ├── tools/                       # Agentic RAG — retrieval/calculator/summarizer tools
│   ├── agent/                       # Agentic RAG — LangGraph state/nodes/graph
│   └── pipeline.py                  # rag_pipeline / corrective_rag_pipeline / agentic_rag_pipeline
│
├── evaluation/
│   ├── generate_eval_dataset.py     # Synthetic eval question generation
│   ├── run_evals.py                  # LLM-as-judge faithfulness eval
│   ├── retrieval_quality.py         # Context precision/recall
│   └── eval_results/
│
├── app/
│   └── streamlit_app.py             # Chat UI (Agentic RAG)
│
├── notebooks/                       # Exploratory / step-by-step test notebooks
├── .env                              # Local config (not committed)
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.11
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Ollama](https://ollama.com)

### 1. Install and pull the required local models
```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct
```

### 2. Start Qdrant with persistent storage
```bash
docker run -d -p 6333:6333 -v qdrant_storage:/qdrant/storage --name qdrant-local qdrant/qdrant
```
The `-v` volume mount keeps data on disk, so it survives container restarts.

### 3. Create a virtual environment and install dependencies
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 4. Configure environment variables
Create a `.env` file in the project root (no API keys are required for the
local setup, but the file is used to load configuration consistently):
```
# Currently unused with local Ollama models, kept for compatibility
OPENAI_API_KEY=
```

---

## Running the pipeline

### Index the course material
Run `notebooks/03-test-embedding.ipynb` end to end. This loads all files
from `data/course/`, chunks them, embeds them, and indexes them into the
`course-qa-collection` Qdrant collection.

### Verify indexing
```python
info = client.get_collection(COLLECTION_NAME)
print(info.points_count)   # should be > 0
```

### Run the chat UI
```bash
streamlit run app/streamlit_app.py
```
Opens at `http://localhost:8501`.

### Run evaluation
- `notebooks/06-run-evaluation.ipynb` — faithfulness (LLM-as-judge)
- `notebooks/06-test-retrieval-quality.ipynb` — context precision/recall

---

## Design notes

- **Local-first:** every embedding and generation call runs through Ollama;
  no external API costs.
- **Source attribution is never model-generated text.** The model returns
  structured output referencing context indices; the app resolves those
  indices to real `source_file` / `page_number` metadata from Qdrant.
- **Every retry loop has a hard step limit** (Corrective RAG's
  `MAX_RETRIES`, Agentic RAG's `MAX_STEPS`) to prevent infinite loops if the
  model doesn't converge on an answer.
- **Persistent Qdrant storage** via Docker volume mount avoids data loss on
  container restarts.

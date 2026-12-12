# HR Policy RAG Assistant

A low-latency, guarded Retrieval-Augmented Generation (RAG) assistant for answering employee questions about company HR policies—covering **Leave**, **Work From Home**, **Probation**, **Notice Period**, **Reimbursement**, **Code of Conduct**, **Holidays**, **Maternity/Paternity Leave**, **Travel Expenses**, and the **Exit Process**.

---

## Key Features

- **Hybrid Retrieval + Metadata Scope Guardrail (`hr_assistant/vector_store.py`, `hr_assistant/tools.py`):**
  - Combines dense Jina embeddings (`jina-embeddings-v2-base-en`, 768-dim) with sparse BM25 (`Qdrant/bm25` via `FastEmbedSparse`) in **Qdrant Cloud**.
  - Hard-filters every query to `HR_POLICY_CATEGORIES` via a `KEYWORD` payload index on `metadata.policy_category`, making cross-domain noise (Finance/Sales/Operations) structurally unreachable.
- **Cross-Encoder Reranking & Relevance Gate (`hr_assistant/reranker.py`):**
  - Re-ranks shortlisted candidates (`RERANK_CANDIDATE_K=6` → `TOP_K_RESULTS=5`) using a local FastEmbed ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2` with sigmoid normalization) or Jina Rerank API (`RERANKER_PROVIDER="jina"`).
  - Enforces `RELEVANCE_THRESHOLD=0.35` so low-relevance/out-of-scope queries return `NOT_FOUND` rather than hallucinating.
- **Safety Guardrails (`hr_assistant/guardrails.py`):**
  - **Input Guardrail (`check_input`):** Screens the current question plus recent user turns (`GUARDRAIL_HISTORY_TURNS=6`) via **Google Cloud Model Armor** (or `gemini_lite` fallback), failing closed on unsafe/prompt-injection inputs.
  - **Output Guardrail (`check_output`):** Screens generated answers via Model Armor (runs asynchronously when `ASYNC_OUTPUT_GUARDRAIL=true` to avoid blocking response delivery).
- **Low-Latency Pipeline (`hr_assistant/pipeline.py`, `hr_assistant/llm.py`):**
  - **Parallel Execution:** Runs `check_input()` concurrently with `SemanticCache.lookup()` and retrieval/reranking.
  - **Embedding Deduplication (`hr_assistant/embeddings.py`):** Thread-safe LRU cache on `embed_query()` shares query embeddings between `SemanticCache` and Qdrant retrieval.
  - **Single-Call RAG & Streaming:** Eliminates the 2-turn ReAct tool-calling overhead in favor of single-call retrieve-then-generate with `st.write_stream()` in `app.py`.
  - **LiteLLM Router (`hr_assistant/llm.py`):** Automatic failover between **Groq** (`openai/gpt-oss-20b`) and **Vertex AI Gemini** (`gemini-2.5-flash` / `gemini-2.5-flash-lite`).
- **Evaluation & Red-Teaming (`hr_assistant/evaluation.py`, `redteam_test.py`):**
  - LangSmith dataset evaluation (`hr-policy-qa-gcp`, 18 QA pairs) scored for **Correctness** and **Groundedness** using `openevals` + Groq `openai/gpt-oss-120b` judge.
  - Adversarial red-team suite testing persona overrides, instruction overrides, roleplay scope escapes, data enumeration, and jailbreaks.

---

## Project Structure

```text
├── app.py                      # Streamlit chat UI (streaming + session memory)
├── main.py                     # CLI demo runner
├── ingest.py                   # Ingestion CLI entry point
├── demo_reliability.py         # Reliability & noise-filtering demo
├── redteam_test.py             # 7-attack adversarial red-team suite
├── langgraph.json              # LangGraph Studio configuration
├── requirements.txt            # Python dependencies
├── data/                       # Source HR policy documents (+ noise/)
├── results/                    # Red-team test outputs & analysis
└── hr_assistant/
    ├── config.py               # Environment settings, models, thresholds
    ├── prompts.py              # System prompts, identity lock, adaptive length
    ├── document_loader.py      # GCS raw/processed document loaders
    ├── processor.py            # PDF/DOCX/PPTX -> processed JSON parser
    ├── splitter.py             # Recursive text chunking (500 / 60)
    ├── embeddings.py           # Cached Jina embeddings client
    ├── vector_store.py         # Qdrant Cloud hybrid store & category filter
    ├── ingestion.py            # GCS upload + Qdrant collection builder
    ├── reranker.py             # Local FastEmbed / Jina cross-encoder reranker
    ├── tools.py                # Guarded search tool & retrieve_and_rerank()
    ├── llm.py                  # In-process LiteLLM Router (Groq <-> Vertex AI)
    ├── guardrails.py           # Model Armor / Gemini Lite safety checks
    ├── semantic_cache.py       # Bounded in-memory cosine similarity cache
    ├── thread_memory.py        # LangGraph InMemorySaver helpers
    ├── agent.py                # LangChain v1 agent builders
    ├── pipeline.py             # Parallelized ask(), ask_with_context(), ask_stream()
    ├── evaluation_dataset.py   # 18 human-verified HR policy QA pairs
    ├── evaluation.py           # LangSmith correctness + groundedness eval
    ├── studio_graph.py         # LangGraph Studio graph export
    ├── tracing.py              # LangSmith tracing helper
    └── logging_config.py       # Console logging setup
```

---

## Setup

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root with the required credentials:

```env
# GCP / Vertex AI / GCS / Model Armor
PROJECT_ID=your-gcp-project-id
LOCATION=us-central1
GCS_BUCKET_NAME=your-gcs-bucket
MODEL_ARMOR_LOCATION=us-central1
MODEL_ARMOR_TEMPLATE_ID=hr-assistant-guardrail

# Jina & Qdrant Cloud
JINA_API_KEY=your-jina-api-key
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key

# LLM Routing & Eval Judge
LLM_PRIMARY_PROVIDER=groq
LLM_MODEL_NAME=gemini-2.5-flash-lite
FALLBACK_MODEL_NAME=openai/gpt-oss-20b
GROQ_API_KEY=your-groq-api-key

# Optional tuning
RERANKER_PROVIDER=local
GUARDRAIL_PROVIDER=model_armor
ASYNC_OUTPUT_GUARDRAIL=true

# LangSmith (optional)
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=hr-policy-assistant
```

---

## Usage

1. **Ingest documents into GCS & Qdrant Cloud (run once):**
   ```powershell
   .\.venv\Scripts\python.exe ingest.py
   ```
2. **Run the Streamlit Web UI:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
3. **Run the CLI Demo:**
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```
4. **Run LangSmith Evaluation (Correctness + Groundedness + Latency):**
   ```powershell
   .\.venv\Scripts\python.exe -m hr_assistant.evaluation
   ```
5. **Run Adversarial Red-Team Tests:**
   ```powershell
   .\.venv\Scripts\python.exe redteam_test.py
   ```
6. **Launch LangGraph Studio (optional):**
   ```powershell
   .\.venv\Scripts\langgraph.exe dev
   ```

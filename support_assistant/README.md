# Module 3 — Support Assistant

## Overview

This module implements a grounded Zepto policy assistant using an 8-document policy corpus, local `all-MiniLM-L6-v2` embeddings, ChromaDB retrieval, LangGraph routing, Pydantic structured output, and FastAPI.

The **graded baseline** is deterministic mock mode: leave `MOCK_LLM` unset or set `MOCK_LLM=1`. No LLM API key is required for that baseline.

## Architecture: ingestion → embedding → retrieval → generation

1. **Ingestion — `ingest.py`** loads the eight files in `docs/` and uses one chunk per document.
2. **Embedding — `ingest.py`** uses `sentence-transformers` with `all-MiniLM-L6-v2` and stores the vectors in the persistent ChromaDB collection `zepto_policies` under `chroma_db/`.
3. **Routing — `graph.py`, `classify_intent`** uses the required keyword heuristic in mock mode and routes through a LangGraph conditional edge to either `retrieve_and_answer` or `direct_answer`.
4. **Retrieval — `graph.py`, `retrieve_and_answer`** embeds the query and retrieves the top 3 chunks from ChromaDB using cosine similarity.
5. **Generation — `graph.py`** uses deterministic mock generation in the graded baseline. For `MOCK_LLM=0`, the optional real-LLM path uses `prompts.py` and `llm_client.py` and retries schema validation failures up to two additional times.
6. **API — `main.py`** exposes `POST /ask` and returns the Pydantic `AnswerResponse` schema.

### Mock vs real LLM

- `MOCK_LLM` unset or `1`: keyword routing + real local retrieval + deterministic canned answer; no LLM provider call.
- `MOCK_LLM=0`: real LLM generation/classification through the optional client. API credentials must be supplied through environment variables and never committed.

## Corpus

The repository contains the required eight policy documents:

- `doc_01.txt` — Delivery Policy
- `doc_02.txt` — Returns & Refunds
- `doc_03.txt` — Membership Tiers
- `doc_04.txt` — Order Tracking
- `doc_05.txt` — Order Cancellation Policy
- `doc_06.txt` — Damaged or Missing Items
- `doc_07.txt` — Gift Cards
- `doc_08.txt` — Customer Support Hours

## Structured prompt

`prompts.py` contains the role–context–task–format–length skeleton, an explicit negative constraint not to use information outside the supplied context, and a few-shot example. It is used by the optional real-LLM path; mock mode remains deterministic as required by the assignment.

## API contract

Request:

```json
{"query": "What is your return policy?"}
```

Response schema:

```json
{
  "answer": "string",
  "sources": ["doc_02"],
  "confidence": 1.0
}
```

## Local run

From `/support_assistant`:

```bash
pip install -r requirements.txt
python ingest.py
uvicorn main:app --host 0.0.0.0 --port 7860
```

Then call the endpoint from another terminal:

```bash
curl -X POST http://localhost:7860/ask -H "Content-Type: application/json" -d "{\"query\": \"What is your return policy?\"}"
curl -X POST http://localhost:7860/ask -H "Content-Type: application/json" -d "{\"query\": \"Tell me a joke\"}"
```

### Required final verification

The two commands above must be executed on a machine with the support-assistant dependencies installed, and their **actual raw JSON responses** should be recorded below before submission.

#### Policy-question response

```text
NOT YET CAPTURED — run the command above and paste the actual JSON response here.
```

#### General-question response

```text
NOT YET CAPTURED — run the command above and paste the actual JSON response here.
```

Do not replace these with fabricated output.

## Docker

Build and run locally:

```bash
docker build -t zepto-support .
docker run -p 7860:7860 zepto-support
```

Then test `POST /ask` against the running container. The Docker build/run must be performed before final submission.

## Files

- `docs/doc_01.txt` … `doc_08.txt` — required policy corpus
- `ingest.py` — chunking, embedding, and ChromaDB storage
- `prompts.py` — structured prompt template
- `schemas.py` — Pydantic request/response models
- `graph.py` — LangGraph StateGraph with 3 nodes and conditional routing
- `llm_client.py` — optional real-LLM path and schema retry logic
- `main.py` — FastAPI wrapper
- `Dockerfile` — local container configuration

## Submission note

The optional real-LLM path and Hugging Face deployment are not required for full marks. The required baseline is the deterministic `MOCK_LLM` path plus locally runnable embeddings, ChromaDB, LangGraph, FastAPI, and Docker.

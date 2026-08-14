"""
main.py
-------
FastAPI wrapper exposing POST /ask. Run locally with:
    uvicorn main:app --host 0.0.0.0 --port 7860

Make sure you've run `python ingest.py` first so the ChromaDB collection
exists. MOCK_LLM defaults to mock mode (graded baseline) if unset.
"""
from fastapi import FastAPI
from schemas import AskRequest, AnswerResponse
from graph import run_query

app = FastAPI(title="Zepto Support Assistant")


@app.post("/ask", response_model=AnswerResponse)
def ask(request: AskRequest) -> AnswerResponse:
    return run_query(request.query)


@app.get("/health")
def health():
    return {"status": "ok"}

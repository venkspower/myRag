"""
Session 4: Retrieval microservice

Wraps the Session 3 retrieve() function behind a small internal HTTP API,
so the Go serving layer can call it over the network instead of needing
its own Python interpreter embedded, or reimplementing TF-IDF/cosine
similarity in Go. This mirrors a common real-world pattern: ML logic
stays in Python, served internally, fronted by a compiled-language API
gateway that handles public traffic, auth, and orchestration.

Usage:
    uvicorn service:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from query import load_store, retrieve, STORE_PATH

app = FastAPI(title="RAG Retrieval Service")

# Load the vector store once at startup, not per-request -- this is the
# kind of detail that matters once you're thinking about latency: a
# pickle load + TF-IDF matrix is cheap here, but for a real embedding
# index (FAISS/HNSW) you'd never want to rebuild or reload it per call.
store = load_store(STORE_PATH)


class RetrieveRequest(BaseModel):
    query: str
    k: int = 3


class Chunk(BaseModel):
    chunk_id: str
    title: str
    text: str
    score: float


class RetrieveResponse(BaseModel):
    query: str
    results: list[Chunk]


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve_endpoint(req: RetrieveRequest) -> RetrieveResponse:
    results = retrieve(req.query, store, k=req.k)
    return RetrieveResponse(query=req.query, results=results)


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(store["chunks"])}

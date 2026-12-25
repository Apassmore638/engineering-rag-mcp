"""FastAPI REST service exposing ingestion, hybrid RAG search, and cited Q&A."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .service import RagService


class IngestTextRequest(BaseModel):
    source: str = Field(..., min_length=1, max_length=256)
    text: str = Field(..., min_length=1)
    chunk_size: int = Field(default=600, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=15)


def create_app(service: RagService | None = None) -> FastAPI:
    rag = service or RagService(db_path=os.getenv("RAG_DB_PATH", "rag_index.db"))
    app = FastAPI(
        title="Engineering RAG & MCP API",
        version="0.1.0",
        description="Local-first technical documentation search & Q&A with BM25 + TF-IDF cosine hybrid retrieval.",
    )
    app.state.rag = rag

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "provider": rag.provider.name,
            "documents": len(rag.list_documents()),
        }

    @app.get("/documents")
    def list_documents() -> list[dict[str, Any]]:
        return rag.list_documents()

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, Any]:
        if not rag.delete_document(doc_id):
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"deleted": True, "doc_id": doc_id}

    @app.post("/ingest/text")
    def ingest_text(payload: IngestTextRequest) -> dict[str, Any]:
        try:
            return rag.ingest_text(
                payload.text,
                source=payload.source,
                chunk_size=payload.chunk_size,
                chunk_overlap=payload.chunk_overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest/file")
    async def ingest_file(file: UploadFile = File(...)) -> dict[str, Any]:
        suffix = Path(file.filename or "upload.txt").suffix.lower()
        if suffix not in {".md", ".markdown", ".txt", ".pdf"}:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")
        data = await file.read()
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / (file.filename or f"upload{suffix}")
            target.write_bytes(data)
            try:
                return rag.ingest_file(target)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/search")
    def search(payload: SearchRequest) -> dict[str, Any]:
        hits = rag.search(payload.query, top_k=payload.top_k)
        return {
            "query": payload.query,
            "results": [{**asdict(hit), "citation": hit.citation} for hit in hits],
        }

    @app.post("/ask")
    def ask(payload: AskRequest) -> dict[str, Any]:
        return rag.ask(payload.question, top_k=payload.top_k)

    return app


app = create_app()

"""High-level orchestration service for document ingestion, hybrid search, and cited Q&A."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from .ingestion import chunk_text, load_file_chunks
from .llm import LLMProvider, resolve_provider
from .store import HybridDocumentStore, SearchResult


class RagService:
    def __init__(
        self,
        db_path: str | Path = "rag_index.db",
        provider: LLMProvider | None = None,
    ) -> None:
        self.store = HybridDocumentStore(db_path)
        self.provider = provider or resolve_provider()

    def ingest_text(
        self,
        text: str,
        *,
        source: str,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
    ) -> dict[str, Any]:
        chunks = chunk_text(
            text,
            source=source,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError("Document text produced zero chunks.")
        count = self.store.add_chunks(chunks)
        return {"doc_id": chunks[0].doc_id, "source": source, "chunks_indexed": count}

    def ingest_file(
        self,
        path: str | Path,
        *,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
    ) -> dict[str, Any]:
        chunks = load_file_chunks(path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError(f"No extractable text found in {path}.")
        count = self.store.add_chunks(chunks)
        return {"doc_id": chunks[0].doc_id, "source": chunks[0].source, "chunks_indexed": count}

    def ingest_directory(self, directory: str | Path) -> list[dict[str, Any]]:
        root = Path(directory)
        results: list[dict[str, Any]] = []
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}:
                results.append(self.ingest_file(path))
        return results

    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.store.search(query, top_k=top_k)

    def ask(self, question: str, *, top_k: int = 4) -> dict[str, Any]:
        hits = self.store.search(question, top_k=top_k)
        answer = self.provider.synthesize(question, hits)
        return {
            "question": question,
            "provider": self.provider.name,
            "answer": answer,
            "citations": [
                {
                    **asdict(hit),
                    "citation": hit.citation,
                }
                for hit in hits
            ],
        }

    def list_documents(self) -> list[dict[str, Any]]:
        return self.store.list_documents()

    def get_document_text(self, doc_id: str) -> str | None:
        return self.store.get_document_text(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        return self.store.delete_document(doc_id)

    def close(self) -> None:
        self.store.close()

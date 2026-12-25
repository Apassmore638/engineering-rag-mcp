"""SQLite FTS5 BM25 + TF-IDF cosine hybrid search store using Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ingestion import DocumentChunk

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    source: str
    chunk_index: int
    heading: str
    page: int | None
    content: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None

    @property
    def citation(self) -> str:
        loc = f"p.{self.page}" if self.page is not None else f"chunk {self.chunk_index}"
        return f"[{self.source}:{loc}]"


class HybridDocumentStore:
    """Persistent SQLite document store with hybrid BM25 + TF-IDF cosine RRF retrieval."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading TEXT NOT NULL,
                page INTEGER,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                heading,
                source,
                content='chunks',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, content, heading, source)
                VALUES (new.id, new.content, new.heading, new.source);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, content, heading, source)
                VALUES ('delete', old.id, old.content, old.heading, old.source);
            END;
            """
        )
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.commit()

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        doc_id = chunks[0].doc_id
        source = chunks[0].source
        with self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute(
                "INSERT OR REPLACE INTO documents (doc_id, source, chunk_count) VALUES (?, ?, ?)",
                (doc_id, source, len(chunks)),
            )
            self._conn.executemany(
                """
                INSERT INTO chunks (doc_id, source, chunk_index, heading, page, content, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.doc_id,
                        c.source,
                        c.chunk_index,
                        c.heading,
                        c.page,
                        c.content,
                        json.dumps(c.metadata),
                    )
                    for c in chunks
                ],
            )
        return len(chunks)

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT doc_id, source, chunk_count, created_at FROM documents ORDER BY created_at DESC, source ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_document_text(self, doc_id: str) -> str | None:
        rows = self._conn.execute(
            "SELECT content FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC", (doc_id,)
        ).fetchall()
        if not rows:
            return None
        return "\n\n".join(r["content"] for r in rows)

    def delete_document(self, doc_id: str) -> bool:
        with self._conn:
            cur = self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def search(self, query: str, *, top_k: int = 5, rrf_k: int = 60) -> list[SearchResult]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        bm25_ranks: dict[int, int] = {}
        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in dict.fromkeys(q_tokens))
        try:
            fts_rows = self._conn.execute(
                """
                SELECT c.id, bm25(chunks_fts) AS rank_score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_query, max(20, top_k * 4)),
            ).fetchall()
            for idx, row in enumerate(fts_rows, start=1):
                bm25_ranks[int(row["id"])] = idx
        except sqlite3.OperationalError:
            bm25_ranks = {}

        # Sparse TF-IDF cosine ranking over corpus chunks
        all_rows = self._conn.execute(
            "SELECT id, doc_id, source, chunk_index, heading, page, content FROM chunks"
        ).fetchall()
        if not all_rows:
            return []

        total_docs = len(all_rows)
        doc_tokens: dict[int, Counter[str]] = {}
        df: Counter[str] = Counter()
        row_map: dict[int, sqlite3.Row] = {}

        for row in all_rows:
            rid = int(row["id"])
            row_map[rid] = row
            counts = Counter(tokenize(f"{row['heading']} {row['content']}"))
            doc_tokens[rid] = counts
            for term in counts:
                df[term] += 1

        def tfidf_vec(counts: Counter[str]) -> dict[str, float]:
            return {
                t: (1.0 + math.log(c)) * math.log((1.0 + total_docs) / (1.0 + df.get(t, 0)))
                for t, c in counts.items()
                if t in df
            }

        q_vec = tfidf_vec(Counter(q_tokens))
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))

        vector_scores: list[tuple[int, float]] = []
        if q_norm > 0:
            for rid, counts in doc_tokens.items():
                d_vec = tfidf_vec(counts)
                dot = sum(v * d_vec.get(t, 0.0) for t, v in q_vec.items())
                if dot <= 0:
                    continue
                d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
                if d_norm > 0:
                    vector_scores.append((rid, dot / (q_norm * d_norm)))

        vector_scores.sort(key=lambda pair: pair[1], reverse=True)
        vector_ranks = {rid: rank for rank, (rid, _) in enumerate(vector_scores[: max(20, top_k * 4)], start=1)}

        candidates = set(bm25_ranks) | set(vector_ranks)
        fused: list[tuple[int, float]] = []
        for rid in candidates:
            score = 0.0
            if rid in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[rid])
            if rid in vector_ranks:
                score += 1.0 / (rrf_k + vector_ranks[rid])
            fused.append((rid, score))

        fused.sort(key=lambda pair: pair[1], reverse=True)

        results: list[SearchResult] = []
        for rid, score in fused[:top_k]:
            row = row_map[rid]
            results.append(
                SearchResult(
                    doc_id=row["doc_id"],
                    source=row["source"],
                    chunk_index=int(row["chunk_index"]),
                    heading=row["heading"],
                    page=row["page"],
                    content=row["content"],
                    score=round(score, 6),
                    bm25_rank=bm25_ranks.get(rid),
                    vector_rank=vector_ranks.get(rid),
                )
            )
        return results

    def close(self) -> None:
        self._conn.close()

"""Document ingestion and overlapping chunking for Markdown, text, and PDF files."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    source: str
    chunk_index: int
    heading: str
    page: int | None
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        loc = f"p.{self.page}" if self.page is not None else f"chunk {self.chunk_index}"
        return f"[{self.source}:{loc}]"


def make_doc_id(source: str, raw_text: str) -> str:
    digest = hashlib.sha256(f"{source}\0{raw_text}".encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "-", Path(source).stem.lower()).strip("-") or "doc"
    return f"{slug}-{digest}"


def chunk_text(
    text: str,
    *,
    source: str,
    doc_id: str | None = None,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    page: int | None = None,
    start_index: int = 0,
    extra_metadata: dict[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks while tracking the latest Markdown heading."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    resolved_id = doc_id or make_doc_id(source, cleaned)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]

    chunks: list[DocumentChunk] = []
    current_heading = ""
    buffer = ""
    idx = start_index

    def flush(buf: str) -> str:
        nonlocal idx
        content = buf.strip()
        if not content:
            return ""
        chunks.append(
            DocumentChunk(
                doc_id=resolved_id,
                source=source,
                chunk_index=idx,
                heading=current_heading,
                page=page,
                content=content,
                metadata=dict(extra_metadata or {}),
            )
        )
        idx += 1
        if chunk_overlap == 0 or len(content) <= chunk_overlap:
            return ""
        tail = content[-chunk_overlap:]
        first_space = tail.find(" ")
        return tail[first_space + 1 :].strip() if first_space != -1 else tail.strip()

    for para in paragraphs:
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", para.splitlines()[0])
        if heading_match:
            current_heading = heading_match.group(2).strip()

        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue

        if buffer:
            overlap = flush(buffer)
            buffer = f"{overlap}\n\n{para}".strip() if overlap else para
        else:
            buffer = para

        while len(buffer) > chunk_size:
            window = buffer[:chunk_size]
            split_at = window.rfind(" ")
            if split_at < chunk_size // 2:
                split_at = chunk_size
            head = buffer[:split_at]
            remainder = buffer[split_at:].strip()
            overlap = flush(head)
            buffer = f"{overlap} {remainder}".strip() if overlap else remainder

    if buffer.strip():
        flush(buffer)

    return chunks


def load_file_chunks(
    path: str | Path,
    *,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Load a .md, .txt, or .pdf file into DocumentChunk objects."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    source = file_path.name

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        all_text = "\n".join((p.extract_text() or "") for p in reader.pages)
        doc_id = make_doc_id(source, all_text)
        chunks: list[DocumentChunk] = []
        next_index = 0
        for page_num, page_obj in enumerate(reader.pages, start=1):
            page_text = (page_obj.extract_text() or "").strip()
            if not page_text:
                continue
            page_chunks = chunk_text(
                page_text,
                source=source,
                doc_id=doc_id,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                page=page_num,
                start_index=next_index,
            )
            chunks.extend(page_chunks)
            next_index += len(page_chunks)
        return chunks

    if suffix in {".md", ".markdown", ".txt", ".rst"}:
        raw = file_path.read_text(encoding="utf-8")
        return chunk_text(
            raw,
            source=source,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    raise ValueError(f"Unsupported file extension: '{suffix}'. Expected .md, .txt, or .pdf.")

from pathlib import Path

import pytest

from engineering_rag_mcp.ingestion import chunk_text, load_file_chunks


def test_chunk_text_tracks_headings_and_overlaps() -> None:
    md = (
        "# Power Management\n\n"
        + ("Stepper motors reduce hold current to 40 percent after 500 ms idle. " * 12)
        + "\n\n## Thermal Limits\n\n"
        + ("Driver junction temperature must remain below 75 C during standby. " * 6)
    )
    chunks = chunk_text(md, source="guide.md", chunk_size=350, chunk_overlap=60)
    assert len(chunks) >= 3
    assert all(c.source == "guide.md" for c in chunks)
    assert any("Thermal Limits" in c.heading for c in chunks)
    assert chunks[0].citation == "[guide.md:chunk 0]"


def test_chunk_text_empty_returns_empty_list() -> None:
    assert chunk_text("   \n\n  ", source="empty.md") == []


def test_load_file_chunks_markdown_and_pdf(tmp_path: Path) -> None:
    md_path = tmp_path / "spec.md"
    md_path.write_text("# Spec\n\nOPC UA polling runs at 250 ms intervals.", encoding="utf-8")
    md_chunks = load_file_chunks(md_path)
    assert len(md_chunks) == 1
    assert "250 ms" in md_chunks[0].content

    # Generate a real minimal PDF via reportlab (or skip cleanly if unavailable)
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    pdf_path = tmp_path / "manual.pdf"
    c = reportlab.Canvas(str(pdf_path))
    c.drawString(72, 720, "Emergency stop relay opens within 15 milliseconds.")
    c.showPage()
    c.save()

    pdf_chunks = load_file_chunks(pdf_path)
    assert len(pdf_chunks) == 1
    assert pdf_chunks[0].page == 1
    assert pdf_chunks[0].citation == "[manual.pdf:p.1]"
    assert "15 milliseconds" in pdf_chunks[0].content

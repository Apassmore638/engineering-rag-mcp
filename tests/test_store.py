from pathlib import Path

from engineering_rag_mcp.service import RagService

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def test_hybrid_search_and_cited_answer_on_sample_docs(tmp_path: Path) -> None:
    rag = RagService(db_path=tmp_path / "rag.db")
    try:
        ingested = rag.ingest_directory(SAMPLE_DIR)
        assert len(ingested) == 3

        hits = rag.search("stepper idle hold current temperature", top_k=3)
        assert hits
        assert hits[0].source == "stepper_motor_tuning_guide.md"
        assert hits[0].bm25_rank is not None
        assert hits[0].vector_rank is not None

        qa = rag.ask("What happens when the PLC misses three heartbeats?", top_k=3)
        assert qa["provider"] == "extractive-offline"
        assert "industrial_safety_interlocks.md" in qa["answer"]
        assert qa["citations"]
    finally:
        rag.close()


def test_delete_document_removes_from_index(tmp_path: Path) -> None:
    rag = RagService(db_path=tmp_path / "rag.db")
    try:
        info = rag.ingest_text("Modbus TCP port defaults to 502.", source="modbus.md")
        assert rag.search("Modbus 502")
        assert rag.delete_document(info["doc_id"]) is True
        assert rag.search("Modbus 502") == []
        assert rag.delete_document(info["doc_id"]) is False
    finally:
        rag.close()

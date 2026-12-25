from pathlib import Path

from fastapi.testclient import TestClient

from engineering_rag_mcp.api import create_app
from engineering_rag_mcp.service import RagService


def test_fastapi_lifecycle(tmp_path: Path) -> None:
    service = RagService(db_path=tmp_path / "api.db")
    client = TestClient(create_app(service))
    try:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        ingest = client.post(
            "/ingest/text",
            json={
                "source": "pump_spec.md",
                "text": "# Cooling Loop\n\nNominal coolant flow rate is 4.2 liters per minute.",
            },
        )
        assert ingest.status_code == 200
        doc_id = ingest.json()["doc_id"]

        search = client.post("/search", json={"query": "coolant flow rate", "top_k": 3})
        assert search.status_code == 200
        results = search.json()["results"]
        assert results
        assert results[0]["source"] == "pump_spec.md"

        ask = client.post("/ask", json={"question": "What is the nominal coolant flow rate?"})
        assert ask.status_code == 200
        assert "4.2 liters per minute" in ask.json()["answer"]

        docs = client.get("/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 1

        deleted = client.delete(f"/documents/{doc_id}")
        assert deleted.status_code == 200
        assert client.get("/documents").json() == []
    finally:
        service.close()

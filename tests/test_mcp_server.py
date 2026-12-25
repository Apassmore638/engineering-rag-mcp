import json
from pathlib import Path

from engineering_rag_mcp.mcp_server import McpRagServer
from engineering_rag_mcp.service import RagService


def test_mcp_jsonrpc_handshake_tools_and_resources(tmp_path: Path) -> None:
    service = RagService(db_path=tmp_path / "mcp.db")
    server = McpRagServer(service)
    try:
        init = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init is not None
        assert init["result"]["serverInfo"]["name"] == "engineering-rag-mcp"

        # Notification returns None
        assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        tools = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools["result"]["tools"]}
        assert {"search_docs", "ask_docs", "list_documents", "ingest_markdown"} <= tool_names

        ing = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "ingest_markdown",
                    "arguments": {
                        "source": "watchdog.md",
                        "text": "Watchdog heartbeat interval is 1000 ms with a 3-miss fault latch.",
                    },
                },
            }
        )
        ing_data = json.loads(ing["result"]["content"][0]["text"])
        doc_id = ing_data["doc_id"]

        ask = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "ask_docs", "arguments": {"question": "What is the watchdog heartbeat interval?"}},
            }
        )
        ask_data = json.loads(ask["result"]["content"][0]["text"])
        assert "1000 ms" in ask_data["answer"]

        res_list = server.handle_message({"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
        assert res_list["result"]["resources"][0]["uri"] == f"doc://{doc_id}"

        res_read = server.handle_message(
            {"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": f"doc://{doc_id}"}}
        )
        assert "1000 ms" in res_read["result"]["contents"][0]["text"]
    finally:
        service.close()

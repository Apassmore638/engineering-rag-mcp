"""Spec-compliant JSON-RPC 2.0 MCP stdio server exposing RAG search & Q&A tools."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .service import RagService

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "engineering-rag-mcp", "version": "0.1.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_docs",
        "description": "Run hybrid BM25 + TF-IDF cosine search across indexed engineering documentation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Technical search query"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ask_docs",
        "description": "Answer an engineering question using retrieved document excerpts with inline citations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Engineering question to answer"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 15, "default": 4},
            },
            "required": ["question"],
        },
    },
    {
        "name": "list_documents",
        "description": "List all currently indexed engineering documents and their chunk counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "ingest_markdown",
        "description": "Index raw Markdown or plain-text engineering documentation into the RAG store.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Document filename or identifier"},
                "text": {"type": "string", "description": "Full Markdown or plain-text content"},
            },
            "required": ["source", "text"],
        },
    },
]


class McpRagServer:
    def __init__(self, service: RagService) -> None:
        self.service = service

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications carry no id and expect no response
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                return self._ok(
                    msg_id,
                    {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}, "resources": {}},
                        "serverInfo": SERVER_INFO,
                    },
                )
            if method == "ping":
                return self._ok(msg_id, {})
            if method == "tools/list":
                return self._ok(msg_id, {"tools": TOOLS})
            if method == "tools/call":
                return self._handle_tool_call(msg_id, params)
            if method == "resources/list":
                docs = self.service.list_documents()
                return self._ok(
                    msg_id,
                    {
                        "resources": [
                            {
                                "uri": f"doc://{d['doc_id']}",
                                "name": d["source"],
                                "mimeType": "text/plain",
                                "description": f"{d['chunk_count']} indexed chunks",
                            }
                            for d in docs
                        ]
                    },
                )
            if method == "resources/read":
                uri = str(params.get("uri", ""))
                if not uri.startswith("doc://"):
                    return self._err(msg_id, -32602, f"Unsupported resource URI: {uri}")
                doc_id = uri.removeprefix("doc://")
                text = self.service.get_document_text(doc_id)
                if text is None:
                    return self._err(msg_id, -32002, f"Resource not found: {uri}")
                return self._ok(
                    msg_id,
                    {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]},
                )
            return self._err(msg_id, -32601, f"Method not found: {method}")
        except Exception as exc:
            return self._err(msg_id, -32603, str(exc))

    def _handle_tool_call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments") or {}

        if name == "search_docs":
            hits = self.service.search(str(args["query"]), top_k=int(args.get("top_k", 5)))
            payload = [{**asdict(h), "citation": h.citation} for h in hits]
            return self._tool_text(msg_id, json.dumps(payload, indent=2))
        if name == "ask_docs":
            result = self.service.ask(str(args["question"]), top_k=int(args.get("top_k", 4)))
            return self._tool_text(msg_id, json.dumps(result, indent=2))
        if name == "list_documents":
            return self._tool_text(msg_id, json.dumps(self.service.list_documents(), indent=2))
        if name == "ingest_markdown":
            info = self.service.ingest_text(str(args["text"]), source=str(args["source"]))
            return self._tool_text(msg_id, json.dumps(info, indent=2))

        return self._err(msg_id, -32602, f"Unknown tool: {name}")

    @staticmethod
    def _tool_text(msg_id: Any, text: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": False},
        }

    @staticmethod
    def _ok(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _err(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def main() -> None:
    db_path = os.getenv("RAG_DB_PATH", "rag_index.db")
    service = RagService(db_path=db_path)

    sample_dir = os.getenv("RAG_PRELOAD_DIR")
    if sample_dir and Path(sample_dir).is_dir() and not service.list_documents():
        service.ingest_directory(sample_dir)

    server = McpRagServer(service)
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        response = server.handle_message(msg)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

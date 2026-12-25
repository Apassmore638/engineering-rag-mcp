# Engineering RAG & MCP Server

[![Python CI](https://github.com/Apassmore638/engineering-rag-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Apassmore638/engineering-rag-mcp/actions/workflows/ci.yml)

A local-first **Python 3.12** technical documentation Retrieval-Augmented Generation (**RAG**) engine pairing **SQLite FTS5 (BM25)** + **TF-IDF cosine** hybrid search (**Reciprocal Rank Fusion**), a **FastAPI** REST API, pluggable **OpenAI / Anthropic / Gemini** LLM synthesis (with a deterministic zero-key extractive fallback), and a spec-compliant **JSON-RPC 2.0 MCP stdio server**.

---

## Architecture

```mermaid
flowchart LR
    DOCS["PDF / Markdown / Text<br/>Engineering Docs"] --> ING["Chunking & Metadata<br/>(ingestion.py)"]
    ING --> DB[("SQLite + FTS5<br/>Hybrid Store")]
    Q["Query / Tool Call"] --> RRF["BM25 + TF-IDF Cosine<br/>Reciprocal Rank Fusion"]
    DB --> RRF
    RRF --> LLM["LLM Provider<br/>(OpenAI · Anthropic · Gemini · Offline)"]
    LLM --> API["FastAPI REST API<br/>(/search, /ask, /ingest)"]
    LLM --> MCP["MCP Stdio Server<br/>(JSON-RPC 2.0)"]
```

---

## Features

- **Document Ingestion:** Overlapping paragraph-aware chunker tracking Markdown headings and PDF page numbers (via `pypdf`).
- **Hybrid Retrieval (No External Vector DB Required):** Combines SQLite **FTS5 BM25** full-text ranking with sparse **TF-IDF cosine similarity** via **Reciprocal Rank Fusion (RRF)** for crisp exact-term and semantic recall.
- **Pluggable LLM Providers:** Automatically uses `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` when set, and cleanly falls back to a deterministic cited extractive synthesizer (`[source:chunk]` / `[source:p.N]`) offline.
- **Dual Interface:**
  - **FastAPI REST API:** `/health`, `/documents`, `/ingest/text`, `/ingest/file`, `/search`, `/ask`
  - **MCP Stdio Server:** `search_docs`, `ask_docs`, `list_documents`, `ingest_markdown`, plus `resources/list` and `resources/read` (`doc://...`).

---

## Quick Start

```bash
# Install editable package + dev dependencies
pip install -e ".[dev]"

# Run full pytest suite
pytest -v

# Start FastAPI server (auto-docs at /docs)
uvicorn engineering_rag_mcp.api:app --reload
```

### MCP Client Configuration (Claude Desktop / Cursor / Antigravity)

```json
{
  "mcpServers": {
    "engineering-rag": {
      "command": "python",
      "args": ["-m", "engineering_rag_mcp.mcp_server"],
      "env": {
        "RAG_DB_PATH": "./rag_index.db",
        "RAG_PRELOAD_DIR": "./sample_docs"
      }
    }
  }
}
```

### Included Sample Docs (`sample_docs/`)
- `opcua_telemetry_spec.md` — Topic hierarchy, OPC UA polling intervals, retry/backoff
- `stepper_motor_tuning_guide.md` — Microstepping, accel ramps, idle hold current
- `industrial_safety_interlocks.md` — Dual-channel E-stop, thermal cutouts, watchdog heartbeat

---

## License

MIT — © 2026 Abraham Passmore

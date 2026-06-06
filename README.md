# my_rag (local RAG database)

This repo provides a local RAG store and MCP service:

- Qdrant vector database, run with Docker Compose
- fastembed local embeddings
- Optional Ollama answering over retrieved context
- OpenClaw/MCP tools for querying and ingesting knowledge by domain

Main entry points:

- `ragdb.py`: create, ingest, query, list, and delete Qdrant collections
- `rag_answer.py`: retrieve from Qdrant and ask an Ollama model to answer with citations
- `rag_mcp_server.py`: MCP stdio server exposing knowledge query and ingest tools
- `agent_self_ingest.py`: update-safe OpenClaw workspace knowledge sync helper
- `export_main_assistant_outputs.py`: export main assistant session outputs into workspace knowledge
- `scripts/rag_sync_crons.sh`: manage the known OpenClaw RAG sync cron jobs

## Start Qdrant

```bash
docker compose up -d
```

Qdrant REST/UI is available at `http://localhost:6333`. gRPC is exposed on `6334`.

## Python Setup

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python -m venv .venv
./.venv/bin/python -m pip install -U pip
./.venv/bin/python -m pip install -r requirements.txt
```

Dependencies are intentionally small:

- `qdrant-client`
- `fastembed`
- `mcp`

## Create Collection And Ingest Docs

```bash
./.venv/bin/python ragdb.py init
./.venv/bin/python ragdb.py ingest sample_docs --source-root sample_docs
```

Notes:

- The embedding model matters: `RAG_EMBED_MODEL` must be the same for ingest and retrieval.
- Chunking defaults are `--chunk-size 1200` and `--overlap 200` characters, with paragraph/line-aware boundaries.
- Ingest defaults include `.txt`, `.md`, `.markdown`, `.patch`, and `.diff`.
- `ragdb.py init --recreate` drops and recreates the collection.
- `ragdb.py list` lists collections.
- `ragdb.py delete --yes` deletes the configured collection.

### Metadata Tags For Logical Isolation

You can tag each ingested document with metadata and let the MCP server enforce access control per agent.

Example: ingest documents only for the news bot:

```bash
./.venv/bin/python ragdb.py ingest sample_docs \
  --source-root sample_docs \
  --domain news \
  --source-tag tech_blog \
  --accessible-by News_bot
```

Equivalent JSON-style metadata:

```bash
./.venv/bin/python ragdb.py ingest sample_docs \
  --source-root sample_docs \
  --metadata-json '{"domain":"news","source":"tech_blog","accessible_by":["News_bot"]}'
```

Recommended tagging patterns:

- main/shared assistant: `--domain main`
- news: `--domain news --accessible-by News_bot`
- social: `--domain social --accessible-by Social_bot`
- stock: `--domain stock --accessible-by Stock_bot`

The ingester stores the original metadata and derives normalized access keys. MCP queries using `agent_role` values like `main`, `news`, `social`, or `stock` only see documents they are allowed to access. Use `agent_role: "all"` only when intentionally bypassing logical isolation.

## Query

Vector search only:

```bash
./.venv/bin/python ragdb.py query "what is this project?"
./.venv/bin/python ragdb.py query --limit 10 --snippet-chars 500 "TCP AO"
```

RAG answer with Ollama:

```bash
# If Ollama already runs as a background service, skip this.
ollama serve

# Optional: install the default model used by this repo.
ollama pull llama3.1

./.venv/bin/python rag_answer.py "what is this project?"
./.venv/bin/python rag_answer.py --k 10 "summarize the sample_docs"
```

`rag_answer.py` prints the model answer and then a `Sources:` section. The prompt asks the model to cite sources like `[1]`, `[2]`, etc.

## MCP Server

`rag_mcp_server.py` exposes three tools over stdio:

- `query_knowledge_base`: query the local RAG store with agent-role filtering
- `ingest_knowledge_base`: ingest fetched or generated documents
- `ingest_knowledge_base_with_dedup`: ingest documents after same-domain vector duplicate checks

The included `config/mcporter.json` registers the server as `my_rag`:

```json
{
  "mcpServers": {
    "my_rag": {
      "command": "/opt/homebrew/Caskroom/miniforge/base/bin/python",
      "args": [
        "/Users/fanyadan/home_B/my_rag/rag_mcp_server.py"
      ]
    }
  },
  "imports": []
}
```

Ensure Qdrant is running and the collection exists before using MCP ingest:

```bash
docker compose up -d
./.venv/bin/python ragdb.py init
```

### MCP Query

Example MCP tool arguments:

```json
{
  "query": "what changed in the TCP patch?",
  "agent_role": "main",
  "limit": 5
}
```

The MCP server first tries vector search. If the embedding model cannot initialize, query falls back to offline keyword search over Qdrant payloads.

### MCP Ingest

Hermes/news fetchers or other agents can call `ingest_knowledge_base` after fetching an article:

```json
{
  "domain": "news",
  "source_tag": "hermes_news_fetcher",
  "documents": [
    {
      "document_path": "https://example.com/news/story-123",
      "url": "https://example.com/news/story-123",
      "title": "Example story",
      "published_at": "2026-06-03T10:00:00Z",
      "source_name": "Example News",
      "content": "Full fetched article text goes here.",
      "metadata": {
        "fetcher": "rag-guarded-news-fetcher"
      }
    }
  ]
}
```

For `domain: "news"`, the MCP ingester defaults access to `News_bot` and also stores normalized `allowed_agents` so `agent_role: "news"` can query those documents. By default, ingest replaces older chunks with the same `document_path` plus `domain`, so use a stable canonical URL or article ID for `document_path`.

### MCP Ingest With Dedup

Use `ingest_knowledge_base_with_dedup` when fetched documents may overlap:

```json
{
  "domain": "news",
  "source_tag": "hermes_news_fetcher",
  "dedup_threshold": 0.82,
  "replace_existing": true,
  "documents": [
    {
      "document_path": "https://example.com/news/story-123",
      "title": "Example story",
      "content": "Full fetched article text goes here."
    }
  ]
}
```

Dedup checks a sample of each document against existing same-domain vectors and against other accepted documents in the same request. Similar different documents are skipped. The same `document_path` is still allowed to update when `replace_existing` is true.

## OpenClaw Self-Ingest

Use `agent_self_ingest.py` when an OpenClaw agent writes knowledge files and needs to update the RAG store.

Single file:

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python agent_self_ingest.py \
  --domain news \
  --path /Users/fanyadan/.openclaw/workspace-news/knowledge/example.md
```

Directory sync:

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python agent_self_ingest.py \
  --domain news \
  --sync
```

Dry-run a sync:

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python agent_self_ingest.py \
  --domain news \
  --sync \
  --dry-run
```

Supported domains are `main`, `news`, `social`, and `stock`. Defaults:

- `main`: workspace `/Users/fanyadan/.openclaw/workspace`, source tag `workspace_main`, no default `accessible_by`
- `news`: workspace `/Users/fanyadan/.openclaw/workspace-news`, source tag `workspace_news`, `News_bot`
- `social`: workspace `/Users/fanyadan/.openclaw/workspace-social`, source tag `workspace_social`, `Social_bot`
- `stock`: workspace `/Users/fanyadan/.openclaw/workspace-stock`, source tag `workspace_stock`, `Stock_bot`

When `--sync` is used, the helper:

- processes only new or changed files
- deletes vectors for tracked files that were deleted locally
- writes sync state to `<workspace>/memory/rag-sync-state.json` by default
- supports `--state-file` to override the state path

Without `--sync`, the helper remains update-safe for the selected files: it deletes older vectors for the same `metadata.document_path` plus `metadata.domain` before writing new chunks.

## Export Main Assistant Outputs

`export_main_assistant_outputs.py` reads main OpenClaw session JSONL files from:

```text
/Users/fanyadan/.openclaw/agents/main/sessions
```

It writes assistant-only Markdown outputs to:

```text
/Users/fanyadan/.openclaw/workspace/knowledge/openclaw_bot
```

Run:

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python export_main_assistant_outputs.py
```

The exporter omits user messages, tool calls, thinking traces, and `NO_REPLY` markers.

## RAG Sync Cron Helper

`scripts/rag_sync_crons.sh` manages the currently known OpenClaw cron jobs for the four RAG domains.

```bash
./scripts/rag_sync_crons.sh ids
./scripts/rag_sync_crons.sh list
./scripts/rag_sync_crons.sh pause
./scripts/rag_sync_crons.sh resume
./scripts/rag_sync_crons.sh run
./scripts/rag_sync_crons.sh run-wait
```

The helper hardcodes current cron job IDs. If those jobs are deleted and recreated, update the IDs in the script.

## Configuration

Shared settings:

- `QDRANT_URL` default: `http://localhost:6333`
- `QDRANT_COLLECTION` default: `rag_docs`
- `RAG_EMBED_MODEL` default: `BAAI/bge-small-en-v1.5`; must match ingest and retrieval
- `FASTEMBED_CACHE_DIR` default: `~/.cache/fastembed`

Ollama answering (`rag_answer.py`):

- `OLLAMA_URL` default: `http://localhost:11434`
- `OLLAMA_MODEL` optional; if unset, `rag_answer.py` tries `llama3.1`, then picks an installed model if available

MCP ingest and dedup (`rag_mcp_server.py`):

- `RAG_MCP_INGEST_CHUNK_SIZE` default: `1200`
- `RAG_MCP_INGEST_OVERLAP` default: `200`
- `RAG_MCP_DEDUP_THRESHOLD` default: `0.82`
- `RAG_MCP_DEDUP_SAMPLE_CHARS` default: `600`
- `RAG_MCP_MIN_DEDUP_CHARS` default: `80`
- `RAG_MCP_MAX_INGEST_DOCUMENTS` default: `50`
- `RAG_MCP_MAX_INGEST_CHARS_PER_DOCUMENT` default: `1000000`

Example:

```bash
QDRANT_COLLECTION=rag_docs \
RAG_EMBED_MODEL=BAAI/bge-small-en-v1.5 \
OLLAMA_URL=http://localhost:11434 \
OLLAMA_MODEL=llama3.1 \
./.venv/bin/python rag_answer.py "what files are in this repo and what do they do?"
```

## Tests

```bash
./.venv/bin/python -m unittest discover tests
```

## License

Licensed under the [Apache License 2.0](LICENSE).

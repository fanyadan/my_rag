# my_rag (local RAG database)

This repo provides a tiny local RAG setup:
- Qdrant (vector DB, via Docker)
- fastembed (local embeddings)
- Ollama (optional, for LLM answering)

There are two entry points:
- `ragdb.py`: create/ingest/query the vector DB
- `rag_answer.py`: retrieve from Qdrant and ask an Ollama model to answer using the retrieved context

## Start Qdrant

```bash
docker compose up -d
```

Qdrant UI/REST will be on `http://localhost:6333`.

## Python setup

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python -m venv .venv
./.venv/bin/python -m pip install -U pip
./.venv/bin/python -m pip install -r requirements.txt
```

## Create collection + ingest docs

```bash
./.venv/bin/python ragdb.py init
./.venv/bin/python ragdb.py ingest sample_docs --source-root sample_docs
```

Notes:
- The embedding model matters: `RAG_EMBED_MODEL` must be the same for ingest + retrieval.
- Chunking defaults are `--chunk-size 1200` and `--overlap 200` (characters), with paragraph/line-aware boundaries.
- Ingest defaults include `.txt`, `.md`, `.markdown`, `.patch`, and `.diff`.

### Metadata tags for logical isolation

You can tag each ingested document with metadata and then let the MCP server enforce access control per agent.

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

- main/shared assistant: `--domain main` (isolated to `agent_role=main` unless you explicitly use `agent_role=all`)

- news: `--domain news --accessible-by News_bot`
- social: `--domain social --accessible-by Social_bot`
- stock: `--domain stock --accessible-by Stock_bot`

The ingester stores the original metadata and also derives normalized access keys so MCP queries using agent roles like `news`, `social`, or `stock` only see the documents they are allowed to access.

### Agent self-ingest helper

For OpenClaw workspaces, use `agent_self_ingest.py` when an agent writes a new knowledge file and wants to update the RAG store immediately.

Example:

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python agent_self_ingest.py \
  --domain news \
  --path /Users/fanyadan/.openclaw/workspace-news/knowledge/example.md
```

The helper is update-safe: before ingesting a file, it deletes older vectors for the same `metadata.document_path` + `metadata.domain`, so agents can re-run it after editing a file without accumulating duplicates.

### MCP ingest for Hermes/news fetchers

The MCP server exposes `ingest_knowledge_base` in addition to `query_knowledge_base`.
Hermes skills such as `rag-guarded-news-fetcher` can call it after fetching an article:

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

For `domain: "news"`, the MCP ingester defaults access to `News_bot` and also stores the normalized `allowed_agents` value that lets `agent_role: "news"` query those documents. By default, it replaces older chunks with the same `document_path` + `domain`, so use a stable canonical URL or article ID for `document_path`.

## Query (vector search only)

```bash
./.venv/bin/python ragdb.py query "what is this project?"
```

## Answer with Ollama (RAG)

1) Start Ollama and ensure you have a model installed.

```bash
# If you run Ollama as a background service already, you can skip this.
ollama serve

# Optional: install the default model used by this repo
ollama pull llama3.1
```

2) Ask a question using retrieved context + Ollama.

```bash
./.venv/bin/python rag_answer.py "what is this project?"

# retrieve more/less context
./.venv/bin/python rag_answer.py --k 10 "summarize the sample_docs"
```

`rag_answer.py` prints the model answer and then a `Sources:` section. The prompt asks the model to cite sources like `[1]`, `[2]`, etc.

### Configuration (env vars)

Both scripts share these:
- `QDRANT_URL` (default: `http://localhost:6333`)
- `QDRANT_COLLECTION` (default: `rag_docs`)
- `RAG_EMBED_MODEL` (default: `BAAI/bge-small-en-v1.5`) **must match what you used for ingest**
- `FASTEMBED_CACHE_DIR` (default: `~/.cache/fastembed`)

Ollama answering (`rag_answer.py`) additionally uses:
- `OLLAMA_URL` (default: `http://localhost:11434`)  
  Can be either the base URL (e.g. `http://localhost:11434`) or a full endpoint URL (e.g. `http://localhost:11434/api/generate`).
- `OLLAMA_MODEL` (optional)  
  If not set, `rag_answer.py` tries `llama3.1`, and if that isn't installed it will pick an installed model.

Example:

```bash
QDRANT_COLLECTION=rag_docs \
RAG_EMBED_MODEL=BAAI/bge-small-en-v1.5 \
OLLAMA_URL=http://localhost:11434 \
OLLAMA_MODEL=llama3.1 \
./.venv/bin/python rag_answer.py "what files are in this repo and what do they do?"
```

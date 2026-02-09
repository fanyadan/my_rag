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
- Chunking defaults are `--chunk-size 1200` and `--overlap 200` (characters).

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

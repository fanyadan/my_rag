# my_rag (local RAG database)

This sets up a local vector database for RAG using:
- Qdrant (Docker)
- fastembed (local embeddings)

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

## Query

```bash
./.venv/bin/python ragdb.py query "what is this project?"
```

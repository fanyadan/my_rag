#!/usr/bin/env python3
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "rag_docs")

# MUST match what you used for ingest, otherwise dimensions won't match / results will be bad
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
FASTEMBED_CACHE_DIR = os.environ.get(
    "FASTEMBED_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "fastembed"),
)

# Can be either the base URL (e.g. http://localhost:11434) or a full endpoint URL (e.g. .../api/generate)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# If not set, we'll try a sensible default and fall back to any installed model.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL")
DEFAULT_OLLAMA_MODEL = "llama3.1"


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def _ensure_scheme(url: str) -> str:
    # urlsplit() treats schemeless URLs as paths; default to http:// for convenience.
    return url if "://" in url else f"http://{url}"


def _ollama_base_url(url: str) -> str:
    """
    Normalize OLLAMA_URL to a base URL.

    Supports either a base URL (e.g. http://localhost:11434) or a full endpoint URL
    (e.g. http://localhost:11434/api/generate).
    """

    u = urlsplit(_ensure_scheme(url))
    path = (u.path or "").rstrip("/")

    for suffix in (
        "/api/generate",
        "/api/chat",
        "/api/tags",
        "/v1/chat/completions",
        "/v1/completions",
    ):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break

    return urlunsplit((u.scheme, u.netloc, path, "", ""))


def _ollama_endpoint(base_url: str, path: str) -> str:
    if not path.startswith("/"):
        raise ValueError(f"endpoint path must start with '/': {path!r}")
    return base_url.rstrip("/") + path


def _list_ollama_models(base_url: str) -> list[dict]:
    url = _ollama_endpoint(base_url, "/api/tags")
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    models: list[dict] = []
    for m in (data.get("models") or []):
        name = m.get("name") or m.get("model")
        if not name:
            continue
        models.append(
            {
                "name": name,
                "size": m.get("size"),
                "modified_at": m.get("modified_at"),
            }
        )
    return models


def _resolve_ollama_model(
    explicit_model: str | None,
    available_models: list[dict],
) -> tuple[str, str | None]:
    names = [m.get("name") for m in available_models if m.get("name")]

    if explicit_model:
        if names and explicit_model not in names:
            raise RuntimeError(
                f"OLLAMA_MODEL={explicit_model!r} not found. Available models: {', '.join(names)}"
            )
        return explicit_model, None

    # No explicit model: try DEFAULT_OLLAMA_MODEL, otherwise fall back to a model we do have.
    if names and DEFAULT_OLLAMA_MODEL in names:
        return DEFAULT_OLLAMA_MODEL, None

    if available_models:
        sized = [m for m in available_models if isinstance(m.get("size"), int) and m.get("name")]
        if sized:
            sized.sort(key=lambda m: int(m.get("size", 0)))
            picked = str(sized[0]["name"])
        else:
            picked = str(available_models[0].get("name"))

        note = (
            f"OLLAMA_MODEL not set; default {DEFAULT_OLLAMA_MODEL!r} is not installed; using {picked!r}. "
            f"(Set OLLAMA_MODEL to override or run `ollama pull {DEFAULT_OLLAMA_MODEL}`.)"
        )
        return picked, note

    # If we can't list tags, fall back to the default and let the request error speak for itself.
    return DEFAULT_OLLAMA_MODEL, None


def retrieve(question: str, k: int = 6):
    client = QdrantClient(url=QDRANT_URL)
    embedder = TextEmbedding(model_name=EMBED_MODEL, cache_dir=FASTEMBED_CACHE_DIR)

    qvec = list(embedder.embed([question]))[0]
    resp = client.query_points(
        collection_name=COLLECTION,
        query=qvec,
        limit=k,
        with_payload=True,
    )

    chunks = []
    for p in resp.points:
        payload = p.payload or {}
        chunks.append(
            {
                "source": payload.get("source", "?"),
                "chunk_index": payload.get("chunk_index", "?"),
                "text": payload.get("text", ""),
                "score": float(p.score),
            }
        )
    return chunks


def build_prompt(question: str, chunks):
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        # Keep context from blowing up your prompt
        text = (c["text"] or "").strip()
        if len(text) > 1800:
            text = text[:1800] + "…"
        context_blocks.append(f"[{i}] source={c['source']} chunk={c['chunk_index']}\n{text}")

    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no context retrieved)"

    return (
        "You are a helpful assistant.\n"
        "Use ONLY the context below. If the context is insufficient, say you don't know.\n"
        "When you use context, cite it like [1], [2], etc.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def call_ollama(prompt: str, *, base_url: str, model: str) -> str:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }
    ).encode("utf-8")

    url = _ollama_endpoint(base_url, "/api/generate")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_text = ""
        try:
            err_text = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass

        err_msg = None
        try:
            parsed = json.loads(err_text) if err_text else None
            if isinstance(parsed, dict):
                err_msg = parsed.get("error")
        except Exception:
            pass

        if err_msg:
            raise RuntimeError(f"Ollama HTTP {e.code}: {err_msg}") from None
        raise RuntimeError(f"Ollama HTTP {e.code}: {e.reason}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to reach Ollama at {url}: {e}") from None

    return str(data.get("response", "")).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    base_url = _ollama_base_url(OLLAMA_URL)
    available_models: list[dict] = []
    try:
        available_models = _list_ollama_models(base_url)
    except Exception:
        # Non-fatal: we can still try /api/generate and let it error.
        available_models = []

    try:
        model, note = _resolve_ollama_model(OLLAMA_MODEL, available_models)
    except RuntimeError as e:
        eprint(e)
        return 2

    if note:
        eprint(note)

    chunks = retrieve(args.question, k=args.k)
    prompt = build_prompt(args.question, chunks)

    try:
        answer = call_ollama(prompt, base_url=base_url, model=model)
    except RuntimeError as e:
        eprint(e)
        if available_models:
            names = ", ".join(str(m.get("name")) for m in available_models if m.get("name"))
            if names:
                eprint(f"Available models: {names}")
        return 2

    print(answer)
    print("\nSources:")
    for i, c in enumerate(chunks, start=1):
        print(f"  [{i}] {c['source']} (score={c['score']:.3f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, PointStruct, VectorParams


DEFAULT_QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
DEFAULT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "rag_docs")
DEFAULT_EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")


@dataclass(frozen=True)
class IngestedChunk:
    chunk_id: str
    source: str
    chunk_index: int
    text: str


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def _to_vector_list(vec: object) -> List[float]:
    # fastembed usually returns numpy arrays; keep this generic.
    if hasattr(vec, "tolist"):
        return vec.tolist()  # type: ignore[no-any-return]
    return list(vec)  # type: ignore[arg-type]


def chunk_text(text: str, *, chunk_size: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(n, start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(0, end - overlap)

    return chunks


def iter_files(root: Path, *, exts: Sequence[str]) -> Iterable[Path]:
    if root.is_file():
        yield root
        return

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in exts:
            yield p


def read_text_file(path: Path, *, max_bytes: int) -> str:
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"File too large ({size} bytes > {max_bytes}): {path}")

    # Best-effort UTF-8; ignore undecodable bytes.
    return path.read_text(encoding="utf-8", errors="ignore")


def get_embedder(model_name: str) -> TextEmbedding:
    # fastembed will download the model on first use.
    return TextEmbedding(model_name=model_name)


def embed_texts(embedder: TextEmbedding, texts: Sequence[str]) -> List[List[float]]:
    vectors = list(embedder.embed(list(texts)))
    return [_to_vector_list(v) for v in vectors]


def get_vector_dim(embedder: TextEmbedding) -> int:
    vec = embed_texts(embedder, ["dimension probe"])[0]
    return len(vec)


def get_client(qdrant_url: str) -> QdrantClient:
    return QdrantClient(url=qdrant_url)


def collection_exists(client: QdrantClient, collection: str) -> bool:
    if hasattr(client, "collection_exists"):
        return bool(client.collection_exists(collection))

    try:
        client.get_collection(collection)
        return True
    except UnexpectedResponse as e:
        if e.status_code == 404:
            return False
        raise


def cmd_init(args: argparse.Namespace) -> int:
    client = get_client(args.qdrant_url)
    embedder = get_embedder(args.model)
    dim = get_vector_dim(embedder)

    vectors_config = VectorParams(size=dim, distance=Distance.COSINE)

    if args.recreate:
        client.recreate_collection(collection_name=args.collection, vectors_config=vectors_config)
        print(f"Recreated collection '{args.collection}' (dim={dim}, distance=COSINE)")
        return 0

    if collection_exists(client, args.collection):
        print(f"Collection '{args.collection}' already exists")
        return 0

    client.create_collection(collection_name=args.collection, vectors_config=vectors_config)
    print(f"Created collection '{args.collection}' (dim={dim}, distance=COSINE)")
    return 0


def build_chunks(
    source_file: Path,
    *,
    chunk_size: int,
    overlap: int,
    max_bytes: int,
    source_root: Path | None,
) -> List[IngestedChunk]:
    text = read_text_file(source_file, max_bytes=max_bytes)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    if source_root is not None:
        try:
            source = str(source_file.relative_to(source_root))
        except Exception:
            source = str(source_file)
    else:
        source = str(source_file)

    out: List[IngestedChunk] = []
    for i, c in enumerate(chunks):
        out.append(
            IngestedChunk(
                chunk_id=uuid.uuid4().hex,
                source=source,
                chunk_index=i,
                text=c,
            )
        )
    return out


def upsert_chunks(
    client: QdrantClient,
    *,
    collection: str,
    embedder: TextEmbedding,
    chunks: Sequence[IngestedChunk],
) -> None:
    vectors = embed_texts(embedder, [c.text for c in chunks])

    now = int(time.time())
    points = [
        PointStruct(
            id=c.chunk_id,
            vector=v,
            payload={
                "source": c.source,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "ingested_at": now,
            },
        )
        for c, v in zip(chunks, vectors)
    ]

    client.upsert(collection_name=collection, points=points)


def cmd_ingest(args: argparse.Namespace) -> int:
    client = get_client(args.qdrant_url)

    if not collection_exists(client, args.collection):
        eprint(
            f"Collection '{args.collection}' does not exist. Run:\n"
            f"  python ragdb.py --collection {args.collection} init\n"
        )
        return 2

    embedder = get_embedder(args.model)

    root = Path(args.path).expanduser().resolve()
    if not root.exists():
        eprint(f"Path does not exist: {root}")
        return 2

    exts = tuple({e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext})
    source_root = Path(args.source_root).expanduser().resolve() if args.source_root else None

    files = list(iter_files(root, exts=exts))
    if not files:
        eprint(f"No matching files under {root} for extensions: {', '.join(exts)}")
        return 2

    total_chunks = 0
    batch: List[IngestedChunk] = []

    for f in files:
        try:
            chunks = build_chunks(
                f,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                max_bytes=args.max_bytes,
                source_root=source_root,
            )
        except Exception as e:
            eprint(f"Skipping {f}: {e}")
            continue

        if not chunks:
            continue

        for c in chunks:
            batch.append(c)
            if len(batch) >= args.batch_size:
                upsert_chunks(client, collection=args.collection, embedder=embedder, chunks=batch)
                total_chunks += len(batch)
                print(f"Upserted {total_chunks} chunks...")
                batch.clear()

    if batch:
        upsert_chunks(client, collection=args.collection, embedder=embedder, chunks=batch)
        total_chunks += len(batch)

    print(f"Done. Upserted {total_chunks} chunks into '{args.collection}'.")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    client = get_client(args.qdrant_url)

    if not collection_exists(client, args.collection):
        eprint(f"Collection '{args.collection}' does not exist.")
        return 2

    embedder = get_embedder(args.model)
    qvec = embed_texts(embedder, [args.query])[0]

    resp = client.query_points(
        collection_name=args.collection,
        query=qvec,
        limit=args.limit,
        with_payload=True,
    )
    hits = resp.points

    if not hits:
        print("No results.")
        return 0

    for i, h in enumerate(hits, start=1):
        payload = h.payload or {}
        source = payload.get("source", "?")
        chunk_index = payload.get("chunk_index", "?")
        text = payload.get("text", "")
        snippet = (text[: args.snippet_chars] + "…") if len(text) > args.snippet_chars else text

        print(f"#{i}  score={h.score:.4f}  {source} [chunk {chunk_index}]")
        print(snippet)
        print("-" * 80)

    return 0


def cmd_list(args: argparse.Namespace) -> int:
    client = get_client(args.qdrant_url)
    cols = client.get_collections().collections
    if not cols:
        print("No collections.")
        return 0

    for c in cols:
        print(c.name)
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    client = get_client(args.qdrant_url)
    if not collection_exists(client, args.collection):
        print(f"Collection '{args.collection}' does not exist")
        return 0

    if not args.yes:
        eprint("Refusing to delete without --yes")
        return 2

    client.delete_collection(collection_name=args.collection)
    print(f"Deleted collection '{args.collection}'")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local RAG vector DB helper (Qdrant + embeddings)")
    p.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL)
    p.add_argument("--collection", default=DEFAULT_COLLECTION)
    p.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="fastembed model name")

    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("init", help="Create the collection if missing")
    sp.add_argument("--recreate", action="store_true", help="Drop and recreate collection")
    sp.set_defaults(func=cmd_init)

    sp = sub.add_parser("ingest", help="Ingest .txt/.md files into the collection")
    sp.add_argument("path", help="File or directory to ingest")
    sp.add_argument("--ext", nargs="+", default=[".txt", ".md", ".markdown"], help="Extensions")
    sp.add_argument("--chunk-size", type=int, default=1200)
    sp.add_argument("--overlap", type=int, default=200)
    sp.add_argument("--batch-size", type=int, default=64)
    sp.add_argument("--max-bytes", type=int, default=5_000_000)
    sp.add_argument("--source-root", default=None, help="Store sources relative to this directory")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("query", help="Semantic search")
    sp.add_argument("query")
    sp.add_argument("--limit", type=int, default=5)
    sp.add_argument("--snippet-chars", type=int, default=240)
    sp.set_defaults(func=cmd_query)

    sp = sub.add_parser("list", help="List collections")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("delete", help="Delete collection")
    sp.add_argument("--yes", action="store_true")
    sp.set_defaults(func=cmd_delete)

    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        eprint("Interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

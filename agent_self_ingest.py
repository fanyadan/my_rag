#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from qdrant_client.http import models

import ragdb


WORKSPACE_ROOTS = {
    "main": Path("/Users/fanyadan/.openclaw/workspace"),
    "news": Path("/Users/fanyadan/.openclaw/workspace-news"),
    "social": Path("/Users/fanyadan/.openclaw/workspace-social"),
    "stock": Path("/Users/fanyadan/.openclaw/workspace-stock"),
}

DEFAULT_SOURCE_TAGS = {
    "main": "workspace_main",
    "news": "workspace_news",
    "social": "workspace_social",
    "stock": "workspace_stock",
}

DEFAULT_ACCESSIBLE_BY = {
    "main": ["all"],
    "news": ["News_bot"],
    "social": ["Social_bot"],
    "stock": ["Stock_bot"],
}

DEFAULT_SYNC_STATE_RELATIVE_PATH = Path("memory/rag-sync-state.json")


@dataclass(frozen=True)
class FileFingerprint:
    sha256: str
    size: int
    mtime_ns: int

    def as_state_entry(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
        }


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Update-safe helper for OpenClaw agents: ingest one file or one directory of knowledge "
            "into Qdrant with domain metadata and replace previous vectors for the same source."
        )
    )
    parser.add_argument("--domain", required=True, choices=sorted(WORKSPACE_ROOTS))
    parser.add_argument(
        "--path",
        default=None,
        help=(
            "File or directory to ingest. Defaults to <workspace>/knowledge if it exists, "
            "otherwise the workspace root."
        ),
    )
    parser.add_argument(
        "--workspace-root",
        default=None,
        help="Override the workspace root used for relative source paths.",
    )
    parser.add_argument("--qdrant-url", default=ragdb.DEFAULT_QDRANT_URL)
    parser.add_argument("--collection", default=ragdb.DEFAULT_COLLECTION)
    parser.add_argument("--model", default=ragdb.DEFAULT_EMBED_MODEL)
    parser.add_argument("--ext", nargs="+", default=[".md", ".txt", ".markdown"])
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    parser.add_argument("--max-bytes", type=int, default=5_000_000)
    parser.add_argument("--source-tag", default=None)
    parser.add_argument("--accessible-by", nargs="+", default=None)
    parser.add_argument("--metadata-json", default=None)
    parser.add_argument(
        "--sync",
        action="store_true",
        help=(
            "When ingesting a directory, only process new/changed files, remove vectors for tracked "
            "files deleted locally, and persist sync state."
        ),
    )
    parser.add_argument(
        "--state-file",
        default=None,
        help=(
            "Override the sync state file path used with --sync. Defaults to "
            "<workspace>/memory/rag-sync-state.json."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which files would be ingested without writing to Qdrant.",
    )
    return parser


def resolve_workspace_root(args: argparse.Namespace) -> Path:
    if args.workspace_root:
        return Path(args.workspace_root).expanduser().resolve()
    return WORKSPACE_ROOTS[args.domain]


def resolve_target_path(args: argparse.Namespace, workspace_root: Path) -> Path:
    if args.path:
        return Path(args.path).expanduser().resolve()

    knowledge_dir = workspace_root / "knowledge"
    if knowledge_dir.exists():
        return knowledge_dir
    return workspace_root


def resolve_state_file(args: argparse.Namespace, workspace_root: Path) -> Path:
    if args.state_file:
        return Path(args.state_file).expanduser().resolve()
    return (workspace_root / DEFAULT_SYNC_STATE_RELATIVE_PATH).resolve()


def normalize_exts(exts: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in exts}))


def iter_target_files(target: Path, *, exts: Sequence[str]) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(ragdb.iter_files(target, exts=exts))


def relative_source_path(path: Path, source_root: Path | None) -> str:
    if source_root is not None:
        try:
            return str(path.relative_to(source_root))
        except Exception:
            pass
    return str(path)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def fingerprint_file(path: Path) -> FileFingerprint:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return FileFingerprint(
        sha256=digest.hexdigest(),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def delete_existing_document(
    client,
    *,
    collection: str,
    document_path: str,
    domain: str,
) -> None:
    must_conditions = [
        models.FieldCondition(
            key="metadata.document_path",
            match=models.MatchValue(value=document_path),
        ),
        models.FieldCondition(
            key="metadata.domain",
            match=models.MatchValue(value=domain),
        ),
    ]
    client.delete(
        collection_name=collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=must_conditions),
        ),
        wait=True,
    )


def load_sync_state(state_file: Path) -> dict[str, Any]:
    if not state_file.exists():
        return {"version": 1, "files": {}}

    try:
        raw = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception as exc:
        eprint(f"Warning: could not read sync state from {state_file}: {exc}")
        return {"version": 1, "files": {}}

    if not isinstance(raw, dict):
        eprint(f"Warning: ignoring malformed sync state in {state_file}")
        return {"version": 1, "files": {}}

    files = raw.get("files")
    if not isinstance(files, dict):
        files = {}

    return {
        **raw,
        "version": 1,
        "files": files,
    }


def write_sync_state(
    state_file: Path,
    *,
    domain: str,
    collection: str,
    workspace_root: Path,
    target_path: Path,
    files: dict[str, dict[str, Any]],
) -> None:
    payload = {
        "version": 1,
        "domain": domain,
        "collection": collection,
        "workspace_root": str(workspace_root),
        "target_path": str(target_path),
        "updated_at": utc_now_iso(),
        "files": files,
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_file.with_name(f"{state_file.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(state_file)


def plan_sync_actions(
    files: Sequence[Path],
    *,
    previous_state_files: dict[str, Any],
    source_root: Path | None,
) -> tuple[
    dict[str, FileFingerprint],
    list[tuple[str, Path, str]],
    list[str],
    list[str],
]:
    current_fingerprints: dict[str, FileFingerprint] = {}
    pending: list[tuple[str, Path, str]] = []
    unchanged: list[str] = []

    for file_path in files:
        source = relative_source_path(file_path, source_root)
        fingerprint = fingerprint_file(file_path)
        current_fingerprints[source] = fingerprint

        previous_entry = previous_state_files.get(source)
        previous_sha256 = previous_entry.get("sha256") if isinstance(previous_entry, dict) else None
        if previous_sha256 == fingerprint.sha256:
            unchanged.append(source)
            continue

        reason = "new" if not isinstance(previous_entry, dict) else "changed"
        pending.append((source, file_path, reason))

    deleted = sorted(source for source in previous_state_files if source not in current_fingerprints)
    return current_fingerprints, pending, deleted, sorted(unchanged)


def build_ingest_metadata(args: argparse.Namespace) -> dict:
    metadata_args = argparse.Namespace(
        domain=args.domain,
        source_tag=args.source_tag or DEFAULT_SOURCE_TAGS[args.domain],
        accessible_by=args.accessible_by or DEFAULT_ACCESSIBLE_BY[args.domain],
        metadata_json=args.metadata_json,
    )
    return ragdb.build_document_metadata(metadata_args)


def main() -> int:
    args = build_parser().parse_args()

    workspace_root = resolve_workspace_root(args)
    target_path = resolve_target_path(args, workspace_root)
    state_file = resolve_state_file(args, workspace_root) if args.sync else None

    if not target_path.exists():
        eprint(f"Path does not exist: {target_path}")
        return 2

    knowledge_dir = workspace_root / "knowledge"
    if args.sync and args.path is None and not knowledge_dir.exists():
        eprint(
            f"--sync expects a knowledge directory by default, but none exists at {knowledge_dir}. "
            "Pass --path explicitly or create the directory first."
        )
        return 2

    if args.sync and not target_path.is_dir():
        eprint("--sync requires the target path to be a directory")
        return 2

    exts = normalize_exts(args.ext)
    files = iter_target_files(target_path, exts=exts)
    if not files and not args.sync:
        eprint(f"No matching files under {target_path} for extensions: {', '.join(exts)}")
        return 2

    source_root = workspace_root if target_path.is_relative_to(workspace_root) else None
    ingest_metadata = build_ingest_metadata(args)

    sync_state: dict[str, Any] | None = None
    current_fingerprints: dict[str, FileFingerprint] = {}
    pending_files: list[tuple[str, Path, str]] = []
    deleted_files: list[str] = []
    unchanged_files: list[str] = []

    if args.sync:
        sync_state = load_sync_state(state_file)
        current_fingerprints, pending_files, deleted_files, unchanged_files = plan_sync_actions(
            files,
            previous_state_files=sync_state["files"],
            source_root=source_root,
        )

    if args.dry_run:
        print(f"domain={args.domain}")
        print(f"workspace_root={workspace_root}")
        print(f"target_path={target_path}")
        print(f"files={len(files)}")
        if args.sync:
            print(f"state_file={state_file}")
            print(f"pending={len(pending_files)}")
            print(f"unchanged={len(unchanged_files)}")
            print(f"deleted={len(deleted_files)}")
            for source, _, reason in pending_files:
                print(f"[{reason}] {source}")
            for source in deleted_files:
                print(f"[deleted] {source}")
        else:
            for file_path in files:
                print(relative_source_path(file_path, source_root))
        return 0

    if args.sync and not pending_files and not deleted_files:
        print(f"No new, changed, or deleted knowledge files for domain '{args.domain}'.")
        print(f"State file: {state_file}")
        return 0

    client = ragdb.get_client(args.qdrant_url)
    if not ragdb.collection_exists(client, args.collection):
        eprint(
            f"Collection '{args.collection}' does not exist. Run:\n"
            f"  /opt/homebrew/Caskroom/miniforge/base/bin/python ragdb.py --collection {args.collection} init\n"
        )
        return 2

    total_files = 0
    total_chunks = 0
    total_deleted = 0

    if args.sync:
        successful_sync_entries: dict[str, dict[str, Any]] = {}

        for source in deleted_files:
            delete_existing_document(
                client,
                collection=args.collection,
                document_path=source,
                domain=args.domain,
            )
            total_deleted += 1
            print(f"Removed {source} (deleted locally)")

        embedder = ragdb.get_embedder(args.model) if pending_files else None

        for source, file_path, reason in pending_files:
            try:
                delete_existing_document(
                    client,
                    collection=args.collection,
                    document_path=source,
                    domain=args.domain,
                )
                chunks = ragdb.build_chunks(
                    file_path,
                    chunk_size=args.chunk_size,
                    overlap=args.overlap,
                    max_bytes=args.max_bytes,
                    source_root=source_root,
                    base_metadata=ingest_metadata,
                )
            except Exception as exc:
                eprint(f"Skipping {file_path}: {exc}")
                continue

            if not chunks:
                successful_sync_entries[source] = current_fingerprints[source].as_state_entry()
                print(f"Synced {source} (0 chunks; existing vectors cleared, reason={reason})")
                continue

            ragdb.upsert_chunks(
                client,
                collection=args.collection,
                embedder=embedder,
                chunks=chunks,
            )
            successful_sync_entries[source] = current_fingerprints[source].as_state_entry()
            total_files += 1
            total_chunks += len(chunks)
            print(f"Ingested {source} ({len(chunks)} chunks, reason={reason})")

        next_state_files: dict[str, dict[str, Any]] = {}
        for source in unchanged_files:
            next_state_files[source] = current_fingerprints[source].as_state_entry()
        next_state_files.update(successful_sync_entries)

        write_sync_state(
            state_file,
            domain=args.domain,
            collection=args.collection,
            workspace_root=workspace_root,
            target_path=target_path,
            files=next_state_files,
        )

        print(
            f"Done. Synced domain '{args.domain}': {total_files} file(s) ingested, "
            f"{total_chunks} chunk(s), {total_deleted} deleted file(s) removed, "
            f"{len(unchanged_files)} unchanged file(s)."
        )
        print(f"State file: {state_file}")
        return 0

    embedder = ragdb.get_embedder(args.model)

    for file_path in files:
        source = relative_source_path(file_path, source_root)
        try:
            delete_existing_document(
                client,
                collection=args.collection,
                document_path=source,
                domain=args.domain,
            )
            chunks = ragdb.build_chunks(
                file_path,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                max_bytes=args.max_bytes,
                source_root=source_root,
                base_metadata=ingest_metadata,
            )
        except Exception as exc:
            eprint(f"Skipping {file_path}: {exc}")
            continue

        if not chunks:
            continue

        ragdb.upsert_chunks(
            client,
            collection=args.collection,
            embedder=embedder,
            chunks=chunks,
        )
        total_files += 1
        total_chunks += len(chunks)
        print(f"Ingested {source} ({len(chunks)} chunks)")

    print(
        f"Done. Ingested {total_files} file(s), {total_chunks} chunk(s) "
        f"into '{args.collection}' for domain '{args.domain}'."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

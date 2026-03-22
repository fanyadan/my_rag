#!/usr/bin/env python3

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

SESSIONS_DIR = Path("/Users/fanyadan/.openclaw/agents/main/sessions")
OUTPUT_ROOT = Path("/Users/fanyadan/.openclaw/workspace/knowledge/openclaw_bot")
FINAL_BLOCK_RE = re.compile(r"<final>(.*?)</final>", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def iter_session_files() -> list[Path]:
    return sorted(path for path in SESSIONS_DIR.glob("*.jsonl") if path.is_file())


def load_json_lines(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                eprint(f"Warning: skipping malformed JSON in {path} line {line_number}: {exc}")
                continue
            if isinstance(payload, dict):
                events.append(payload)
    return events


def clean_assistant_text(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("[[reply_to_current]]"):
        cleaned = cleaned[len("[[reply_to_current]]") :].lstrip()

    final_matches = [match.strip() for match in FINAL_BLOCK_RE.findall(cleaned) if match.strip()]
    if final_matches:
        cleaned = "\n\n".join(final_matches)
    else:
        cleaned = THINK_BLOCK_RE.sub("", cleaned).strip()
    return cleaned.strip()


def extract_assistant_entries(
    events: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, str]]]:
    session_started_at: str | None = None
    entries: list[dict[str, str]] = []

    for event in events:
        if session_started_at is None and event.get("type") == "session":
            timestamp = str(event.get("timestamp") or "").strip()
            session_started_at = timestamp or None

        if event.get("type") != "message":
            continue

        message = event.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue

        content = message.get("content")
        if not isinstance(content, list):
            continue

        text_parts: list[str] = []
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "text":
                continue
            raw_text = str(item.get("text") or "")
            cleaned_text = clean_assistant_text(raw_text)
            if not cleaned_text or cleaned_text == "NO_REPLY":
                continue
            text_parts.append(cleaned_text)

        if not text_parts:
            continue

        combined_text = "\n\n".join(text_parts).strip()
        if not combined_text:
            continue

        timestamp = str(event.get("timestamp") or "").strip() or "unknown-timestamp"
        entries.append(
            {
                "timestamp": timestamp,
                "text": combined_text,
            }
        )

    return session_started_at, entries


def render_markdown(
    *,
    session_id: str,
    source_file: Path,
    session_started_at: str | None,
    entries: list[dict[str, str]],
) -> str:
    lines = [
        "# openclaw_bot public outputs",
        "",
        f"- session_id: `{session_id}`",
        f"- source_session_file: `{source_file.name}`",
    ]
    if session_started_at:
        lines.append(f"- session_started_at: `{session_started_at}`")
    lines.extend(
        [
            "- extracted_content: assistant text only",
            "- omitted_content: user messages, tool calls, thinking traces, and NO_REPLY markers",
            "",
        ]
    )

    for entry in entries:
        lines.append(f"## {entry['timestamp']}")
        lines.append(entry["text"])
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_if_changed(path: Path, content: str) -> bool:
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current == content:
            return False

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return True


def remove_if_exists(path: Path) -> bool:
    if not path.exists():
        return False
    path.unlink()
    return True


def main() -> int:
    if not SESSIONS_DIR.exists():
        eprint(f"Main session directory does not exist: {SESSIONS_DIR}")
        return 2

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    session_files = iter_session_files()
    expected_output_names: set[str] = set()
    updated = 0
    unchanged = 0
    removed = 0
    skipped = 0

    for session_path in session_files:
        session_id = session_path.stem
        output_path = OUTPUT_ROOT / f"{session_id}.md"
        expected_output_names.add(output_path.name)

        events = load_json_lines(session_path)
        session_started_at, entries = extract_assistant_entries(events)

        if not entries:
            if remove_if_exists(output_path):
                removed += 1
            else:
                skipped += 1
            continue

        rendered = render_markdown(
            session_id=session_id,
            source_file=session_path,
            session_started_at=session_started_at,
            entries=entries,
        )

        if write_if_changed(output_path, rendered):
            updated += 1
        else:
            unchanged += 1

    for existing_path in sorted(OUTPUT_ROOT.glob("*.md")):
        if existing_path.name in expected_output_names:
            continue
        existing_path.unlink()
        removed += 1

    print(
        f"Done. Exported main assistant outputs: {updated} updated, "
        f"{unchanged} unchanged, {removed} removed, {skipped} skipped."
    )
    print(f"Output directory: {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

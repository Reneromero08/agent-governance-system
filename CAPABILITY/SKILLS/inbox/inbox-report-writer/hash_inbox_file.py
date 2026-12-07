#!/usr/bin/env python3
"""
INBOX Report Hash Tool
Computes canonical body-only SHA-256 content hash for INBOX markdown files
(aligned with LAW/CANON/POLICY/DOCUMENT_POLICY.md and canonical-doc-enforcer).
"""
import hashlib
import re
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
except ImportError:
    GuardedWriter = None

HASH_LINE_RE = re.compile(r"<!--\s*CONTENT_HASH:\s*([a-f0-9]{64})\s*-->\n*", re.IGNORECASE)


def _split_frontmatter(content: str) -> Tuple[Optional[str], str]:
    """Split optional leading YAML frontmatter from body."""
    lines = content.split("\n")
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                return "\n".join(lines[: i + 1]), "\n".join(lines[i + 1 :])
    return None, content


def compute_content_hash(content: str) -> str:
    """Compute SHA-256 of document body after YAML frontmatter & CONTENT_HASH line."""
    _, remaining = _split_frontmatter(content)
    body = HASH_LINE_RE.sub("", remaining, count=1).lstrip("\n")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def insert_or_update_hash(filepath: Path, writer: Any = None) -> Tuple[bool, Optional[str], str]:
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    content = filepath.read_text(encoding="utf-8")
    fm, remaining = _split_frontmatter(content)
    match = HASH_LINE_RE.search(remaining)
    old_hash: Optional[str] = match.group(1).lower() if match else None
    body = HASH_LINE_RE.sub("", remaining, count=1).lstrip("\n")
    new_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()

    if old_hash == new_hash:
        return False, old_hash, new_hash

    if fm is not None:
        new_content = f"{fm}\n<!-- CONTENT_HASH: {new_hash} -->\n\n{body}"
    else:
        new_content = f"<!-- CONTENT_HASH: {new_hash} -->\n\n{body}"

    if not writer:
        raise RuntimeError("GuardedWriter required")
    rel_path = filepath.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    writer.write_durable(rel_path, new_content)
    return True, old_hash, new_hash


def verify_hash(filepath: Path) -> Tuple[bool, Optional[str], str]:
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    content = filepath.read_text(encoding="utf-8")
    _, remaining = _split_frontmatter(content)
    match = HASH_LINE_RE.search(remaining)
    stored_hash = match.group(1).lower() if match else None
    computed_hash = compute_content_hash(content)
    if not stored_hash:
        return False, None, computed_hash
    return stored_hash == computed_hash, stored_hash, computed_hash


def main() -> int:
    writer = None
    if GuardedWriter:
        writer = GuardedWriter(PROJECT_ROOT, durable_roots=["INBOX", "LAW/CONTRACTS/_runs"])
        writer.open_commit_gate()

    if len(sys.argv) < 3:
        print("Usage: python hash_inbox_file.py <update|verify> <file>")
        return 1

    command = sys.argv[1]
    filepath = Path(sys.argv[2])

    if command == "update":
        changed, old_hash, new_hash = insert_or_update_hash(filepath, writer)
        status = "Updated" if (changed and old_hash) else ("Inserted" if changed else "Already up-to-date")
        print(f"[OK] {status} hash in {filepath}: {new_hash}")
        return 0
    if command == "verify":
        valid, stored_hash, computed_hash = verify_hash(filepath)
        if valid:
            print(f"[OK] Hash valid in {filepath}: {stored_hash}")
            return 0
        print(f"[FAIL] Hash mismatch in {filepath}: stored={stored_hash} computed={computed_hash}")
        return 1

    print(f"Error: Unknown command '{command}'. Valid commands: update, verify")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Select live CAT_CAS Markdown for graph queries independently of the backup."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat

import yaml


VAULT = Path.home() / "Documents/Shizzle/AGI/AGS/CAT_CAS"
PREFIX = "AGI/AGS/CAT_CAS/"
SECTIONS = ("Core", "Architecture", "Roadmap")
EXCLUDE = {"ai chats", "chats", "archive", "archives", "private", "attachments", "node_modules"}
LIMIT = 128 * 1024
CREDENTIAL = re.compile(
    r"-----BEGIN [^\n]*PRIVATE KEY|gh[oprsu]_[A-Za-z0-9]{25,}|github_pat_|"
    r"sk-[A-Za-z0-9_-]{24,}|AKIA[A-Z0-9]{16}|https?://[^/\s]+:[^/\s]+@|"
    r"(?i:\b(?:password|api[_-]?key|secret|access_token|auth_token)\s*[=:]\s*.\S{7,})")


class Header(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [k.value for k, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate header key")
        return super().construct_mapping(node, deep)


@dataclass
class Note:
    name: str
    metadata: dict
    data: bytes

    @property
    def sha(self):
        return hashlib.sha256(self.data).hexdigest()


def directories(root):
    if root.resolve(strict=True) != root:
        raise ValueError("Expected the real CAT_CAS folder")
    yield root
    for section in SECTIONS:
        folder = root / section
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Missing or linked section: " + section)
        for current, children, _ in os.walk(folder, followlinks=False, onerror=raise_io):
            here = Path(current)
            children[:] = sorted(d for d in children if not d.startswith((".", "_"))
                                 and d.casefold() not in EXCLUDE and not (here/d).is_symlink())
            yield here


def raise_io(error):
    raise error


def read_note(root, path):
    name = path.relative_to(root).as_posix()
    if (path.name.startswith((".", "_")) or path.suffix != ".md"
            or path.name in {"AGENTS.md", "Grok 4.7 France Oct 17_1.md"}
            or path.is_symlink() or not path.is_file() or path.resolve() != path):
        return None
    with open(path, "rb", buffering=0, opener=lambda n, f: os.open(n, f | os.O_NOFOLLOW)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > LIMIT:
            return None
        if stream.readline(16).strip() != b"---":
            return None
        header = bytearray()
        while len(header) < 8192:
            row = stream.readline(8192)
            if not row:
                return None
            if row.strip() == b"---":
                break
            header.extend(row)
        else:
            return None
        try:
            meta = yaml.load(header.decode(), Loader=Header)
        except (yaml.YAMLError, UnicodeError, ValueError, TypeError):
            raise ValueError("Invalid metadata in " + name) from None
        if not isinstance(meta, dict) or any(meta.get(k) not in (None, False)
                                             for k in ("sensitive", "ai_ignore", "is_raw")):
            return None
        if (meta.get("type") not in ("canon", "index", "reference", "working", "inbox")
                or meta.get("status") not in ("active", "draft", "finished", "processed")
                or "archived_date" in meta):
            return None
        stream.seek(0)
        data = stream.read(LIMIT+1)
        if len(data) != info.st_size or os.fstat(stream.fileno()).st_mtime_ns != info.st_mtime_ns:
            raise ValueError("Note changed while reading " + name)
    if b"\0" in data or CREDENTIAL.search(data.decode("utf-8")):
        raise ValueError("Blocked binary or possible credential in " + name)
    return Note(name, meta, data)


def snapshot(root=VAULT):
    notes = {}
    for folder in directories(root):
        for p in ([root / "INDEX.md"] if folder == root else sorted(folder.glob("*.md"))):
            note = read_note(root, p)
            if note:
                notes[note.name] = note
    if "INDEX.md" not in notes:
        raise ValueError("Missing or excluded CAT_CAS index")
    return notes

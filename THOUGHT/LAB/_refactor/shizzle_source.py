"""Backup boundary for Shizzle. Do not use this wider file set for research retrieval."""
import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
import re
import stat
import zipfile

import yaml


ROOT = Path.home() / "Documents/Shizzle"
SKIP_DIRS = {".git", ".trash", "__pycache__", "node_modules", ".venv", ".github", "private"}
PRIVATE_NAMES = {"api keys.md", "cb pw.md", ".env", ".netrc", ".npmrc", "id_rsa", "id_ed25519"}
SKIP_TYPES = {".key", ".kdbx", ".pem", ".p12", ".pfx", ".pyc", ".swp", ".tmp", ".lock", ".bak"}
SECRET = re.compile(
    rb"-----BEGIN [^\n]*PRIVATE KEY|\bgh[oprsu]_[A-Za-z0-9]{25,}|github_pat_|"
    rb"\bsk-[A-Za-z0-9_-]{24,}|\bAKIA[A-Z0-9]{16}|\bxox[baprs]-[\w-]{16,}|"
    rb"\bAIza[\w-]{32,}|https?://[^/\s:@]+:[^/\s]+@|\beyJ[\w-]{15,}\.[\w-]{16,}\.[\w-]{12,}")
ASSIGN = re.compile(
    rb"""(?im)^\s*["']?(?:api[_-]?key|password|access[_-]?token|auth[_-]?token|secret|client_secret)["']?\s*[=:]\s*["']?([^"'\s,]{8,})""")
MAX_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class Document:
    name: str
    data: bytes

    @property
    def blob(self):
        return hashlib.sha1(b"blob %d\0" % len(self.data) + self.data).hexdigest()


def private_header(f):
    if f.readline(20).lstrip(b"\xef\xbb\xbf").strip() != b"---":
        return False
    header = bytearray()
    while f.tell() < 16384:
        line = f.readline(16384)
        if not line:
            return True
        if line.rstrip() == b"---":
            try:
                doc = yaml.compose(header.decode(), Loader=yaml.SafeLoader)
                if not isinstance(doc, yaml.MappingNode):
                    return True
                for key, value in doc.value:
                    if not isinstance(key, yaml.ScalarNode) or key.value == "<<":
                        return True
                    if key.value.strip().casefold() in ("sensitive", "ai_ignore"):
                        if (not isinstance(value, yaml.ScalarNode)
                                or value.value.strip().casefold() not in ("false", "no", "0")):
                            return True
                return False
            except (yaml.YAMLError, UnicodeError, RecursionError):
                return True
        header.extend(line)
    return True


def blocked(data):
    if SECRET.search(data):
        return True
    for value in ASSIGN.findall(data):
        val = value.lower()
        if (val.startswith((b"your-", b"your_", b"process.env.", b"os.getenv(",
                            b"os.environ[", b"\x24{", b"example-", b"<"))
                or (b"local" in val and b"change" in val)):
            continue
        return True
    return False


def fail(err):
    raise err


def folders(root=ROOT):
    if root.resolve(strict=True) != root or not (root / "VAULT_MAP.md").is_file():
        raise ValueError("Unexpected Shizzle vault")
    for row, children, _ in os.walk(root, followlinks=False, onerror=fail):
        folder = Path(row)
        children[:] = sorted(c for c in children if c.casefold() not in SKIP_DIRS
                             and not (folder/c).is_symlink() and not c.startswith(".env"))
        yield folder


def collect(root=ROOT):
    files, held = {}, []
    for folder in folders(root):
        for p in sorted(folder.iterdir()):
            name = str(p.relative_to(root))
            if (p.is_symlink() or not p.is_file() or p.resolve() != p
                    or p.name.casefold() in PRIVATE_NAMES
                    or p.name.casefold().startswith((".env", ".#", ".goutputstream-", "~$"))
                    or p.suffix.casefold() in SKIP_TYPES or p.name.endswith("~")
                    or name.startswith(".obsidian/workspace")):
                continue
            with open(p, "rb", buffering=0, opener=lambda n, f: os.open(n, f | os.O_NOFOLLOW)) as f:
                info = os.fstat(f.fileno())
                if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
                    held.append(name)
                    continue
                if p.suffix.lower() in (".md", ".txt", ".markdown") and private_header(f):
                    continue
                f.seek(0)
                data = f.read(MAX_BYTES+1)
                if info.st_size != len(data) or info.st_mtime_ns != os.fstat(f.fileno()).st_mtime_ns:
                    raise ValueError("Vault changed while reading")
            if blocked(data):
                held.append(name)
                continue
            if p.suffix.lower() == ".docx":
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    if (sum(i.file_size for i in z.infolist()) > MAX_BYTES or
                            any(blocked(z.read(i)) for i in z.namelist() if i.endswith(".xml"))):
                        held.append(name)
                        continue
            files[name] = Document(name, data)
    if not all(k in files for k in ("VAULT_MAP.md", "AGI/AGS/CAT_CAS/INDEX.md")):
        raise ValueError("Incomplete vault")
    return files, held

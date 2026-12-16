"""Read a Git index snapshot for hook checks, including partially staged files."""
import io
import os
from pathlib import Path
import subprocess


class View:
    def __init__(self, root, staged=False):
        self.root = root
        self.blobs = None
        self.texts = {}
        if staged:
            self.blobs = {}
            for entry in self.git("ls-files", "--stage", "-z", "--", "THOUGHT/LAB").split(b"\0"):
                if not entry:
                    continue
                header, name = entry.split(b"\t", 1)
                mode, oid, stage = header.split()
                if stage != b"0":
                    raise ValueError("Unmerged Lab index")
                self.blobs[root / os.fsdecode(name)] = oid if mode in (b"100644", b"100755") else None

    def git(self, *args, data=None):
        return subprocess.check_output(["git", "-C", str(self.root), *args], input=data)

    def changed(self, folder):
        raw = self.git("diff", "--cached", "--name-only", "--no-renames", "-z",
                       "--diff-filter=ACMT", "--", str(folder))
        return [self.root / os.fsdecode(p) for p in raw.split(b"\0") if p]

    def exists(self, path):
        if self.blobs is None:
            return path.exists()
        return bool(self.blobs.get(Path(os.path.abspath(path))))

    def files(self, folder, pattern, recursive=False):
        if self.blobs is None:
            return list(folder.rglob(pattern) if recursive else folder.glob(pattern))
        return [p for p in self.blobs if p.is_relative_to(folder)
                and (recursive or p.parent == folder) and p.relative_to(folder).match(pattern)]

    def preload(self, paths):
        if self.blobs is None:
            return
        selected = [p for p in paths if p not in self.texts]
        if not selected:
            return
        if any(not self.blobs.get(p) for p in selected):
            raise ValueError("Expected regular files in staged lint inputs")
        stream = io.BytesIO(self.git("cat-file", "--batch",
                                     data=b"".join(self.blobs[p] + b"\n" for p in selected)))
        for path in selected:
            oid, kind, count = stream.readline().split()
            raw = stream.read(int(count))
            if (oid != self.blobs[path] or kind != b"blob" or len(raw) != int(count)
                    or stream.read(1) != b"\n"):
                raise ValueError(f"Invalid staged blob for {path}")
            self.texts[path] = raw.decode("utf-8").replace("\r\n", "\n")

    def text(self, path):
        if self.blobs is None:
            return path.read_text(encoding="utf-8", errors="replace")
        self.preload([path])
        return self.texts[path]

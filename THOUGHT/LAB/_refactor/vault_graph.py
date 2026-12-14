"""Join the live CAT_CAS Markdown selection to an in-memory copy of an AGS graph."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import sqlite3
from urllib.parse import unquote, urlsplit

if __package__:
    from . import connections
    from .vault_source import PREFIX, snapshot
else:
    import connections
    from vault_source import PREFIX, snapshot


WIKI = re.compile(r"\[\[([^\]\n]+)\]\]")
LINK = re.compile(r"\]\(<?(file://[^)>\n]+)>?\)")
CODE = re.compile(r"`([^`\n]+/[^`\n]+)`")
LOCATION = re.compile(r":(?:L?\d+(?:[-,]L?\d+)*)$")
# Historical QGT inventories contain prose, backticks and Windows separators.
# Match only the two reviewed Python modules, never an arbitrary filename.
QGT = re.compile(
    r"(?<![\w./\\:])(?:(?:THOUGHT[/\\]LAB[/\\])?EIGEN_ALIGNMENT[/\\])?"
    r"qgt_lib[/\\]python[/\\](qgt(?:_phase)?\.py)(?![\w./\\])")


def qgt_targets(repo):
    targets = {}
    for module in ("qgt.py", "qgt_phase.py"):
        suffix = "qgt_lib/python/" + module
        path = "THOUGHT/LAB/_lib/" + suffix
        matches = {p for p in repo if p == suffix or p.endswith("/" + suffix)}
        if matches == {path}:
            targets[module] = path
    return targets


def citation(value, repo):
    """Only unique tracked paths, with optional line/range suffixes."""
    name = LOCATION.sub("", value)
    if name.startswith(("/", ".")) or ".." in name.split("/") or "\\" in name:
        return None
    matches = [p for p in (name, "THOUGHT/LAB/" + name) if p in repo]
    return matches[0] if len(matches) == 1 else None


HEADING = re.compile(r"^#{1,6}\s+(.+)$", re.M)


def values(meta, field):
    items = meta.get(field) or []
    return [items] if isinstance(items, str) else [s for s in items if isinstance(s, str)]


def labels(note):
    d = note.metadata
    return [Path(note.name).stem, *values(d, "aliases"), *values(d, "tags"),
            *values(d, "keywords"), d.get("summary", ""), *HEADING.findall(note.data.decode())]


def resolve_wiki(value, paths, short):
    key = unquote(value.split("|", 1)[0].split("#", 1)[0].rstrip("\\").strip())
    key = key.removeprefix(PREFIX).removesuffix(".md").casefold()
    if key in paths:
        return paths[key]
    # An old qualified path must be a unique explicit alias in full.
    # Never strip its parent to match a namesake in a different directory.
    if len(short.get(key, ())) == 1:
        return next(iter(short[key]))
    return None


def join(graph, root, notes):
    paths = {}
    short = defaultdict(set)
    repo = {p for p, in graph.execute("SELECT path FROM files WHERE tracked=1")}
    qgt = qgt_targets(repo)
    for name, note in notes.items():
        node = "vault/" + name
        key = name[:-3].casefold()
        if key in paths:
            raise ValueError("Ambiguous Obsidian path")
        paths[key] = node
        for value in (Path(name).stem, *values(note.metadata, "aliases")):
            short[value.casefold()].add(node)
        graph.execute("INSERT INTO files(path,sha,bytes,tracked) VALUES(?,?,?,0)",
                      (node, note.sha, len(note.data)))
        connections.index(graph, Path(node), note.data.decode())
    edges, gaps = set(), set()
    for name, note in notes.items():
        src = "vault/" + name
        fence = None
        for n, line in enumerate(note.data.decode().splitlines(), 1):
            if line.lstrip().startswith(("```", "~~~")):
                marker = line.lstrip()[:3]
                if not fence or fence == marker:
                    fence = None if fence else marker
                continue
            if fence:
                continue
            for value in WIKI.findall(line):
                dst = resolve_wiki(value, paths, short)
                if dst and dst != src:
                    edges.add((src, dst, "wiki", "explicit", n, ""))
            for url in LINK.findall(line):
                uri = urlsplit(url)
                path = Path(unquote(uri.path))
                if uri.netloc or not path.is_relative_to(root) or ".." in path.parts:
                    continue
                dst = str(path.relative_to(root))
                if dst in repo:
                    edges.add((src, dst, "vault_cites", "explicit", n, ""))
                elif dst != "AGENTS.md":
                    gaps.add((src, n, dst))
            for value in CODE.findall(line):
                dst = citation(value, repo)
                if dst:
                    edges.add((src, dst, "vault_path", "recorded", n, ""))
            for match in QGT.finditer(line):
                dst = qgt.get(match[1])
                if dst:
                    edges.add((src, dst, "vault_path", "historical", n, match[0]))
    graph.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?)", sorted(edges))
    return Counter(kind for src, dst, kind, *_ in edges), sorted(gaps)


class Overlay:
    def __init__(self, original, root, *, decorate=None):
        self.notes = snapshot()
        self.db = sqlite3.connect(":memory:")
        self.db.execute("PRAGMA temp_store=MEMORY")
        original.backup(self.db)
        self.counts, self.gaps = join(self.db, root, self.notes)
        if decorate:
            decorate(self.db)
        self.db.execute("PRAGMA query_only=ON")

    def close(self):
        self.db.close()

    def current(self, path, sha):
        note = self.notes.get(str(path).removeprefix("vault/"))
        return note is not None and note.sha == sha

    def search(self, query, limit):
        text = query.casefold().strip().replace("-", " ")
        results = []
        for name, note in self.notes.items():
            values = [str(v).casefold().replace("-", " ") for v in labels(note)]
            weight = sum(3 if v == text else 1 for v in values if text in v)
            if weight:
                results.append((-weight, "vault/" + name))
        return [name for _, name in sorted(results)[:limit]]

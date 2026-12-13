"""Check both file catalogs and their sources without importing experiments."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote


FAMILY = Path(__file__).resolve().parent
LAB = FAMILY.parent
PROJECTS = (FAMILY / "eigen_buddy", FAMILY / "holo")


def _files():
    """Include new files before staging. Local model stores and caches stay private."""
    paths = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."],
        cwd=FAMILY,
    )
    return {FAMILY / name.decode() for name in paths.split(b"\0") if name}


def test_catalogs():
    files = _files()
    covered = {FAMILY / "README.md", Path(__file__).resolve()}
    for project in PROJECTS:
        catalog = (project / "FILES.md").read_text()
        entries = re.findall(r"^- \[([^\]]+)\]\(([^)]+)\) \u2014 (\S.*)$", catalog, re.M)
        counts = Counter()
        for label, href, _ in entries:
            path = project / unquote(href)
            assert label == path.name and path.is_relative_to(project) and ".." not in path.parts, href
            assert path.is_file(), path
            counts[path] += 1
        duplicates = [p for p, n in counts.items() if n != 1]
        assert not duplicates, duplicates
        covered.update(counts)
    assert files == covered, sorted(str(p.relative_to(FAMILY)) for p in files ^ covered)


def test_routing():
    siblings = json.loads((LAB / "SIBLING_PROJECTS_INDEX.json").read_text())["projects"]
    for project in PROJECTS:
        card = json.loads((project / "PROJECT_CARD.json").read_text())
        name = str(project.relative_to(LAB))
        sibling, = [row for row in siblings if row["name"] == name]
        assert card["path"] == name
        assert project / card["front_door"] == LAB / sibling["front_door"] == project / "README.md"
        assert card["one_line_purpose"] == sibling["one_line_purpose"]


def _prose(path):
    """Exclude fenced examples from inline-link and heading checks."""
    fence = None
    for line in path.read_text().splitlines():
        marker = line.lstrip()[:3]
        if marker in ("~~~", "`" * 3) and fence in (None, marker):
            fence = None if fence else marker
        elif not fence:
            yield line


def _anchors(path):
    for line in _prose(path):
        if re.match(r"^#{1,6} ", line):
            yield re.sub(r"[^\w -]", "", line.lstrip("# ").lower()).replace(" ", "-")


def test_guide_links():
    docs = {p for p in _files() if p.suffix == ".md" and "_archive" not in p.parts}
    edges = {}
    broken = []
    for doc in docs:
        edges[doc] = set()
        for line in _prose(doc):
            for url in re.findall(r"\]\(([^)]+)\)", line):
                if re.match(r"[a-z]+:", url, re.I):
                    continue
                href, _, fragment = url.partition("#")
                dest = (doc.parent / unquote(href)).resolve() if href else doc
                if not dest.exists() or (fragment and unquote(fragment) not in _anchors(dest)):
                    broken.append((str(doc.relative_to(FAMILY)), url))
                if dest in docs:
                    edges[doc].add(dest)
    assert not broken, broken
    visited = set()
    todo = {FAMILY / "README.md"}
    while todo:
        p = todo.pop()
        visited.add(p)
        todo.update(edges[p] - visited)
    assert docs == visited, sorted(docs - visited)


def test_native_sources():
    manifest = FAMILY / "holo/weights/native/CANONICAL_POINTERS.json"
    rows = json.loads(manifest.read_text())["pointers"]
    assert len({r["copy"] for r in rows}) == len({r["canonical"] for r in rows}) == len(rows) == 431
    for row in rows:
        path = LAB / row["canonical"]
        assert path.resolve().is_relative_to(LAB / "CAT_CAS"), path
        data = path.read_bytes()
        assert len(data) == row["bytes"] and sha256(data).hexdigest() == row["sha256_full"], path


if __name__ == "__main__":
    test_catalogs()
    test_routing()
    test_guide_links()
    test_native_sources()
    print(f"Verified {len(_files())} files, project routing, Markdown links and native source hashes.")

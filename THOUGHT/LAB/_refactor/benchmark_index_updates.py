"""Paired native index checks on synthetic inputs. Use the pinned Python and disk Scratch."""
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import os
import sqlite3
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_search as g


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calls(job, root, previous, *, mapped=False):
    cmd = g.isolated(job)
    if mapped:
        size = (job / "db/ags.db").stat().st_size
        assert size > 64 * 1024**2, "Fixture does not exceed native default mapping"
        cmd.extend(["--setenv", "CBM_SQLITE_MMAP_SIZE", str(size)])
    for k, v in dict(CBM_CACHE_DIR="/job/db", CBM_RUNTIME_DIR="/job/run", CBM_WORKERS="6",
                     CBM_LSP_DISABLED="1", XDG_CONFIG_HOME="/job/config").items():
        cmd.extend(["--setenv", k, v])
    cmd += ["--ro-bind", str(root), "/fixture/project", "/tools/codebase-memory-mcp", "cli", "--quiet",
            "index_repository", "--repo-path", "/fixture/project", "--name", "ags", "--mode", "fast"]
    summary = json.loads(subprocess.check_output(cmd, timeout=180))
    assert summary["status"] == "indexed", summary


def call_result(job, root, slot):
    with closing(sqlite3.connect((job / "db/ags.db").as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        hashes = dict(db.execute("SELECT rel_path,sha256 FROM file_hashes"))
        source = {p: h for p, h in hashes.items() if not p.startswith(".codebase-memory/.semantic-input/")}
        assert source == {p.name: digest(p) for p in root.iterdir()}
        nodes = {row[0]: row[1:] for row in db.execute("SELECT * FROM nodes")}
        edges = Counter((nodes[src], nodes[dst], kind, props) for src, dst, kind, props in
                        db.execute("SELECT source_id,target_id,type,properties FROM edges"))
        assert nodes and edges
        assert db.execute("SELECT recording_status,hash_records_complete,unresolved_calls_complete "
                          "FROM index_coverage_meta WHERE project='ags'").fetchall() == [("complete", 1, 1)]
        evidence = tuple(Counter(db.execute("SELECT * FROM " + table)) for table in (
            "index_coverage", "index_unresolved_candidates", "lsp_surface",
            "doc_link_candidates", "doc_link_unresolved"))
        return Counter(nodes.values()), edges, Counter(hashes.items()), *evidence


def large_calls():
    """Cross the native 64 MiB window. Rotate order and compare identical final inputs."""
    base = Path(tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    root = base / "input"
    root.mkdir()
    for i in range(4600):
        header = "from unit0 import read_0\n" if i else "def read_0(x):\n    return x+1\n"
        functions = "".join(f"def transform_{i}_{k}(x):\n    return read_0(x)+{k}\n" for k in range(10))
        (root / f"unit{i}.py").write_text(header + functions)

    def run(name):
        job = base / name
        for sub in ("cache", "home", "run", "db"):
            (job / sub).mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        calls(job, root, None, mapped=name == "mapped" and (job / "db/ags.db").exists())
        print(name, round(time.monotonic() - start, 3), flush=True)

    run("default")
    run("mapped")
    target = root / "unit1.py"
    for trial in range(3):
        text = target.read_text()
        updated = text.replace(f"read_0(x)+{trial}", f"read_0(x)+{trial + 1}")
        assert text != updated
        target.write_text(updated)
        names = ["default", "mapped", f"clean{trial}"]
        for name in names[-trial:] + names[:-trial]:
            run(name)
        clean = call_result(base / names[2], root, None)
        for name in names[:2]:
            assert call_result(base / name, root, None) == clean, name
        print("Matched", trial, flush=True)
        del clean


def semantic(job, root, previous):
    cmd = [str(g.PY312), "-IB", __file__, "child", str(job), str(root)]
    req = dict(files={p.name: digest(p) for p in root.iterdir()}, slot=previous)
    return json.loads(subprocess.check_output(cmd, input=json.dumps(req).encode(), timeout=180))["slot"]


def semantic_child(job, root):
    class Locations:
        def __truediv__(self, name):
            return (g.TOOLS.parent if name.startswith("models/") else job) / name

    g.ROOT, g.BASE = root, Locations()
    print(json.dumps(g.semantic(json.load(sys.stdin))))


def semantic_result(job, root, slot):
    sys.path.insert(0, str(g.TOOLS / "sem_packages"))
    os.environ.update(HF_HUB_OFFLINE="1", SEMBLE_MODEL_NAME=str(g.BASE / "models/blink-code-16M-int8"),
                      SEMBLE_SPARSE_MODEL_NAME=str(g.BASE / "models/shimmer"))
    from semble import SembleIndex
    idx = SembleIndex.load_from_disk(job / "sem" / str(slot))
    assert set(idx._manifest) == {p.name for p in root.iterdir()}
    chunks = [(c.file_path, c.start_line, c.end_line, c.content) for c in idx.chunks]
    assert len(set(chunks)) == len(chunks) == len(idx._semantic_index.vectors)
    return dict(zip(chunks, idx._semantic_index.vectors))


def xerj(job, req):
    cmd = g.isolated(job) + ["--ro-bind", str(g.BASE / "models/minilm"), "/models/minilm",
                             "--ro-bind", g.__file__, "/worker.py", "/usr/bin/python3", "-IB",
                             "/worker.py", "docs"]
    return json.loads(subprocess.check_output(cmd, input=json.dumps(req).encode(), timeout=180))


def docs(job, root, previous):
    old = previous or {}
    files = {p.name: digest(p) for p in root.iterdir()}
    rows = [(p, sha, (root / p).read_text()) for p, sha in files.items() if old.get(p) != sha]
    req = dict(rows=rows, removed=sorted(old.keys() - files.keys()), expected=len(files))
    assert xerj(job, req) == len(rows)
    return files


def doc_result(job, root, files):
    hits = xerj(job, dict(query="measurement"))
    assert len(hits) == len(files) and dict(hits) == files
    return dict(hits)


def pair(build, inspect, trial):
    base = Path(tempfile.mkdtemp(dir=os.environ["TMPDIR"]))
    root = base / "input"
    root.mkdir()
    jobs = [base / "warm", base / "fresh"]
    for job in jobs:
        for sub in ("cache", "home", "run", "db", "index", "sem/0", "sem/1"):
            (job / sub).mkdir(parents=True)
    suffix = ".md" if build is docs else ".py"

    def path(i):
        return root / f"unit{i}{suffix}"

    for i in range(20 if build is docs else 200):
        if build is docs:
            text = f"Measurement {i} records a calibrated signal from source {i}."
        else:
            text = f"def read_{i}(x):\n    return x + {i}\n"
            if i:
                text = f"from unit0 import read_0\n\n{text.replace('x +', 'read_0(x) +')}"
        path(i).write_text(text)
    seed = build(jobs[0], root, None)
    path(1).write_text("Measurement updated" if build is docs else "def changed(x):\n    return x * 5\n")
    path(2).rename(path(300))
    path(3).rename(base / "retired")
    path(301).write_text("Measurement added" if build is docs else "def added(x):\n    return x - 9\n")
    results = {}
    for i in (1, 0) if trial % 2 else (0, 1):
        start = time.monotonic()
        slot = build(jobs[i], root, None if i else seed)
        print(build.__name__, trial, jobs[i].name, round(time.monotonic() - start, 3), flush=True)
        results[i] = slot
    a, b = [inspect(job, root, results[i]) for i, job in enumerate(jobs)]
    if build is semantic:
        import numpy as np
        assert a and a.keys() == b.keys()
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1e-5, rtol=1e-5)
    elif build is calls:
        for left, right in zip(a, b):
            assert left == right, (len(left - right), len(right - left), str(list((left-right).keys())[:1])[:240])
    else:
        assert a == b
    print(build.__name__, "matched", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if sys.argv[1:2] == ["child"]:
        job, root = [Path(p).resolve(strict=True) for p in sys.argv[2:]]
        assert job.parent.parent == scratch and root == job.parent / "input"
        assert job.name in ("warm", "fresh")
        semantic_child(job, root)
    elif sys.argv[1:] == ["large-calls"]:
        large_calls()
    else:
        pairs = ((calls, call_result), (semantic, semantic_result), (docs, doc_result))
        if not sys.argv[1:] or set(sys.argv[1:]) - {engine.__name__ for engine, _ in pairs}:
            raise SystemExit("Select one or more engines: calls semantic docs")
        for engine, inspect in pairs:
            if engine.__name__ in sys.argv[1:]:
                for trial in range(3):
                    pair(engine, inspect, trial)

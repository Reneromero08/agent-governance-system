"""Offline optional indexes. Only the local CLI consumes their ranked paths."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

BASE = Path.home() / ".local/share/ags-graph"
TOOLS = BASE / "tools"
ROOT = Path(__file__).resolve().parents[3] if __name__ != "__main__" or __file__ != "/worker.py" else None
PY312 = Path.home() / ".local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"
STATE = BASE / "state"
CONTROL = STATE / "indexes.db"

HOLO = Path("THOUGHT/LAB/EIGEN_HOLO/holo")
COMPASS = Path("THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass")
PMU = Path("THOUGHT/LAB/CAT_CAS/dormant_gold/d07_pmu_carrier_tomography")
WALL_RUNS = Path("THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments")
FORMULA = Path("THOUGHT/LAB/FORMULA/data")
QEC_SWEEP = FORMULA / "v4/qec_precision_sweep"
TOKENIZER_DATA = {"tokenizer.json", "vocab.json"}
COMPASS_OUTPUTS = {
    Path(name) for name in (
        "anonymous_memory/late.json", "arbitrary_pairs/census.json", "coordinate_invention/census.json",
        "fault_depth/depth.json", "language_growth/census.json", "missing_link/stopping.json",
        "missing_link/stopping.jsonl", "online_map/tape.json", "partial_trust/tape.json",
        "phase_transfer/relay.json", "scientific_compass/census.json", "strategy_audit/fit.json",
        "unknown_geometry/census.json", "unknown_geometry/holdout.json", "unknown_geometry/relay.json",
    )
}
SPECTRAL_OUTPUTS = {"calibrated_fixed.json", "fixed.json", "predictions.json", "reference_inputs.json",
                    "references.json", "streams.json", "waves.json"}
PMU_OUTPUTS = {"RELATION_GRAMMAR.json", "RELATION_MARGINAL_EQUALITY_PROOF.json",
               "RELATION_SPATIAL_BUILD_READINESS.json"}
QEC_OUTPUTS = {"analysis.json", "combined_sweep.json", "evaluation_v2.json", "highshot_sweep.json",
               "qec_precision_sweep.json", "qec_precision_sweep_v2.json", "sweep.json",
               "threshold_reanalysis.json"}


def evidence_only(path):
    """Generated data families that AGS records as files without CBM symbols."""
    if path.suffix not in (".json", ".jsonl"):
        return False
    if path.name in TOKENIZER_DATA:
        packages = HOLO / "compression/models"
        return path.parent == HOLO / "models" or path.parent.parent == packages
    if path.is_relative_to(COMPASS):
        relative = path.relative_to(COMPASS)
        if path.name == "results.json" or relative in COMPASS_OUTPUTS:
            return True
        return (len(relative.parts) == 3 and relative.parts[0] == "automorphic_instruments"
                and re.fullmatch(r"spectral_[0-9]+_[0-9]+", relative.parts[1]) is not None
                and path.name in SPECTRAL_OUTPUTS)
    if path.name in PMU_OUTPUTS and path.is_relative_to(PMU):
        relative = path.relative_to(PMU)
        return (len(relative.parts) >= 3 and relative.parts[0] in {"official", "screens"}
                and relative.parts[1].startswith("family10h_relation_"))
    if path.parent == WALL_RUNS:
        return re.fullmatch(r"E[0-9]+_audio_[0-9]+\.json", path.name) is not None
    if path.is_relative_to(QEC_SWEEP):
        parts = path.relative_to(QEC_SWEEP).parts
        return (len(parts) == 4 and parts[1] == "results"
                and re.fullmatch(r"v[0-9]+", parts[0]) is not None
                and (path.name in QEC_OUTPUTS or path.name == f"{parts[0]}_analysis.json"))
    return (path == FORMULA / "v1/questions/high_q12_1520/results/Q12_RESULTS.json"
            or (path.parent == FORMULA / "v1/questions/lower_q27_1220/results"
                and re.fullmatch(r"q27_entropy_filter_[0-9]{8}_[0-9]{6}\.json", path.name) is not None))


def index_format(name):
    # Rerun calls on the existing checkout generation when symbol discovery changes.
    return 3 if name == "calls" else 2


def index_current(name, state, generation):
    return state.get("generation") == generation and state.get("format") == index_format(name)


def read_state():
    if not CONTROL.is_file():
        return {}
    with closing(sqlite3.connect(CONTROL.as_uri()+"?mode=ro", uri=True)) as db:
        return {k: json.loads(v) for k, v in db.execute("SELECT * FROM engines")}


def record(name, data):
    with closing(sqlite3.connect(CONTROL)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS engines(name TEXT PRIMARY KEY, data)")
        db.execute("INSERT OR REPLACE INTO engines VALUES(?,?)", (name, json.dumps(data)))


def isolated(job):
    return ["/usr/bin/bwrap", "--die-with-parent", "--unshare-all", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/job/home",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "TMPDIR", "/job/cache",
            "--setenv", "XDG_CACHE_HOME", "/job/cache", "--setenv", "XDG_RUNTIME_DIR", "/job/run",
            "--bind", str(job), "/job", "--ro-bind", str(TOOLS), "/tools", "--chdir", "/job"]


def evidence_masks(paths):
    masks = []
    for path in sorted(map(Path, paths)):
        file = ROOT / path
        if evidence_only(path) and file.is_relative_to(ROOT) and file.resolve() == file and file.is_file():
            masks.append(file)
    return masks


def call_policy_file():
    return BASE / "cbm/cache/ags-symbol-policy.json"


def write_call_policy(masks):
    # In CBM 0.13 a file that disappears from discovery but still stats can
    # keep its old nodes. A changed extension-config digest makes CBM rebuild
    # through its native staged publication path. Use an isolated config with
    # the same default language mappings and the digest of this mask set.
    manifest = hashlib.sha256()
    for file in masks:
        manifest.update(os.fsencode(file.relative_to(ROOT)) + b"\0")
    policy = dict(extra_extensions={}, ags_symbol_policy=index_format("calls"),
                  ags_evidence_paths=manifest.hexdigest())
    call_policy_file().write_text(json.dumps(policy) + "\n")


def call_command(pins, masks):
    # No network or writable checkout. Mask the root instructions and all gitlinks.
    cmd = isolated(BASE / "cbm")
    for k, v in dict(CBM_CACHE_DIR="/job/db", CBM_RUNTIME_DIR="/job/run", CBM_WORKERS="3",
                     CBM_LSP_DISABLED="1", XDG_CONFIG_HOME="/cbm-config").items():
        cmd.extend(["--setenv", k, v])
    cmd.extend(["--ro-bind", str(call_policy_file()), "/cbm-config/codebase-memory-mcp/config.json"])
    cmd.extend(["--ro-bind", str(ROOT), str(ROOT), "--ro-bind", "/dev/null", str(ROOT / "AGENTS.md")])
    for p in [ROOT / ".git", *(ROOT / name for name in pins)]:
        if p.is_dir() and p.resolve() == p and p.is_relative_to(ROOT):
            cmd.extend(["--ro-bind", str(BASE / "empty"), str(p)])
    # CBM 0.13 discovers regular files only. These mounts hide the selected
    # artifacts from CBM's pre-extraction walk without altering their host paths.
    for file in masks:
        cmd.extend(["--ro-bind", "/dev/null", str(file)])
    cmd.extend(["/tools/codebase-memory-mcp", "cli", "--quiet", "index_repository",
                "--repo-path", str(ROOT), "--name", "ags", "--mode", "fast"])
    return cmd


def call_index(pins, paths):
    masks = evidence_masks(paths)
    write_call_policy(masks)
    run = subprocess.run(call_command(pins, masks), capture_output=True, timeout=1800)
    if run.returncode:
        if (BASE / "cbm/db/ags.db").is_file():
            for line in (run.stdout + b"\n" + run.stderr).splitlines():
                try:
                    notice = json.loads(line)
                except ValueError:
                    continue
                if isinstance(notice, dict) and notice.get("status") == "aborted_previous_preserved":
                    return None
        raise RuntimeError(f"Codebase Memory failed ({run.returncode}). Check the private index log.")
    result = json.loads(run.stdout)
    if result.get("status") != "indexed":
        raise ValueError("Call index not published")
    return {k: result[k] for k in ("files_indexed", "nodes", "edges")}


def semantic(request):
    # Pinned Semble 0.9.0. Replace its directory walker with the graph allowlist.
    import logging
    logging.disable(logging.WARNING)
    os.environ.update(HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      RAYON_NUM_THREADS="2", SEMBLE_INDEX_WORKERS="0", TOKENIZERS_PARALLELISM="false",
                      SEMBLE_MODEL_NAME=str(BASE / "models/blink-code-16M-int8"),
                      SEMBLE_SPARSE_MODEL_NAME=str(BASE / "models/shimmer"))
    sys.path.insert(0, str(TOOLS / "sem_packages"))
    from semble import ContentType, SembleIndex
    from semble.index import index, create
    from semble.index.types import PreviousIndex
    from semble.index.dense import load_model
    index.save_search_stats = lambda *a, **kw: None
    paths = [BASE / "sem" / str(n) for n in range(2)]
    slot = request.get("slot")
    if "query" in request:
        hashes = json.loads((paths[slot] / "hashes.json").read_bytes())
        idx = SembleIndex.load_from_disk(paths[slot])
        hits = idx.search(request["query"], top_k=40, max_snippet_lines=0)
        return [[x.chunk.file_path, x.chunk.start_line, hashes[x.chunk.file_path]]
                for x in hits if x.chunk.file_path in hashes]
    files = request["files"]

    def walk(root, extensions):
        suffixes = set(extensions)
        for name in sorted(files):
            path = ROOT / name
            if (name != "AGENTS.md" and path.suffix.lower() in suffixes and path.is_relative_to(ROOT)
                    and path.is_file() and path.resolve() == path):
                yield path

    create.walk_files = walk
    previous = None
    if slot is not None:
        try:
            hashes = json.loads((paths[slot] / "hashes.json").read_bytes())
            old = SembleIndex.load_from_disk(paths[slot])
            for path, entry in old._manifest.items():
                if hashes.get(path) != files.get(path):
                    entry.mtime_ns = -1
            previous = PreviousIndex(old.chunks, old._semantic_index.vectors, old._manifest, old._sparse_index)
        except (OSError, ValueError):
            previous = None
    model, name = load_model()
    result = index._build(ROOT, model, name, tuple(ContentType), False, previous)
    new = int(slot == 0)
    result.save(paths[new])
    (paths[new] / "hashes.json").write_text(json.dumps(files))
    return dict(slot=new, files_indexed=result.stats.indexed_files, chunks=result.stats.total_chunks)


def sem_run(request):
    raw = subprocess.check_output([str(PY312), "-IB", __file__, "semantic"],
                                  input=json.dumps(request).encode(), timeout=1200)
    return json.loads(raw)


def documents(request):
    """Short-lived XERJ inside a private network namespace. No host listener."""
    import urllib.request
    import urllib.error
    job = Path("/job")
    (job / "config.toml").write_text('[embedding]\nlocal_model_dir = "/models/minilm"\n')
    server = subprocess.Popen(["/tools/xerj", "--config", "/job/config.toml", "--data-dir", "/job/index",
                               "--bind", "127.0.0.1", "--port", "9520", "--insecure",
                               "--disable-feedback", "--embed-mode", "neural"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = "http://127.0.0.1:9520/"

    def send(path, data, method="POST", bulk=False):
        req = urllib.request.Request(url+path, data=data if bulk else json.dumps(data).encode(),
                                     method=method, headers={"Content-Type": "application/x-ndjson"
                                                             if bulk else "application/json"})
        with urllib.request.urlopen(req, timeout=120) as reply:
            return json.load(reply)
    try:
        for _ in range(150):
            if server.poll() is not None:
                raise RuntimeError("XERJ failed to start")
            try:
                with urllib.request.urlopen(url, timeout=1):
                    break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError("XERJ offline")
        if "query" in request:
            q = request["query"]
            obj = {"hybrid": {"queries": [
                {"query": {"match": {"text": q}}, "weight": 1.0},
                {"query": {"semantic": {"field": "body", "query": q, "k": 32}}, "weight": 1.0}]}}
            hits = send("agsdocs/_search", dict(size=24, query=obj))["hits"]["hits"]
            return [[x["_source"]["path"], x["_source"]["sha"]] for x in hits]
        try:
            with urllib.request.urlopen(url+"agsdocs/_mapping", timeout=10):
                pass
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            props = dict(body=dict(type="semantic_text", dimensions=384), text=dict(type="text"),
                         path=dict(type="keyword"), sha=dict(type="keyword"))
            send("agsdocs", dict(mappings=dict(properties=props)), "PUT")
        rows = request["rows"]
        for start in range(0, len(rows), 36):
            lines = []
            for name, sha, text in rows[start:start+36]:
                lines.append({"index": {"_index": "agsdocs", "_id": hashlib.sha256(name.encode()).hexdigest()}})
                lines.append(dict(body=text[:512], text=text, path=name, sha=sha))
            data = "".join(json.dumps(x)+"\n" for x in lines).encode()
            if send("_bulk?refresh=true", data, bulk=True).get("errors"):
                raise RuntimeError("Document index batch failed")
        return len(rows)
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=45)


def docs_run(request):
    import fcntl
    job = BASE / "docs"
    for child in ("cache", "home", "run"):
        (job / child).mkdir(exist_ok=True)
    cmd = isolated(job) + ["--ro-bind", str(BASE / "models/minilm"), "/models/minilm",
                           "--ro-bind", __file__, "/worker.py", "/usr/bin/python3", "-IB", "/worker.py", "docs"]
    with (job / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = subprocess.check_output(cmd, input=json.dumps(request).encode(), timeout=1200,
                                      stderr=subprocess.DEVNULL if "query" in request else None)
    return json.loads(out)


def lexical(query):
    """Read the same Markdown excerpts when a sandbox disallows private namespaces."""
    import re
    terms = re.findall(r"\w+", query)[:12]
    if not terms:
        return []
    expr = " OR ".join(f'"{word}"' for word in terms)
    with closing(sqlite3.connect((BASE / "docs/manifest.db").as_uri()+"?mode=ro", uri=True)) as db:
        return db.execute("SELECT path,sha FROM excerpts WHERE excerpts MATCH ? ORDER BY rank LIMIT 24",
                          (expr,)).fetchall()


def wait_for_quiet(state, meta, now):
    """Avoid starting a large retry during a burst, without starving active work."""
    last = state.get("deferred")
    return bool(last and 0 <= now - last < 25*60 and 0 <= now - int(meta["updated"]) < 120)


def refresh(name):
    import fcntl
    if name not in ("calls", "semantic", "docs"):
        raise ValueError("Unknown index")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import live_graph
    live_graph.boundary()
    with (STATE / (name+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with closing(live_graph.graph.readonly(live_graph.DB)) as db:
            db.execute("BEGIN")
            meta = dict(db.execute("SELECT * FROM meta"))
            files = dict(db.execute("SELECT path,sha FROM files"))
            pins = dict(db.execute("SELECT * FROM gitlinks"))
        old = read_state().get(name, {})
        if index_current(name, old, meta["generation"]):
            return
        if name == "calls":
            if wait_for_quiet(old, meta, time.time()):
                print("Recent AGS changes. Waiting for a quieter timer tick before retrying.", flush=True)
                return
            summary = call_index(pins, files)
            if summary is None:
                record(name, dict(old, deferred=int(time.time()), retries=old.get("retries", 0)+1))
                print("Codebase Memory kept the previous index. Retrying on the next timer.", flush=True)
                return
        elif name == "semantic":
            summary = sem_run(dict(files=files, slot=old.get("slot")))
        elif name == "docs":
            keep = {p: sha for p, sha in files.items() if p.endswith(".md") and p != "AGENTS.md"}
            rows = []
            with closing(sqlite3.connect(BASE / "docs/manifest.db")) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS documents(path TEXT PRIMARY KEY,sha)")
                db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS excerpts USING fts5(path,sha UNINDEXED,text)")
                indexed = dict(db.execute("SELECT * FROM documents"))
                cached = dict(db.execute("SELECT path,sha FROM excerpts"))
                changed = []
                for path, sha in keep.items():
                    if indexed.get(path) == cached.get(path) == sha:
                        continue
                    if not live_graph.graph.regular(Path(path)):
                        raise ValueError("Document disappeared during scan")
                    data = (ROOT / path).read_bytes()
                    if hashlib.sha256(data).hexdigest() != sha:
                        raise ValueError("Document changed during scan")
                    text = data[:3000].decode(errors="replace").strip()
                    row = (path, sha, Path(path).stem + "\n" + text)
                    rows.append(row)
                    if indexed.get(path) != sha:
                        changed.append(row)
                if changed and docs_run(dict(rows=changed)) != len(changed):
                    raise ValueError("Incomplete document update")
                db.executemany("DELETE FROM excerpts WHERE path=?", [(p,) for p,h in cached.items()
                                                                     if keep.get(p) != h])
                db.executemany("INSERT INTO excerpts VALUES(?,?,?)", rows)
                db.executemany("INSERT OR REPLACE INTO documents VALUES(?,?)", [(p, h) for p, h, _ in rows])
                summary = dict(files_indexed=sum(1 for p,h in db.execute("SELECT * FROM documents")
                                                 if keep.get(p) == h))
        else:
            raise ValueError("Unknown index")
        record(name, dict(summary, generation=meta["generation"], updated=int(time.time()),
                          format=index_format(name)))
        print(name, summary, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "update":
        refresh(sys.argv[2])
    elif sys.argv[1] == "docs":
        print(json.dumps(documents(json.load(sys.stdin))))
    elif sys.argv[1] == "semantic":
        print(json.dumps(semantic(json.load(sys.stdin))))

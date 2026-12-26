"""Offline optional indexes. Only the local CLI consumes their ranked paths."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

BASE = Path.home() / ".local/share/ags-graph"
TOOLS = BASE / "tools"
ROOT = Path(__file__).resolve().parents[3] if __name__ != "__main__" or __file__ != "/worker.py" else None
if __package__:
    from . import call_overlay
elif ROOT is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import call_overlay
PY312 = Path.home() / ".local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"
STATE = BASE / "state"
CONTROL = STATE / "indexes.db"

# AGS owns document links, data provenance and hashes. JSON keys have no
# executable call sites. The native calls worker gets a private ignore overlay.
NON_CODE = (".md", ".json", ".jsonl")
# Keep names in the key for additions and removals. Content changes to
# unindexed data still update the main graph and its provenance edges.
DATA_OUTPUTS = (".holo", ".sha256", ".tsv", ".csv", ".png", ".wav")


def call_generation(files, pins, exceptions=()):
    """Key symbol freshness to inputs, independent of commits and report churn."""
    digest = hashlib.sha256()
    for path, sha in sorted(files.items()):
        if path in exceptions or not path.endswith(NON_CODE + DATA_OUTPUTS):
            digest.update(os.fsencode(path) + b"\0" + sha.encode() + b"\0")
        elif path.endswith(DATA_OUTPUTS):
            digest.update(os.fsencode(path) + b"\0data\0")
    for path in sorted(pins):
        digest.update(b"link\0" + os.fsencode(path) + b"\0")
    return digest.hexdigest()


def call_key(live, files, pins, *, hot=None):
    # Nested ignore rules can admit files even under the private overlay.
    # Never skip a content change for a path in the native manifest.
    exceptions = set()
    if live.CBM.is_file():
        with closing(live.graph.readonly(live.CBM)) as db:
            query = ("SELECT rel_path,sha256 FROM file_hashes" if hot is not None else
                     "SELECT rel_path,NULL FROM file_hashes")
            for path, previous in db.execute(query):
                if path.endswith(NON_CODE + DATA_OUTPUTS):
                    exceptions.add(path)
                # An unfinished edit may outlive the recent-stamp window.
                # Keep protecting it until a native publication includes it.
                if (hot is not None and path in files and call_overlay.bindable(path)
                        and files[path] != previous):
                    hot[path] = files[path]
    return call_generation(files, pins, exceptions)


def semantic_generation(files, state, fallback):
    # The pinned worker supplies the same extensions that its walker receives.
    # Older publications keep using their full snapshot until the next build.
    extensions = state.get("extensions")
    if not extensions:
        return fallback
    suffixes = set(extensions)
    digest = hashlib.sha256()
    for name, sha in sorted(files.items()):
        if name != "AGENTS.md" and Path(name).suffix.lower() in suffixes:
            digest.update(os.fsencode(name) + b"\0" + sha.encode() + b"\0")
    return digest.hexdigest()


def document_inputs(files):
    return {p: sha for p, sha in files.items() if p.endswith(".md") and p != "AGENTS.md"}


def document_generation(files):
    """Hash the same path IDs and full content hashes that XERJ reconciles."""
    digest = hashlib.sha256(b"ags-documents-v1\0")
    for path, sha in sorted(document_inputs(files).items()):
        digest.update(os.fsencode(path) + b"\0" + sha.encode() + b"\0")
    return digest.hexdigest()


def index_format(name):
    # Rerun calls on the existing checkout generation when symbol discovery changes.
    return {"calls": 4, "docs": 3}.get(name, 2)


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


def call_policy_file():
    return BASE / "cbm/cache/ags-symbol-policy.json"


def call_ignore_file():
    return BASE / "cbm/cache/ags-symbol-ignore"


def source_rules(files):
    """Freeze Lab source names independently of the hot content overlay."""
    roots, suffixes = call_overlay.ROOTS, call_overlay.SUFFIXES
    # Only Git-visible regular paths can be named here. Refuse to form
    # patterns from metacharacters. Put original checkout rules last so an
    # exception here cannot unignore a path excluded by the repository.
    paths = sorted(p for p in files if p.startswith(roots) and p.endswith(suffixes))
    if not paths or any(".." in Path(p).parts or set(p).intersection("*?[]\\\n\r") for p in paths):
        return b""
    rules = [f"/{root}**/*{ext}" for root in roots for ext in suffixes]
    rules.extend("!/" + p for p in paths)
    return os.fsencode("\n".join(rules) + "\n")


def write_call_policy(rules):
    # Original exclusions take precedence over generated name exceptions.
    # New result names cannot change the config digest.
    source = ROOT / ".gitignore"
    if source.resolve(strict=True) != source or not source.is_file():
        raise ValueError("Expected regular checkout ignore rules")
    extra = "".join("*" + ext + "\n" for ext in NON_CODE)
    call_ignore_file().write_bytes(rules + source.read_bytes() + b"\n" + extra.encode())
    policy = dict(extra_extensions={}, ags_symbol_policy=index_format("calls"))
    call_policy_file().write_text(json.dumps(policy) + "\n")


def call_command(pins, mounts=()):
    # No network or writable checkout. Mask the root instructions and all gitlinks.
    cmd = isolated(BASE / "cbm")
    for k, v in dict(CBM_CACHE_DIR="/job/db", CBM_RUNTIME_DIR="/job/run", CBM_WORKERS="6",
                     CBM_LSP_DISABLED="1", XDG_CONFIG_HOME="/cbm-config").items():
        cmd.extend(["--setenv", k, v])
    cmd.extend(["--ro-bind", str(call_policy_file()), "/cbm-config/codebase-memory-mcp/config.json"])
    cmd.extend(["--ro-bind", str(ROOT), str(ROOT), "--ro-bind", "/dev/null", str(ROOT / "AGENTS.md")])
    for p in [ROOT / ".git", *(ROOT / name for name in pins)]:
        if p.is_dir() and p.resolve() == p and p.is_relative_to(ROOT):
            cmd.extend(["--ro-bind", str(BASE / "empty"), str(p)])
    cmd.extend(["--ro-bind", str(call_ignore_file()), str(ROOT / ".gitignore")])
    cmd.extend(mounts)
    cmd.extend(["/tools/codebase-memory-mcp", "cli", "--quiet", "index_repository",
                "--repo-path", str(ROOT), "--name", "ags", "--mode", "fast"])
    return cmd


CALL_SECONDS = 900


def worker_group(name):
    lines = Path("/proc/self/cgroup").read_text().splitlines()
    group = Path(next(line[3:] for line in lines if line.startswith("0::/")))
    if group.name != f"ags-graph-index@{name}.service" or ".." in group.parts:
        raise ValueError("Outside index service")
    return Path("/sys/fs/cgroup") / group.relative_to("/")


def call_io_stalls():
    """Only credit time when the entire native service was blocked on I/O."""
    try:
        lines = (worker_group("calls") / "io.pressure").read_text().splitlines()
        row = next(s for s in lines if s.startswith("full "))
        total = int(dict(pair.split("=") for pair in row.split()[1:])["total"])
        if total >= 0:
            return total
    except (OSError, StopIteration, KeyError, ValueError):
        pass
    return None


def run_calls(command, deadline):
    before = call_io_stalls()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            try:
                streams = proc.communicate(timeout=CALL_SECONDS)
            except subprocess.TimeoutExpired:
                after = call_io_stalls()
                if before is None or after is None:
                    raise
                credit = min(CALL_SECONDS, (after - before) / 1_000_000,
                             deadline - time.monotonic())
                if credit <= 0:
                    raise
                print(f"calls: allowing {credit:.2f}s for measured I/O stalls", flush=True)
                streams = proc.communicate(timeout=credit)
        except BaseException:
            proc.kill()
            raise
        return subprocess.CompletedProcess(command, proc.returncode, *streams)


def call_index(pins, rules, *, deadline, hot=None):
    write_call_policy(rules)
    if hot:
        if __package__:
            from . import impact
        else:
            import impact
        if any(parent.as_posix() in pins for name in hot for parent in Path(name).parents):
            raise ValueError("Calls overlay crosses a gitlink")
        with call_overlay.bindings(ROOT, STATE / "cache/calls", hot, impact.InputScan(ROOT)) as mounts:
            run = run_calls(call_command(pins, mounts), deadline)
    else:
        run = run_calls(call_command(pins), deadline)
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


def document_paths(paths, *, with_stat=False, frozen=None):
    """Validate only the requested leaves and recheck their shared parents."""
    # The isolated XERJ subprocess has no checkout or sibling modules.
    if __package__:
        from . import impact
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import impact
    scan = None
    for path in paths:
        if frozen and ROOT / path in frozen:
            yield (path, frozen[ROOT / path][0]) if with_stat else path
            continue
        if scan is None:
            scan = impact.InputScan(ROOT)
        info = scan.regular_stat(path)
        yield (path, info) if with_stat else path
    if scan is not None:
        scan.verify()


def semantic_paths(files, suffixes, *, with_stat=False, frozen=None):
    frozen = frozen or {}
    paths = (Path(name) for name in sorted(files) if name != "AGENTS.md")
    selected = (p for p in paths if p.suffix.lower() in suffixes)
    for relative, info in document_paths(selected, with_stat=True, frozen=frozen):
        yield (ROOT / relative, info) if with_stat else ROOT / relative


def semantic_text(path, files, frozen=None):
    """Semble suppresses OSError during chunking. Never silently drop an input."""
    name = str(path.relative_to(ROOT))
    try:
        data = frozen[path][1] if frozen and path in frozen else path.read_bytes()
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise call_overlay.InputMoved(name) from exc
    except OSError as exc:
        raise RuntimeError(f"Cannot read semantic input {name}") from exc
    if hashlib.sha256(data).hexdigest() != files[name]:
        raise call_overlay.InputMoved(name)
    return data.decode(errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def capture_semantic(files, hot, limit):
    """Pin recent inputs before loading the index and model. Never trust a timestamp alone."""
    frozen = {}
    remaining = 16 * limit  # opportunistic read cache only, overflow uses checked live reads
    try:
        for relative, info in document_paths(map(Path, hot), with_stat=True):
            name = str(relative)
            if info.st_size != hot[name]:
                raise call_overlay.InputMoved(name)
            if info.st_size > min(limit, remaining):
                continue
            path = ROOT / relative
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                if not os.path.samestat(info, os.fstat(fd)):
                    raise call_overlay.InputMoved(name)
                data = stream.read(info.st_size + 1)
            if len(data) != info.st_size or hashlib.sha256(data).hexdigest() != files[name]:
                raise call_overlay.InputMoved(name)
            frozen[path] = info, data
            remaining -= len(data)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise call_overlay.InputMoved(call_overlay.moved_path(ROOT, exc, hot)) from exc
    return frozen


def semantic_stats(create, files, suffixes, display_root, previous, skipped, frozen=None):
    """Use the validated lstat instead of Semble's second, error-suppressing stat."""
    rows = []
    try:
        for path, info in semantic_paths(files, suffixes, with_stat=True, frozen=frozen):
            status = create.get_file_status(path, info)
            if status is create.FileStatus.TOO_LARGE:
                skipped.append(str(path))
            if status is create.FileStatus.VALID:
                name = str(path.relative_to(display_root) if display_root else path)
                rows.append((path, name, info.st_mtime_ns, previous.get(name)))
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise call_overlay.InputMoved(call_overlay.moved_path(ROOT, exc, files)) from exc
    return rows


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
    from semble.index import index, create, files as file_io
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
    try:
        frozen = capture_semantic(files, request.get("hot", {}), file_io.MAX_FILE_BYTES)
    except call_overlay.InputMoved as exc:
        return {"moved": exc.args[0]}

    supported = set()

    def stats(root, extensions, display_root, previous_manifest, skipped_large):
        suffixes = set(extensions)
        supported.update(suffixes)
        return semantic_stats(create, files, suffixes, display_root, previous_manifest, skipped_large, frozen)

    # Private, single-use subprocess. Cover both empty-file checks and chunk reads.
    create._stat_files = stats
    create.read_file_text = file_io.read_file_text = lambda path: semantic_text(path, files, frozen)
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
    try:
        result = index._build(ROOT, model, name, tuple(ContentType), False, previous)
    except call_overlay.InputMoved as exc:
        return {"moved": exc.args[0]}
    new = int(slot == 0)
    result.save(paths[new])
    (paths[new] / "hashes.json").write_text(json.dumps(files))
    return dict(slot=new, files_indexed=result.stats.indexed_files, chunks=result.stats.total_chunks,
                extensions=sorted(supported))


def sem_run(request):
    raw = subprocess.check_output([str(PY312), "-IB", __file__, "semantic"],
                                  input=json.dumps(request).encode(), timeout=1200)
    return json.loads(raw)


def prune_documents(send, removed):
    """Retire derived records by the same path IDs used for upserts."""
    for start in range(0, len(removed), 512):
        ids = [hashlib.sha256(p.encode()).hexdigest() for p in removed[start:start+512]]
        data = "".join(json.dumps({"delete": {"_index": "agsdocs", "_id": key}}) + "\n"
                       for key in ids).encode()
        result = send("_bulk?refresh=true", data, bulk=True)
        items = [item["delete"] for item in result["items"]]
        if ([item["_id"] for item in items] != ids
                or any(item.get("error") or item["status"] not in (200, 404) for item in items)):
            raise ValueError("Incomplete document removal")


class XerjStartupTimeout(TimeoutError):
    """No document request has been sent to this server yet."""


def startup_activity(pid):
    """Sample the server itself, not pressure from unrelated host processes."""
    root = Path("/proc") / str(pid)
    try:
        reads = int((root / "io").read_text().splitlines()[0].split()[1])
        queued = int((root / "schedstat").read_text().split()[1])
        blocked = (root / "stat").read_text().rsplit(")", 1)[1].split()[0] == "D"
        return reads, queued, blocked
    except (OSError, ValueError, IndexError):
        return None


def await_xerj(server, url, background):
    """Probe immediately. Extend only a live, progressing or stalled indexer."""
    import urllib.request
    import urllib.error
    start = time.monotonic()
    deadline = start + 15
    last = "no response"
    previous = startup_activity(server.pid) if background else None
    while True:
        code = server.poll()
        elapsed = time.monotonic() - start
        if code is not None:
            raise RuntimeError(f"XERJ exited during startup: code={code} elapsed={elapsed:.2f}s last={last}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            current = startup_activity(server.pid) if background else None
            detail = f"elapsed={elapsed:.2f}s last={last} activity(read_chars,queued_ns,blocked)={previous}->{current}"
            if (not previous or not current or elapsed >= 60
                    or not (current[0] > previous[0] or current[1] - previous[1] >= 10**9 or current[2])):
                raise XerjStartupTimeout(detail)
            previous = current
            deadline = min(start + 60, deadline + 15)
            print(f"XERJ extending startup to {deadline-start:.0f}s: {detail}", file=sys.stderr, flush=True)
            continue
        try:
            with urllib.request.urlopen(url, timeout=min(1, remaining)):
                return
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code not in (502, 503, 504):
                raise
            last = f"HTTP {exc.code}"
        except OSError as exc:
            reason = getattr(exc, "reason", exc)
            last = f"{type(reason).__name__} errno={getattr(reason, 'errno', None)}"
        time.sleep(min(.1, max(0, deadline - time.monotonic())))


def documents(request):
    """Short-lived XERJ inside a private network namespace. No host listener."""
    import urllib.request
    import urllib.error
    from collections import deque
    from threading import Thread
    background = "query" not in request
    job = Path("/job")
    (job / "config.toml").write_text('[embedding]\nlocal_model_dir = "/models/minilm"\n')
    server = subprocess.Popen(["/tools/xerj", "--config", "/job/config.toml", "--data-dir", "/job/index",
                               "--bind", "127.0.0.1", "--port", "9520", "--insecure",
                               "--disable-feedback", "--embed-mode", "neural"],
                              stdout=subprocess.PIPE if background else subprocess.DEVNULL,
                              stderr=subprocess.STDOUT)
    url = "http://127.0.0.1:9520/"

    def send(path, data, method="POST", bulk=False):
        req = urllib.request.Request(url+path, data=data if bulk else json.dumps(data).encode(),
                                     method=method, headers={"Content-Type": "application/x-ndjson"
                                                             if bulk else "application/json"})
        with urllib.request.urlopen(req, timeout=120) as reply:
            return json.load(reply)
    # Drain continuously so verbose startup cannot block on a full pipe.
    # Only report a bounded tail on startup failure, before sending any rows.
    tail = deque(maxlen=2)
    def drain():
        with server.stdout:
            while chunk := server.stdout.read1(2048):
                tail.append(chunk)

    reader = Thread(target=drain, daemon=True) if background else None
    ready = False
    try:
        if reader:
            reader.start()
        await_xerj(server, url, background)
        ready = True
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
        prune_documents(send, request["removed"])
        count = send("agsdocs/_count", dict(query={"match_all": {}}))
        if count.get("_shards", {}).get("failed") or count["count"] != request["expected"]:
            raise ValueError("XERJ document count differs from the graph")
        return len(rows)
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=45)
        if reader and reader.ident is not None:
            reader.join(timeout=1)
            if not ready:
                print(f"XERJ startup log tail: {b''.join(tail)[-2048:]!r}", file=sys.stderr)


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
    result = json.loads(out)
    if isinstance(result, dict) and "startup_timeout" in result:
        raise XerjStartupTimeout(result["startup_timeout"])
    return result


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


def capture_cutoff(state, now_ns):
    """Keep drafts first seen during a failed pass eligible on its retry."""
    cutoff = now_ns - CALL_SECONDS * 10**9
    if state.get("deferred") and state.get("updated", 0) > 0:
        # A pass may last two native deadlines with I/O stall credit. Bound
        # expansion after long downtime. Ordinary checked reads still apply.
        start = max(state["updated"] * 10**9, now_ns - (4 * CALL_SECONDS + 100) * 10**9)
        cutoff = min(cutoff, start)
    return cutoff


def snapshot(live, *, hot=None, semantic_hot=None, extensions=()):
    states = read_state() if hot is not None or semantic_hot is not None else {}
    with closing(live.graph.readonly(live.DB)) as db:
        db.execute("BEGIN")
        generation = db.execute("SELECT value FROM meta WHERE key='generation'").fetchone()[0]
        files = dict(db.execute("SELECT path,sha FROM files"))
        pins = dict(db.execute("SELECT * FROM gitlinks"))
        if hot is not None:
            cutoff = capture_cutoff(states.get("calls", {}), time.time_ns())
            hot.update(call_overlay.recent(db, files, cutoff))
        if semantic_hot is not None and extensions:
            suffixes = set(extensions)
            state = states.get("semantic", {})
            cutoff = capture_cutoff(state, time.time_ns())
            semantic_hot.update((name, size) for name, size in db.execute(
                "SELECT path,size FROM stamps WHERE max(mtime,ctime)>=? ORDER BY max(mtime,ctime) DESC,path",
                (cutoff,)) if name in files and name.startswith(call_overlay.ROOTS)
                and Path(name).suffix.lower() in suffixes)
            prioritize(semantic_hot, state.get("conflict"))
    return generation, files, pins


def prioritize(hot, conflict):
    """Give a previously moving file first access to the bounded Semble cache."""
    if conflict in hot:
        ordered = {conflict: hot[conflict], **hot}
        hot.clear()
        hot.update(ordered)


def call_inputs(live):
    hot = {}
    _, files, pins = snapshot(live, hot=hot)
    return call_key(live, files, pins, hot=hot), pins, source_rules(files), hot


def watcher_advanced(live, name, sha):
    """Wait only on conflicts. Poll one indexed row without holding a read lock."""
    for attempt in range(21):
        if attempt:
            time.sleep(5)
        with closing(live.graph.readonly(live.DB)) as db:
            row = db.execute("SELECT sha FROM files WHERE path=?", (name,)).fetchone()
        if row != (sha,):
            return True
    return False


def memory_pressure():
    """Read the user slice monitored by oomd, or host PSI outside systemd."""
    if not sys.platform.startswith("linux"):
        return None
    uid = os.getuid()
    group = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")
    for path in (group / "memory.pressure", Path("/proc/pressure/memory")):
        try:
            row = next(s for s in path.read_text().splitlines() if s.startswith("full "))
            fields = dict(pair.split("=") for pair in row.split()[1:])
            return path, int(fields["total"]), float(fields["avg10"]), float(fields["avg60"])
        except (OSError, StopIteration, KeyError, ValueError):
            continue
    return None


def defer_index(name, old, start):
    """Only delay new background work. Never poll, throttle or stop a running job."""
    reason = None
    peak = old.get("peak_kib", 0)
    if peak:
        try:
            lines = Path("/proc/meminfo").read_text().splitlines()
            available = next(int(s.split()[1]) for s in lines if s.startswith("MemAvailable:"))
            if available < peak:
                reason = "available memory below previous worker peak"
        except (OSError, StopIteration, IndexError, ValueError):
            pass
    now = memory_pressure()
    if start and now and start[0] == now[0]:
        # Demand both a new full stall during this scan and a non-falling trend.
        _, total, recent, baseline = now
        if total > start[1] and recent > 0 and recent >= baseline:
            reason = "active memory stalls"
    if reason is None:
        return False
    record(name, dict(old, deferred=int(time.time()), pressure=reason))
    print(f"{name}: {reason}. Retrying on the next timer.", flush=True)
    return True


def worker_peak(name):
    """Include sandbox descendants, but never borrow a desktop group's peak."""
    try:
        return int((worker_group(name) / "memory.peak").read_text()) // 1024
    except (OSError, StopIteration, ValueError):
        pass
    import resource
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss


def publish(name, summary, generation, old, *, worker_ran=True):
    peak = worker_peak(name) if worker_ran else 0
    state = dict(summary, generation=generation, updated=int(time.time()),
                 format=index_format(name), peak_kib=peak or old.get("peak_kib", 0))
    record(name, state)
    return state


RECHECK_DELAYS = {"calls": (20, 40, 80, 160), "semantic": (20, 40, 80), "docs": (20, 40, 80)}


def schedule_recheck(name, delay):
    """Wake the same pinned, serialized unit. Never start the native tool directly."""
    if name not in RECHECK_DELAYS or delay not in RECHECK_DELAYS[name]:
        raise ValueError("Unexpected index recheck")
    try:
        worker_group(name)
        subprocess.run([
            "/usr/bin/systemd-run", "--user", "--quiet", "--collect",
            f"--unit=ags-graph-{name}-recheck", f"--on-active={delay}s",
            "--timer-property=AccuracySec=1s", "--timer-property=RemainAfterElapse=no",
            "/usr/bin/systemctl", "--user", "start", "--no-block",
            f"ags-graph-index@{name}.service",
        ], check=True, timeout=5)
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError) as exc:
        print(f"{name}: recheck unavailable ({exc}). Regular timer remains active.", flush=True)
        return False
    return True


def run_scheduled(name, live, old):
    """Allow the watcher one poll after publication. Back off under sustained churn."""
    started = int(time.time())
    refresh_engine = {"calls": refresh_calls, "semantic": refresh_semantic, "docs": refresh_docs}[name]
    retry = refresh_engine(live, old)
    if not retry and "recheck_at" not in old:
        return
    current = read_state()[name]
    if retry:
        # Preserve the worker's actual publication or deferral, including its slot.
        interval = 600 if name == "calls" else 120
        rounds = old.get("rounds", 0) if started - old.get("recheck_at", 0) < interval else 0
        delays = RECHECK_DELAYS[name]
        if rounds < len(delays) and schedule_recheck(name, delays[rounds]):
            delay = delays[rounds]
            record(name, dict(current, rounds=rounds + 1, recheck_at=int(time.time()) + delay))
            print(f"{name}: rechecking source key in {delay}s", flush=True)
            return
    if "recheck_at" in current:
        record(name, {k: v for k, v in current.items() if k not in ("recheck_at", "rounds")})


def refresh_calls(live, old):
    """Return whether a delayed key check is needed. At most two native attempts."""
    start = memory_pressure()
    deadline = time.monotonic() + 2 * CALL_SECONDS + 100  # two passes plus snapshot waits
    generation, pins, rules, hot = call_inputs(live)
    for attempt in range(2):
        if index_current("calls", old, generation):
            return bool(attempt)
        if defer_index("calls", old, start):
            return True
        if attempt and deadline - time.monotonic() < CALL_SECONDS:
            break
        moved = None
        try:
            summary = call_index(pins, rules, deadline=deadline, hot=hot)
        except call_overlay.InputMoved as exc:
            moved = exc.args[0]
            summary = None
        if summary is not None:
            old = publish("calls", summary, generation, old)
            print("calls", summary, flush=True)
            if not attempt:
                # A cold source can move too. Compare the complete symbol key,
                # including new names and gitlinks, without walking the checkout.
                start = memory_pressure()
                generation, pins, rules, hot = call_inputs(live)
                continue
            return True
        conflict = moved or "native publication rejected"
        print(f"calls: conflict={ascii(conflict)} pinned={len(hot)} "
              f"rules={len(rules)} key={generation[:12]}", flush=True)
        old = dict(old, deferred=int(time.time()), conflict=conflict, retries=old.get("retries", 0) + 1,
                   peak_kib=worker_peak("calls") or old.get("peak_kib", 0))
        old.pop("pressure", None)
        record("calls", old)
        if attempt:
            break
        if moved:
            if not watcher_advanced(live, moved, hot[moved]):
                break
            start = memory_pressure()
            generation, pins, rules, hot = call_inputs(live)
            continue
        # The watcher polls every 20s. Wait for two matching code snapshots,
        # with no SQLite transaction held while sleeping or indexing.
        generation, pins, rules, hot = call_inputs(live)
        for _ in range(4):
            time.sleep(25)
            previous = generation
            start = memory_pressure()
            generation, pins, rules, hot = call_inputs(live)
            if generation == previous:
                break
        else:
            break
    print("Codebase Memory kept the previous index. Retrying on the next timer.", flush=True)
    return True


def document_batch(live, generation, files, indexed, cached):
    """Retry one stale Markdown snapshot before any manifest or XERJ writes."""
    for attempt in range(2):
        keep = document_inputs(files)
        pending = (Path(p) for p, h in keep.items() if not indexed.get(p) == cached.get(p) == h)
        rows = []
        try:
            for relative in document_paths(pending):
                path = str(relative)
                data = (ROOT / relative).read_bytes()
                if hashlib.sha256(data).hexdigest() != keep[path]:
                    conflict = path
                    break
                text = data[:3000].decode(errors="replace").strip()
                rows.append((path, keep[path], relative.stem + "\n" + text))
            else:
                return generation, keep, rows
        except (FileNotFoundError, NotADirectoryError) as exc:
            # A rename can race either a leaf read or the parent recheck.
            conflict = call_overlay.moved_path(ROOT, exc, keep)
        if not attempt:
            if not watcher_advanced(live, conflict, keep[conflict]):
                return None
            _, files, _ = snapshot(live)
            generation = document_generation(files)
    return None


def sync_documents(db, keep, indexed, cached, rows, old, start):
    changed = [row for row in rows if indexed.get(row[0]) != row[1]]
    removed = sorted(indexed.keys() - keep.keys())
    worker = bool(changed or removed)
    if worker:
        if defer_index("docs", old, start):
            return None
        # A failed batch may already have changed XERJ. Track all attempted
        # IDs until the next success, even if the checkout reverts meanwhile.
        record("docs", dict(old, generation=None))
        db.executemany("INSERT OR REPLACE INTO documents VALUES(?,NULL)",
                       [(r[0],) for r in changed] + [(p,) for p in removed])
        db.commit()
        if docs_run(dict(rows=changed, removed=removed, expected=len(keep))) != len(changed):
            raise ValueError("Incomplete document update")
    db.executemany("DELETE FROM documents WHERE path=?", [(p,) for p in removed])
    db.executemany("DELETE FROM excerpts WHERE path=?", [(p,) for p,h in cached.items()
                                                         if keep.get(p) != h])
    db.executemany("INSERT INTO excerpts VALUES(?,?,?)",
                   (row for row in rows if cached.get(row[0]) != row[1]))
    db.executemany("INSERT OR REPLACE INTO documents VALUES(?,?)", [(p, h) for p, h, _ in rows])
    if dict(db.execute("SELECT * FROM documents")) != keep:
        raise ValueError("Incomplete document manifest")
    return worker


def semantic_batch(live, generation, files, old, start, hot=None):
    for attempt in range(2):
        if defer_index("semantic", old, start):
            return None
        request = dict(files=files, slot=old.get("slot"))
        if hot:
            request["hot"] = hot
        summary = sem_run(request)
        if "moved" not in summary:
            return semantic_generation(files, summary, generation), summary
        path = summary["moved"]
        print(f"semantic: conflict={ascii(path)} captured candidates={len(hot or {})}", flush=True)
        if attempt or not watcher_advanced(live, path, files[path]):
            record("semantic", dict(old, deferred=int(time.time()), conflict=path, pressure="semantic input moved"))
            print("semantic: inputs still changing. Keeping previous slot.", flush=True)
            return None
        start = memory_pressure()
        hot = {}
        generation, files, _ = snapshot(live, semantic_hot=hot, extensions=old.get("extensions"))
        prioritize(hot, path)
        if index_current("semantic", old, semantic_generation(files, old, generation)):
            return None


def refresh_semantic(live, old):
    start = memory_pressure()
    hot = {}
    generation, files, _ = snapshot(live, semantic_hot=hot, extensions=old.get("extensions"))
    if index_current("semantic", old, semantic_generation(files, old, generation)):
        return False
    batch = semantic_batch(live, generation, files, old, start, hot)
    if batch is not None:
        generation, summary = batch
        publish("semantic", summary, generation, old)
        print("semantic", {k: v for k, v in summary.items() if k != "extensions"}, flush=True)
    return True


def refresh_docs(live, old):
    """Schedule extra checks only for confirmed pre-write readiness timeouts."""
    start = memory_pressure()
    _, files, _ = snapshot(live)
    generation = document_generation(files)
    if index_current("docs", old, generation):
        return False
    with closing(sqlite3.connect(BASE / "docs/manifest.db")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS documents(path TEXT PRIMARY KEY,sha)")
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS excerpts USING fts5(path,sha UNINDEXED,text)")
        indexed = dict(db.execute("SELECT * FROM documents"))
        cached = dict(db.execute("SELECT path,sha FROM excerpts"))
        batch = document_batch(live, generation, files, indexed, cached)
        if batch is None:
            record("docs", dict(old, deferred=int(time.time()), pressure="Markdown changed during scan"))
            print("docs: Markdown still differs from the graph. Retrying on the next timer.", flush=True)
            return
        generation, keep, rows = batch
        try:
            worker_ran = sync_documents(db, keep, indexed, cached, rows, old, start)
        except XerjStartupTimeout as exc:
            # sync_documents invalidated the generation before launching XERJ.
            # Keep pending IDs for reconciliation even if the checkout reverts.
            record("docs", dict(old, generation=None, deferred=int(time.time()),
                                pressure="XERJ startup timeout"))
            print(f"XERJ startup timeout: {exc}", flush=True)
            return True
        if worker_ran is None:
            return
        summary = dict(files_indexed=len(keep))
    publish("docs", summary, generation, old, worker_ran=worker_ran)
    print("docs", summary, flush=True)
    return False


def refresh(name):
    import fcntl
    if name not in ("calls", "semantic", "docs"):
        raise ValueError("Unknown index")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import live_graph
    live_graph.boundary()
    with (STATE / (name+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read_state().get(name, {})
        return run_scheduled(name, live_graph, old)


if __name__ == "__main__":
    if sys.argv[1] == "update":
        refresh(sys.argv[2])
    elif sys.argv[1] == "docs":
        try:
            result = documents(json.load(sys.stdin))
        except XerjStartupTimeout as exc:
            result = {"startup_timeout": str(exc)}
        print(json.dumps(result))
    elif sys.argv[1] == "semantic":
        print(json.dumps(semantic(json.load(sys.stdin))))

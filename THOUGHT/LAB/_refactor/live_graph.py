"""Live AGS file graph. Only the background process writes derived indexes."""
from contextlib import closing
import fcntl
import hashlib
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import time

if __package__:
    from . import graph_search as engines, repo_graph as graph
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import repo_graph as graph
    import graph_search as engines

ROOT = graph.ROOT
BASE = Path.home() / ".local/share/ags-graph"
STATE = BASE / "state"
DB = STATE / "graph.db"
CBM = BASE / "cbm/db/ags.db"
VERSION = "18"  # Nested inputs in sealed Compass records.


def boundary():
    root, head = graph.git("rev-parse", "--show-toplevel", "HEAD").decode().splitlines()
    if root != str(ROOT) or (ROOT / graph.LAB / ".agent-root").read_text().strip() != "ags-lab-root-v1":
        raise ValueError("Unexpected AGS checkout")
    return head


def inventory():
    """Collect only Git-visible files. Never follow a linked file or folder."""
    head = boundary()
    tracked, pins = graph.tracked_inventory()
    paths = tracked | graph.inventory("--others", "--exclude-standard")
    stamps, parents = {}, {ROOT: ROOT.resolve(strict=True) == ROOT}
    for p in paths:
        if p == graph.PROTECTED or str(p) in pins:
            continue
        path = ROOT / p
        try:
            if not graph.impact.real_directory(path.parent, parents):
                continue
            st = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            stamps[p] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, int(p in tracked))
    if not stamps or not tracked:
        raise ValueError("Empty AGS inventory")
    return head, pins, stamps


def map_native_reads(db, path):
    """Use demand-paged reads for the atomically published local calls DB only."""
    try:
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size > 0:
            db.execute(f"PRAGMA main.mmap_size={info.st_size}")
    except (OSError, sqlite3.OperationalError):
        # Mapping is optional. All graph reads and checks still have to succeed.
        pass


def db_token():
    try:
        st = CBM.stat()
        # Invalidate only the imported relationships when confidence rules change.
        reviewed = bool(graph.impact.reviewed_calls())
        return f"symbol-pairs-v7-{reviewed}-{st.st_ino}-{st.st_size}-{st.st_mtime_ns}"
    except FileNotFoundError:
        return ""


def generation(db):
    h = hashlib.sha256()
    for name, sha in db.execute("SELECT path,sha FROM files ORDER BY path"):
        h.update(name.encode() + b"\0" + sha.encode())
    return h.hexdigest()


class LiveGraph(graph.Graph):
    def code(self, src, data):
        tree = super().code(src, data)
        if tree is not None:
            # Keep unresolved qualified imports too. A future module can satisfy
            # them without changing the consumer's content or timestamps.
            names = {name for name, _, _ in graph.impact.imports(tree) if "." in name}
            self.db.executemany("INSERT INTO qualified_imports VALUES(?,?)",
                                ((name, str(src)) for name in names))
        return tree


def import_consumers(db, added):
    """A module suffix selects candidates. The normal resolver must prove every edge."""
    names = set()
    for path in added:
        if path.suffix != ".py":
            continue
        parts = (path.parent if path.name == "__init__.py" else path.with_suffix("")).parts
        names.update(".".join(parts[i:]) for i in range(len(parts)-1))
    for name in names:
        for src, in db.execute("SELECT src FROM qualified_imports WHERE name=?", (name,)):
            yield Path(src)


class DeltaGraph(LiveGraph):
    """Invalidate only hash links that fail revalidation, even if an input disappeared."""

    def __init__(self, db, paths):
        super().__init__(db, paths, resume=True)
        self.stale = set(db.execute("SELECT * FROM edges WHERE basis='sha256'"))

    def link_pins(self):
        # The affected sources' old pins have already been removed. Filter
        # against *post-scan* hashes so newly arriving targets are visible.
        # A bound receipt still needs its drift check when its target vanished.
        sources = {}
        for path, sha, ptr in self.db.execute("""
                SELECT path,sha,ptr FROM pins
                WHERE sha IN (SELECT sha FROM files)
                   OR path IN (SELECT src FROM receipt_fields WHERE primary_ptr IS NOT NULL)
                ORDER BY rowid"""):
            if path not in sources:
                sources[path] = Path(path)
            self.pins.setdefault((sources[path], sha), []).append(ptr)
        super().link_pins()

    def add(self, src, dst, kind, basis, line=0, detail=""):
        if basis == "sha256":
            row = (str(src), str(dst), kind, basis, line, detail)
            if row in self.stale:
                self.stale.remove(row)
                return
        super().add(src, dst, kind, basis, line, detail)

    def expire(self):
        self.db.executemany("""DELETE FROM edges WHERE src=? AND dst=? AND kind=? AND basis=?
                            AND line=? AND detail=?""", self.stale)


def local_consumers(paths, added):
    """A protocol can refer to a script before the script exists."""
    if not added:
        return
    siblings = {}
    for p in added:
        siblings.setdefault(p.parent, set()).add((p.stem if p.suffix == ".py" else p.name).encode())
    for p in paths:
        if p.parent not in siblings or p in added or p.suffix not in (".md", ".py", ".sh", ".json", ".lean"):
            continue
        file = ROOT / p
        if graph.regular(p) and file.stat().st_size <= 4 * 1024 * 1024:
            data = file.read_bytes()
            if any(key in data for key in siblings[p.parent]):
                yield p


def index(db, snapshot, before=None, memory=None):
    head, submodules, stamps = snapshot
    tracked = {p for p, sig in stamps.items() if sig[-1]}
    paths = set(stamps)
    old = before or {}
    changed = {p for p in paths | old.keys() if old.get(p) != stamps.get(p)}
    g = DeltaGraph(db, paths) if before else LiveGraph(db, paths)
    if before:
        db.execute("CREATE INDEX IF NOT EXISTS detail_lookup ON edges(detail)")
        db.execute("CREATE INDEX IF NOT EXISTS by_stamp ON stamps(path)")
        db.execute("CREATE INDEX IF NOT EXISTS by_pin ON pins(path)")
        retained = {p: sha for p, sha in db.execute("SELECT path,sha FROM files WHERE cbm=1")}
        # Re-evaluate consumers when a dependency or its resolution changes.
        affected = set(changed)
        if graph.evidence_links.INPUT_INDEX in changed:
            # Re-evaluate old consumers even if the sidecar was removed or corrupted.
            affected.update(Path(p) for p, in db.execute(
                "SELECT DISTINCT src FROM holo_pins WHERE field LIKE 'inputs/%' OR field LIKE 'skeleton/inputs/%'"))
            if graph.evidence_links.INPUT_INDEX in tracked:
                try:
                    catalog = graph.evidence_links.input_catalog(ROOT)
                    affected.update(paths & {graph.evidence_links.COMPASS / p for p in catalog["files"]})
                except (ValueError, OSError):
                    pass  # The scanner reports the invalid projection below.
        if graph.evidence_links.PREDICTION_INDEX in changed:
            affected.update(graph.evidence_links.PREDICTIONS.keys() & paths)
        if graph.impact.HOLO_SHIM in paths and any(
                p.is_relative_to(graph.LAB) and p.parts[-2:] == graph.impact.RECEIPT.parts for p in changed):
            affected.add(graph.impact.HOLO_SHIM)
        added = paths - old.keys()
        affected.update(local_consumers(paths, added))
        affected.update(import_consumers(db, added))
        for p in changed:
            affected.update(Path(a) for a, in db.execute(
                """SELECT CASE WHEN kind IN ('alias','proof_source') AND detail!='' THEN detail ELSE src END
                   FROM edges WHERE dst=? AND basis NOT IN ('indexed','ambiguous','sha256')""", (str(p),)))
        g.replays = [(Path(a), Path(b), h, k) for a, b, h, k in db.execute("SELECT * FROM replays")
                     if Path(a) not in affected]
        for p in affected:
            for table, key in (("files", "path"), ("signals", "path"), ("gaps", "src"),
                               ("pins", "path"), ("replays", "src"), ("holo_pins", "src"), ("qualified_imports", "src"),
                               ("research_targets", "path"), ("receipt_fields", "src")):
                db.execute(f"DELETE FROM {table} WHERE {key}=?", (str(p),))
            db.execute("DELETE FROM edges WHERE src=? AND basis NOT IN ('indexed','ambiguous','sha256')", (str(p),))
            db.execute("DELETE FROM edges WHERE detail=? AND kind IN ('alias','proof_source') AND basis!='sha256'",
                       (str(p),))
        db.execute("""DELETE FROM gaps WHERE reason IN ('replay pin drift','ambiguous file hash','receipt input drift',
                   'holo pin drift','invalid research registry','unverified transfer',
                   'unverified frozen input','missing receipt','ambiguous receipt','receipt mismatch',
                   'wrong schedule path','hash mismatch','invalid audio freeze')""")
        db.executemany("DELETE FROM stamps WHERE path=?", ((str(p),) for p in changed))
        db.execute("DELETE FROM gitlinks")
    else:
        db.executescript("""
            CREATE INDEX inbound ON edges(dst,kind);
            CREATE INDEX by_hash ON files(sha);
            CREATE INDEX by_src ON gaps(src);
            CREATE TABLE pins(path,sha,ptr);
            CREATE TABLE replays(src,dst,sha,kind);
            CREATE TABLE stamps(path,size,mtime,ctime,inode,tracked);
            CREATE TABLE qualified_imports(name TEXT,src TEXT,PRIMARY KEY(name,src)) WITHOUT ROWID;
            CREATE INDEX qualified_by_src ON qualified_imports(src);
        """)
        affected = paths
    db.executemany("INSERT INTO gitlinks VALUES(?,?)", submodules.items())
    g.scan(tracked, only=paths & affected)
    if before:
        g.expire()
    if db.execute("SELECT count(*) FROM files").fetchone()[0] != len(paths):
        raise ValueError("Inventory changed during scan. Retrying on next poll.")
    db.executemany("INSERT INTO stamps VALUES(?,?,?,?,?,?)", ((str(p), *stamps[p]) for p in paths & changed))
    db.executemany("INSERT INTO pins VALUES(?,?,?)", ((str(p), h, ptr) for (p, h), pointers in g.pins.items()
                                                      if p in affected for ptr in pointers))
    db.executemany("INSERT INTO replays VALUES(?,?,?,?)", ((str(p), str(q), h, k) for p, q, h, k in g.replays
                                                           if p in affected))
    if memory:
        db.execute("DELETE FROM edges WHERE basis IN ('indexed','ambiguous')")
        db.execute("UPDATE files SET cbm=0")
        with closing(graph.readonly(memory)) as cbm:
            map_native_reads(cbm, memory)
            g.memory(cbm)
    elif before:
        for p in map(str, affected):
            if p in retained and not db.execute("UPDATE files SET cbm=1 WHERE path=? AND sha=?",
                                                (p, retained[p])).rowcount:
                db.execute("DELETE FROM edges WHERE (src=? OR dst=?) AND basis IN ('indexed','ambiguous')",
                           (p, p))
    now = str(int(time.time()))
    meta = dict(root=str(ROOT), live=VERSION, head=head, tracked_only="0", updated=now,
                generation=generation(db))
    if not before:
        meta["full"] = now
        meta["full_generation"] = meta["generation"]
    db.executemany("INSERT OR REPLACE INTO meta VALUES(?,?)", meta.items())
    return len(changed)


def write_snapshot(db, snapshot, before, token, join):
    """Publish all deltas together. Roll back if a scan or the boundary check fails."""
    with db:
        if before:
            db.execute("BEGIN IMMEDIATE")
        n = index(db, snapshot, before, CBM if join else None)
        if join:
            db.execute("INSERT OR REPLACE INTO meta VALUES('cbm',?)", (token,))
        boundary()
    return n


def refresh(live, full=False):
    snapshot = inventory()
    token = db_token()
    before = {}
    if not full and live.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone():
        meta = dict(live.execute("SELECT * FROM meta"))
        due = (time.time() - int(meta.get("full", 0)) >= 21600 and
               meta.get("full_generation") != meta.get("generation"))
        if meta.get("root") == str(ROOT) and meta.get("live") in ("14", "15", "16", "17", VERSION) and not due:
            # Reuse inventory paths. Only deleted files need a new Path object.
            paths = {str(p): p for p in snapshot[2]}
            before = {paths.get(row[0]) or Path(row[0]): row[1:]
                      for row in live.execute("SELECT * FROM stamps")}
            if meta.get("live") != VERSION and graph.evidence_links.INPUT_INDEX in before:
                before[graph.evidence_links.INPUT_INDEX] = ()
            if meta.get("live") in ("14", "15", "16"):
                for path in (graph.evidence_links.PREDICTIONS.keys() |
                             {graph.evidence_links.PREDICTION_INDEX}) & before.keys():
                    before[path] = ()
            if meta.get("live") in ("14", "15"):
                for path in graph.evidence_links.SOURCE_RECORDS.keys() & before.keys():
                    before[path] = ()
            if meta.get("live") == "14":
                # Identical schema. Only the parser for these manifests changed.
                # Keep old keys so vanished paths and old links still expire.
                for path in before:
                    if path.name == "SHA256SUMS" and path.is_relative_to(graph.connections.COMPASS):
                        before[path] = ()
    if before:
        if (meta.get("live") == VERSION and meta.get("cbm", "") == token
                and snapshot[1] == dict(live.execute("SELECT * FROM gitlinks")) and snapshot[2] == before):
            if snapshot[0] == meta["head"]:
                return False
            # The watcher already indexed the working files before the commit.
            # Keep the content generation and full-scan deadline intact.
            with live:
                live.execute("BEGIN IMMEDIATE")
                live.executemany("INSERT OR REPLACE INTO meta VALUES(?,?)",
                                 [("head", snapshot[0]), ("updated", str(int(time.time())))])
                boundary()
            n = 0
        else:
            n = write_snapshot(live, snapshot, before, token, bool(token and meta.get("cbm") != token))
    else:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            n = write_snapshot(db, snapshot, {}, token, bool(token))
            db.backup(live)
    print("Published", snapshot[0][:8], "changes", n, "files", len(snapshot[2]),
          "edges", live.execute("SELECT count(*) FROM edges").fetchone()[0], flush=True)
    return True


def unit_states(names):
    units = [f"ags-graph-index@{name}.{kind}" for name in names for kind in ("service", "timer")]
    output = subprocess.check_output(
        ["/usr/bin/systemctl", "--user", "show", "-p", "Id,ActiveState", *units],
        text=True, timeout=3)
    states = {}
    for block in output.strip().split("\n\n"):
        row = dict(line.split("=", 1) for line in block.splitlines())
        states[row["Id"]] = row["ActiveState"]
    return states


class IndexEvents:
    """One outstanding key per worker. Timers still own retries and recovery."""

    def __init__(self):
        self.keys = {}
        self.pending = {}

    def poll(self, published):
        if self.keys and not published and not self.pending:
            return
        state = engines.read_state()
        if published or not self.keys:
            watcher = sys.modules[__name__]
            generation, files, pins = engines.snapshot(watcher)
            keys = {
                "semantic": engines.semantic_generation(files, state.get("semantic", {}), generation),
                "docs": engines.document_generation(files),
            }
            try:
                keys["calls"] = engines.call_key(watcher, files, pins)
            except sqlite3.Error as exc:
                print("Calls key unavailable:", exc, flush=True)
                self.pending.pop("calls", None)
            for name, key in keys.items():
                if key != self.keys.get(name):
                    self.pending[name] = key
            self.keys = keys
        if not self.pending:
            return
        states = unit_states(self.pending)
        ready = []
        for name, key in list(self.pending.items()):
            unit = "ags-graph-index@" + name
            if states.get(unit + ".timer") != "active":
                del self.pending[name]
                continue
            status = states.get(unit + ".service")
            if status in ("activating", "active", "deactivating", "reloading"):
                # Even a matching publication may be replaced by the busy worker.
                continue
            old = state.get(name, {})
            del self.pending[name]
            if (status == "inactive" and not engines.index_current(name, old, key)
                    and "recheck_at" not in old and "deferred" not in old):
                ready.append(unit + ".service")
        if ready:
            subprocess.run(["/usr/bin/systemctl", "--user", "start", "--no-block", *ready],
                           check=True, timeout=3)
            print("Graph event:", *ready, flush=True)


def main():
    with (STATE / "writer.lock").open("a") as lock, closing(sqlite3.connect(DB, timeout=30)) as live:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Keep the shared reader files available even to sandboxed, read-only clients.
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("PRAGMA temp_store=MEMORY")
        if "--once" in sys.argv:
            refresh(live, "--full" in sys.argv)
            return
        events = IndexEvents()
        while True:
            started = time.monotonic()
            try:
                published = refresh(live)
                (STATE / "heartbeat").touch(mode=0o600)
            except Exception as exc:
                print("Refresh paused:", type(exc).__name__, str(exc)[:180], flush=True)
                time.sleep(20)
                continue
            try:
                events.poll(published)
            except Exception as exc:
                print("Index timers taking over:", type(exc).__name__, str(exc)[:180], flush=True)
                events = IndexEvents()
            time.sleep(max(1, 20 - (time.monotonic() - started)))


if __name__ == "__main__":
    main()

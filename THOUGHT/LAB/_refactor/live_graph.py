"""Live AGS file graph. Only the background process writes derived indexes."""
from contextlib import closing
import fcntl
import hashlib
from pathlib import Path
import sqlite3
import stat
import sys
import time

if __package__:
    from . import repo_graph as graph
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import repo_graph as graph

ROOT = graph.ROOT
BASE = Path.home() / ".local/share/ags-graph"
STATE = BASE / "state"
DB = STATE / "graph.db"
CBM = BASE / "cbm/db/ags.db"
VERSION = "1"


def boundary():
    if (ROOT / graph.LAB / ".agent-root").read_text().strip() != "ags-lab-root-v1" or (
            graph.git("rev-parse", "--show-toplevel").decode().strip() != str(ROOT)):
        raise ValueError("Unexpected AGS checkout")


def inventory():
    """Collect only Git-visible files. Never follow a linked file or folder."""
    boundary()
    head = graph.git("rev-parse", "HEAD").decode().strip()
    tracked = graph.inventory("--cached")
    paths = tracked | graph.inventory("--others", "--exclude-standard")
    pins = graph.gitlinks()
    stamps, parents = {}, {}
    for p in paths:
        if p == graph.PROTECTED or str(p) in pins:
            continue
        path = ROOT / p
        try:
            if p.parent not in parents:
                parents[p.parent] = path.parent.resolve(strict=True) == path.parent
            if not parents[p.parent]:
                continue
            st = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            stamps[p] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, int(p in tracked))
    if not stamps or not tracked:
        raise ValueError("Empty AGS inventory")
    return head, pins, stamps


def db_token():
    try:
        st = CBM.stat()
        return f"{st.st_ino}-{st.st_size}-{st.st_mtime_ns}"
    except FileNotFoundError:
        return ""


def generation(db):
    h = hashlib.sha256()
    for name, sha in db.execute("SELECT path,sha FROM files ORDER BY path"):
        h.update(name.encode() + b"\0" + sha.encode())
    return h.hexdigest()


def resume(db, src):
    """A read-only copy keeps readers on the last committed snapshot throughout a refresh."""
    with closing(graph.readonly(src)) as previous:
        if dict(previous.execute("SELECT * FROM meta")).get("live") != VERSION:
            return {}
        previous.backup(db)
    return {Path(p): tuple(row) for p, *row in db.execute("SELECT * FROM stamps")}


def index(db, snapshot, before=None, memory=None):
    head, submodules, stamps = snapshot
    tracked = {p for p, sig in stamps.items() if sig[-1]}
    paths = set(stamps)
    old = before or {}
    changed = {p for p in paths | old.keys() if old.get(p) != stamps.get(p)}
    g = graph.Graph(db, paths, resume=bool(before))
    if before:
        db.execute("CREATE INDEX IF NOT EXISTS detail_lookup ON edges(detail)")
        retained = {p: sha for p, sha in db.execute("SELECT path,sha FROM files WHERE cbm=1")}
        # Re-evaluate consumers when a dependency or its resolution changes.
        affected = set(changed)
        for p in changed:
            affected.update(Path(a) for a, in db.execute(
                """SELECT CASE WHEN kind IN ('alias','proof_source') AND detail!='' THEN detail ELSE src END
                   FROM edges WHERE dst=? AND basis NOT IN ('indexed','ambiguous','sha256')""", (str(p),)))
        for p, sha, ptr in db.execute("SELECT * FROM pins"):
            if Path(p) not in affected:
                g.pins[Path(p), sha] = ptr
        g.replays = [(Path(a), Path(b), h, k) for a, b, h, k in db.execute("SELECT * FROM replays")
                     if Path(a) not in affected]
        for p in affected:
            for table, key in (("files", "path"), ("signals", "path"), ("gaps", "src")):
                db.execute(f"DELETE FROM {table} WHERE {key}=?", (str(p),))
            db.execute("DELETE FROM edges WHERE src=? AND basis NOT IN ('indexed','ambiguous')", (str(p),))
            db.execute("DELETE FROM edges WHERE detail=? AND kind IN ('alias','proof_source')", (str(p),))
        db.execute("DELETE FROM edges WHERE basis='sha256'")
        db.execute("""DELETE FROM gaps WHERE reason IN ('replay pin drift','ambiguous file hash',
                   'unverified frozen input','missing receipt','ambiguous receipt','receipt mismatch',
                   'wrong schedule path','hash mismatch','invalid audio freeze')""")
        for table in ("pins", "replays", "stamps", "gitlinks"):
            db.execute("DELETE FROM " + table)
    else:
        db.executescript("""
            CREATE INDEX inbound ON edges(dst,kind);
            CREATE INDEX by_hash ON files(sha);
            CREATE INDEX by_src ON gaps(src);
            CREATE TABLE pins(path,sha,ptr);
            CREATE TABLE replays(src,dst,sha,kind);
            CREATE TABLE stamps(path,size,mtime,ctime,inode,tracked);
        """)
        affected = paths
    db.executemany("INSERT INTO gitlinks VALUES(?,?)", submodules.items())
    g.scan(tracked, only=paths & affected)
    if db.execute("SELECT count(*) FROM files").fetchone()[0] != len(paths):
        raise ValueError("Inventory changed during scan. Retrying on next poll.")
    db.executemany("INSERT INTO stamps VALUES(?,?,?,?,?,?)", ((str(p), *v) for p, v in stamps.items()))
    db.executemany("INSERT INTO pins VALUES(?,?,?)", ((str(p), h, v) for (p, h), v in g.pins.items()))
    db.executemany("INSERT INTO replays VALUES(?,?,?,?)", ((str(p), str(q), h, k) for p, q, h, k in g.replays))
    if memory:
        db.execute("DELETE FROM edges WHERE basis IN ('indexed','ambiguous')")
        db.execute("UPDATE files SET cbm=0")
        with closing(graph.readonly(memory)) as cbm:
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
    db.commit()
    return len(changed)


def publish(db, path):
    """SQLite's backup transaction keeps an interrupted build off the live database."""
    with closing(sqlite3.connect(path, timeout=30)) as dest:
        db.backup(dest)


def refresh(full=False):
    snapshot = inventory()
    token = db_token()
    if DB.exists() and not full:
        with closing(graph.readonly(DB)) as previous:
            meta = dict(previous.execute("SELECT * FROM meta"))
            if (meta.get("root") != str(ROOT) or meta.get("live") != VERSION or
                    (time.time() - int(meta.get("full", 0)) >= 21600 and
                     meta.get("full_generation") != meta.get("generation"))):
                full = True
            elif (meta.get("cbm", "") == token and snapshot[0] == meta["head"]
                  and snapshot[1] == dict(previous.execute("SELECT * FROM gitlinks"))
                  and snapshot[2] == {Path(p): tuple(row) for p, *row in previous.execute("SELECT * FROM stamps")}):
                return False
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        before = resume(db, DB) if not full and DB.exists() else {}
        prior = dict(db.execute("SELECT * FROM meta")) if before else {}
        join = bool(token and prior.get("cbm") != token)
        n = index(db, snapshot, before, CBM if join else None)
        if join:
            db.execute("INSERT OR REPLACE INTO meta VALUES('cbm',?)", (token,))
            db.commit()
        boundary()
        publish(db, DB)
        print("Published", snapshot[0][:8], "changes", n, "files", len(snapshot[2]),
              "edges", db.execute("SELECT count(*) FROM edges").fetchone()[0], flush=True)
        return True


def main():
    with (STATE / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if "--once" in sys.argv:
            refresh("--full" in sys.argv)
            return
        while True:
            started = time.monotonic()
            try:
                refresh()
                (STATE / "heartbeat").touch(mode=0o600)
            except Exception as exc:
                print("Refresh paused:", type(exc).__name__, str(exc)[:180], flush=True)
                time.sleep(20)
                continue
            time.sleep(max(1, 20 - (time.monotonic() - started)))


if __name__ == "__main__":
    main()

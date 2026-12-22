"""Describe indexed Compass artifacts without reading models or executing research."""
from collections import Counter, defaultdict
from pathlib import Path

ROOT = "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/"


def inventory(db):
    revision = dict(db.execute("SELECT * FROM meta")).get("head")
    rows = {}
    for name, digest, size in db.execute(
            "SELECT path,sha,bytes FROM files WHERE tracked=1 AND instr(path,?)=1 "
            "AND substr(path,-5)='.holo' ORDER BY path", (ROOT,)):
        rows[name] = dict(path=name[len(ROOT):], sha256=digest, bytes=size,
                          inputs=[], warnings=[], consumers=set())
    copies = Counter(r["sha256"] for r in rows.values() if r["sha256"])
    for src, dst, field, wanted, actual, revision_id in db.execute("""
        SELECT p.src,p.dst,p.field,p.sha,f.sha,h.revision FROM holo_pins p
        LEFT JOIN files f ON p.dst=f.path AND f.tracked=1
        LEFT JOIN holo_history h ON h.src=p.src AND h.dst=p.dst AND h.sha=p.sha
        ORDER BY p.src,p.dst,p.field"""):
        if src in rows:
            state = "indexed" if wanted == actual else "historical" if revision_id else "unresolved"
            rows[src]["inputs"].append(dict(path=dst, field=field, sha256=wanted,
                                            state=state, revision=revision_id))
    for src, reason, detail in db.execute("SELECT src,reason,detail FROM gaps ORDER BY src,reason,detail"):
        if src in rows:
            rows[src]["warnings"].append(dict(reason=reason, detail=detail))
    for src, dst in db.execute("""
        SELECT e.src,e.dst FROM edges e JOIN files f ON f.path=e.src
        WHERE f.tracked=1 AND e.basis='sha256' AND instr(e.dst,?)=1 AND substr(e.dst,-5)='.holo'
        """, (ROOT,)):
        if dst in rows and src != dst:
            rows[dst]["consumers"].add(src)
    for row in rows.values():
        row["consumers"] = sorted(row["consumers"])
        row["copies"] = copies[row["sha256"]]
        states = {item["state"] for item in row["inputs"]}
        if row["warnings"] or "unresolved" in states or not row["sha256"]:
            row["status"] = "inspect"
        elif not states:
            row["status"] = "no indexed pins"
        elif "historical" in states:
            row["status"] = "needs history"
        else:
            row["status"] = "pins match"
    return dict(head=revision, files=len(rows), bytes=sum(r["bytes"] for r in rows.values()),
                distinct_hashes=len(copies), counts=dict(Counter(r["status"] for r in rows.values())),
                inventory=list(rows.values()))


def display(report, limit):
    yield (f"Compass .holo | graph at {report['head']} | {report['files']} tracked | "
           f"{report['bytes']/2**20:.1f} MiB | {report['distinct_hashes']} distinct hashes")
    yield " | ".join(f"{k}: {v}" for k, v in sorted(report["counts"].items()))
    yield "Indexed input checks only. Replay and archive eligibility remain unverified."
    def priority(row):
        return (not any(i["state"] == "unresolved" for i in row["inputs"]), -row["bytes"])
    for row in sorted((r for r in report["inventory"] if r["status"] == "inspect"), key=priority)[:limit]:
        missing = [Path(i["path"]).name for i in row["inputs"] if i["state"] == "unresolved"]
        reasons = sorted({w["reason"] for w in row["warnings"]})
        yield row["path"] + " | " + ", ".join(reasons + missing or ["check digest"])

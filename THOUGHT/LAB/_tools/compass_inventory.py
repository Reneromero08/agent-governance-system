"""Describe indexed Compass artifacts without reading models or executing research."""
from collections import Counter, defaultdict
from pathlib import Path

ROOT = "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/"


def _native_targets(db):
    from _tools.holo_native import INDEX, PIN, registry

    def indexed(name, digest):
        return db.execute("SELECT sha FROM files WHERE tracked=1 AND path=?",
                          ("THOUGHT/LAB/" + name,)).fetchone() == (digest,)

    if not indexed(INDEX, PIN):
        return {}
    catalog = registry()
    if not all(indexed(name, pin) for name, pin in catalog["readers"].items()):
        return {}
    routes = {"THOUGHT/LAB/" + key: (*value, "native-holo") for key, value in catalog["files"].items()}
    from _tools import holo_history as history
    if indexed(history.INDEX, history.PIN):
        for key, row in history.registry().items():
            routes["THOUGHT/LAB/" + key] = ("HFS5", row["sha256"], "holo-history")
    return routes


def inventory(db):
    revision = dict(db.execute("SELECT * FROM meta")).get("head")
    rows = {}
    for name, digest, size in db.execute(
            "SELECT path,sha,bytes FROM files WHERE tracked=1 AND instr(path,?)=1 "
            "AND substr(path,-5)='.holo' ORDER BY path", (ROOT,)):
        rows[name] = dict(path=name[len(ROOT):], sha256=digest, bytes=size,
                          inputs=[], references=[], manifests=[], warnings=[], consumers=set())
    copies = Counter(r["sha256"] for r in rows.values() if r["sha256"])
    generated = set(db.execute("SELECT src,dst,detail FROM edges "
                               "WHERE kind='holo_generated' AND basis='sha256'"))
    for src, dst, field, wanted, actual, revision_id in db.execute("""
        SELECT p.src,p.dst,p.field,p.sha,f.sha,h.revision FROM holo_pins p
        LEFT JOIN files f ON p.dst=f.path AND f.tracked=1
        LEFT JOIN holo_history h ON h.src=p.src AND h.dst=p.dst AND h.sha=p.sha
        ORDER BY p.src,p.dst,p.field"""):
        if src in rows:
            state = "indexed" if wanted == actual else "historical" if revision_id else "unresolved"
            if field.startswith("generated/"):
                state = "generated" if (src, dst, field) in generated else "unresolved"
            rows[src]["inputs"].append(dict(path=dst, field=field, sha256=wanted,
                                            state=state, revision=revision_id))
    for src, reason, detail in db.execute("SELECT src,reason,detail FROM gaps ORDER BY src,reason,detail"):
        if src in rows:
            rows[src]["warnings"].append(dict(reason=reason, detail=detail))
    for src, dst, detail, digest in db.execute("""
        SELECT e.src,e.dst,e.detail,f.sha FROM edges e JOIN files f ON f.path=e.dst
        WHERE f.tracked=1 AND e.basis='sha256' AND e.kind='hash_ref' AND instr(e.src,?)=1
        ORDER BY e.src,e.dst,e.detail""", (ROOT,)):
        if src in rows and detail.startswith("/geometry/coordinates/"):
            rows[src]["references"].append(dict(path=dst, field=detail, sha256=digest))
    for src, dst in db.execute("""
        SELECT e.src,e.dst FROM edges e JOIN files f ON f.path=e.src
        WHERE f.tracked=1 AND e.basis='sha256' AND instr(e.dst,?)=1 AND substr(e.dst,-5)='.holo'
        """, (ROOT,)):
        if dst in rows and src != dst:
            if Path(src).name == "SHA256SUMS":
                rows[dst]["manifests"].append(src)
            else:
                rows[dst]["consumers"].add(src)
    native = _native_targets(db)
    for path, row in rows.items():
        if path in native and row["sha256"] == native[path][1]:
            row["native_target"] = dict(format=native[path][0], command=native[path][2])
        row["consumers"] = sorted(row["consumers"])
        row["manifests"] = sorted(set(row["manifests"]))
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
    rows = report["inventory"]
    yield (f"{sum(len(r['references']) for r in rows)} content references | "
           f"{sum(bool(r['manifests']) for r in rows)} cartridges with named checksums | "
           f"{sum(bool(r['consumers']) and not r['inputs'] for r in rows)} used without input pins")
    rebuilt = [i["sha256"] for r in rows for i in r["inputs"] if i["state"] == "generated"]
    if rebuilt:
        yield f"{len(set(rebuilt))} generated source digests verified at {len(rebuilt)} fields"
    commands = Counter(row["native_target"]["command"] for row in rows if "native_target" in row)
    for cmd, count in sorted(commands.items()):
        suffix = " --build-dir <disk-scratch>" if cmd == "native-holo" else ""
        yield f"{count} pinned native targets | python -B -m _tools.lab run {cmd}{suffix}"
    yield "Indexed input checks only. Replay and archive eligibility remain unverified."
    yield "Inspect nested content references separately with ags-graph audit lineage."
    def priority(row):
        return (not any(i["state"] == "unresolved" for i in row["inputs"]), -row["bytes"])
    for row in sorted((r for r in report["inventory"] if r["status"] == "inspect"), key=priority)[:limit]:
        missing = [Path(i["path"]).name for i in row["inputs"] if i["state"] == "unresolved"]
        reasons = sorted({w["detail"] + " requires native audit"
                          if w["reason"] == "binary holo requires native audit" else w["reason"]
                          for w in row["warnings"]})
        yield row["path"] + " | " + ", ".join(reasons + missing or ["check digest"])


def _digest_fields(value, pointer="/geometry/coordinates"):
    from _refactor.evidence_links import SHA

    if isinstance(value, (dict, list)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, child in items:
            field = str(key).replace("~", "~0").replace("/", "~1")
            yield from _digest_fields(child, pointer + "/" + field)
    elif isinstance(value, str) and SHA.fullmatch(value):
        yield pointer, value


def lineage(db, files, issues):
    """Content identity only. Never turn coordinate values into declared input pins."""
    from _refactor.evidence_links import coordinates
    from _tools.lab_drift import PREFIX, blobs

    report = inventory(db)
    used = {ROOT[len(PREFIX):] + r["path"]: r for r in report["inventory"]
            if r["status"] == "no indexed pins" and r["consumers"]}
    origins = defaultdict(list)
    for path, digest in db.execute("SELECT path,sha FROM files"):
        origins[digest].append(path)
    candidates = {}
    targets = set()
    for src, raw in blobs(report["head"], used, issues, files):
        try:
            fields = list(_digest_fields(coordinates(raw)))
        except (ValueError, TypeError, KeyError, RecursionError):
            issues.append(src)
            continue
        links = defaultdict(list)
        for field, digest in fields:
            paths = origins.get(digest, ())
            if len(paths) != 1 or not paths[0].startswith(PREFIX):
                continue
            dst = paths[0][len(PREFIX):]
            if dst != src and files.get(dst) == digest:
                links[dst].append(field)
                targets.add(dst)
        candidates[src] = links, len(fields)
    checked = {p for p, _ in blobs(report["head"], targets, issues, files)}
    for src, (links, total) in candidates.items():
        matches = sorted(checked.intersection(links))
        unresolved = total - sum(len(links[d]) for d in matches)
        for dst in matches or [""]:
            yield dict(path=src, line=1, target=dst, sha256=files.get(dst), source_sha256=files[src],
                       fields=links.get(dst, []), unresolved_fields=unresolved,
                       consumers=len(used[src]["consumers"]),
                       kind="content match only" if dst else "no unique content match")

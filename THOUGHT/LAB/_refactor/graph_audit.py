"""Conservative Lab query-time reviews. The background worker keeps its raw evidence."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from . import repo_graph as graph, d07_headers as d07
else:
    import repo_graph as graph
    import d07_headers as d07

LAB = "THOUGHT/LAB/"
LOADERS = Path(__file__).with_name("reviewed_loaders.json")
# These schemas explicitly use packet-relative names. Remote and archive
# member lists have a different root and must never inherit this rule.
PACKETS = {
    "ORBITSTATE_COPYBACK_MANIFEST_V2": ("entries", "path", "size"),
    "CAT_CAS_CONFIRMATION_V2_COPYBACK_MANIFEST": ("files", "path", "size"),
    "CAT_CAS_INDEPENDENT_WINDOW_COPYBACK_MANIFEST_V3": ("files", "path", "size"),
    "CAT_CAS_PHASE6B6_GATE_A_EVIDENCE_INVENTORY_V1": ("files", "path", "size"),
    "CAT_CAS_PHASE6B6_GATE_A_FREQUENCY_PRECONDITION_FINAL_INVENTORY_V1": ("files", "path", "size_bytes"),
    "CAT_CAS_ORBIT_QUERY_FILE_MANIFEST_V1": ("files", "path", "size"),
    "FAMILY10H_ATTEMPT2_EVIDENCE_INVENTORY_V1": ("files", "relative_path", "size"),
    "FAMILY10H_ATTEMPT3_EVIDENCE_INVENTORY_V1": ("files", "relative_path", "size"),
    "catalytic_waveform_ising_heldout_manifest_v1": ("files", "path", "bytes"),
    "catalytic_waveform_ising_v3_final_manifest_v1": ("files", "path", "bytes"),
    "catalytic_waveform_ising_v3_six_site_final_manifest_v1": ("files", "path", "bytes"),
}


def current(src, sha):
    path = Path(src)
    try:
        if src.startswith(LAB) and graph.regular(path):
            data = (graph.ROOT / path).read_bytes()
            if hashlib.sha256(data).hexdigest() == sha:
                return data
    except OSError:
        pass
    return None


def packet(data, ptr, sha):
    """Require an unambiguous member list and the precise pin at this pointer."""
    obj = json.loads(data, object_pairs_hook=graph.evidence_links.unique)
    if not isinstance(obj, dict) or ("schema" in obj and "schema_id" in obj):
        return None
    layout = PACKETS.get(str(obj.get("schema", obj.get("schema_id"))))
    if not layout:
        return None
    group, key, length = layout
    rows = obj.get(group)
    if not isinstance(rows, list):
        return None
    count = obj.get("entry_count", len(rows))
    if type(count) is not int or count != len(rows):
        return None
    names = set()
    found = None
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            return None
        name, size = row.get(key), row.get(length)
        if not graph.evidence_links.member(name, size) or name in names:
            return None
        names.add(name)
        if ptr == f"/{group}/{index}/sha256" and row.get("sha256") == sha:
            found = (name, size)
    return found


# A readable copy, never an assertion that the run used this particular directory.
D07_COPIES = {
    "864e270bf693cc633c0c56fe4c7d84604dbcd98d498a4857e22ecc11c95f77c4":
        d07.BASE / "relation_spatial_adjudication.py",
    "f40b7b9ca7afc62f84467a0a79db7ebf0a917571933c06bec2075f76b5565948":
        d07.BASE / "relation_spatial_pmu_preflight.c",
    "cdad3d5f92ec0f1ac19ae1cab9e5aeab5fd5ad4c257174255a64a27ae226f01b":
        d07.BASE / "relation_spatial_live_controller.py",
    "62a433135c1683d75732b33174347a49d52db42d85564f534bd9716a3272c80b":
        d07.directory("offset_signed_source_off_sweep_discovery") / "generated_source" / d07.HEADER,
}


def d07_copy(src, ptr, sha, expected, caller, read):
    dst = D07_COPIES.get(sha)
    if not dst or not expected or not src.is_relative_to(d07.LANE):
        return None
    path = Path(expected)
    if (path.parent.name != "generated_source" or path.name != dst.name
            or not path.is_relative_to(d07.LANE / "screens") or ".." in path.parts):
        return None
    keys = {d07.MANIFEST: ("files", dst.name),
            d07.RECEIPT: ("files", "source/" + dst.name),
            "DISCOVERY_CONTROLLER_RESULT.json": ("package", "files", "source/" + dst.name)}
    fields = keys.get(src.name)
    if not fields or ptr != "/" + "/".join(k.replace("/", "~1") for k in fields) + "/sha256":
        return None
    try:
        item = json.loads(read(src, caller), object_pairs_hook=graph.evidence_links.unique)
        for key in fields:
            item = item[key]
    except (KeyError, ValueError, TypeError, RecursionError):
        return None
    data = read(dst, sha)
    if data is not None and item == d07.stamp(data) and item["sha256"] == sha:
        return str(dst)
    return None


def hashes(db, *, details=True):
    sql = """SELECT g.src,g.detail,p.sha,r.dst,r.size,f.sha
             FROM gaps g JOIN files f ON f.path=g.src AND f.tracked=1
             JOIN pins p ON p.path=g.src AND p.ptr=g.detail
             LEFT JOIN receipt_fields r ON r.src=g.src AND r.ptr=g.detail
             WHERE g.reason='ambiguous file hash' AND g.src GLOB 'THOUGHT/LAB/*'
             ORDER BY g.src,g.detail"""
    copies, tracked = {}, {}
    if details:
        tracked = dict(db.execute("SELECT path,sha FROM files WHERE tracked=1"))
        for path, sha in tracked.items():
            copies.setdefault(sha, []).append(path)
    reviewed = None
    checked = {}

    def read(path, expected=None):
        name = str(path)
        if name not in checked:
            file = db.execute("SELECT sha FROM files WHERE tracked=1 AND path=?", (name,)).fetchone()
            checked[name] = (file[0], current(name, file[0])) if file else (None, None)
        digest, data = checked[name]
        return data if expected is None or digest == expected else None

    for src, ptr, sha, recorded, size, caller in db.execute(sql):
        row = dict(src=src, pointer=ptr, sha256=sha)
        if details:
            row["candidates"] = sorted(copies.get(sha, ()))
        if sha in D07_COPIES and not recorded:
            inferred = graph.named_input(Path(src), ptr)
            recorded = str(inferred) if inferred else None
        if sha in D07_COPIES and recorded and not db.execute(
                "SELECT 1 FROM files WHERE path=? AND tracked=1", (recorded,)).fetchone():
            copy = d07_copy(Path(src), ptr, sha, recorded, caller, read)
            if copy:
                yield dict(row, status="verified D07 content copy", dst=copy, expected=recorded)
                continue
        if ptr == d07.POINTER and src.startswith(str(d07.LANE / "screens") + "/"):
            if reviewed is None:
                reviewed = d07.registry()
            proof = d07.review(reviewed, Path(src), sha, read)
            if proof:
                yield dict(row, **proof)
                continue
            if details:
                yield dict(row, status="header provenance needs review")
            continue
        if re.fullmatch(r"/(?:files|entries)/[0-9]+/sha256", ptr):
            data = current(src, caller)
            if data is None:
                yield dict(row, status="stale source")
                continue
            try:
                field = packet(data, ptr, sha)
            except (ValueError, RecursionError):
                field = None
            if field:
                name, size = field
                dst = str(Path(src).parent / name)
                if dst != src and db.execute(
                    "SELECT 1 FROM files WHERE path=? AND tracked=1 AND sha=? AND bytes=?",
                    (dst, sha, size)
                ).fetchone() and graph.regular(Path(dst)) and graph.digest(Path(dst)) == sha:
                    yield dict(row, status="verified member", dst=dst)
                else:
                    yield dict(row, status="member unavailable or changed", expected=dst)
                continue
        if not details:
            continue
        expected = recorded or graph.named_input(Path(src), ptr)
        if expected:
            row["expected"] = str(expected)
            actual = tracked.get(str(expected))
            if actual is None:
                status = "named path outside tracked set"
            elif actual != sha:
                status = "named path differs"
                row["indexed_sha256"] = actual
            else:
                status = "needs receipt review"
        elif sha == hashlib.sha256(b"").hexdigest():
            status = "empty content"
        elif len({Path(p).name for p in row["candidates"]}) == 1:
            status = "repeated filename and content"
        else:
            status = "shared content"
        yield dict(row, status=status)


CATOS_COHORT = ("CAT_CAS/active/birth_of_a_compass/neon_compass_aids/"
                "catos/v4/tests/test_v43_eigen_buddy_v3.py")


def selection_matches(entry):
    """Recheck directory-dependent test selections without running code."""
    base = graph.ROOT / LAB
    if entry["file"] == CATOS_COHORT:
        folder = base / "CAT_CAS/active/c_wall_2_multitape/moonshot_core/candidates"
        if folder.resolve() != folder or len(entry["targets"]) != 20:
            return False
        selected = sorted(folder.glob("cand_*.py"))[:20]
        return selected == [base / name for name in entry["targets"]]
    if entry["file"] == "FORMALGEN/tests/test_formalgen_boundaries.py":
        for name in entry["targets"]:
            path = base / name
            if not graph.evidence_links.member(name, 0) or not graph.regular(Path(LAB + name)):
                return False
            if list(path.parent.glob(path.name[:5] + "*.py")) != [path]:
                return False
    if entry["file"] == "CAT_CAS/tests/test_family10h_schedule_paths.py":
        folder = base / "CAT_CAS/dormant_gold/d07_pmu_carrier_tomography/screens"
        if folder.resolve() != folder:
            return False
        expected = {base / name for name in entry["targets"]
                    if name.endswith("/generated_source/relation_spatial_target.py")}
        if set(folder.glob("*/generated_source/relation_spatial_target.py")) != expected:
            return False
    return True


def sites(db, registry=LOADERS):
    reviewed = {}
    for entry in json.loads(registry.read_bytes(), object_pairs_hook=graph.evidence_links.unique):
        key = (LAB + entry["file"], entry["line"])
        if key in reviewed:
            raise ValueError("Duplicate loader site")
        reviewed[key] = entry
    sql = """SELECT DISTINCT src,line,sha,reason,detail FROM gaps JOIN files ON path=src
             WHERE tracked AND reason IN ('computed loader','loader path absent')
             AND src GLOB 'THOUGHT/LAB/*' ORDER BY src,line"""
    checked = {}

    def source_pin(name, *, binding=False):
        suffixes = (".py", ".sh", ".json") if binding else (".py",)
        if not graph.evidence_links.member(name, 0) or not name.endswith(suffixes):
            raise ValueError("Invalid loader path")
        dst = LAB + name
        if dst not in checked:
            file = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (dst,)).fetchone()
            checked[dst] = file[0] if file and current(dst, file[0]) is not None else None
        return checked[dst]

    for src, line, sha, reason, detail in db.execute(sql):
        row = dict(src=src, line=line, targets=[])
        entry = reviewed.get((src, line))
        if reason == "loader path absent":
            if not entry:
                continue  # Leave unrelated missing paths to the raw scanner.
            if (not detail or entry.get("literal") != detail or not entry.get("bindings")
                    or entry["targets"] != [str(Path(entry["file"]).parent / detail)]
                    or not entry.get("pins", {}).get(entry["targets"][0])):
                yield dict(row, status="changed relative loader")
                continue
        elif entry and "literal" in entry:
            yield dict(row, status="changed relative loader")
            continue
        if not entry:
            yield dict(row, status="unreviewed")
            continue
        if entry["sha256"] != sha or current(src, sha) is None:
            yield dict(row, status="changed caller")
            continue
        if not selection_matches(entry):
            yield dict(row, status="changed directory selection")
            continue
        if "note" in entry:
            row["note"] = entry["note"]
        if any(not pin or source_pin(name, binding=True) != pin
               for name, pin in entry.get("bindings", {}).items()):
            yield dict(row, status="changed path binding")
            continue
        if "pins" in entry and set(entry["pins"]) != set(entry["targets"]):
            yield dict(row, status="incomplete target pins")
            continue
        for name in entry["targets"]:
            dst = LAB + name
            observed = source_pin(name)
            pin = entry.get("pins", {}).get(name)
            if observed and dst != src and ("pins" not in entry or observed == pin):
                row["targets"].append(dst)
        if len(row["targets"]) != len(entry["targets"]):
            yield dict(row, targets=[], status="target unavailable or changed")
        else:
            yield dict(row, status="reviewed targets" if row["targets"] else "deferred")


def standalone(src, sha):
    """Filter only cross-file Lean homonyms in files without project imports."""
    if not src.startswith(LAB) or not src.endswith(".lean"):
        return False
    data = current(src, sha)
    if data is None:
        return False
    other = re.sub(rb"(?m)^[ \t]*import[ \t]+(?:Std|Init)[ \t]*\r?$", b"", data)
    return not re.search(rb"\bimport\b", other)


def calls(db):
    sources = {}
    sql = """SELECT e.src,e.dst,e.line,e.detail,f.sha FROM edges e
             JOIN files f ON f.path=e.src WHERE e.kind='calls' AND e.basis='ambiguous'
             AND e.src GLOB 'THOUGHT/LAB/*' ORDER BY e.src,e.line,e.dst,e.detail"""
    for src, dst, line, detail, sha in db.execute(sql):
        if src not in sources:
            sources[src] = standalone(src, sha)
        hidden = sources[src] and dst.endswith(".lean") and src != dst
        yield dict(src=src, dst=dst, line=line, detail=detail,
                   status="standalone Lean homonym" if hidden else "unresolved")


def review(db):
    rows = list(hashes(db))
    candidates = {r["sha256"]: r.pop("candidates") for r in rows}
    return dict(hashes=rows, calls=list(calls(db)), loaders=list(sites(db)), candidates=candidates)


def display(report):
    for key in ("hashes", "calls", "loaders"):
        rows = report[key]
        counts = Counter(row["status"] for row in rows)
        extra = ""
        if key == "hashes":
            extra = f" in {len({row['src'] for row in rows})} files"
        if key == "loaders":
            extra = f" · {sum(len(row['targets']) for row in rows)} site-target links"
        yield f"{len(rows)} {key}{extra} · " + " · ".join(f"{n} {s}" for s, n in sorted(counts.items()))


HISTORICAL_LINKS = Path(__file__).with_name("historical_links.tsv")


def link_target(target):
    """Lab-relative by default. Repository destinations require explicit scope."""
    external = target.startswith("@repo/")
    path = Path(target.removeprefix("@repo/"))
    if (not path.parts or path.is_absolute() or ".." in path.parts or "\\" in target
            or (external and path.parts[0] not in {"LAW", "CAPABILITY", "NAVIGATION", "LICENSE"})):
        raise ValueError("Invalid historical link target")
    return str(path) if external else LAB + str(path)


def historical_links(db):
    """Recover reviewed Markdown citations only while the old link is broken."""
    sources = {}
    routes = {}
    for row in HISTORICAL_LINKS.read_text(encoding="utf-8").splitlines():
        source, number, old, target = row.split("\t")
        line = int(number)
        if (line < 1 or not source.endswith(".md") or not old or
                any(Path(p).is_absolute() or ".." in Path(p).parts for p in (source, target))):
            raise ValueError("Invalid historical link")
        key = LAB + source, line, old
        if key in routes:
            raise ValueError("Duplicate historical link")
        routes[key] = link_target(target)

    for (src, line, old), dst in routes.items():
        if src not in sources:
            row = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (src,)).fetchone()
            data = current(src, row[0]) if row else None
            sources[src] = data.decode("utf-8").splitlines() if data else []
        lines = sources[src]
        if line > len(lines) or f"]({old})" not in lines[line - 1]:
            continue
        if (graph.ROOT / src).parent.joinpath(old).exists():
            continue
        if db.execute("SELECT 1 FROM files WHERE path=? AND tracked=1", (dst,)).fetchone():
            yield src, dst, "links", "reviewed", line, old


GIT_CITATIONS = Path(__file__).with_name("git_citations.tsv")


def git_citations(db):
    """Expose a historical endpoint only for an unchanged citation and exact Git object."""
    pending = {}
    sources = {}
    for row in GIT_CITATIONS.read_text(encoding="utf-8").splitlines():
        name, number, old, commit, path, oid = row.split("\t")
        line = int(number)
        if (line < 1 or not name.endswith(".md") or not old or
                any(not re.fullmatch("[0-9a-f]{40}", key) for key in (commit, oid)) or
                any(not re.fullmatch(r"[A-Za-z0-9_./-]+", part) or Path(part).is_absolute()
                    or ".." in Path(part).parts for part in (name, path)) or
                Path(old).is_absolute() or Path(old).name != Path(path).name):
            raise ValueError("Invalid Git citation")
        src = LAB + name
        if src not in sources:
            pin = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (src,)).fetchone()
            data = current(src, pin[0]) if pin else None
            sources[src] = data.decode("utf-8").splitlines() if data else []
        lines = sources[src]
        if (line <= len(lines) and f"]({old})" in lines[line - 1]
                and not (graph.ROOT / src).parent.joinpath(old).exists()):
            pending.setdefault(f"{commit}:{path}", []).append(
                (src, f"git/{commit}/{path}", "links", "historical", line, old, oid))
    if not pending:
        return
    objects = subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "--batch-check=%(objectname) %(objecttype)"],
        cwd=graph.ROOT, input="".join(key + "\n" for key in pending), text=True)
    for rows, obj in zip(pending.values(), objects.splitlines(), strict=True):
        for edge in rows:
            kind = "tree" if edge[5].endswith("/") else "blob"
            if obj == f"{edge[6]} {kind}":
                yield edge[:6]


REVIEW_KINDS = {"adapter": "adapters", "profile": "profiles", "trial_receipt": "origins", "behavior": "behavior",
                "decision": "decisions", "blind": "blind", "consumer": "consumers",
                "theorem_receipt": "theorems", "replay_drift": "history", "interval": "intervals"}


def review_edges(db, kind):
    """Opt-in trace views. They never become imports, input pins or certifications."""
    from _tools.lab_inventory import audit

    report = audit(db, REVIEW_KINDS[kind])
    if report["skipped"]:
        raise ValueError(f"Incomplete {kind} review. See ags-graph audit {report['audit']} --json")
    if kind == "decision":
        from _tools.decision_links import edges
        yield from edges(report["inventory"], LAB)
        return
    for row in report["inventory"]:
        if not row["target"] or row["kind"] == "library absent from index":
            continue
        if kind == "theorem_receipt" and not row["named"]:
            continue
        basis = {"adapter": "candidate", "behavior": "recorded", "blind": "saved", "consumer": "external",
                 "interval": "boundary", "profile": "candidate",
                 "trial_receipt": "control" if row.get("arm") else "binding",
                 "theorem_receipt": "catalogue", "replay_drift": "difference"}[kind]
        if kind == "consumer" and row.get("companion"):
            yield (LAB + row["path"], LAB + row["replay"], kind, "replay", 0, row["reuse"])
            yield (LAB + row["replay"], LAB + row["companion"], kind, "comparison", 0, row["name"])
        detail = row.get("name", row["kind"]) if kind == "consumer" else row.get("reuse", row.get("name", row["kind"]))
        if kind == "blind" and "releases" in row.get("result", {}):
            releases = row["result"]["releases"]
            detail += (f" | holdout unit={releases['unit']}, releases={releases['count']}, "
                       f"calibrated={releases['calibrated']}")
        yield (LAB + row["path"], LAB + row["target"], kind, basis,
               row["line"] if kind in ("adapter", "profile", "theorem_receipt", "interval") else 0, detail)


def decorate(db, kind=None, ambiguous=False):
    """Overlay a read-only file or a private vault snapshot for one trace."""
    extra = []
    if kind in REVIEW_KINDS:
        extra.extend(review_edges(db, kind))
    if kind == "commit":
        if __package__:
            from . import commit_registry
        else:
            import commit_registry
        extra.extend(commit_registry.edges(db))
    if kind in (None, "links"):
        extra.extend(historical_links(db))
        extra.extend(git_citations(db))
    if kind in (None, "hash_ref", "derived_from", "generated_by"):
        for row in hashes(db, details=False):
            if "dst" in row and kind in (None, "hash_ref"):
                basis = "content_copy" if row["status"] == "verified D07 content copy" else "sha256"
                extra.append((row["src"], row["dst"], "hash_ref", basis, 0, row["pointer"]))
            if "variant" in row:
                if kind in (None, "derived_from"):
                    extra.append((row["variant"], row["dst"], "derived_from", "reconstructed", 0, ""))
                if kind in (None, "generated_by"):
                    extra.append((row["variant"], row["runners"][-1], "generated_by", "reviewed", 0, ""))
    if kind in (None, "loads"):
        extra.extend((r["src"], dst, "loads", "reviewed", r["line"], r.get("note", ""))
                     for r in sites(db) for dst in r["targets"])
    db.execute("CREATE TEMP TABLE additions(src,dst,kind,basis,line,detail)")
    db.executemany("INSERT INTO additions VALUES(?,?,?,?,?,?)", extra)
    where = ""
    if ambiguous and kind in (None, "calls"):
        hidden = {r["src"] for r in calls(db) if r["status"] == "standalone Lean homonym"}
        db.execute("CREATE TEMP TABLE standalone(src TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO standalone VALUES(?)", ((src,) for src in hidden))
        where = """WHERE NOT (kind='calls' AND basis='ambiguous' AND src<>dst
                   AND dst GLOB '*.lean' AND src IN (SELECT src FROM standalone))"""
    db.execute(f"""CREATE TEMP VIEW edges AS SELECT src,dst,kind,basis,line,detail FROM main.edges
                   {where} UNION ALL SELECT * FROM additions""")
    db.execute("PRAGMA query_only=ON")

"""On-demand Lab navigation. Keep filename groups separate from linked evidence."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re

if __package__:
    from . import repo_graph as graph
    from . import lab_routes
else:
    import repo_graph as graph
    import lab_routes


BAND = re.compile(r"(BAND|REPLAY|TRANSFER)(\d+)\.md$")
ENTRY = ("README.md", "PROTOCOL.md", "HYPOTHESIS.md", "VERDICT.md", "RESULTS.md",
         "REPLAY.md", "HANDOFF.md", "INDEX.md", "LAB_INDEX.md", "LAB_MAP.md", "PROJECT_CARD.json")
FIELDS = {"CORE_TARGET": "question", "REPRO": "replay", "BRANCH_STATUS": "status"}
LEGACY = graph.LAB / "_refactor"
RESEARCH = graph.LAB / "_research"
TOOLS = graph.LAB / "_tools"

# Navigation ownership only. Evidence and tests must never become discovery seeds.
SUPPORT = {
    "COMPASS_COMPRESSION": ("compass_compression.json",),
    "DECISION_MEMORY": ("memory_reference.json",),
    "DECISION_PROBE": ("decision_probe.json",),
    "FRONTIER_CONNECTIONS": ("draw_ten_flips.txt", "height_six_witnesses.txt"),
    "HANDOFF": ("handoff.json",),
    "OBSERVABILITY": ("observability.json",),
    "PACKING_TRANSFER": ("packing_transfer.json",),
    "SPARSE_TRANSFER": ("sparse_transfer.json",),
}
TOOL_GROUPS = {
    "graph": """GRAPH.md GRAPH_USAGE.md GRAPH_OPERATIONS.md GRAPH_BENCHMARKS.md
        ags-knowledge-graph ags_graph.py experiment_map.py graph_search.py live_graph.py
        install_graph.py benchmark_graph.py repo_graph.py research.py connections.py
        research_memory.json reviewed_connections.json research_transfers.json evidence_links.py
        impact.py board.py board_ops.py board_research.py board_verify.py board_vectors.py
        frontier.py lab_routes.py reviewed_calls.tsv audio_refs.py graph_audit.py
        d07_headers.py reviewed_d07.tsv reviewed_loaders.json board_citations_20261214.tsv hormigua_catvm_phase.py
        hormigua_phase_bridge.py hormigua_prime_regrade.py""",
    "replay": """REPLAY_GUIDE.md COMPASS_REPLAYS.md replay_manifests replay_audit.py
        replay_doctor.py holo_replay.py compass_freeze.py paired_replay.py canon_handoff.py""",
    "maintenance": """CORTEX_AUDIT.md PROMPT_PHASE2_CODE_AUDIT.md ABSORPTION_LEDGER.json
        DUPLICATE_LEDGER.json PINNED_CONTRACT_REFS.json path_aliases.json root_check.py
        check_pinned_contracts.py apply_flash_thought_outputs.py audit_thought_deterministic.py
        build_phase2_code_pack.py run_flash_swarm_thought.py test_embedding_contract.py
        test_native_eigen_contract.py test_path_aliases.py""",
    "vault": "shizzle_source.py vault_backup.py vault_graph.py vault_results.py vault_source.py",
    "retired": "execute_batch_0a.py execute_batch_0b.py consolidate_duplicates.py",
}


def legacy_routes():
    """Keep unsupported drafts visible in the physical map without guessing their role."""
    routes = {"CONNECTIONS.md": (RESEARCH, "connections"),
              "connection_checks.py": (RESEARCH, "connections"),
              "test_transfer_controls.py": (RESEARCH, "connections"),
              "test_research_bridges.py": (RESEARCH, "connections")}
    for title, drivers in graph.connections.STUDIES.items():
        for name in (title + ".md", *drivers, *SUPPORT.get(title, ()), f"test_{title.lower()}.py"):
            routes[name] = (RESEARCH, title)
    for group, names in TOOL_GROUPS.items():
        for name in names.split():
            routes[name] = (TOOLS, group)
            if name.endswith(".py") and not name.startswith("test_"):
                routes["test_" + name] = (TOOLS, group)
    return routes


def resolve(db, term):
    """Prefer literal Lab paths, then try a unique folder name or suffix."""
    p = Path(term or ".")
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("Expected a Lab path or unique Lab folder name")
    rooted = p.is_relative_to(graph.LAB)
    base = p if rooted else graph.LAB / p
    if lab_routes.indexed(db, base):
        return base
    if not rooted and p.parts:
        prefix = str(graph.LAB) + "/"
        suffix = p.parts
        matches = set()
        for path, in db.execute(
                "SELECT path FROM files WHERE instr(path,?)=1 AND instr(path,?)>0",
                (prefix, "/" + p.as_posix() + "/")):
            parts = path[len(prefix):].split("/")[:-1]
            for end in range(len(suffix), len(parts) + 1):
                if tuple(parts[end - len(suffix):end]) == suffix:
                    matches.add(graph.LAB.joinpath(*parts[:end]))
        if len(matches) == 1:
            return matches.pop()
        if matches:
            choices = ", ".join(str(m.relative_to(graph.LAB)) for m in sorted(matches)[:3])
            raise ValueError(f"Ambiguous Lab folder. Use a full path such as {choices}")
    raise ValueError(f"No indexed Lab path for {term}")


def role(path):
    suffix = path.suffix.lower()
    if suffix == ".lean":
        return "proof"
    if suffix in graph.connections.SOURCE or suffix in {".sh", ".js", ".ts"}:
        return "code"
    if suffix in {".json", ".jsonl", ".csv", ".tsv", ".npz", ".yaml", ".yml", ".holo"}:
        return "data"
    return "docs" if suffix == ".md" else "other"


def numbered_guides(root, files):
    """Later series replaced BAND reports with several reproducible named reports."""
    if root.name != "one_digit":
        return {}
    start = min((int(m[2]) for p, (_, tracked) in files.items()
                 if tracked and p.parent == root and (m := BAND.fullmatch(p.name))),
                default=None)
    if start is None:
        return {}
    groups = defaultdict(list)
    for p, (sha, tracked) in files.items():
        m = re.fullmatch(r"([A-Z_]+?)(\d+)\.md", p.name)
        if (not tracked or p.parent != root or not m or "PLAN" in m[1]
                or int(m[2]) < start or BAND.fullmatch(p.name)):
            continue
        groups[m[2]].append(p)
    found = {}
    for key, docs in groups.items():
        if len(docs) < 2 or root / f"BAND{key}.md" in files:
            continue
        linked = []
        for p in sorted(docs):
            text = header(p, files[p][0]).get("replay", "")
            scripts = re.findall(r"(?<![\w/])([a-zA-Z_]+(\d+)\.py)\b", text)
            if any(n == key and files.get(root / name, (None, False))[1] for name, n in scripts):
                linked.append(p)
        if len(linked) >= 2:
            found[key] = linked
    return found


def partition(root, files, additional=()):
    """Group a folder one level at a time. Require local band documents first."""
    groups = defaultdict(list)
    local = [p for p in files if p.parent == root]
    bands = {m[2] for p in local if (m := BAND.fullmatch(p.name))}
    if bands:
        bands.update(additional)
        # The first run sometimes predates the BAND convention.
        bands.update(m[1] for p in local if (m := re.fullmatch(r"t(\d+)_catalogue.json", p.name)))
    for p in files:
        relative = p.relative_to(root)
        if len(relative.parts) > 1:
            key = relative.parts[0] + "/"
        elif bands:
            numbers = bands.intersection(re.findall(r"\d+", p.stem))
            key = numbers.pop() if len(numbers) == 1 else "shared"
        else:
            key = "."
        groups[key].append(p)
    return groups


def anchors(root, key, group):
    if key.isdecimal():
        names = (f"BAND{key}.md", f"TRANSFER{key}.md", f"REPLAY{key}.md")
    else:
        names = ENTRY
    folder = root / key if key.endswith("/") else root
    if folder == LEGACY and key in graph.connections.STUDIES:
        names = (key + ".md",)
    elif folder == LEGACY:
        names = ("CONNECTIONS.md", "GRAPH.md", "REPLAY_GUIDE.md", "CORTEX_AUDIT.md")
    members = set(group)
    return [folder / name for name in names if folder / name in members]


def header(path, expected):
    if not graph.regular(path):
        raise ValueError(f"Missing or linked entry point {path}")
    data = (graph.ROOT / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed since indexing: {path}. Retry after the next poll.")
    result = {}
    for raw in data[:8192].decode(errors="replace").splitlines()[:60]:
        if raw.startswith("# "):
            result.setdefault("title", raw[2:].strip()[:180])
        name, _, value = raw.partition(":")
        if name in FIELDS and value.strip():
            result.setdefault(FIELDS[name], value.strip()[:240])
    return result


def references(db, documents, valid):
    """Keep evidence tied to a specific document and check both endpoints."""
    seen = set()
    for path in documents:
        for reverse in (False, True):
            src, dst = ("dst", "src") if reverse else ("src", "dst")
            sql = f"""SELECT {dst},kind,basis,line FROM edges WHERE {src}=?
                      AND ((kind='links' AND basis='explicit') OR
                           (kind='reproduces' AND basis='inferred') OR basis='sha256')
                      ORDER BY line,{dst}"""
            for name, kind, basis, line in db.execute(sql, (str(path),)):
                target = Path(name)
                if not target.is_relative_to(graph.LAB) or target in documents:
                    continue
                if reverse and target.suffix != ".md" and kind not in ("holo_input", "transfer_input"):
                    continue
                key = (path, target, kind, reverse)
                if key in seen:
                    continue
                seen.add(key)
                if not valid(db, name):
                    continue
                source, dest = (target, path) if reverse else (path, target)
                yield dict(source=str(source.relative_to(graph.LAB)), line=line, kind=kind,
                           basis=basis, target=str(dest.relative_to(graph.LAB)))


def early_guides(root, members, files):
    """Older runs sometimes document their command only in the folder guide."""
    scripts = {p.name for p in members if role(p) == "code"}
    for name in ("README.md", "PROTOCOL.md"):
        path = root / name
        if path in files:
            command = header(path, files[path][0]).get("replay", "")
            if any(token.removeprefix("./") in scripts for token in command.split()):
                yield path


def indexed(db, root, only=None):
    prefix = str(root) + "/"
    return {Path(p): (sha, bool(tracked)) for p, sha, tracked in db.execute(
        "SELECT path,sha,tracked FROM files WHERE path>=? AND path<? ORDER BY path",
        (prefix, str(root) + "0")) if only is None or p == str(only)}


def brief(db, term, valid):
    """Show explicit guidance and dependencies when there is no reviewed synthesis."""
    root = resolve(db, term)
    if db.execute("SELECT 1 FROM files WHERE path=?", (str(root),)).fetchone():
        root = root.parent
    prefix = str(root) + "/"
    docs = [root / name for name in ENTRY if name.endswith(".md")]
    docs.extend(Path(p) for p, in db.execute(
        "SELECT path FROM files WHERE path>=? AND path<? AND tracked=1 AND path LIKE '%.md' "
        "AND instr(substr(path,?),'/')=0 ORDER BY length(path),path LIMIT 3",
        (prefix, str(root) + "0", len(prefix)+1)))
    info = {}
    for path in dict.fromkeys(docs):
        row = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1 AND bytes<=262144",
                         (str(path),)).fetchone()
        if not row or not valid(db, str(path), row[0]):
            continue
        data = (graph.ROOT / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != row[0]:
            continue
        labels = {"question": "question", "core_target": "question", "finding": "result",
                  "result": "result", "verdict": "result", "limitation": "limit", "limits": "limit",
                  "failure": "limit", "off-frame": "off-frame", "reuse": "reuse", "next": "next", "next step": "next",
                  "repro": "replay", "branch_status": "status", "status": "status"}
        for n, line in enumerate(data.decode(errors="replace").splitlines(), 1):
            name, sep, value = line.replace("**", "").partition(":")
            key = labels.get(name.strip().casefold())
            if sep and key and value.strip():
                info.setdefault(key, f"{value.strip()[:160]} · {path.relative_to(root)}:{n}")
            if line.startswith("# "):
                info.setdefault("title", f"{line[2:162]} · {path.relative_to(root)}:{n}")
    scope = root.relative_to(graph.LAB)
    if "reuse" not in info:
        for dst, count in db.execute("""
                SELECT e.dst,count(DISTINCT e.src) FROM edges e
                JOIN files s ON s.path=e.src JOIN files d ON d.path=e.dst
                WHERE e.dst>=? AND e.dst<? AND s.tracked=1 AND d.tracked=1
                AND e.kind IN ('imports','loads','invokes') AND e.basis!='ambiguous'
                GROUP BY e.dst ORDER BY 2 DESC,e.dst LIMIT 3""", (prefix, str(root) + "0")):
            if valid(db, dst):
                info["dependency"] = f"{Path(dst).relative_to(root)} · {count} indexed callers"
                break
    yield f"{scope} | Tracked guides and dependencies"
    for key, backup in (("question", "title"), ("result", "status"), ("limit", "off-frame"),
                        ("reuse", "dependency"), ("next", "replay")):
        label = key if key in info or backup not in info else backup
        if label in info:
            yield f"{label.title()} | {info[label]}"
    yield f"Map | ags-graph map {scope}"


def build(db, term, valid, band=None, detail=False, limit=3):
    path = resolve(db, term)
    single = db.execute("SELECT 1 FROM files WHERE path=?", (str(path),)).fetchone()
    root = path.parent if single else path
    files = indexed(db, root, path if single else None)
    extra = numbered_guides(root, files) if not single else {}
    groups = partition(root, files, extra) if root != LEGACY else defaultdict(list)
    base = root
    if root == LEGACY or (not single and root in (RESEARCH, TOOLS)):
        routes = legacy_routes()
        if root != LEGACY:
            base = graph.LAB  # Both real and legacy paths are Lab-relative in a combined view.
        legacy = files if root == LEGACY else indexed(db, LEGACY)
        for p, meta in legacy.items():
            owner, key = routes.get(p.relative_to(LEGACY).parts[0], (None, "unassigned"))
            if root == LEGACY or root == owner:
                if root != LEGACY:
                    files[p] = meta
                groups[key].append(p)
    if band is not None:
        if single or (band != "shared" and not band.isdecimal()) or band not in groups:
            raise ValueError("Choose a numbered band or shared from the folder map")
        groups = {band: groups[band]}
    def priority(key):
        if key.isdecimal():
            return 0, -int(key), key
        if key in graph.connections.STUDIES:
            return 0, 0, key
        if root == TOOLS and key in TOOL_GROUPS:
            return 0, list(TOOL_GROUPS).index(key), key
        if key == "." and root != graph.LAB:
            return 1, 0, key
        if key.casefold() in ("archive/", "_archive/", "fixtures/"):
            return 3, 0, key
        return 2, -len(groups[key]), key

    keys = sorted(groups, key=priority)
    report = dict(scope=str(root.relative_to(graph.LAB)), groups=len(keys),
                  files=sum(map(len, groups.values())), entries=[])
    if single and path.suffix == ".holo" and db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='holo_history'").fetchone():
        report["history"] = [dict(path=str(Path(dst).relative_to(graph.LAB)), revision=rev, sha256=sha)
                             for dst, rev, sha in db.execute(
                                 "SELECT dst,revision,sha FROM holo_history WHERE src=?", (str(path),))]
        report["gaps"] = [dict(reason=why, detail=detail) for why, detail in db.execute(
            "SELECT reason,detail FROM gaps WHERE src=?", (str(path),))]
    if base != root:
        report["base"] = "."
    report["bands"] = [key for key in keys if key.isdecimal()]
    report["has_shared"] = "shared" in groups
    if detail:
        report["inventory"] = []
    for key in keys if detail else keys[:limit]:
        members = groups[key]
        folder = LEGACY if members[0].is_relative_to(LEGACY) and root in (TOOLS, RESEARCH) else root
        docs = [path] if single else anchors(folder, key, members)
        if not docs and key in extra:
            docs = extra[key][:limit]
        fallback = key.isdecimal() and not docs
        if fallback:
            docs = list(early_guides(root, members, files))
        entry = dict(group=key, files=len(members), drafts=sum(not files[p][1] for p in members),
                     roles=dict(Counter(role(p) for p in members)), guides={})
        if folder == LEGACY and key in graph.connections.STUDIES:
            drivers = graph.connections.STUDIES[key]
            entry["drivers"] = [str(p.relative_to(base)) for p in members
                                if p.name in drivers and valid(db, str(p))]
        for doc in docs:
            if doc.suffix == ".md":
                info = header(doc, files[doc][0])
            else:
                if not valid(db, str(doc)):
                    raise ValueError(f"Changed since indexing: {doc}")
                info = {}
            entry["guides"][str(doc.relative_to(base))] = dict(info, draft=not files[doc][1])
        if single or band or (key == "." and root != graph.LAB):
            entry["links"] = list(references(db, docs, valid))
            if fallback:
                # A shared README may also discuss later runs in this folder.
                paths = {str(p.relative_to(graph.LAB)) for p in members}
                entry["links"] = [r for r in entry["links"] if r["target"] in paths]
        if detail:
            report["inventory"].extend(dict(path=str(p.relative_to(base)), group=key, role=role(p),
                                             sha256=files[p][0], tracked=files[p][1]) for p in members)
        report["entries"].append(entry)
    return report


def display(report):
    scope = report["scope"]
    heading = "THOUGHT/LAB" if scope == "." else scope
    total = report["files"]
    count = f"{total} file" + ("s" if total != 1 else "")
    more = f" | showing {len(report['entries'])} of {report['groups']} groups" if report["groups"] > 1 else ""
    yield heading + " | " + count + more
    for past in report.get("history", [])[:3]:
        yield f"Historical input | {past['path']} @ {past['revision'][:8]}"
    for gap in report.get("gaps", [])[:3]:
        yield f"Check | {gap['reason']} · {gap['detail']}"
    if scope == "_refactor" and report["groups"] > 1:
        yield "By purpose | ags-graph map _research · ags-graph map _tools · ags-graph replay"
    if len(report["bands"]) > 1:
        yield "Choose --band | " + " ".join(report["bands"]) + (" shared" if report["has_shared"] else "")
    for entry in report["entries"]:
        key = entry["group"]
        names = [name + (" (draft)" if d["draft"] else "") for name, d in entry["guides"].items()]
        names.extend(entry.get("drivers", []))
        counts = ", ".join(f"{v} {k}" for k, v in entry["roles"].items())
        label = "band " + key if key.isdecimal() else key
        drafts = f", drafts {entry['drafts']}" if entry["drafts"] else ""
        guides_text = " | " + " · ".join(names) if names else ""
        yield f"{label} | {counts}{drafts}{guides_text}"
        first = next(iter(entry["guides"].values()), {})
        if "links" not in entry:
            if first.get("title"):
                yield "  " + first["title"]
            continue
        for field in ("title", "question", "status", "replay"):
            for name, guide in entry["guides"].items():
                if field in guide:
                    label = "REPRO" if field == "replay" else field
                    yield f"  {label} ({name}) | {guide[field]}"
                    break
        guides = {str(Path(report.get("base", scope)) / p) for p in entry["guides"]}
        related = defaultdict(list)
        for row in entry["links"]:
            incoming = row["target"] in guides
            other = Path(row["source"] if incoming else row["target"])
            kind = "cited by" if incoming else role(other)
            short = str(other.relative_to(scope)) if other.is_relative_to(scope) else str(other)
            if short not in related[kind]:
                related[kind].append(short)
        for kind, paths in related.items():
            if kind == "cited by":
                paths.sort(key=lambda n: not Path(n).name.startswith("TRANSFER"))
            if kind == "data":
                paths.sort(key=lambda n: not n.endswith("_results.json"))
            yield f"  {kind} ({len(paths)}) | " + " · ".join(paths[:3])

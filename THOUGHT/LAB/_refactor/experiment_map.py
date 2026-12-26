"""On-demand Lab navigation. Keep filename groups separate from linked evidence."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import repo_graph as graph
    from . import lab_routes
else:
    import repo_graph as graph
    import lab_routes


class NoIndexedPath(ValueError):
    """No indexed Lab path matches the requested term."""


BAND = re.compile(r"(BAND|REPLAY|TRANSFER)(\d+)\.md$")
ENTRY = ("README.md", "PROTOCOL.md", "HYPOTHESIS.md", "VERDICT.md", "RESULTS.md",
         "REPLAY.md", "HANDOFF.md", "INDEX.md", "LAB_INDEX.md", "LAB_MAP.md", "PROJECT_CARD.json")
FIELDS = {"CORE_TARGET": "question", "REPRO": "replay", "BRANCH_STATUS": "status"}
LEGACY = graph.LAB / "_refactor"
RESEARCH = graph.LAB / "_research"
TOOLS = graph.LAB / "_tools"
COMPASS = graph.LAB / "CAT_CAS/active/birth_of_a_compass"
REPORTS = COMPASS / "knowability_reports"
NEO = COMPASS / "neon_compass_aids/neo_catalytic_bridge"
CATOS = COMPASS / "neon_compass_aids/catos/v4/frontier"
SERIES = {NEO: re.compile(r"(?:^|_)(wave\d+(?:_\d+)?)[a-z]?(?=_|$)"),
          CATOS: re.compile(r"(?:^|_)(v4\d+)(?=_|$)")}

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
    raise NoIndexedPath(f"No indexed Lab path for {term}")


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
        if root / f"BAND{key}.md" in files:
            continue
        # A titled STUDY is a standalone guide when its local check is pinned
        # by the graph. Do not promote plans or generic single reports.
        study = root / f"STUDY{key}.md"
        if study in docs:
            info = header(study, files[study][0])
            check = re.fullmatch(
                rf"bash \.\./compass_cpu\.sh ([a-zA-Z_]+{key}\.py) --check",
                info.get("replay", ""))
            if (info.get("title", "").startswith(f"Study {key}. ") and check
                    and files.get(root / check[1], (None, False))[1]):
                found[key] = [study]
        if len(docs) < 2:
            continue
        linked = []
        for p in sorted(docs):
            text = header(p, files[p][0]).get("replay", "")
            scripts = re.findall(r"(?<![\w/])([a-zA-Z_]+(\d+)\.py)\b", text)
            if any(n == key and files.get(root / name, (None, False))[1] for name, n in scripts):
                linked.append(p)
        if len(linked) >= 2:
            found[key] = sorted(linked, key=lambda p: p != study)
    return found


def family(root, path, reports):
    """Filename navigation only. Do not infer ownership or evidence links."""
    if root in SERIES:
        tags = set(SERIES[root].findall(path.stem))
        return tags.pop() if len(tags) == 1 else "shared"
    stem = path.stem
    if path.suffix == ".lean":
        stem = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", stem)
    stem = stem.lower()
    # Prefer the longest complete stem (briar_unique before briar).
    if stem not in reports:
        stem = re.sub(r"^(?:verify|audit)_", "", stem)
    while stem:
        if stem in reports:
            return stem
        stem = stem.rpartition("_")[0]
    return "shared"


def partition(root, files, additional=()):
    """Group a folder one level at a time. Keep subdirectories intact."""
    groups = defaultdict(list)
    local = [p for p in files if p.parent == root]
    reports = {p.stem for p in local if root == REPORTS and p.suffix == ".md"
               and p.stem.islower() and files[p][1] and p.stem not in ("shared", "readme")}
    bands = {m[2] for p in local if (m := BAND.fullmatch(p.name))}
    if bands:
        bands.update(additional)
        # The first run sometimes predates the BAND convention.
        bands.update(m[1] for p in local if (m := re.fullmatch(r"t(\d+)_catalogue.json", p.name)))
    for p in files:
        relative = p.relative_to(root)
        if len(relative.parts) > 1:
            key = relative.parts[0] + "/"
        elif root in SERIES or root == REPORTS:
            key = family(root, p, reports)
        elif bands:
            numbers = bands.intersection(re.findall(r"\d+", p.stem))
            key = numbers.pop() if len(numbers) == 1 else "shared"
        else:
            key = "."
        groups[key].append(p)
    return groups


def anchors(root, key, group):
    if root == REPORTS and not key.endswith("/") and key != "shared":
        names = (key + ".md",)
    elif key.isdecimal():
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


def _short(value, limit=180):
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _state(db, path, valid, limit=262144):
    """Return current tracked bytes, or a short unavailable reason."""
    path = Path(path)
    if not path.is_relative_to(graph.LAB):
        return None, "missing"
    row = db.execute("SELECT sha,tracked,bytes FROM files WHERE path=?",
                     (str(path),)).fetchone()
    if not row:
        return None, "missing"
    sha, tracked, size = row
    if not tracked:
        return None, "draft"
    if size is not None and size > limit:
        return None, "unavailable"
    try:
        if not graph.regular(path):
            return None, "missing"
        with (graph.ROOT / path).open("rb") as stream:
            data = stream.read(limit + 1)
    except (OSError, KeyError):
        return None, "missing"
    if len(data) > limit:
        return None, "unavailable"
    if hashlib.sha256(data).hexdigest() != sha:
        return None, "stale"
    if not valid(db, str(path), sha):
        return None, "unavailable"
    return data, None


def _current(db, path, valid, limit=262144):
    return _state(db, path, valid, limit)[0]


def _safe_target(root, value):
    if not isinstance(value, str) or not value.strip():
        return None
    relative = Path(value.strip())
    if relative.is_absolute() or ".." in relative.parts:
        return None
    target = root / relative
    return target if target.is_relative_to(root) else None


def _project_card(db, root, valid):
    """Read only a current tracked card owned by this exact project folder."""
    data = _current(db, root / "PROJECT_CARD.json", valid)
    if data is None:
        return {}
    try:
        card = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(card, dict):
        return {}
    expected = root.relative_to(graph.LAB).as_posix()
    declared = card.get("path")
    if declared is not None:
        if not isinstance(declared, str):
            return {}
        path = Path(declared)
        if (path.is_absolute() or ".." in path.parts
                or path.as_posix().strip("/") != expected):
            return {}
    result = {}
    status = card.get("status")
    if status is not None:
        if not isinstance(status, str) or not status.strip():
            return {}
        result["status"] = _short(status, 120)
    limit = card.get("honest_limitations")
    if limit is not None:
        if not isinstance(limit, str):
            return {}
        if limit.strip():
            result["limit"] = _short(limit)
    dont = card.get("do_not_cite")
    if dont is not None:
        if not isinstance(dont, list) or any(not isinstance(item, str) for item in dont):
            return {}
        values = [item.strip() for item in dont if item.strip()]
        if values:
            result["do_not_cite"] = _short("; ".join(values), 200)
    front = card.get("front_door")
    if front is not None:
        target = _safe_target(root, front)
        if target is None:
            return {}
        if _current(db, target, valid) is not None:
            result["front_door"] = target.relative_to(root).as_posix()
    if not result:
        return {}
    return {"scope": expected, "source": "PROJECT_CARD.json", **result}


def _guide_lines(data):
    """Yield plausible header fields, skipping fenced and indented examples."""
    fence = None
    for number, raw in enumerate(data.decode(errors="replace").splitlines(), 1):
        if raw.startswith(("    ", "\t")):
            continue
        line = raw.lstrip()
        marker = re.match(r"(`{3,}|~{3,})", line)
        if marker:
            run = marker.group(1)
            if fence is None:
                fence = (run[0], len(run))
            elif run[0] == fence[0] and len(run) >= fence[1]:
                fence = None
            continue
        if fence is not None or line.startswith(">"):
            continue
        if line.startswith("# "):
            yield number, "title", line[2:].strip()
            continue
        line = line.replace("**", "")
        line = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", line)
        name, sep, value = line.partition(":")
        if sep and value.strip():
            yield number, name.strip().strip("*_").casefold(), value.strip()


def _document_fields(data, source, labels):
    """Parse one document and suppress only that document's superseded claims."""
    fields = {}
    statuses = []
    seen_statuses = set()
    superseded = False
    for number, name, value in _guide_lines(data):
        location = f"{source}:{number}"
        if name == "title":
            fields.setdefault("title", f"{_short(value, 160)} · {location}")
            continue
        key = labels.get(name)
        if not key and re.fullmatch(r"(?i)superseded(?:\s*\([^)]*\))?", name):
            key = "superseded"
        if not key:
            continue
        text = f"{_short(value, 160)} · {location}"
        if key == "status":
            marker = bool(re.match(r"(?i)^superseded(?:_|[- ]|$)", value))
            normalized = " ".join(value.split()).casefold()
            if normalized not in seen_statuses:
                seen_statuses.add(normalized)
                statuses.append((text, marker))
            if marker:
                superseded = True
        elif key == "superseded":
            fields.setdefault("superseded", text)
            superseded = True
        else:
            fields.setdefault(key, text)
    if superseded:
        for key in ("claim", "suggested_reuse", "next", "replay"):
            fields.pop(key, None)
    if statuses:
        fields["status"] = statuses
    return fields


def brief(db, term, valid, on_folder=None):
    """Show explicit guidance and dependencies when there is no reviewed synthesis."""
    path = resolve(db, term)
    single = bool(db.execute("SELECT 1 FROM files WHERE path=?", (str(path),)).fetchone())
    root = path.parent if single else path
    single_markdown = single and path.suffix.lower() == ".md"
    if not single and on_folder is not None:
        on_folder(root)
    prefix = str(root) + "/"
    if single_markdown:
        docs = [path]
    else:
        docs = [root / name for name in ENTRY if name.endswith(".md")]
        docs.extend(Path(p) for p, in db.execute(
            "SELECT path FROM files WHERE path>=? AND path<? AND tracked=1 AND path LIKE '%.md' "
            "AND instr(substr(path,?),'/')=0 ORDER BY length(path),path LIMIT 3",
            (prefix, str(root) + "0", len(prefix)+1)))
    labels = {"question": "question", "core_target": "question",
              "finding": "claim", "result": "claim", "verdict": "claim", "claim": "claim",
              "limitation": "limit", "limits": "limit", "failure": "limit",
              "off-frame": "off-frame", "reuse": "suggested_reuse",
              "next": "next", "next step": "next", "repro": "replay",
              "branch_status": "status", "status": "status",
              "superseded by": "superseded", "superseded-by": "superseded"}
    info = {}
    statuses = []
    unavailable = None
    for doc in dict.fromkeys(docs):
        data, reason = _state(db, doc, valid)
        if data is None:
            if single_markdown:
                unavailable = reason
            continue
        for key, value in _document_fields(data, doc.relative_to(root), labels).items():
            if key == "status":
                statuses.extend(value)
            else:
                info.setdefault(key, value)
    scope = root.relative_to(graph.LAB)
    card = {} if single_markdown else _project_card(db, root, valid)
    if not single_markdown:
        for dst, count in db.execute("""
                SELECT e.dst,count(DISTINCT e.src) FROM edges e
                JOIN files s ON s.path=e.src JOIN files d ON d.path=e.dst
                WHERE e.dst>=? AND e.dst<? AND s.tracked=1 AND d.tracked=1
                AND e.kind IN ('imports','loads','invokes') AND e.basis!='ambiguous'
                GROUP BY e.dst ORDER BY 2 DESC,e.dst LIMIT 3""", (prefix, str(root) + "0")):
            if valid(db, dst):
                word = "caller" if count == 1 else "callers"
                info["dependency"] = f"{Path(dst).relative_to(root)} · {count} indexed {word}"
                break
    yield f"{scope} | Tracked guides and dependencies"
    if single_markdown:
        relative = path.relative_to(root).as_posix()
        yield f"Document | {relative}"
        if unavailable:
            yield f"Evidence | {relative} · {unavailable}"
    rows = []
    if "question" in info:
        rows.append(("Question", info["question"]))
    elif "title" in info:
        rows.append(("Title", info["title"]))
    if card.get("status"):
        rows.append(("Project status", f"{card['status']} · owning project {card['scope']} only"
                                        f" · {card['source']}"))
    if card.get("front_door"):
        rows.append(("Front door", f"{card['front_door']} · verified"))
    picked = [i for i, (_, marked) in enumerate(statuses) if marked][:3]
    picked += [i for i, (_, marked) in enumerate(statuses)
               if not marked][:3 - len(picked)]
    rows.extend(("Status", statuses[index][0]) for index in sorted(picked[:3]))
    for key, label in (("superseded", "Superseded"), ("claim", "Claim"), ("limit", "Limit"),
                       ("off-frame", "Off-Frame")):
        if key in info:
            rows.append((label, info[key]))
    if card.get("limit"):
        rows.append(("Project limit", f"{card['limit']} · {card['source']}"))
    if card.get("do_not_cite"):
        rows.append(("Do not cite", f"{card['do_not_cite']} · {card['source']}"))
    for key, label in (("suggested_reuse", "Suggested reuse"), ("dependency", "Dependency")):
        if key in info:
            rows.append((label, info[key]))
    if "next" in info:
        rows.append(("Next", info["next"]))
    elif "replay" in info:
        rows.append(("Replay", info["replay"]))
    for label, value in rows:
        yield f"{label} | {value}"
    yield f"Map | ags-graph map {scope}"


def build(db, term, valid, band=None, detail=False, limit=3):
    path = resolve(db, term)
    single = db.execute("SELECT 1 FROM files WHERE path=?", (str(path),)).fetchone()
    root = path.parent if single else path
    files = indexed(db, root, path if single else None)
    extra = numbered_guides(root, files) if not single else {}
    groups = partition(root, files, extra) if root != LEGACY else defaultdict(list)
    if single and (root in SERIES or root == REPORTS):
        groups = {".": [path]}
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
        named = (root in SERIES or root == REPORTS) and not band.endswith("/")
        if single or band not in groups or not (named or band == "shared" or band.isdecimal()):
            raise ValueError("Choose a numbered band, named group or shared from the folder map")
        groups = {band: groups[band]}
    def priority(key):
        if root in SERIES and (match := re.match(r"(?:v|wave)(\d+)", key)):
            return 0, -int(match[1]), key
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
    if not single and (root == REPORTS or root in SERIES):
        report["families"] = [key for key in keys if not key.endswith("/") and key != "shared"]
    if root == CATOS and (not band or re.fullmatch(r"v4(?:2[6-9]|3[0-9]|4[0-6])", band)):
        report["notice"] = ("Historical drivers write tracked files. Use python3 -B -m _tools.catos_replay"
                            + (f" {band[1:]}" if band else "") + " from the Lab.")
    if not single and root == COMPASS / "automorphic_instruments/one_digit" and band in (None, "292", "shared"):
        freeze = root / "FREEZE292.md"
        if files.get(freeze, (None, False))[1] and valid(db, str(freeze)):
            if b"**Study 293 withdrawn before grading.**" in (graph.ROOT / freeze).read_bytes():
                report["notice"] = "Study 293 withdrawn before grading. See FREEZE292.md for the end of calibration."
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
        if key in report.get("families", ()) and (band or root in SERIES):
            candidates = [p for p in sorted(members) if p not in docs and files[p][1]
                          and (band or p.suffix == ".py")]
            entry["companions"] = [p.name for p in (candidates if band else candidates[:2])
                                   if valid(db, str(p))]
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
    if report.get("notice"):
        yield report["notice"]
    if report.get("families") and len(report["families"]) > 1:
        examples = " ".join(report["families"][:5])
        more_groups = " ..." if len(report["families"]) > 5 else ""
        shared = " | shared for unassigned files" if report["has_shared"] else ""
        yield f"Choose --group | {examples}{more_groups}{shared}"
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
        if entry.get("companions"):
            companions = entry["companions"]
            suffix = f" · +{len(companions) - 8} in --json" if len(companions) > 8 else ""
            yield "  Same name group | " + " · ".join(companions[:8]) + suffix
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

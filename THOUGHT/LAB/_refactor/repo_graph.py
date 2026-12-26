"""Build and query the local AGS file graph. No repository modules are executed."""
import argparse
import ast
from collections import Counter, deque
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import warnings

if __package__:
    from . import audio_refs, connections, evidence_links, impact
else:
    import audio_refs
    import connections
    import evidence_links
    import impact


ROOT = impact.LAB.parents[1]
LAB = impact.PREFIX
CAT = LAB / "CAT_CAS"
REPLAY_DIR = LAB / "_refactor/replay_manifests"
REPLAY_GROUPS = ("recorded", "supplemental", "support")
AUDIO = LAB / audio_refs.LANE
AUDIO_LAUNCHER = LAB / "_refactor/audio_refs.py"
AUDIO_INPUTS = {
    AUDIO / audio_refs.SOURCES[name]: {field: AUDIO / audio_refs.SOURCES[target]
                                      for field, target in fields.items()}
    for name, fields in audio_refs.INPUTS.items()
}
PROTECTED = Path("AGENTS.md")
XERJ_LINKS = LAB / "_refactor/xerj_links.tsv"
XERJ_COLUMNS = "xerj_id kind source target literal source_line source_sha256 target_sha256 note".split()
TOKEN = re.compile(
    r"(?<![\w./-])((?:[\w.-]+/)*[\w.-]+\.(?:py|lean|md|jsonl?|tsv|csv|sh|rs|toml|ya?ml|c|cpp|h|txt|sha256))\b"
)
ARCHIVE = re.compile(r"^([0-9a-f]{64})\s+\*?(THOUGHT/LAB/.*)$")
SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def json_locations(value, literal, pointer=""):
    """Yield RFC 6901 pointers in document order, rejecting duplicate keys at parse time."""
    if isinstance(value, str) and value == literal:
        yield pointer
    elif isinstance(value, (list, dict)):
        items = enumerate(value) if isinstance(value, list) else value.items()
        for key, child in items:
            escaped = str(key).replace("~", "~0").replace("/", "~1")
            yield from json_locations(child, literal, pointer + "/" + escaped)


def citation_locations(src, text, literal, spec, sha, indexed_sha):
    hits = [n for n, s in enumerate(text, 1) if literal in s and literal in TOKEN.findall(s)]
    if spec == "-":
        if src.suffix != ".md" or len(hits) != 1:
            raise ValueError("missing or repeated citation")
        return [(hits[0], "")]
    # The reviewer approved these positions together, including their surrounding context.
    if sha != indexed_sha or len(hits) < 2:
        raise ValueError("reviewed citation context changed")
    pointers = [""] * len(hits)
    if src.suffix == ".json":
        data = json.loads("\n".join(text), object_pairs_hook=evidence_links.unique)
        pointers = list(json_locations(data, literal))
    locations = list(zip(hits, pointers, strict=True))
    if spec != ",".join(str(n) + ("@" + ptr if ptr else "") for n, ptr in locations):
        raise ValueError("citation locations differ from review")
    return locations


def recorded_hashes(data, pointer=""):
    """Yield exact JSON string values with their RFC 6901 locations."""
    if isinstance(data, str):
        if SHA256.fullmatch(data):
            yield data.lower(), pointer
    elif isinstance(data, (list, dict)):
        items = enumerate(data) if isinstance(data, list) else data.items()
        for key, value in items:
            escaped = str(key).replace("~", "~0").replace("/", "~1")
            yield from recorded_hashes(value, pointer + "/" + escaped)


def named_input(src, pointer):
    """Only recognized filename maps can disambiguate a digest. Never search by basename."""
    parts = pointer.split("/")
    if len(parts) not in (3, 4) or parts[1] not in {"sources", "files", "source_hashes", "artifact_sha256"}:
        return None
    if len(parts) == 4 and (parts[3] != "sha256" or parts[1] == "artifact_sha256"):
        return None
    name = parts[2].replace("~1", "/").replace("~0", "~")
    path = Path(name)
    # These same fields also contain role labels and array indices.
    if (not path.suffix or name.startswith((".", "/", "~")) or "\\" in name or ":" in name
            or "\x00" in name or ".." in path.parts or path.as_posix() != name):
        return None
    return src.parent / path


INVENTORIES = {
    "CAT_CAS_PHASE6B6_GATE_A_TARGET_NONEXEC_EVIDENCE_INVENTORY_V1": ("files", "path", "size"),
    "CAT_CAS_PHASE6B6_NONHARDWARE_GIT_OBJECT_EVIDENCE_INVENTORY_V2": ("entries", "relative_path", "byte_size"),
}


def inventory_fields(obj, layout):
    """The recorded host root is historical. Bind each entry only within this packet."""
    group, key, length = layout
    rows = obj.get(group)
    if not isinstance(rows, list) or type(obj.get("file_count")) is not int or obj["file_count"] != len(rows):
        raise ValueError("inventory count")
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("inventory entry")
        name, size, digest = row.get(key), row.get(length), row.get("sha256")
        if (not evidence_links.member(name, size) or name == "EVIDENCE_INVENTORY.json" or name in seen
                or not isinstance(digest, str) or not SHA256.fullmatch(digest)):
            raise ValueError(f"inventory entry {index}")
        seen.add(name)
        yield name, size, (f"/{group}/{index}/sha256",)


def receipt_fields(src, obj):
    """Yield schema-bound paths and every field that attests to their bytes."""
    if not isinstance(obj, dict):
        return
    if src.name == "EVIDENCE_INVENTORY.json":
        layout = INVENTORIES.get(str(obj.get("schema_id")))
        if layout:
            yield from inventory_fields(obj, layout)
        return
    if (src.name == "RELATION_SPATIAL_SOURCE_HASHES.json"
            and obj.get("schema") == "FAMILY10H_RELATION_SPATIAL_SOURCE_HASHES_V1"):
        name = "relation_spatial_pmu_preflight.c"
        helper = obj.get("pmu_preflight_helper_authority")
        files = obj.get("files")
        item = files.get(name) if isinstance(files, dict) else None
        if (isinstance(helper, dict) and helper.get("present") is True and isinstance(item, dict)
                and type(item.get("size_bytes")) is int and 0 <= item["size_bytes"] < 2**63
                and SHA256.fullmatch(str(item.get("sha256"))) and item["sha256"] == helper.get("helper_c_sha256")):
            yield name, item["size_bytes"], ("/files/" + name + "/sha256",
                                             "/pmu_preflight_helper_authority/helper_c_sha256")
    elif (src.name == "FINAL_BINDINGS.json"
          and obj.get("schema_id") == "CAT_CAS_PHASE6B6_GATE_A_FINAL_BINDINGS_V1"):
        name = "AUTHORITY_ARTIFACT.json"
        files = obj.get("artifact_sha256")
        if (isinstance(files, dict) and SHA256.fullmatch(str(files.get(name)))
                and files[name] == obj.get("authority_sha256")):
            yield name, None, ("/artifact_sha256/" + name, "/authority_sha256")


SCHEMA = evidence_links.SCHEMA + """
CREATE TABLE files(path TEXT PRIMARY KEY, sha TEXT, bytes INTEGER, tracked INTEGER, cbm INTEGER DEFAULT 0);
CREATE TABLE edges(src TEXT, dst TEXT, kind TEXT, basis TEXT, line INTEGER, detail TEXT,
                   PRIMARY KEY(src, dst, kind, basis, line, detail)) WITHOUT ROWID;
CREATE TABLE gaps(src TEXT, line INTEGER, reason TEXT, detail TEXT);
CREATE TABLE receipt_fields(src TEXT, ptr TEXT, dst TEXT, size INTEGER, primary_ptr TEXT,
                            PRIMARY KEY(src,ptr)) WITHOUT ROWID;
CREATE TABLE gitlinks(path TEXT PRIMARY KEY, oid TEXT);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE research_targets(path TEXT, question INTEGER, line INTEGER, topic TEXT,
                              PRIMARY KEY(path,question)) WITHOUT ROWID;
CREATE INDEX by_question ON research_targets(question);
"""


def research_targets(src, text):
    """Explicit research intent only. Never turn a target into a verdict or import."""
    if (not src.is_relative_to(LAB) or not connections.eligible(src)
            or {"baselines", "fixtures", "vendor", "snapshots"} & set(src.parts)):
        return
    for line, raw in enumerate(text[:8192].splitlines()[:60], 1):
        if raw.startswith("CORE_TARGET:"):
            topic = " ".join(raw.partition(":")[2].split())[:240]
            for number in sorted(set(re.findall(r"\bQ0?([1-9]\d?)\b", topic))):
                yield str(src), int(number), line, topic


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *args])


def inventory(*flags):
    output = git("ls-files", "-z", *flags, "--", ".", ":(top,exclude)AGENTS.md")
    return {Path(os.fsdecode(s)) for s in output.split(b"\0") if s}


def tracked_inventory():
    """Read tracked paths and submodule pins from the same Git index pass."""
    tracked, pins = set(), {}
    for entry in git("ls-files", "-sz", "--", ".", ":(top,exclude)AGENTS.md").split(b"\0"):
        if not entry:
            continue
        header, name = entry.split(b"\t", 1)
        path = os.fsdecode(name)
        tracked.add(Path(path))
        if header.startswith(b"160000 "):
            pins[path] = header.split()[1].decode()
    return tracked, pins


def regular(path):
    return (path != PROTECTED and not path.is_absolute() and ".." not in path.parts
            and (ROOT / path).resolve() == ROOT / path and (ROOT / path).is_file())


def digest(path):
    with (ROOT / path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readonly(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA temp_store=MEMORY")
    return db


def relative(source, text, files):
    """Exact path from the report, repository or Lab. Never guess by basename."""
    path = Path(text)
    if path.is_absolute():
        return None
    anchors = [source.parent, Path()]
    if source.is_relative_to(LAB):
        anchors.append(LAB)
    if source.is_relative_to(CAT):
        anchors.append(CAT)
    for anchor in anchors:
        candidate = Path(os.path.normpath(anchor / path))
        if candidate != PROTECTED and candidate in files:
            return candidate
    return None


class Graph:
    def __init__(self, db, paths, *, resume=False, proof_path=None):
        self.db = db
        self.paths = paths
        self.proof_path = proof_path or (lambda path: path)
        # Graph scans cannot import experiment code. Bind the old identifier
        # only to an unambiguous tracked subject/study/relative-file tuple.
        root = connections.COMPASS / "studies"
        self.study_files = {}
        for path in paths:
            if not path.is_relative_to(root):
                continue
            parts = path.relative_to(root).parts
            if len(parts) < 3:
                continue
            key = connections.COMPASS.joinpath(*parts[1:])
            if key in paths or key in self.study_files:
                raise ValueError(f"Ambiguous Compass file: {key}")
            self.study_files[key] = path
        self.python = {p for p in paths if p.suffix == ".py"}
        self.resolver = impact.ScriptImports(self.python, ROOT)
        self.pins = {}
        self.replays = []
        if not resume:
            self.db.executescript(SCHEMA + connections.SCHEMA)

    def add(self, src, dst, kind, basis, line=0, detail=""):
        if dst and src != dst and PROTECTED not in (src, dst):
            self.db.execute("INSERT OR IGNORE INTO edges VALUES(?,?,?,?,?,?)",
                            (str(src), str(dst), kind, basis, line, detail))

    def gap(self, src, line, reason, detail=""):
        self.db.execute("INSERT INTO gaps VALUES(?,?,?,?)", (str(src), line, reason, str(detail)))

    def code(self, src, data):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(data, filename=str(src))
        except (SyntaxError, ValueError) as err:
            self.gap(src, getattr(err, "lineno", 0) or 0, "parse", type(err).__name__)
            return
        modules = {}
        for target, line, basis in self.resolver.targets(src, tree, modules=modules):
            self.add(src, target, "imports", basis, line)
            if target == LAB / "_lib/env_paths.py" and any(
                    isinstance(stmt, ast.ImportFrom) and stmt.module == "_lib" and not stmt.level
                    and stmt.lineno == line and any(a.name == "env_paths" and not a.asname for a in stmt.names)
                    for stmt in tree.body):
                modules["env_paths"] = (line, "lab-env")
        for script, line in impact.invoked_scripts(tree, src, modules):
            if script in self.python:
                self.add(src, script, "invokes", "inferred", line)
        redirected = set()
        if src in AUDIO_INPUTS and AUDIO_LAUNCHER in self.python:
            for node in tree.body:
                if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
                    continue
                field = node.targets[0].id
                dst = AUDIO_INPUTS[src].get(field)
                if dst in self.python:
                    self.add(src, dst, "audio_input", "recorded", node.lineno, field)
                    redirected.add(src.parent.parent / dst.parent.name / dst.name)
                elif dst:
                    self.gap(src, node.lineno, "missing audio input", dst)
        for target, line in impact.file_loads(tree, src, modules, data=data):
            if target in self.python:
                self.add(src, target, "loads", "inferred" if src == impact.HOLO_SHIM else "explicit", line)
            elif target in redirected:
                self.gap(src, line, "requires audio_refs.py", target)
            else:
                self.gap(src, line, "loader path absent" if target else "computed loader", target or "")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if func not in ("run", "Popen", "call", "check_call", "check_output", "system"):
                continue
            command = node.args[0]
            for arg in getattr(command, "elts", [command]):
                value = impact.path_value(arg, {"__file__": src})
                if value and value.suffix in (".py", ".sh", ".lean"):
                    self.add(src, relative(src, str(value), self.paths), "invokes", "inferred", node.lineno)
        return tree

    def references(self, src, text):
        ledger = src.parent == LAB / "_archive"
        for line, row in enumerate(text.splitlines(), 1):
            if ledger and (match := ARCHIVE.fullmatch(row)):
                self.add(src, Path(match[2]), "archived", "recorded", line, match[1])
                continue
            for token in TOKEN.findall(row):
                target = relative(src, token, self.paths)
                if not target:
                    continue
                if src.suffix == ".md" and "](" + token + ")" in row:
                    if Path(os.path.normpath(src.parent / token)) == target:
                        self.add(src, target, "links", "explicit", line)
                    else:
                        self.add(src, target, "mentions", "inferred", line)
                elif src.suffix == ".md" and re.search(r"\b(python[3]?|lean|bash)\s", row):
                    self.add(src, target, "reproduces", "inferred", line)
                else:
                    self.add(src, target, "mentions", "inferred", line)

    def records(self, src, text):
        try:
            receipt = src.is_relative_to(CAT) and src.name in {
                "RELATION_SPATIAL_SOURCE_HASHES.json", "FINAL_BINDINGS.json", "EVIDENCE_INVENTORY.json"}
            packet = src.name in evidence_links.PACKETS and (
                src.is_relative_to(evidence_links.PMU) or src.is_relative_to(evidence_links.WALL))
            obj = json.loads(text, object_pairs_hook=evidence_links.unique if receipt or packet else None)
            if src.parent == REPLAY_DIR:
                # A later audit must never count as original evidence.
                if (not isinstance(obj, dict) or obj.get("schema") != "lab.replay.v1"
                        or not all(isinstance(obj.get(k), dict) for k in REPLAY_GROUPS)):
                    self.gap(src, 0, "invalid replay manifest")
                    return
                for group in REPLAY_GROUPS:
                    for path, sha in obj[group].items():
                        dst = LAB / path
                        if (not dst.is_relative_to(LAB) or ".." in dst.parts
                                or not isinstance(sha, str) or not SHA256.fullmatch(sha)):
                            self.gap(src, 0, "invalid replay pin", path)
                        else:
                            self.replays.append((src, self.study_files.get(dst, dst), sha, group))
                return
            if src.is_relative_to(LAB):
                if receipt:
                    try:
                        bindings = list(receipt_fields(src, obj))
                    except ValueError as exc:
                        self.gap(src, 0, "invalid receipt", exc)
                        return
                    for name, size, fields in bindings:
                        self.db.executemany("INSERT INTO receipt_fields VALUES(?,?,?,?,?)",
                                            ((str(src), ptr, str(src.parent / name), size, fields[0])
                                             for ptr in fields))
                if packet:
                    # NULL primary_ptr distinguishes archive-layout hints from required local inputs.
                    self.db.executemany("INSERT INTO receipt_fields VALUES(?,?,?,?,NULL)",
                                        ((str(src), ptr, str(dst), size)
                                         for ptr, dst, size in evidence_links.packet_members(src, obj)))
                for sha, pointer in recorded_hashes(obj):
                    self.pins.setdefault((src, sha), []).append(pointer)
        except (ValueError, RecursionError):
            self.gap(src, 0, "json parse")
            return
        if not isinstance(obj, dict):
            return
        # A composed Lean receipt hashes the expanded program, which need
        # not exist on disk. Its explicit source paths still tell us which
        # verifier to rerun after an edit breaks a recorded hash match.
        sources = obj.get("sources")
        receipt = re.fullmatch(r"(?:(\w+)_)?verification\.json", src.name)
        if (receipt and src.is_relative_to(CAT)
                and obj.get("status") == "lean_kernel_verified" and isinstance(sources, dict)):
            stage = receipt[1]
            verifier = src.with_name(f"verify_{stage}.py" if stage else "verify.py")
            if verifier in self.paths and SHA256.fullmatch(str(sources.get(verifier.name))):
                for name, sha in sources.items():
                    if (not Path(name).is_absolute() and name.endswith((".lean", "verification.json"))
                            and SHA256.fullmatch(str(sha))):
                        target = Path(os.path.normpath(src.parent / name))
                        if target.is_relative_to(CAT) and target in self.paths and target != src:
                            self.add(verifier, target, "proof_source", "inferred", detail=str(src))
        cert = obj.get("formalgen_certification")
        if isinstance(cert, dict) and isinstance(cert.get("mechanism_file"), str):
            self.add(src, relative(src, cert["mechanism_file"], self.paths), "evidence_for", "explicit")
        if src.name.endswith(".mechanism.json") and isinstance(obj.get("source_ref"), str):
            lean = relative(src, obj["source_ref"], self.paths)
            if lean is None:
                lean = self.study_files.get(Path(obj["source_ref"]))
            if lean and lean.suffix == ".lean":
                self.add(src, lean, "proof_source", "explicit")
                proof = self.proof_path(lean)
                if not regular(proof):
                    self.gap(src, 0, "missing proof source", lean)
                    return
                declarations = (ROOT / proof).read_text(encoding="utf-8", errors="replace")
                for proof in re.findall(r'"domain_proof_id"\s*:\s*"([\w.]+)"', text):
                    name = re.escape(proof.rsplit(".", 1)[-1])
                    decl = re.search(r"(?m)^\s*(?:theorem|lemma)\s+" + name + r"\b", declarations)
                    if decl:
                        self.add(src, lean, "cites_theorem", "explicit", 0, proof)
                    else:
                        self.gap(src, 0, "declaration unresolved", proof)
        if src.name.endswith("aliases.json"):
            base = CAT if src.is_relative_to(CAT) else LAB
            for key, val in obj.items():
                if isinstance(val, str) and base / val in self.paths:
                    self.add(base / key, base / val, "alias", "recorded", 0, str(src))

    def link_pins(self):
        """Resolve after scanning every file. A hash identifies bytes, not a producer."""
        for src, dst, sha, group in self.replays:
            if self.db.execute("SELECT 1 FROM files WHERE path=? AND sha=?", (str(dst), sha)).fetchone():
                self.add(src, dst, "replay_pin", "sha256", detail=group)
            else:
                self.gap(src, 0, "replay pin drift", dst)
        bound, hints = {}, {}
        for src, ptr, dst, size, primary in self.db.execute("SELECT * FROM receipt_fields"):
            if primary is None:
                hints[Path(src), ptr] = (Path(dst), size)
            else:
                bound.setdefault(Path(src), {})[ptr] = (Path(dst), size, primary)
        by_hash, sizes = {}, {}
        for path, sha, size in self.db.execute("SELECT path,sha,bytes FROM files"):
            target = Path(path)
            by_hash.setdefault(sha, set()).add(target)
            sizes[target] = size
        for (src, sha), pointers in self.pins.items():
            matches = by_hash.get(sha)
            if src in bound:
                remaining = []
                for ptr in pointers:
                    if ptr not in bound[src]:
                        remaining.append(ptr)
                        continue
                    dst, size, primary = bound[src][ptr]
                    if ptr != primary:
                        continue
                    if matches and dst in matches and (size is None or sizes[dst] == size):
                        self.add(src, dst, "hash_ref", "sha256", detail=primary)
                    elif matches and len(matches) > 1:
                        self.gap(src, 0, "ambiguous file hash", primary)
                    else:
                        self.gap(src, 0, "receipt input drift", primary)
                pointers = remaining
                if not pointers:
                    continue
            if not matches:
                continue  # May identify an external asset, old version or non-file object.
            if len(matches) == 1:
                # A unique digest still identifies content across moves. If several
                # files were named, prefer the surviving file's own citation.
                dst = next(iter(matches))
                first = pointers[0]
                declared = named_input(src, first)
                if declared is not None and declared != dst:
                    # A remaining copy with a different name cannot inherit a
                    # vanished sibling's citation just because it is now unique.
                    first = next((p for p in pointers if named_input(src, p) == dst), first)
                    if first == pointers[0] and declared.name != dst.name:
                        continue
                self.add(src, dst, "hash_ref", "sha256", detail=first)
                continue
            # One receipt can name several distinct files containing identical bytes.
            # Retain the first exact pointer per destination, in document order.
            resolved = {}
            unknown = None
            for pointer in pointers:
                hint = hints.get((src, pointer))
                if hint:
                    target, size = hint
                    if sizes.get(target) != size:
                        target = None
                else:
                    target = named_input(src, pointer)
                if target in matches and target != src:
                    resolved.setdefault(target, pointer)
                elif unknown is None:
                    unknown = pointer
            for target, pointer in resolved.items():
                self.add(src, target, "hash_ref", "sha256", detail=pointer)
            if unknown is not None:
                self.gap(src, 0, "ambiguous file hash", unknown)

    def audio_freeze(self):
        """Follow V3's historical relative paths only with an exact content match."""
        freeze = AUDIO / audio_refs.R / "audio_catalytic_waveform_ising_v3/V3_FREEZE.json"
        if freeze not in self.paths or not regular(freeze):
            return
        try:
            record = json.loads((ROOT / freeze).read_bytes())
            local = record["execution_source_sha256"].items()
            dependencies = record["transitive_dependency_sha256"].items()
        except (ValueError, TypeError, KeyError, AttributeError):
            self.gap(freeze, 0, "invalid audio freeze")
            return
        groups = (AUDIO / audio_refs.R, AUDIO / audio_refs.W)
        for entries, parents in ((local, (freeze.parent,)), (dependencies, groups)):
            for name, sha in entries:
                candidates = [p / name for p in parents if p / name in self.python]
                if len(candidates) == 1 and isinstance(sha, str) and self.db.execute(
                        "SELECT 1 FROM files WHERE path=? AND sha=?", (str(candidates[0]), sha)).fetchone():
                    self.add(freeze, candidates[0], "frozen_input", "sha256", detail=name)
                else:
                    self.gap(freeze, 0, "unverified frozen input", name)

    def schedules(self):
        """A manifest identifies the logical schedule. Verify its shared TSV by content."""
        control = CAT / "control/path_aliases.json"
        shared = CAT / "_lib/family10h_schedule_aliases.json"
        if control not in self.paths or shared not in self.paths:
            return
        aliases = json.loads((ROOT / control).read_bytes())
        shares = json.loads((ROOT / shared).read_bytes())
        targets = set(shares.values())
        manifests = {}
        for path in self.paths:
            if path.name.endswith("SCHEDULE_MANIFEST.json"):
                manifests.setdefault(path.parent, []).append(path)
        for key, val in aliases.items():
            dest = shares.get(val, val)
            if dest not in targets:
                continue
            logical, retained = CAT / key, CAT / dest
            if logical.name == "RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv":
                receipt = logical.with_suffix(".json")
                sidecar = logical.with_suffix(".sha256")
                if receipt not in self.paths or sidecar not in self.paths:
                    self.gap(control, 0, "missing receipt", logical)
                    continue
                sha = json.loads((ROOT / receipt).read_bytes())["expanded_schedule_file_sha256"]
                if sha != (ROOT / sidecar).read_text().strip():
                    self.gap(sidecar, 0, "receipt mismatch", logical)
                    continue
            else:
                candidates = manifests.get(logical.parent.parent, ())
                if len(candidates) != 1:
                    self.gap(control, 0, "ambiguous receipt", logical)
                    continue
                receipt = candidates[0]
                item = json.loads((ROOT / receipt).read_bytes())["variants"][logical.stem]
                if receipt.parent / item["path"] != logical:
                    self.gap(receipt, 0, "wrong schedule path", logical)
                    continue
                sha = item["sha256"]
            if not self.db.execute("SELECT 1 FROM files WHERE path=? AND sha=?", (str(retained), sha)).fetchone():
                self.gap(receipt, 0, "hash mismatch", retained)
                continue
            self.add(receipt, retained, "verifies", "sha256", 0, str(logical))
            self.add(logical, retained, "alias", "sha256", 0, str(receipt))

    def reviewed_links(self):
        """Revalidate a small explicit list even on registry-only or endpoint-only deltas."""
        # Also upgrade an existing live snapshot in its next normal write transaction.
        self.db.execute("""CREATE TABLE IF NOT EXISTS xerj_locations(
            edge_id TEXT, line INTEGER, pointer TEXT, PRIMARY KEY(edge_id,line)) WITHOUT ROWID""")
        self.db.execute("DELETE FROM xerj_locations")
        self.db.execute("DELETE FROM edges WHERE basis='xerj_review'")
        self.db.execute("DELETE FROM gaps WHERE src=? AND reason='unverified XERJ link'", (str(XERJ_LINKS),))
        if XERJ_LINKS not in self.paths:
            return

        def indexed(path):
            row = self.db.execute("SELECT sha FROM files WHERE path=?", (str(path),)).fetchone()
            if not row:
                raise ValueError("missing indexed endpoint")
            return row[0]

        texts = {}

        def lines(path):
            if path not in texts:
                if not regular(path) or (ROOT / path).stat().st_size > 4 * 1024 * 1024:
                    raise ValueError("missing or oversized text")
                raw = (ROOT / path).read_bytes()
                if hashlib.sha256(raw).hexdigest() != indexed(path):
                    raise ValueError("text changed while indexing")
                texts[path] = raw.decode().splitlines()
            return texts[path]

        try:
            rows = lines(XERJ_LINKS)
            if not rows or rows[0].split("\t") != XERJ_COLUMNS:
                raise ValueError("invalid header")
        except (ValueError, OSError) as exc:
            self.gap(XERJ_LINKS, 1, "unverified XERJ link", str(exc)[:120])
            return
        seen = set()
        pairs = set()
        for number, row in enumerate(rows[1:], 2):
            try:
                key, kind, a, b, literal, line, sha, other, note = row.split("\t")
                src, dst = LAB / a, LAB / b
                if (not re.fullmatch("[0-9a-f]{32}", key) or key in seen or not note
                        or src == dst or (src, dst) in pairs
                        or not (src.suffix == ".md" or (src.suffix == ".json" and kind == "citation"))
                        or any(p not in self.paths or not p.is_relative_to(LAB) or ".." in p.parts
                               for p in (src, dst))):
                    raise ValueError("invalid review or absent endpoint")
                seen.add(key)
                text = lines(src)
                target_sha = indexed(dst)
                if kind == "citation":
                    # Only this reviewed source/target pair may use the shortened spelling.
                    if "/" not in literal or not b.endswith("/" + literal):
                        raise ValueError("citation target mismatch")
                    locations = citation_locations(src, text, literal, line, sha, indexed(src))
                    anchor = locations[0][0]
                    if len(locations) > 1:
                        self.db.executemany("INSERT INTO xerj_locations VALUES(?,?,?)",
                                            ((key, n, ptr) for n, ptr in locations))
                elif kind in ("numeric_match", "protocol_comparison"):
                    anchor = int(line)
                    if indexed(src) != sha or target_sha != other or not 1 <= anchor <= len(text):
                        raise ValueError("research evidence changed")
                else:
                    raise ValueError("unknown review kind")
                self.add(src, dst, kind, "xerj_review", anchor, key)
                pairs.add((src, dst))
            except (ValueError, OSError, RecursionError) as exc:
                self.gap(XERJ_LINKS, number, "unverified XERJ link", str(exc)[:120])

    def scan(self, tracked, *, only=None):
        catalog = None
        inputs = None
        for src in sorted(self.paths if only is None else only):
            if not regular(src):
                self.gap(src, 0, "not regular or missing")
                continue
            path = ROOT / src
            size = path.stat().st_size
            holo = src.suffix == ".holo" and src.is_relative_to(connections.COMPASS)
            sums = src.name == "SHA256SUMS" and src.is_relative_to(connections.COMPASS)
            read = sums or src.suffix in connections.SOURCE or src.suffix in (".md", ".json", ".sha256", ".sh", ".yaml", ".yml")
            if size > 4 * 1024 * 1024 and read:
                self.gap(src, 0, "metadata only over 4 MiB")
                read = False
            if holo:
                read = size <= evidence_links.MAX_BYTES
            data = path.read_bytes() if read or src.name in ("Makefile", "pre-commit", "pre-push") else None
            sha = hashlib.sha256(data).hexdigest() if data is not None else digest(src)
            self.db.execute("INSERT INTO files(path,sha,bytes,tracked) VALUES(?,?,?,?)",
                            (str(src), sha, size, src in tracked))
            if src in (evidence_links.PREDICTION_INDEX, evidence_links.INPUT_INDEX):
                continue  # A derived index cannot itself witness a research input.
            projected = False
            if src in evidence_links.PREDICTIONS and src in tracked:
                if catalog is None:
                    catalog = {}
                    if evidence_links.PREDICTION_INDEX in tracked:
                        try:
                            catalog = evidence_links.prediction_catalog(ROOT)
                        except (OSError, ValueError) as exc:
                            self.gap(evidence_links.PREDICTION_INDEX, 0, "invalid prediction index", str(exc))
                projected = evidence_links.prediction(self, src, sha, catalog)
            if holo and size > evidence_links.MAX_BYTES:
                if not projected:
                    self.gap(src, 0, "metadata only over 16 MiB")
                continue
            if data is None or src == evidence_links.REGISTRY:
                continue
            if holo:
                if inputs is None:
                    inputs = {}
                    if evidence_links.INPUT_INDEX in tracked:
                        try:
                            inputs = evidence_links.input_catalog(ROOT)
                        except (ValueError, OSError) as exc:
                            self.gap(evidence_links.INPUT_INDEX, 0, "invalid Compass input index", str(exc))
                evidence_links.record(self, src, data, index=inputs if src in tracked else None, sha=sha)
                continue
            if sums:
                evidence_links.sums(self, src, data)
                continue
            tree = self.code(src, data) if src.suffix == ".py" else None
            text = data.decode("utf-8", errors="replace")
            connections.index(self.db, src, text, tree)
            if "CORE_TARGET:" in text[:8192]:
                self.db.executemany("INSERT OR IGNORE INTO research_targets VALUES(?,?,?,?)",
                                    research_targets(src, text))
            if src.suffix in connections.SOURCE - {".py", ".lean"}:
                continue
            self.references(src, text)
            if src.suffix == ".json" and (src.parent == REPLAY_DIR or "mechanism" in src.name
                                          or "formalgen_certification" in text
                                          or src.name.endswith("aliases.json")
                                          or (src.is_relative_to(LAB) and SHA256.search(text))):
                self.records(src, text)
        self.link_pins()
        evidence_links.link(self, ROOT, git)
        self.reviewed_links()
        connections.link_functions(self.db)
        self.schedules()
        self.audio_freeze()

    def _external_bases(self, src, sha, local_names, scan):
        """Only disprove an indexed base using the exact indexed Python source."""
        path = ROOT / src
        try:
            if scan.regular_stat(src).st_size > 4 * 1024 * 1024:
                return set()
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                return set()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(data, filename=str(src))
        except (OSError, SyntaxError, ValueError):
            return set()
        return impact.external_bases(tree, local_names)

    def memory(self, cbm):
        """Collapse symbol edges to file links only where both hashes match."""
        projects = cbm.execute("SELECT name FROM projects WHERE root_path=?", (str(ROOT),)).fetchall()
        if len(projects) != 1:
            raise ValueError("Expected one Codebase Memory project for this repository")
        project = projects[0][0]
        hashes = dict(cbm.execute("SELECT rel_path,sha256 FROM file_hashes WHERE project=?", (project,)))
        valid = {p for p, sha in self.db.execute("SELECT path,sha FROM files") if hashes.get(p) == sha}
        self.db.executemany("UPDATE files SET cbm=1 WHERE path=?", ((p,) for p in valid))
        rows = cbm.execute("""
            SELECT a.file_path,b.file_path,e.type, json_extract(e.properties,'$.candidates'),
                   json_extract(e.properties,'$.strategy'),e.source_id,e.target_id,
                   a.start_line,a.name,b.name
            FROM edges e JOIN nodes a ON e.source_id=a.id JOIN nodes b ON e.target_id=b.id
            WHERE e.project=? AND a.file_path!=b.file_path AND e.type IN
            ('CALLS','IMPORTS','SPAWNS','TESTS','TESTS_FILE','REFERENCES_FILE','INHERITS','DEPENDS_ON')
        """, (project,))
        links = Counter()
        calls, tests, collisions, builtins = set(), [], set(), {}
        reviewed = impact.reviewed_calls()
        local_names = self.resolver.names | {part for p in self.python for part in p.parts[:-1]}
        external = {}
        scan = impact.InputScan(ROOT)
        for a, b, kind, n, strategy, src, dst, line, child, parent in rows:
            if a not in valid or b not in valid:
                continue
            if kind == "INHERITS" and a.endswith((".py", ".pyi")):
                if a not in external:
                    external[a] = self._external_bases(Path(a), hashes[a], local_names, scan)
                if (line, child, parent) in external[a]:
                    continue
            # Header suffixes and standard library names (h, vector, std)
            # can collide with Python symbols. Keep references and loaders.
            if kind == "IMPORTS":
                if (a.lower().endswith((".rs", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".inc"))
                        and b.lower().endswith((".py", ".pyi"))):
                    continue
                if a.endswith((".py", ".pyi")) and b.lower().endswith((".ini", ".json", ".c", ".rs")):
                    continue
            if kind == "TESTS":
                tests.append((a, b, src, dst))
                continue
            uncertain = impact.uncertain_call(n, strategy)
            if kind == "CALLS" and uncertain and (
                    (a, b, parent, hashes[a], hashes[b]) in reviewed
                    or (parent in impact.BUILTIN_CALLS
                        and impact.builtin_collision(ROOT, Path(a), hashes[a], parent, builtins, scan))):
                collisions.add((src, dst))
                continue
            if kind == "CALLS" and not uncertain:
                calls.add((src, dst))
            links[a, b, kind.lower(), "ambiguous" if uncertain else "indexed"] += 1
        scan.verify()
        # CBM drops resolution details on derived TESTS edges. Only the same
        # symbol pair can support one, even if another call in this file is sound.
        for a, b, src, dst in tests:
            if (src, dst) in collisions and (src, dst) not in calls:
                continue
            links[a, b, "tests", "indexed" if (src, dst) in calls else "ambiguous"] += 1
        for (a, b, kind, basis), count in links.items():
            self.add(a, b, kind, basis, 0, str(count))


def build(db, memory=None, tracked_only=False):
    head = git("rev-parse", "HEAD").decode().strip()
    tracked, pins = tracked_inventory()
    untracked = set() if tracked_only else inventory("--others", "--exclude-standard")
    graph = Graph(db, (tracked | untracked) - set(map(Path, pins)))
    db.executemany("INSERT INTO gitlinks VALUES(?,?)", pins.items())
    graph.scan(tracked)
    if memory:
        with closing(readonly(memory)) as cbm:
            graph.memory(cbm)
    db.execute("CREATE INDEX inbound ON edges(dst,kind)")
    db.execute("CREATE INDEX by_hash ON files(sha)")
    db.executemany("INSERT INTO meta VALUES(?,?)", [
        ("head", head), ("root", str(ROOT)), ("tracked_only", str(int(tracked_only)))])
    db.commit()
    print("Files, tracked, matching Codebase Memory hashes",
          db.execute("SELECT count(*),sum(tracked),sum(cbm) FROM files").fetchone())
    for table, field in (("edges", "kind"), ("gaps", "reason")):
        print(table, dict(db.execute(f"SELECT {field},count(*) FROM {table} GROUP BY {field}")))


def changes(db):
    tracked, pins = tracked_inventory()
    live = tracked.copy()
    if dict(db.execute("SELECT * FROM meta")).get("tracked_only") != "1":
        live.update(inventory("--others", "--exclude-standard"))
    for path, oid in db.execute("SELECT path,oid FROM gitlinks"):
        if pins.get(path) != oid:
            yield Path(path)
        live.discard(Path(path))
    for path, sha, was_tracked in db.execute("SELECT path,sha,tracked FROM files"):
        src = Path(path)
        if src not in live or not regular(src) or digest(src) != sha or was_tracked != (src in tracked):
            yield src
        live.discard(src)
    yield from sorted(live)


def trace(db, start, outward, depth, kinds, limit, to=None, overlay=None, *, include_ambiguous=False):
    """One shortest path per destination. Verify the live endpoints of each hop."""
    source, other = ("src", "dst") if outward else ("dst", "src")
    sql = f"""SELECT {other},kind,basis,line,detail FROM edges WHERE {source}=?
              ORDER BY CASE basis WHEN 'sha256' THEN 0 WHEN 'explicit' THEN 1
                       WHEN 'recorded' THEN 2 WHEN 'indexed' THEN 3 ELSE 4 END,
                       kind='mentions', {other}, kind, line"""
    queue = deque([(start, ())])
    seen = {start}
    checked = {}
    reviewed = {}
    have_locations = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='xerj_locations'").fetchone()
    have_fields = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='receipt_fields'").fetchone()

    def current(name, expected=None):
        if name not in checked:
            row = db.execute("SELECT sha FROM files WHERE path=?", (name,)).fetchone()
            path = Path(name)
            if row and overlay and name.startswith("vault/"):
                checked[name] = overlay.current(path, row[0])
            elif row:
                checked[name] = regular(path) and digest(path) == row[0]
            else:
                checked[name] = not regular(path)
        if expected is not None:
            return checked[name] and db.execute(
                "SELECT 1 FROM files WHERE path=? AND sha=?", (name, expected)).fetchone()
        return checked[name]

    if not db.execute("SELECT 1 FROM files WHERE path=? UNION ALL SELECT 1 FROM edges WHERE src=? OR dst=?",
                      (start, start, start)).fetchone():
        raise ValueError("Unknown repository-relative file or recorded alias")
    if not current(start):
        raise ValueError("File changed since indexing. Rebuild before tracing.")
    while queue and limit:
        item, chain = queue.popleft()
        if len(chain) >= depth:
            continue
        for path, kind, basis, line, detail in db.execute(sql, (item,)):
            if basis == "ambiguous" and not include_ambiguous:
                continue
            if path in seen or (kinds and kind not in kinds):
                continue
            if not current(path):
                raise ValueError(f"Stale link at {path}. Rebuild before tracing.")
            if basis == "xerj_review" and not current(str(XERJ_LINKS)):
                raise ValueError("Reviewed links changed since indexing. Refresh before tracing.")
            if kind == "holo_input":
                source = Path(item if outward else path)
                if source in evidence_links.PREDICTIONS:
                    if not current(str(evidence_links.PREDICTION_INDEX), evidence_links.PREDICTION_PIN):
                        raise ValueError("Stale Compass prediction index. Refresh before tracing.")
                elif detail.startswith(("inputs/", "skeleton/inputs/")) and not current(
                        str(evidence_links.INPUT_INDEX), evidence_links.INPUT_PIN):
                    raise ValueError("Stale Compass input index. Refresh before tracing.")
            if kind == "holo_generated":
                src, dst = (item, path) if outward else (path, item)
                pin = db.execute("SELECT sha FROM holo_pins WHERE src=? AND dst=? AND field=?",
                                 (src, dst, detail)).fetchone()
                if not pin or evidence_links.generated_sources(db, ROOT).get(dst) != pin[0]:
                    raise ValueError(f"Stale generated input at {src}. Recheck its sources.")
            if kind in evidence_links.TRANSFER_KINDS:
                name = detail.split("/", 1)[0]
                key = name, kind.startswith("historical_"), detail.partition("/")[2].partition("/")[0]
                if key not in reviewed:
                    cards = evidence_links.registry(db, ROOT).get("transfers", [])
                    reviewed[key] = any(
                        c["id"] == name and ("snapshot" in c) == key[1]
                        and evidence_links.transfer_valid(c, lambda p, sha: current(str(p), sha), git)
                        and (not key[1] or c["snapshot"]["revision"] == key[2])
                        for c in cards)
                if not reviewed[key]:
                    raise ValueError(f"Stale transfer {name}. Recheck its evidence.")
            seen.add(path)
            label = f"{kind}/{basis}"
            if kind == "reuse" and basis == "ast":
                label += f" {detail}"
            locations = []
            if have_locations and basis == "xerj_review" and kind == "citation":
                locations = db.execute("SELECT line,pointer FROM xerj_locations WHERE edge_id=? ORDER BY line",
                                       (detail,)).fetchall()
            if locations:
                label += " " + ", ".join(f"L{n} {ptr}".rstrip() for n, ptr in locations)
            elif line:
                label += f" L{line}"
            elif kind == "hash_ref" and have_fields:
                pair = (item, path) if outward else (path, item)
                extra = db.execute("SELECT ptr FROM receipt_fields WHERE src=? AND dst=? AND primary_ptr=? AND ptr!=?",
                                   (*pair, detail, detail))
                label += " " + ", ".join([detail, *(p for p, in extra)])
            elif kind in ("cites_theorem", "hash_ref", "replay_pin", "holo_input", "holo_generated") or kind in evidence_links.TRANSFER_KINDS:
                label += " " + detail
            step = (f" -[{label}]-> " if outward else f" <-[{label}]- ") + path
            queue.append((path, chain + (step,)))
            if to and path != to:
                continue
            yield start + "".join(chain) + step
            limit -= 1
            if not limit or to:
                return


def suggestions(db, seed, against=None, kind=None, limit=3, overlay=None, *,
                reviewed=frozenset(), vault_slot=False):
    def current(path, sha):
        if overlay and path.parts[0] == "vault":
            return overlay.current(path, sha)
        return regular(path) and digest(path) == sha
    importance = {}
    if overlay:
        for name, note in overlay.notes.items():
            value = note.metadata.get("importance")
            if type(value) is int and 0 <= value <= 3:
                importance["vault/" + name] = value
    return connections.discover(db, seed, current, against, kind, limit,
                                reviewed=reviewed, vault_slot=vault_slot, importance=importance)


def impact_hints(targets):
    """Offer a worked example or one optional live lead, without blocking impact."""
    if __package__:
        from . import board
    else:
        import board
    targets = sorted(targets)
    headline = board.hint(targets)
    if headline:
        yield headline
    examples = list(connections.hints(targets, regular))
    if examples:
        yield from examples
        return
    path = os.environ.get("AGS_DISCOVERY_GRAPH")
    if not path or len(targets) != 1 or not connections.eligible(targets[0]):
        return
    try:
        with closing(readonly(Path(path))) as db:
            meta = dict(db.execute("SELECT * FROM meta"))
            if meta.get("root") != str(ROOT):
                raise ValueError("Expected an AGS graph for this checkout")
            for lead in suggestions(db, targets[0], limit=1):
                yield connections.display(lead)
    except (OSError, ValueError, sqlite3.Error) as exc:
        yield f"Discovery unavailable | {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_cmd = commands.add_parser("build", help="Create a fresh local graph in managed Scratch")
    build_cmd.add_argument("db", type=Path)
    build_cmd.add_argument("--cbm", type=Path, help="Optional Codebase Memory database for the repo root")
    build_cmd.add_argument("--tracked-only", action="store_true", help="Exclude untracked work from build and check")
    audit = commands.add_parser("check", help="Check contents and Git membership against the graph")
    audit.add_argument("db", type=Path)
    vault = commands.add_parser("vault", help="Check CAT_CAS note links or search live note metadata")
    vault.add_argument("db", type=Path)
    vault.add_argument("words", nargs="?")
    vault.add_argument("--limit", type=int, default=3)
    find = commands.add_parser("discover", help="Suggest cross-project experiments, reuse and cleanup reviews")
    find.add_argument("db", type=Path)
    find.add_argument("seed", help="Repository or Lab relative file or directory")
    find.add_argument("--against", help="Restrict the other side to a file or directory")
    find.add_argument("--kind", choices=("transfer", "related", "reuse", "copy"))
    find.add_argument("--limit", type=int, default=3)
    find.add_argument("--json", action="store_true")
    query = commands.add_parser("trace", help="Show incoming links by default")
    query.add_argument("db", type=Path)
    query.add_argument("file", help="Repository-relative path")
    query.add_argument("--out", action="store_true")
    query.add_argument("--to", help="Show only a path reaching this repository-relative file")
    query.add_argument("--depth", type=int, choices=range(1, 6), default=1)
    query.add_argument("--limit", type=int, default=5)
    query.add_argument("--kind", action="append", help="Filter by edge kind. Repeat for multiple types.")
    query.add_argument("--include-ambiguous", action="store_true", help="Also show uncertain symbol matches")
    for command in (find, query):
        command.add_argument("--vault", action="store_true", help="Join live CAT_CAS notes in memory")
    args = parser.parse_args()
    if git("rev-parse", "--show-toplevel").decode().strip() != str(ROOT):
        parser.error("Unexpected repository root")
    try:
        if args.command == "build":
            if args.db.resolve().is_relative_to(ROOT):
                parser.error("Keep generated databases in managed Scratch outside the repository")
            args.db.touch(mode=0o600, exist_ok=False)
            with closing(sqlite3.connect(args.db)) as db:
                db.execute("PRAGMA temp_store=MEMORY")
                build(db, args.cbm, args.tracked_only)
            return
        with ExitStack() as stack:
            db = stack.enter_context(closing(readonly(args.db)))
            meta = dict(db.execute("SELECT * FROM meta"))
            if meta.get("root") != str(ROOT):
                parser.error("Not a completed graph of this repository")
            overlay = None
            if args.command == "vault" or getattr(args, "vault", False):
                if __package__:
                    from .vault_graph import Overlay
                else:
                    from vault_graph import Overlay
                overlay = stack.enter_context(closing(Overlay(db, ROOT)))
                db = overlay.db
            if args.command == "vault":
                if args.limit < 1:
                    parser.error("Use a positive limit")
                print(len(overlay.notes), "live notes", dict(overlay.counts),
                      len(overlay.gaps), "file citations outside the tracked snapshot")
                if args.words:
                    for name in overlay.search(args.words, args.limit):
                        print(name)
                else:
                    for src, line, dst in overlay.gaps[:args.limit]:
                        print(f"{src}:{line} -> {dst}")
                return
            if args.command == "discover":
                if args.limit < 1:
                    parser.error("Use a positive limit")
                leads = suggestions(db, args.seed, args.against, args.kind, args.limit, overlay)
                tracked = meta.get("tracked_only") == "1"
                if args.json:
                    print(json.dumps(dict(tracked_only=tracked, leads=leads), indent=2))
                else:
                    print("Cross-project leads for review" + (" (tracked only)" if tracked else ""))
                    for lead in leads:
                        print(connections.display(lead))
                    if not leads:
                        print("No qualifying matches in this snapshot.")
                return
            if meta.get("tracked_only") == "1":
                print("Tracked files only. Untracked work is outside this snapshot.")
            if args.command == "check":
                changed = list(changes(db))
                print(f"{len(changed)} paths differ from the graph")
                for path in changed[:10]:
                    print(path)
                return int(bool(changed))
            if args.limit < 1:
                parser.error("Use a positive limit")
            found = False
            for line in trace(db, args.file, args.out, args.depth, args.kind, args.limit, args.to, overlay,
                              include_ambiguous=args.include_ambiguous):
                print(line)
                found = True
            if not found:
                print("No matching path in this snapshot. Computed dependencies may be absent.")
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

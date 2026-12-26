"""Verified research inputs and reviewed study transfers. Never import a producer."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
from functools import lru_cache

LAB = Path("THOUGHT/LAB")
COMPASS = LAB / "CAT_CAS/active/birth_of_a_compass"
REGISTRY = LAB / "_refactor/research_transfers.json"
MAX_BYTES = 16 * 1024 * 1024
SHA = re.compile("[0-9a-f]{64}")
PMU = LAB / "CAT_CAS/dormant_gold/d07_pmu_carrier_tomography"
WALL = LAB / "CAT_CAS/active/small_wall_phase6/phase6b6/evidence"
RECONCILIATIONS = {"POST_SEAL_GIT_OBJECT_RECONCILIATION.json",
                   "110_detect_worktree_vs_git_blob_hash_mismatch.json",
                   "111_enumerate_every_mismatched_inventory_entry.json"}
PACKETS = {"SOURCE_PACKAGE_RECEIPT.json", "DISCOVERY_CONTROLLER_RESULT.json",
           "OFFICIAL_SOURCE_PACKAGE_RECEIPT.json", "OFFICIAL_DEPLOYMENT_RECEIPT.json",
           "FINAL_BINDINGS.json", "FINAL_EVIDENCE_INVENTORY.json", "TARGET_EVIDENCE_INVENTORY.json",
           "superseded_root_inventory.json", "negative_test_summary.json", "result.json"} | RECONCILIATIONS
TRANSFER_KINDS = {"research_transfer", "transfer_evidence", "transfer_input"}
SCHEMA = """
CREATE TABLE holo_pins(src TEXT, dst TEXT, field TEXT, sha TEXT,
                        PRIMARY KEY(src, dst, field)) WITHOUT ROWID;
CREATE TABLE holo_history(src TEXT, dst TEXT, revision TEXT, sha TEXT,
                           PRIMARY KEY(src, dst)) WITHOUT ROWID;
"""


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def member(name, size):
    """Validate a canonical packet member before joining it to a reviewed root."""
    return (isinstance(name, str) and bool(name) and not name.startswith(("/", "~"))
            and ":" not in name and "\\" not in name and "\x00" not in name
            and not set(name.split("/")) & {"", ".", ".."}
            and type(size) is int and 0 <= size < 2**63)


def official_members(src, obj):
    """Local paired runs name a separate official science package in deployment custody."""
    nested = src.name == "OFFICIAL_DEPLOYMENT_RECEIPT.json"
    if nested and obj.get("schema") != "FAMILY10H_LOCAL_PAIRED_DEPLOYMENT_RECEIPT_V1":
        return
    pkg = obj.get("source_package") if nested else obj
    if not isinstance(pkg, dict) or pkg.get("schema") != "FAMILY10H_LOCAL_PAIRED_SOURCE_PACKAGE_RECEIPT_V1":
        return
    custody = pkg.get("deployment_custody")
    if not isinstance(custody, dict) or custody.get("schema") != "FAMILY10H_RELATION_SPATIAL_DEPLOYMENT_CUSTODY_V1":
        return
    package = custody.get("science_package_id")
    run = custody.get("local_paired_transaction_run_id")
    if (not re.fullmatch(r"family10h_relation_spatial_[a-z0-9_]+", str(package))
            or not re.fullmatch(r"family10h_primary_minus_sham_local_paired_differential_v1_\d+", str(run))
            or not re.fullmatch(package + r"_\d+", str(custody.get("transaction_run_id")))):
        return
    attempt = PMU / "runs" / run / "attempt_1"
    if src.parent in (attempt, attempt / "preflight_failed_0"):
        prefix = "/source_package/files/" if nested else "/files/"
        yield from source_members(pkg, prefix, PMU / "official" / package)


def pmu_members(src, obj):
    """Screen packages store generated_source beneath source/ inside the tarball."""
    if not isinstance(obj, dict):
        return
    if src.name in ("OFFICIAL_SOURCE_PACKAGE_RECEIPT.json", "OFFICIAL_DEPLOYMENT_RECEIPT.json"):
        yield from official_members(src, obj)
        return
    if src.name == "DISCOVERY_CONTROLLER_RESULT.json":
        pkg = obj.get("package")
        if (not isinstance(pkg, dict) or obj.get("run_id") != pkg.get("run_id")
                or src.parent.parent.parent != PMU / "runs"
                or src.parent.parent.name != obj.get("run_id")):
            return
        prefix = "/package/files/"
    elif src.name == "SOURCE_PACKAGE_RECEIPT.json":
        pkg, prefix = obj, "/files/"
    else:
        return
    run = re.fullmatch(r"(family10h_relation_[a-z0-9_]+)_\d+", str(pkg.get("run_id")))
    if (not run or not re.fullmatch(r"FAMILY10H_RELATION_[A-Z0-9_]+_SOURCE_PACKAGE_V1", str(pkg.get("schema")))
            or not isinstance(pkg.get("files"), dict)):
        return
    screen = PMU / "screens" / run[1]
    if pkg is obj and src.parent != screen:
        return
    yield from source_members(pkg, prefix, screen / "generated_source")


def source_members(pkg, prefix, base):
    if not isinstance(pkg.get("files"), dict):
        return
    for key, item in pkg["files"].items():
        if not isinstance(item, dict) or not key.startswith("source/") or not member(key, item.get("size_bytes")):
            continue
        pointer = prefix + key.replace("~", "~0").replace("/", "~1") + "/sha256"
        yield pointer, base / key[7:], item["size_bytes"]


def reconciled_members(src, obj):
    """Only match the Git bytes, never the superseded CRLF inventory digest."""
    if not isinstance(obj, dict):
        return
    base = src.parent
    if src.name == "POST_SEAL_GIT_OBJECT_RECONCILIATION.json":
        schema = "CAT_CAS_PHASE6B6_POST_SEAL_GIT_OBJECT_RECONCILIATION_V1"
    else:
        schema = "CAT_CAS_PHASE6B6_GIT_OBJECT_MISMATCH_DETECTION_V1"
        if base.parts[-2:] != ("local", "git_object_reconciliation"):
            return
        base = base.parent.parent
    rows = obj.get("mismatches")
    if (obj.get("schema_id") != schema or base.parent != WALL
            or not re.fullmatch(r"nonhardware_qualification_[a-f0-9]{8}_subject_[a-f0-9]{8}", base.name)
            or not isinstance(rows, list) or len(rows) != obj.get("mismatch_count")):
        return
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("difference_class") != "CRLF_WORKTREE_VS_LF_GIT_BLOB":
            continue
        name, size = row.get("relative_path"), row.get("git_blob_byte_size")
        if member(name, size):
            yield f"/mismatches/{i}/git_blob_sha256", base / name, size


def stream_members(base, row, prefix):
    """Translate only streams from the matching portable negative-test tree."""
    if not isinstance(row, dict) or base.name != "negative_tests" or base.parent.name != "results":
        return
    version = re.fullmatch(r"(?:final|superseded)_([0-9a-f]{8})_root", base.parent.parent.name)
    if not version:
        return
    home = f"/root/catcas_phase6b6_portable_{version[1]}/results/negative_tests/"
    for stream in ("stdout", "stderr"):
        path, size = row.get(stream + "_path"), row.get(stream + "_bytes")
        if not isinstance(path, str) or not path.startswith(home):
            continue
        tail = path[len(home):]
        if member(tail, size) and re.fullmatch(r"[^/]+/" + stream + r"\.(txt|json)", tail):
            yield prefix + "/" + stream + "_sha256", base / tail, size


def packet_members(src, obj):
    """Candidate paths for repeated hashes only. The graph verifies size and digest."""
    if src.is_relative_to(PMU):
        yield from pmu_members(src, obj)
        return
    if not src.is_relative_to(WALL):
        return
    if src.name in RECONCILIATIONS:
        yield from reconciled_members(src, obj)
        return
    base, prefix = src.parent, ""
    schema = obj.get("schema_id") if isinstance(obj, dict) else None
    if src.name == "result.json" and base.parent.name == "negative_tests":
        for ptr, target, size in stream_members(base.parent, obj, ""):
            if target.parent == base:
                yield ptr, target, size
        return
    if src.name == "negative_test_summary.json" and schema == "CAT_CAS_PHASE6B6_TARGET_NEGATIVE_TEST_SUMMARY_V1":
        for key in ("mutation_results", "option_results"):
            rows = obj.get(key)
            if isinstance(rows, list):
                for i, row in enumerate(rows):
                    yield from stream_members(base, row, f"/{key}/{i}")
        yield from stream_members(base, obj.get("mandatory_mode_only_0644_to_0600"), "/mandatory_mode_only_0644_to_0600")
        return
    if src.name == "FINAL_EVIDENCE_INVENTORY.json" and schema == "CAT_CAS_PHASE6B6_GATE_A_FINAL_EVIDENCE_INVENTORY_V1":
        rows, prefix = obj.get("files"), "/files"
    elif src.name == "FINAL_BINDINGS.json" and schema in (
            "CAT_CAS_PHASE6B6_GATE_A_TARGET_NONEXEC_ORCHESTRATION_V1",
            "CAT_CAS_PHASE6B6_GATE_A_TARGET_NONEXEC_ORCHESTRATION_V2"):
        rows, prefix = obj.get("target_evidence_inventory"), "/target_evidence_inventory"
        base = base / "copy_back/target_evidence"
    elif src.name == "TARGET_EVIDENCE_INVENTORY.json" and base.parts[-2:] == ("copy_back", "target_evidence"):
        rows = obj
    elif src.name == "superseded_root_inventory.json" and re.fullmatch(r"superseded_[0-9a-f]{8}_root", base.name):
        rows = obj
    else:
        return
    if isinstance(rows, list):
        for i, row in enumerate(rows):
            if isinstance(row, dict) and member(row.get("path"), row.get("size")):
                yield f"{prefix}/{i}/sha256", base / row["path"], row["size"]


def coordinates(data):
    obj = json.loads(data, object_pairs_hook=unique)
    if (not isinstance(obj, dict) or obj.get("schema_family") != "CAT_CAS_HOLO_GEOMETRY"
            or obj.get("schema_version") != "1.4.0"):
        raise ValueError("unsupported Compass record")
    # Same outer seal as CAT_CAS/_lib/holo_schema.py. Never interpret a state digest as a path.
    expected = obj.pop("object_digest", None)
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("object digest mismatch")
    return obj["geometry"]["coordinates"]


def sums(graph, src, data):
    """Only pair unambiguous SHA256SUMS entries with the named local cartridge."""
    members = {}
    for line, item in enumerate(data.splitlines(), 1):
        if not item.rstrip().endswith(b".holo"):
            continue
        m = re.fullmatch(rb"([0-9a-f]{64}) [ *]([^\\\x00]+\.holo)", item)
        if not m:
            graph.gap(src, line, "invalid holo manifest", "expected a local cartridge")
            return
        name = m[2].decode("utf-8", "replace")
        # Nested sessions are relative to this manifest. member rejects
        # absolute paths, empty components, traversal and Windows aliases.
        if not member(name, 0) or name in members or name.encode() != m[2]:
            graph.gap(src, line, "invalid holo manifest", "duplicate or unsafe name")
            return
        members[name] = (m[1].decode("ascii"), f"line {line}")
    for name, (sha, pointer) in members.items():
        graph.pins.setdefault((src, sha), []).append(pointer)
        graph.db.execute("INSERT INTO receipt_fields VALUES (?,?,?,NULL,?)",
                         (str(src), pointer, str(src.parent / name), pointer))


def record(graph, src, data):
    """Only allow canonical paths relative to the producer, including sibling inputs."""
    for header, kind in ((b"HFS4\x04\0\0\0", "HFS4"), (b"HFS5\0\0\0\0\x05\0\0\0", "HFS5")):
        if data.startswith(header):
            graph.gap(src, 0, "binary holo requires native audit", kind)
            return
    try:
        body = coordinates(data)
        if not isinstance(body, dict):
            return
        # A scalar digest identifies content only. Reuse the graph's unique-hash
        # resolver, including its ambiguity handling and incremental invalidation.
        for field in ("source", "parent", "origin"):
            value = body.get(field)
            if isinstance(value, str) and SHA.fullmatch(value):
                graph.pins.setdefault((src, value), []).append("/geometry/coordinates/" + field)
        for field in ("sources", "runtime", "source"):
            group = body.get(field, {})
            if field == "source" and not isinstance(group, dict):
                continue
            if not isinstance(group, dict):
                graph.gap(src, 0, "invalid holo input", field)
                continue
            for name, sha in group.items():
                # Some singular source objects describe a state instead of a file map.
                if field == "source" and not Path(name).suffix:
                    continue
                path = Path(name)
                base = src.parent
                parts = list(path.parts)
                while parts and parts[0] == ".." and base != LAB:
                    parts.pop(0)
                    base = base.parent
                dst = base.joinpath(*parts)
                if (not parts or path.is_absolute() or str(path) != name or ".." in parts
                        or "\x00" in name or "\\" in name or dst == src or not isinstance(sha, str)
                        or not SHA.fullmatch(sha)):
                    graph.gap(src, 0, "invalid holo input", field + "/" + name[:200])
                    continue
                graph.db.execute("INSERT INTO holo_pins VALUES(?,?,?,?)", (str(src), str(dst), field, sha))
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        graph.gap(src, 0, "invalid holo record", str(exc)[:120])


def registry(db, root):
    row = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (str(REGISTRY),)).fetchone()
    if not row:
        return {}
    path = root / REGISTRY
    if path.resolve() != path or not path.is_file():
        return {}
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row[0]:
        return {}
    obj = json.loads(data, object_pairs_hook=unique)
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k, []), list) for k in ("transfers", "history")):
        raise ValueError("invalid research transfer registry")
    seen = set()
    for card in obj.get("transfers", []):
        if (not isinstance(card, dict) or not isinstance(card.get("pins"), dict)
                or not all(isinstance(card.get(k), str) and card[k]
                           for k in ("id", "method", "finding", "limit", "topics"))
                or not re.fullmatch("[a-z0-9-]+", card["id"]) or card["id"] in seen
                or not {"report", "study"} <= card["pins"].keys()
                or not card.get("bindings") or not card.get("evidence")):
            raise ValueError("invalid transfer entry")
        seen.add(card["id"])
        paths(card)
    return obj


def paths(card):
    result = {}
    for key, pin in card["pins"].items():
        if (not isinstance(pin, dict) or not isinstance(pin.get("path"), str)
                or not isinstance(pin.get("sha256"), str) or not SHA.fullmatch(pin["sha256"])):
            raise ValueError("invalid transfer pin")
        path = LAB / pin["path"]
        if (not path.is_relative_to(LAB) or ".." in path.parts or "\x00" in pin["path"]
                or str(path.relative_to(LAB)) != pin["path"]):
            raise ValueError("invalid transfer input")
        result[key] = path
    return result


def current(card, valid):
    return all(valid(path, card["pins"][key]["sha256"]) for key, path in paths(card).items())


def bindings(card, root):
    """Check reviewed field-to-file mappings against the actual receipts and constants."""
    files = paths(card)
    maps = {}
    for role, field, target in card["bindings"]:
        src = files[role]
        if role not in maps:
            path = root / src
            if path.resolve() != path or not path.is_file() or path.stat().st_size > MAX_BYTES:
                raise ValueError("unsafe transfer input")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != card["pins"][role]["sha256"]:
                raise ValueError("changed transfer input")
            if src.suffix == ".py":
                maps[role] = unique([(n.targets[0].id, n.value.value) for n in ast.parse(data).body
                                     if isinstance(n, ast.Assign) and len(n.targets) == 1
                                     and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)])
            elif src.suffix == ".holo":
                maps[role] = coordinates(data)
            else:
                maps[role] = json.loads(data, object_pairs_hook=unique)
        if maps[role][field] != card["pins"][target]["sha256"]:
            raise ValueError("incorrect transfer binding")
        yield src, files[target], field


@lru_cache(maxsize=32)
def historical(git, revision, dst, sha):
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", revision):
        return False
    try:
        name = f"{revision}:{dst}"
        if int(git("cat-file", "-s", name)) > MAX_BYTES:
            return False
        blob = git("cat-file", "blob", name)
    except (ValueError, OSError, subprocess.CalledProcessError):
        return False
    return hashlib.sha256(blob).hexdigest() == sha


# This mechanism uses a single label for a group of queries in a pinned source.
# The graph records citations. _tools.cw08 separately checks them in Lean.
FRONTIER = COMPASS / "neon_compass_aids/catos/v4/frontier"
CW08 = FRONTIER / "cw08_oblivious_batched_b3_t4.mechanism.json"
CW08_PROOF = FRONTIER / "catos_v442_four_walls_p6_t5_and_cwall_theorems.lean"
CW08_ID = "proof_cw08_oblivious_batched_b3_t4_and_deg4_ceiling"
CW08_PINS = {
    CW08: "a1acbea5d305fbfaf49a722ec3d0b5362c83faa495a5d7a80704387cf5c9923a",
    CW08_PROOF: "b13affa80edb0ebc59010890ea554949f5f1f1fce789f13f89ccf253f71c4e27",
}
CW08_NAMES = ("b3FixedTraj_exact", "oblivious_batched_b3_t4_restores",
              "oblivious_batched_b3_t4_basis_exact", "oblivious_batched_b3_t4_any_vector_exact",
              "four_corner_square_deg4_impossible", "four_corner_square_and4_impossible")


def compound_citation(graph):
    db = graph.db
    if not db.execute("SELECT 1 FROM files WHERE path=?", (str(CW08),)).fetchone():
        return
    db.execute("DELETE FROM gaps WHERE src=? AND reason='declaration unresolved' AND detail=?",
               (str(CW08), CW08_ID))
    for path, sha in CW08_PINS.items():
        if not db.execute("SELECT 1 FROM files WHERE tracked=1 AND path=? AND sha=?",
                          (str(path), sha)).fetchone():
            graph.gap(CW08, 0, "declaration unresolved", CW08_ID)
            return
    for name in CW08_NAMES:
        graph.add(CW08, CW08_PROOF, "cites_theorem", "sha256", detail=name)


def link(graph, root, git):
    compound_citation(graph)
    db = graph.db
    db.execute("DELETE FROM holo_history")
    errors = (ValueError, KeyError, TypeError, AttributeError, SyntaxError, OSError, RecursionError)
    history = {}
    try:
        records = registry(db, root)
        for item in records.get("history", []):
            history[str(LAB / item["record"]), str(LAB / item["path"]), item["sha256"],
                    item["record_sha256"]] = item["revision"]
    except errors as exc:
        records = {}
        history.clear()
        graph.gap(REGISTRY, 0, "invalid research registry", str(exc)[:120])
    for src, dst, field, expected, actual, record_sha in db.execute("""
        SELECT h.src,h.dst,h.field,h.sha,d.sha,s.sha FROM holo_pins h
        JOIN files s ON s.path=h.src LEFT JOIN files d ON d.path=h.dst"""):
        if actual == expected:
            graph.add(src, dst, "holo_input", "sha256", detail=field)
            continue
        revision = history.get((src, dst, expected, record_sha))
        if isinstance(revision, str) and historical(git, revision, dst, expected):
            db.execute("INSERT OR IGNORE INTO holo_history VALUES(?,?,?,?)", (src, dst, revision, expected))
        else:
            graph.gap(src, 0, "holo pin drift", dst)

    def valid(path, sha):
        return db.execute("SELECT 1 FROM files WHERE path=? AND sha=? AND tracked=1", (str(path), sha)).fetchone()

    for card in records.get("transfers", []):
        try:
            if not current(card, valid):
                raise ValueError("transfer pins changed")
            files = paths(card)
            name = card["id"]
            edges = list(bindings(card, root))
            report = files["report"]
            evidence = [files[k] for k in card["evidence"]]
            graph.add(report, files["study"], "research_transfer", "sha256", detail=name)
            for dst in evidence:
                graph.add(report, dst, "transfer_evidence", "sha256", detail=name)
            for src, dst, field in edges:
                graph.add(src, dst, "transfer_input", "sha256", detail=f"{name}/{field}")
        except errors as exc:
            graph.gap(REGISTRY, 0, "unverified transfer", str(exc)[:120])

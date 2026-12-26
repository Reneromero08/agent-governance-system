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
TRANSFER_KINDS.update({"historical_" + kind for kind in TRANSFER_KINDS})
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


# Only these sealed originals use role names, ordinal predictions and nested
# maps. The original SHA fields stay authoritative. Never search by basename.
EXPANDING = COMPASS / "self_expanding_compass"
SCHOOLS = {
    52: EXPANDING / "buying_only_what_matters",
    53: EXPANDING / "generating_challengers",
    54: EXPANDING / "learning_when_to_look",
    55: EXPANDING / "questioning_the_clock",
    56: EXPANDING / "combining_contradictions",
    57: EXPANDING / "generating_its_own_tests",
    58: EXPANDING / "learning_to_test_its_clock",
    59: EXPANDING / "learning_to_question_agreement",
    60: EXPANDING / "inventing_a_reference",
    61: EXPANDING / "learning_what_must_be_known",
    62: EXPANDING / "learning_to_invent_measurements",
    63: EXPANDING / "learning_to_choose_instruments",
    64: EXPANDING / "learning_to_question_the_instrument",
    65: EXPANDING / "learning_to_correct_the_reading",
    66: EXPANDING / "learning_which_change_to_make",
    67: EXPANDING / "learning_from_equivalent_worlds",
    68: EXPANDING / "learning_to_escape",
}
# The 32 reviewed predictions share a small projection per school. Their full
# canonical seals and every input can be rechecked with _tools.prediction_replay.
PREDICTION_INDEX = LAB / "_refactor/prediction_inputs.json"
PREDICTION_PIN = "91f9690881b49ac1de6b139ec4381b02c313b6a2b07f385a10d7a8a9938d348e"
PREDICTIONS = {SCHOOLS[n] / f"predict{n}_{i}.holo": str(n)
               for n in range(58, 62) for i in range(8)}


def prediction_catalog(root):
    path = root / PREDICTION_INDEX
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 256 * 1024:
        raise ValueError("Missing or redirected Compass prediction index")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PREDICTION_PIN:
        raise ValueError("Changed Compass prediction index")
    return json.loads(data, object_pairs_hook=unique)


def prediction_fields(node, trail=()):
    if isinstance(node, (dict, list)):
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for key, item in items:
            yield from prediction_fields(item, (*trail, str(key)))
    elif isinstance(node, str) and SHA.fullmatch(node):
        yield "/".join(trail), node
    else:
        raise ValueError("Invalid prediction input")


def prediction(graph, src, sha, catalog):
    if not catalog or catalog["files"].get(src.name) != sha:
        graph.gap(src, 0, "unverified prediction index" if not catalog else "prediction bytes changed")
        return False
    subset = catalog["inputs"][PREDICTIONS[src]]
    rows = [(str(src), str(LAB / catalog["targets"][pin]), field, pin)
            for field, pin in prediction_fields(subset)]
    graph.db.executemany("INSERT INTO holo_pins VALUES(?,?,?,?)", rows)
    return True


SOURCE_RECORDS = {
    SCHOOLS[52] / "audit52.holo": "d655e5ea75f2eeea7e1f447c0d0bf06a837fdd6f9d999e6af5e9020205ef1398",
    SCHOOLS[52] / "results52.holo": "f90e1198b277e6f4273030520df5cc1f7cad5dc514a4cbdda9c933785112f213",
    SCHOOLS[53] / "results53.holo": "7ac5f5206c46b30eb7fa092fe1e657ad2b20bfc6d12363e3bd999c66ebb9e58b",
    SCHOOLS[54] / "results54.holo": "567b4a1bdfa65dfd7551c74a4f7a2fa3fc689fbb907e12b69e18816a4ef7dec3",
    SCHOOLS[55] / "results55.holo": "f262d8089b6f002d38d8f19af64a767a45737ac696f592e3d23b3b00ddff7b4a",
    SCHOOLS[56] / "results56.holo": "5096004ea803113e596c9e804d3a5e94246c15ba03402affd28dbb9543540a29",
    SCHOOLS[57] / "results57.holo": "303c648b77b3b0ac2d587be93cedc313336f6bcaf356cf490c17af945b4d4aa1",
    SCHOOLS[58] / "results58.holo": "fbe276b900c213a10f528b299b734c9c0b176184f5900bfd9368b395884ab79b",
    SCHOOLS[59] / "results59.holo": "457ca419e2c724c51dde7bcd5b42a3970609eb1fc187eddad5879c571b8e7559",
    SCHOOLS[60] / "results60.holo": "ef483071cf6b332651e4da7bd1a3d0b0f01b2c03d37da13ebb8e010f12af6e38",
    SCHOOLS[61] / "fallback61.holo": "edbc77a031245478c72efd070110665bd7835d977e4e055bbed7289750dd57c5",
    SCHOOLS[61] / "results61.holo": "1bb74b9dd31915fd3d4fe5c78cf2e583b6c641896a92de3185f391a48b84f520",
    SCHOOLS[62] / "plans62.holo": "b9709b6e083f04b417146c1f82ca390468731cec46aa7da66424a142a693a370",
    SCHOOLS[64] / "results64.holo": "5afaeb6f1c6a6102d1d7f3542c0b453d94612a85f7ebbe58606304cb0c95872d",
    SCHOOLS[64] / "school64.holo": "ab84fea01d9bf224bcaf2cfa55122eae516da19de6bc7d1d913acb6b958c7870",
    SCHOOLS[65] / "results65.holo": "1fa308facafa3a3a191d245519995e12e4f883cf928b1bec50c92f6b2d6b554b",
    SCHOOLS[66] / "results66.holo": "bd301f43ec04f387ff5f4bf75ca4ed0639bbde4ba05d2feb7b0eda38d81699f1",
    SCHOOLS[66] / "school66.holo": "8652662f46c622288037dfa59724616e6d6578b37fb109e5f31a7caafddd7fa0",
    SCHOOLS[67] / "results67.holo": "f48c7c267404f39896e8a134e96814ff70942be2b2d348acdf3a4f7d884b0457",
    SCHOOLS[67] / "school67.holo": "8945d7b7646a494905880fecab3b578d17e5f97cb090cec7944179f0de14127e",
    SCHOOLS[68] / "school68.holo": "cb814eefe54e30bf091dc9f8204d21a33fab8d610db1740180256b31e33eae73",
}
GENERATORS = (
    (SCHOOLS[65] / "solver65.cpp", "3109a4b7abc8a0f096340784182c61ed9c18b35f58ee29b3a8b0d6c96a00d993"),
    (SCHOOLS[66] / "search66.py", "8f38eb8ad4c352b12b733dcfc2ba2fc41c9eb41446c891ebba6fc780456a95e6"),
    (SCHOOLS[66] / "origin66.py", "75d6a0bcebaa030ae724e5ebc8dd13ade88b60a926760f7ac9b6c68e756a3db5"),
    (SCHOOLS[67] / "search67.py", "68a843d9f29c87b53ae49dff7531fcc39a2a79abc94eecfe0218593d059baa00"),
    (SCHOOLS[68] / "fold68.py", "a0108832d8e567799a3c89ec8f37a69523090319c963e7804b64f7465596e936"),
)
GROUPS = {"parent": 61, "legacy": 62, "files": 62, "reuse": 63, "ancestor": 63,
          "source": 64, "src": 64, "frozen": 64, "current": 65, "old": 65, "hooks": 66,
          "local": 66, "grader": 67, "deps": 67}
WALL_BENCH = COMPASS / "neon_compass_aids/wall_followups/wall4_noisy_3xor_lpn_benchmark.py"
ROLES = {"history": SCHOOLS[61] / "oppose61.holo", "atlas": COMPASS / "studies/geometry/discovery_law/independent.py",
         "records": COMPASS / "studies/instruments/checking_the_instrument/records.jsonl",
         "triple": WALL_BENCH, "topology": WALL_BENCH, "result": SCHOOLS[65] / "results65.holo"}
GENERATED = {"derived": GENERATORS[1][0], "compiled_source": GENERATORS[3][0], "engine": GENERATORS[4][0]}


def school_inputs(src, values, trail=()):
    """Preserve every nested field, including repeated references in inherited records."""
    number = int(src.stem[-2:])
    if not trail and isinstance(values, list):
        for i, value in enumerate(values):
            yield src.parent / f"predict{number}_{i}.holo", f"sources/{i}", value
        return
    for key, value in values.items():
        if not member(key, 0) or "/" in key:
            raise ValueError("invalid source key")
        if isinstance(value, dict):
            yield from school_inputs(src, value, (*trail, key))
            continue
        field = "/".join(("sources", *trail, key))
        if key in GENERATED:
            yield GENERATED[key], "generated/" + field, value
            continue
        if key in ROLES:
            path = ROLES[key]
        elif key in ("prior", "parent"):
            parent = 66 if "training" in trail else number - 1
            path = SCHOOLS[parent] / f"reader{parent}.holo"
        else:
            group = trail[-1]
            if group == "here":
                school = 67 if "training" in trail else number
            elif group == "source" and number == 62:
                school = 62
            else:
                school = GROUPS[group]
            path = SCHOOLS[school] / key
        yield path, field, value


def generated_sources(db, root):
    """Rebuild three C++ byte sequences from pinned literal edits. No imports or compilation."""
    outputs = {}
    for path, pin in GENERATORS:
        source = root / path
        row = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (str(path),)).fetchone()
        if (not row or row[0] != pin or source.resolve() != source or not source.is_file()
                or source.stat().st_size > MAX_BYTES):
            break
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != pin:
            break
        if path.suffix == ".cpp":
            raw = data
            continue
        function, = (node for node in ast.parse(data).body
                     if isinstance(node, ast.FunctionDef) and node.name == "extension")
        if path.name == "origin66.py":
            # The intermediate adapter uses one literal replace instead of patch().
            a = ast.literal_eval(function.body[1].value)
            b = ast.literal_eval(function.body[-1].value.args[1])
            if raw.count(a) != 1:
                raise ValueError("choice anchor drift")
            raw = raw.replace(a, b)
            continue
        for node in function.body:
            if not isinstance(node, ast.Expr):
                continue
            call = node.value
            # The first stage checks solver65.cpp, already pinned above.
            if path == GENERATORS[1][0] and node is function.body[1]:
                continue
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "patch" and not call.keywords):
                raise ValueError("unexpected source operation")
            a, b = (ast.literal_eval(arg) for arg in call.args)
            if isinstance(a, str):
                a, b = a.encode(), b.encode()
            if raw.count(a) != 1:
                raise ValueError("source anchor drift")
            raw = raw.replace(a, b)
        outputs[str(path)] = hashlib.sha256(raw).hexdigest()
    return outputs


# This projection pins both ends of each reviewed nested input. A digest
# under another field may denote a state, a proof skeleton or a scalar.
INPUT_INDEX = LAB / "_refactor/compass_inputs.json"
INPUT_PIN = "92b123fd636a547570fadc13c9879c574bdbcde64481525ce217afc51f71575a"


def input_catalog(root):
    path = root / INPUT_INDEX
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 256 * 1024:
        raise ValueError("Missing or redirected Compass input index")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != INPUT_PIN:
        raise ValueError("Changed Compass input index")
    return json.loads(data, object_pairs_hook=unique)


def input_fields(node, trail="inputs"):
    if isinstance(node, (dict, list)):
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for key, item in items:
            token = str(key).replace("~", "~0").replace("/", "~1")
            yield from input_fields(item, trail + "/" + token)
    elif isinstance(node, str) and SHA.fullmatch(node):
        yield trail, node


def reviewed_inputs(graph, src, body, sha, index):
    want = index["files"].get(str(src.relative_to(COMPASS)))
    if not want:
        return
    if sha != want:
        graph.gap(src, 0, "reviewed input record changed")
        return
    rows = []
    for field, pin in input_fields(body["inputs"]):
        if pin in index["skeletons"]:
            # The file SHA belongs to the Lean source. The lock has a
            # different digest, replayed by _tools.compass_input_replay.
            dest, raw = index["skeletons"][pin]
            field = "skeleton/" + field
        elif pin in index["history"]:
            dest, raw = index["history"][pin], pin
        elif pin in index["targets"]:
            dest, raw = index["targets"][pin], pin
        else:
            graph.gap(src, 0, "unresolved Compass input", field)
            continue
        rows.append((str(src), str(LAB / dest), field, raw))
    graph.db.executemany("INSERT INTO holo_pins VALUES(?,?,?,?)", rows)


def record(graph, src, data, *, index=None, sha=None):
    """Only allow canonical paths relative to the producer, including sibling inputs."""
    for header, kind in ((b"HFS4\x04\0\0\0", "HFS4"), (b"HFS5\0\0\0\0\x05\0\0\0", "HFS5")):
        if data.startswith(header):
            graph.gap(src, 0, "binary holo requires native audit", kind)
            return
    try:
        body = coordinates(data)
        if not isinstance(body, dict):
            return
        if index:
            reviewed_inputs(graph, src, body, sha, index)
        # A scalar digest identifies content only. Reuse the graph's unique-hash
        # resolver, including its ambiguity handling and incremental invalidation.
        for field in ("source", "parent", "origin"):
            value = body.get(field)
            if isinstance(value, str) and SHA.fullmatch(value):
                graph.pins.setdefault((src, value), []).append("/geometry/coordinates/" + field)
        for field in ("sources", "runtime", "source"):
            group = body.get(field, {})
            if field == "sources" and src in SOURCE_RECORDS:
                if hashlib.sha256(data).hexdigest() != SOURCE_RECORDS[src]:
                    graph.gap(src, 0, "invalid holo input", "reviewed source record changed")
                    continue
                pins = list(school_inputs(src, group))
                if not pins or any(not isinstance(h, str) or not SHA.fullmatch(h) for _, _, h in pins):
                    raise ValueError("invalid school source")
                graph.db.executemany("INSERT INTO holo_pins VALUES(?,?,?,?)",
                                     ((str(src), str(dst), ptr, h) for dst, ptr, h in pins))
                continue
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


def transfer_name(card):
    return card["id"] + ("/" + card["snapshot"]["revision"] if "snapshot" in card else "")


def transfer_valid(card, valid, git):
    """Keep current() strict. Only a reviewed, dual-pinned migration can use history."""
    if "snapshot" not in card:
        return current(card, valid)
    snapshot = card["snapshot"]
    files = paths(card)
    if not isinstance(snapshot, dict) or set(snapshot) != {"revision", "successor", "replacements"}:
        return False
    pair = snapshot["revision"], snapshot["successor"]
    if pair[0] == pair[1] or any(not isinstance(r, str) or not re.fullmatch("[0-9a-f]{40}", r) for r in pair):
        return False
    changes = snapshot["replacements"]
    # Binding sources (receipts, wiring constants) must remain contemporaneous.
    if (not isinstance(changes, dict) or set(changes) != {"study", "original"}
            or not changes.keys() <= files.keys() or any(b[0] in changes for b in card["bindings"])):
        return False
    for role, path in files.items():
        original = card["pins"][role]["sha256"]
        if role not in changes:
            if not valid(path, original):
                return False
            continue
        replacement = changes[role]
        if (not isinstance(replacement, str) or not SHA.fullmatch(replacement)
                or original == replacement or not valid(path, replacement)
                or not historical(git, pair[0], path, original)
                or not historical(git, pair[1], path, replacement)):
            return False
    return True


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
    generated = None
    for src, dst, field, expected, actual, record_sha, tracked in db.execute("""
        SELECT h.src,h.dst,h.field,h.sha,d.sha,s.sha,d.tracked FROM holo_pins h
        JOIN files s ON s.path=h.src LEFT JOIN files d ON d.path=h.dst"""):
        if field.startswith("generated/"):
            if generated is None:
                try:
                    generated = generated_sources(db, root)
                except errors:
                    generated = {}
            if generated.get(dst) == expected and SOURCE_RECORDS.get(Path(src)) == record_sha:
                graph.add(src, dst, "holo_generated", "sha256", detail=field)
            else:
                graph.gap(src, 0, "holo pin drift", field)
            continue
        if actual == expected and tracked:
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
            if not transfer_valid(card, valid, git):
                raise ValueError("transfer pins changed")
            files = paths(card)
            name = transfer_name(card)
            prefix = "historical_" if "snapshot" in card else ""
            edges = list(bindings(card, root))
            report = files["report"]
            evidence = [files[k] for k in card["evidence"]]
            graph.add(report, files["study"], prefix + "research_transfer", "sha256", detail=name)
            for dst in evidence:
                graph.add(report, dst, prefix + "transfer_evidence", "sha256", detail=name)
            for src, dst, field in edges:
                graph.add(src, dst, prefix + "transfer_input", "sha256", detail=f"{name}/{field}")
        except errors as exc:
            graph.gap(REGISTRY, 0, "unverified transfer", str(exc)[:120])

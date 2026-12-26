"""On-demand Compass replay coverage and reverse dependency queries.

Run under THOUGHT/LAB. Never execute experiments, regenerate evidence or
refresh a baseline during an audit. All CLI paths are Lab-relative.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

if __package__:
    from . import repo_graph as graph, local_paths
else:
    import repo_graph as graph, local_paths


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CAT_CAS._lib.compass_paths import physical, recorded

LAB = graph.LAB
COMPASS = Path("CAT_CAS/active/birth_of_a_compass")
BANDS = COMPASS / "automorphic_instruments"
MANIFESTS = Path(__file__).with_name("replay_manifests")
CODE = {"imports", "loads", "invokes"}
GENERATION_CHECK = Path("CAT_CAS/tools/check_compass_generation.py")


@dataclass(frozen=True)
class Case:
    entry: Path
    revision: str
    records: tuple
    checks: tuple
    support: tuple = ()
    # A later implementation can trigger parity checks without being
    # misrepresented as part of the historical evidence.
    alternative: Path | None = None
    # Some Lean verifiers never import the numerical driver. Both closures
    # matter when selecting checks or detecting a changed replay dependency.
    drivers: tuple = ()


def proof_case(name, revision, drivers, checks, records=(), *, result="results.json"):
    return Case(
        COMPASS / name / "verify.py", revision,
        ("verification.json", result, *records),
        (*checks, "python3 -B verify.py --check",
         f"(cd ../../../.. && python3 -B -m CAT_CAS.tools.audit_compass_proofs {name})"),
        ("README.md", "../../../_lib/lean/lean-toolchain"),
        alternative=Path("CAT_CAS/tools/audit_compass_proofs.py"), drivers=drivers)


# Result-producing commits. Checks are reviewed commands, relative to the
# experiment directory. These are printed only, never passed to a shell.
CASES = {
    "blind_refinement": proof_case(
        "blind_refinement", "1aff795db611adeb310620be35799f7744d33cbc",
        ("experiment.py", "apparatus_test.py", "challenge.py", "audit.py", "sweep.py",
         "verify_sweep.py", "pulse_test.py", "verify_pulse.py", "reuse.py", "test_blind.py"),
        ("python3 -B experiment.py --check", "python3 -B apparatus_test.py --check",
         "python3 -B challenge.py --check", "python3 -B audit.py --check",
         "python3 -B sweep.py --check", "python3 -B verify_sweep.py --check",
         "python3 -B pulse_test.py --check", "python3 -B verify_pulse.py --check",
         "python3 -B reuse.py --check", "python3 -B test_blind.py -v"),
        ("reuse.json", "sweep_verification.json", "pulse_verification.json")),
    "calibration_drift": proof_case(
        "calibration_drift", "aef0629903f637293eee7d934608fc4ec57ad9b5",
        ("experiment.py", "certify.py", "stream.py", "speed.py", "test_drift.py"),
        ("python3 -B experiment.py --check", "python3 -B certify.py --check",
         "python3 -B stream.py --check", "python3 -B speed.py --check",
         "python3 -B test_drift.py -v"), ("speed.json",)),
    "moving_reference": proof_case(
        "moving_reference", "eb422218748c92034690cea03928167b9ed5925e",
        ("experiment.py", "swaps.py", "vote_trials.py", "boundary.py", "test_reference.py"),
        ("python3 -B experiment.py --check", "python3 -B swaps.py --check",
         "python3 -B vote_trials.py --check", "python3 -B boundary.py --check",
         "python3 -B test_reference.py -v"), result="boundary.json"),
    "commitment_distance": Case(
        COMPASS / "commitment_distance/verify.py",
        "993fa12c0cec8d783f4600f9d5316923de1e501d",
        ("evidence_search.json", "evidence_lead.json"),
        ("python3 -B -m unittest -v test_distance", "python3 -B transfer.py --check",
         "python3 -B verify.py", "python3 -B ../../../../FORMALGEN/cli.py audit . --strict",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.audit_compass_distance)"),
        ("test_distance.py", "distance_search.mechanism.json", "distance_lead.mechanism.json",
         "README.md", "diagnose.py", "diagnosis.json", "plot_distance.py", "distance.png",
         "../../../../FORMALGEN/cli.py", "../../../_lib/lean/lean-toolchain"),
        alternative=Path("CAT_CAS/tools/audit_compass_distance.py"), drivers=("transfer.py",)),
    "radical_readout": proof_case(
        "radical_readout", "cb76c808a7dd44220ece9738aa3d1cf8a4b14e6f",
        ("radical.py",), ("python3 -B radical.py --check",)),
    "selective_resolution": proof_case(
        "selective_resolution", "158c08e31916a20be5e994ae10d64a6352c8f021",
        ("run.py", "faults.py", "test_resolution.py"),
        ("python3 -B test_resolution.py -v", "python3 -B faults.py --check",
         'python3 -B run.py --check --table "${TMPDIR:?managed Scratch required}/s16.txt"'),
        ("faults.json",)),
    "coherent_substitution": Case(
        COMPASS / "coherent_substitution/experiment.py",
        "098f898ed290309cf67da5cbd3b0109a700aa019",
        ("results.json", "followup.json"),
        ("python3 -B experiment.py --check", "python3 -B followup.py --check",
         "python3 -B test_coherence.py -v"),
        ("README.md",), drivers=("followup.py", "test_coherence.py")),
    "intervention_calibration": proof_case(
        "intervention_calibration", "f13b9233d559c363f96530545beb59dddf928029",
        ("experiment.py", "walk_test.py", "test_calibration.py"),
        ("python3 -B experiment.py --check", "python3 -B walk_test.py --check",
         "python3 -B test_calibration.py -v"), ("walk.json",)),
    "shared_world": proof_case(
        "shared_world", "39e2481154fa7aebedb6bbf51468e0866733c043",
        ("experiment.py", "test_shared.py"),
        ("python3 -B experiment.py --check", "python3 -B test_shared.py -v")),
    "new_measurements": proof_case(
        "new_measurements", "c48b8c6c45aa497d924e6783617fe482090b077d",
        ("experiment.py", "test_measurement.py"),
        ("python3 -B experiment.py --check", "python3 -B test_measurement.py -v")),
    "spectral_150_160": Case(
        BANDS / "spectral_150_160/transfer_check.py",
        "60adbe7b34afdf1e6867453c86bcfcbc8f389d9a",
        ("results.json",),
        ("python3 -B transfer_check.py match --check",
         "python3 -B transfer_check.py score --check", "python3 -B ambiguity.py --check"),
        ("ambiguity.py", "ambiguity.json")),
    "spectral_160_170": Case(
        BANDS / "spectral_160_170/evaluate_band.py",
        "f95063631f2306fb5b77c127f13196834c7ac4db",
        ("results.json",),
        ("python3 -B test_validation.py", "python3 -B evaluate_band.py match --check",
         "python3 -B evaluate_band.py score --check", "python3 -B independent.py"),
        ("test_validation.py", "independent.py")),
    "challenge_memory": Case(
        COMPASS / "challenge_memory/verify.py",
        "e385ff173d7b27058528a5486c065a1dc68bf63a",
        ("evidence_separation.json", "evidence_counterexample.json"),
        ("python3 -B -m unittest -v test_challenge", "python3 -B verify.py",
         "python3 -B ../../../../FORMALGEN/cli.py audit . --strict",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.audit_compass_queries challenge_memory)"),
        ("test_challenge.py", "challenge_separation.mechanism.json", "challenge_counterexample.mechanism.json",
         "README.md", "diagnosis.py", "diagnosis.json", "unanimity.py", "unanimity.json",
         "plot_challenge.py", "challenge.png", "../../../../FORMALGEN/cli.py", "../../../_lib/lean/lean-toolchain"),
        alternative=Path("CAT_CAS/tools/audit_compass_queries.py")),
    "timing_inquiry": Case(
        COMPASS / "timing_inquiry/verify.py",
        "5a18eea58721a26f02e61703b23fdfae4d59fac9",
        ("evidence_choices.json", "evidence_boundary.json"),
        ("python3 -B -m unittest -v test_timing", "python3 -B verify.py",
         "python3 -B ../../../../FORMALGEN/cli.py audit . --strict",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.audit_compass_queries timing_inquiry)"),
        ("test_timing.py", "timing_choices.mechanism.json", "timing_boundary.mechanism.json",
         "README.md", "plot_timing.py", "timing.png", "sensitivity.py", "sensitivity.json",
         "../../../../FORMALGEN/cli.py", "../../../_lib/lean/lean-toolchain"),
        alternative=Path("CAT_CAS/tools/audit_compass_queries.py")),
    "rule_recall": Case(
        COMPASS / "rule_recall/verify.py",
        "050c51f441a1bc21466abca320a2b79b174ce2e2",
        ("evidence_activation.json", "evidence_ambiguity.json"),
        ("python3 -B -m unittest -v test_recall", "python3 -B verify.py",
         "python3 -B ../../../../FORMALGEN/cli.py audit . --strict",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.check_compass_generation rule_recall)",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.replay_rule_recall)"),
        ("test_recall.py", "recall_activation.mechanism.json", "recall_ambiguity.mechanism.json",
         "README.md", "plot_recall.py", "example.png", "timing.png", "diagnostic.py",
         "question_sites.json", "../../../../FORMALGEN/cli.py", "../../../_lib/lean/lean-toolchain"),
        alternative=Path("CAT_CAS/tools/replay_rule_recall.py")),
    "adaptive_memory": Case(
        COMPASS / "adaptive_memory/verify.py",
        "94ee537241c06878c1d43578b1c07857480a013d",
        ("evidence_reset.json", "evidence_rebuild.json"),
        ("python3 -B -m unittest -v test_memory", "python3 -B verify.py",
         "python3 -B ../../../../FORMALGEN/cli.py audit . --strict",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.replay_adaptive_memory)"),
        ("test_memory.py", "memory_reset.mechanism.json", "memory_rebuild.mechanism.json",
         "README.md", "plot_memory.py", "memory.png",
         "../../../../FORMALGEN/cli.py", "../../../_lib/lean/lean-toolchain"),
        alternative=Path("CAT_CAS/tools/replay_adaptive_memory.py")),
    "online_map": Case(
        COMPASS / "online_map/verify.py",
        "136297552e894b20743266954f551b1ea42451f3",
        ("evidence_blend.json", "evidence_weight.json"),
        ("python3 -B -m unittest -v test_online", "python3 -B verify.py",
         "python3 -B ../../../../FORMALGEN/cli.py audit . --strict",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.replay_online_map)"),
        ("test_online.py", "map_blend.mechanism.json", "map_weight.mechanism.json",
         "README.md", "plot_response.py", "switch_response.png",
         "../../../../FORMALGEN/cli.py", "../../../_lib/lean/lean-toolchain"),
        alternative=Path("CAT_CAS/tools/replay_online_map.py")),
    "partial_trust": Case(
        COMPASS / "partial_trust/trust.py",
        "4bfc93e7c1af6ff36a08c1f785afea82f8078f75",
        ("results.json",),
        ("python3 -B -m unittest -v test_trust", "python3 -B trust.py --check",
         "(cd ../../../.. && python3 -B -m CAT_CAS.tools.replay_partial_trust)"),
        ("test_trust.py", "diagnostic.py"),
        alternative=Path("CAT_CAS/tools/replay_partial_trust.py")),
    "strategy_audit": Case(
        COMPASS / "strategy_audit/verify.py",
        "557a52e5e2d077a431edbbe3b0d6c04bdfe8463c",
        ("evidence_gain.json", "evidence_exposure.json"),
        ("python3 -B -m unittest -v test_strategy test_paths", "python3 -B verify.py",
         "python3 -B ../../../../FORMALGEN/cli.py audit . --strict"),
        ("test_strategy.py", "test_paths.py", "Strategy.lean",
         "strategy_exposure.mechanism.json", "strategy_gain.mechanism.json",
         "../../../../FORMALGEN/cli.py", "../../../_lib/lean/lean-toolchain")),
}


def local(path):
    """Reject paths outside the Lab, including traversal via a symlink."""
    local_paths.local_path(graph.ROOT / LAB, physical(path), require_file=False)
    return recorded(path)


def closure(seeds, links):
    seen = set()
    todo = list(seeds)
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo.extend(links.get(path, ()))
    return seen


class Dependencies:
    def __init__(self):
        self.sha = {}
        self.code = defaultdict(set)
        self.records = defaultdict(set)
        self.reverse = defaultdict(set)
        self.gaps = defaultdict(set)
        self.instructions = defaultdict(list)

    def edge(self, src, dst, kind):
        if kind in CODE and dst.suffix == ".py":
            self.code[src].add(dst)
        elif kind == "hash_ref":
            self.records[src].add(dst)
        elif kind not in {"proof_source", "evidence_for", "cites_theorem"}:
            return
        self.reverse[dst].add(src)

    def coverage(self, entry, records, drivers=()):
        scripts = [entry, *drivers]
        if any(p.suffix != ".py" for p in scripts) or not records or any(p.suffix != ".json" for p in records):
            raise ValueError("Expected a Python entry point and one or more JSON records")
        scripts = closure(scripts, self.code)
        evidence = closure(records, self.records)
        missing = (scripts | evidence) - self.sha.keys()
        if missing:
            raise ValueError("Missing inputs: " + ", ".join(map(str, sorted(missing))))
        for path in sorted(scripts | evidence):
            if path in self.gaps:
                raise ValueError(f"{path}: {', '.join(sorted(self.gaps[path]))}")
        return scripts, evidence


def replay_commands(text):
    """Select simple documented checks, excluding writes and shell fragments."""
    for line in text.splitlines():
        command = line.strip()
        match = re.fullmatch(r"python3 -B (\w+\.py)(?: (?:match|score|evaluate))? --check", command)
        if match:
            yield match[1], command


def live(scope=COMPASS):
    """Build only the relevant part of the file graph, including live work."""
    names = graph.git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", str(LAB))
    # Immutable manifests and source-relative references use the original
    # study keys. Disk reads always select the unique current physical file.
    paths = {recorded(Path(os.fsdecode(name))) for name in names.split(b"\0") if name}
    pending = {p for p in paths if p.is_relative_to(LAB / scope)
               or p.is_relative_to(LAB / COMPASS)
               or p.is_relative_to(LAB / "CAT_CAS/tests")}
    pending.update(LAB / Path(os.path.normpath(case.entry.parent / name))
                   for case in CASES.values() for name in case.support)
    pending.update(LAB / case.alternative for case in CASES.values() if case.alternative)
    pending.add(LAB / GENERATION_CHECK)
    info = Dependencies()
    db = sqlite3.connect(":memory:")
    try:
        scanner = graph.Graph(db, paths, proof_path=physical)
        scanner.resolver = graph.impact.ScriptImports(
            scanner.python, graph.ROOT, read=lambda p: (graph.ROOT / physical(p)).read_bytes()
            if graph.regular(physical(p)) and (graph.ROOT / physical(p)).stat().st_size <= 4 * 1024 * 1024
            else b"")
        # Parse Python dependencies outside the experiment tree on demand.
        while pending:
            src = pending.pop()
            path = src.relative_to(LAB)
            if path in info.sha or src not in paths or not graph.regular(physical(src)):
                continue
            disk = graph.ROOT / physical(src)
            parse = path.suffix in {".py", ".json"} or path.name == "README.md"
            if parse and disk.stat().st_size <= 4 * 1024 * 1024:
                data = disk.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                if path.suffix == ".py":
                    scanner.code(src, data)
                    if is_verifier(path):
                        command = f"python3 -B {path.name} --check"
                        if f"REPRO: {command}".encode() in data.splitlines():
                            info.instructions[path].append(command)
                    pending.update(Path(d) for d, kind in db.execute(
                        "SELECT dst,kind FROM edges WHERE src=?", (str(src),)) if kind in CODE)
                elif path.suffix == ".json":
                    try:
                        scanner.records(src, data.decode("utf-8"))
                    except UnicodeDecodeError:
                        info.gaps[path].add("invalid JSON encoding")
                else:
                    for script, command in replay_commands(data.decode("utf-8", errors="replace")):
                        info.instructions[path.with_name(script)].append(command)
            else:
                sha = graph.digest(physical(src))
                if path.suffix in {".py", ".json"}:
                    info.gaps[path].add("metadata only over 4 MiB")
            info.sha[path] = sha
            db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(src), sha))
        scanner.link_pins()
        for src, dst, kind in db.execute("SELECT src,dst,kind FROM edges"):
            if Path(src).is_relative_to(LAB) and Path(dst).is_relative_to(LAB):
                info.edge(Path(src).relative_to(LAB), Path(dst).relative_to(LAB), kind)
        for src, reason in db.execute("SELECT src,reason FROM gaps"):
            if reason in {"parse", "json parse", "computed loader", "loader path absent"}:
                info.gaps[Path(src).relative_to(LAB)].add(reason)
    finally:
        db.close()
    return info


def snapshot(info, case):
    home = case.entry.parent
    roots = [home / name for name in case.records]
    scripts, evidence = info.coverage(case.entry, roots, [home / name for name in case.drivers])
    extras = {local(os.path.normpath(home / p)) for p in case.support}
    paths = scripts | evidence | extras
    absent = paths - info.sha.keys()
    if absent:
        raise ValueError("Missing support: " + ", ".join(map(str, sorted(absent))))

    def hashes(group):
        return {str(p): info.sha[p] for p in sorted(group)}

    return {
        "schema": "lab.replay.v1", "revision": case.revision, "entry": str(case.entry),
        "records": list(map(str, roots)), "recorded": hashes(scripts & evidence),
        "supplemental": hashes(scripts - evidence), "support": hashes(paths - scripts),
    }


def frozen_files(manifest):
    return {local(path): sha for section in graph.REPLAY_GROUPS for path, sha in manifest[section].items()}


def revision_blobs(revision, paths):
    """Read just the requested regular Lab blobs without scanning each entire tree."""
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision):
        raise ValueError("Expected a full Git revision")
    if not paths or any(p.is_absolute() or ".." in p.parts or not p.parts for p in paths):
        raise ValueError("Expected Lab-relative blob paths")
    raw = graph.git("--literal-pathspecs", "ls-tree", "-r", "-z", revision, "--",
                    *(str(LAB / p) for p in paths))
    blobs = {}
    for row in raw.split(b"\0"):
        if row:
            meta, path = row.split(b"\t", 1)
            mode, kind, oid = meta.split()
            if kind == b"blob" and mode in (b"100644", b"100755"):
                blobs[Path(os.fsdecode(path)).relative_to(LAB)] = oid.decode()
    return blobs


def blobs(oids):
    """Read Git blobs in order and verify batch framing, including repeated IDs."""
    if not oids:
        return
    raw = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(graph.ROOT), "cat-file", "--batch"],
        input="".join(oid + "\n" for oid in oids).encode())
    stream = io.BytesIO(raw)
    for oid in oids:
        header = stream.readline().split()
        if len(header) != 3 or header[:2] != [oid.encode(), b"blob"]:
            raise ValueError(f"Missing Git blob {oid}")
        size = int(header[2])
        data = stream.read(size)
        if len(data) != size or stream.read(1) != b"\n":
            raise ValueError(f"Incomplete Git blob {oid}")
        yield oid, data


def blob_hashes(oids):
    return {oid: hashlib.sha256(data).hexdigest() for oid, data in blobs(oids)}


def verify_history(case, manifest, cache):
    """Check the saved claim against its registered revision, independent of live drift."""
    home = case.entry.parent
    roots = [str(home / p) for p in case.records]
    if (manifest["schema"] != "lab.replay.v1" or manifest["revision"] != case.revision
            or manifest["entry"] != str(case.entry) or manifest["records"] != roots):
        raise ValueError("Manifest identity differs from the registered case")
    pins = {}
    for section in graph.REPLAY_GROUPS:
        for name, sha in manifest[section].items():
            path = Path(name)
            if (path.is_absolute() or ".." in path.parts or not path.parts or str(path) != name
                    or path in pins or not graph.SHA256.fullmatch(sha)):
                raise ValueError(f"Invalid or duplicate historical pin {name}")
            pins[path] = sha
    required = {case.entry, *(Path(r) for r in roots)}
    required.update(Path(os.path.normpath(home / p)) for p in (*case.drivers, *case.support))
    if required - pins.keys():
        raise ValueError("Missing registered pins: " + ", ".join(map(str, sorted(required - pins.keys()))))

    blobs = revision_blobs(case.revision, pins)
    cache.update(blob_hashes(sorted({blobs[p] for p in pins if p in blobs} - cache.keys())))
    failed = [str(p) for p, sha in pins.items() if p not in blobs or cache[blobs[p]] != sha]
    if failed:
        raise ValueError(f"Historical mismatch at {case.revision[:8]}: " + ", ".join(failed))
    return len(pins)


def verify_revision(manifest):
    """A proposed snapshot must match both the live files and original Git blobs."""
    files = frozen_files(manifest)
    blobs = revision_blobs(manifest["revision"], files)
    failed = []
    for path, sha in files.items():
        data = (graph.ROOT / LAB / physical(local(path))).read_bytes()
        oid = blobs.get(path, "")
        digest = hashlib.sha1 if len(oid) == 40 else hashlib.sha256
        if (digest(b"blob %d\0" % len(data) + data).hexdigest() != oid
                or hashlib.sha256(data).hexdigest() != sha):
            failed.append(str(path))
    if failed:
        raise ValueError(f"Files differ from {manifest['revision'][:8]}: " + ", ".join(failed))


def read_manifest(name):
    path = MANIFESTS / (name + ".json")
    if path.resolve() != path:
        raise ValueError(f"Redirected manifest: {name}")
    return json.loads(path.read_bytes())


_RECEIPT_FIELDS = {
    ("formalgen_certification", "lean_lock_sha256"),
    ("formalgen_certification", "mechanism_receipt_hash"),
    ("formalgen_certification", "upstream_receipt_hash"),
    ("receipt", "receipt_hash"),
    ("receipt", "parent_receipt_hash"),
    ("receipt", "metadata", "lean_lock_sha256"),
    ("receipt", "metadata", "mechanism_receipt_hash"),
}


def receipt_fields(before, after):
    """Report only substitutions of existing digests at reviewed JSON paths."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate evidence key")
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON constant {value}")

    def parse(raw):
        return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)

    old, new = parse(before), parse(after)
    changed = []
    substitutions = []
    for path in sorted(_RECEIPT_FIELDS):
        left, right = old, new
        for key in path[:-1]:
            left = left.get(key) if isinstance(left, dict) else None
            right = right.get(key) if isinstance(right, dict) else None
        if not isinstance(left, dict) or not isinstance(right, dict):
            continue
        key = path[-1]
        values = left.get(key), right.get(key)
        if values[0] != values[1] and all(isinstance(v, str) and graph.SHA256.fullmatch(v)
                                         for v in values):
            changed.append(".".join(path))
            substitutions.append((key, *values))
            left[key] = right[key]
    # Keep bools distinct from integers and preserve list order.
    if json.dumps(old, sort_keys=True, allow_nan=False) != json.dumps(new, sort_keys=True, allow_nan=False):
        return []
    # Also require exact bytes outside these substitutions. JSON parsing
    # alone can round distinct decimal measurements to the same float.
    for key, previous, replacement in substitutions:
        pattern = rb'("' + key.encode() + rb'"\s*:\s*")' + previous.encode() + rb'"'
        before = re.sub(pattern, lambda m: m[1] + replacement.encode() + b'"', before)
    return changed if before == after else []


def verified_receipt_fields(path, revision, expected, observed):
    """Return changed digest paths only for a byte-verified comparison."""
    if not graph.regular(LAB / physical(path)):
        raise ValueError("not a regular evidence file")
    oid = revision_blobs(revision, [path])[path]
    original = graph.git("cat-file", "blob", oid)
    current = (graph.ROOT / LAB / physical(path)).read_bytes()
    if (hashlib.sha256(original).hexdigest() != expected or
            hashlib.sha256(current).hexdigest() != observed):
        return None
    return receipt_fields(original, current)


def evidence_difference(path, revision, expected, observed):
    """Diagnostic only. Never turn a mismatch into a successful replay."""
    try:
        fields = verified_receipt_fields(path, revision, expected, observed)
        if fields is None:
            return "unverified comparison"
    except (KeyError, OSError, ValueError, RecursionError, subprocess.CalledProcessError):
        return "unclassified"
    if fields:
        return "receipt hashes only (" + ", ".join(fields) + ")"
    return "inspect evidence"


def changes(info, case, baseline, *, explain=False):
    """Compare saved paths first so lost imports cannot hide deleted files."""
    for path, sha in frozen_files(baseline).items():
        if path not in info.sha:
            yield f"missing: {path}"
        elif info.sha[path] != sha:
            if explain and path.suffix == ".json" and str(path) in baseline["records"]:
                reason = evidence_difference(path, case.revision, sha, info.sha[path])
                yield f"changed: {path} · {reason}"
            else:
                yield f"changed: {path}"
    current = snapshot(info, case)
    for group in graph.REPLAY_GROUPS:
        for p in sorted(set(current[group]) - set(baseline[group])):
            yield f"new {group}: {p}"
        for p in sorted(set(baseline[group]) - set(current[group])):
            yield f"left {group}: {p}"
    if current != baseline:
        yield "manifest differs from current coverage or case definition"


def audit(info, names, mode="both", details=False):
    """Keep the default strict while reporting historical and current evidence separately."""
    names = tuple(names)
    cache, drift = {}, Counter()
    history_ok = current_ok = pins = 0
    errors = (ValueError, OSError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError)
    for name in names:
        case = CASES[name]
        try:
            saved = read_manifest(name)
        except errors as exc:
            print(f"FAIL {name} · manifest · {exc}")
            continue
        if mode != "current":
            try:
                pins += verify_history(case, saved, cache)
            except errors as exc:
                print(f"FAIL {name} · history · {exc}")
            else:
                history_ok += 1
                if details:
                    print(f"OK {name} · history @{case.revision[:8]}")
        if mode != "history":
            problems = []
            try:
                problems.extend(changes(info, case, saved, explain=True))
            except errors as exc:
                problems.append(str(exc))
            if problems:
                drift.update(problems)
                if details:
                    print(f"DIFF {name} · current")
                    for problem in problems:
                        print("  " + problem)
            else:
                current_ok += 1
                if details:
                    print(f"OK {name} · current")
    if mode != "current":
        print(f"History {history_ok}/{len(names)} manifests match Git · {pins} pins verified")
    if mode != "history":
        print(f"Current {current_ok}/{len(names)} manifests match live files and coverage")
        if not details:
            for problem, count in drift.most_common():
                print(f"  {count} × {problem}")
    return ((mode == "current" or history_ok == len(names))
            and (mode == "history" or current_ok == len(names)))


def is_verifier(path):
    return re.fullmatch(r"verify(?:_\w+)?\.py", path.name) is not None


def is_check(path):
    return path.suffix == ".py" and (is_verifier(path) or path.name.startswith("test_")
                                     or path.stem.endswith("_test"))


def effects(info, targets, saved, scope=COMPASS):
    """Select every downstream group, including lost edges from saved replays."""
    affected = closure(targets, info.reverse)
    by_dir = defaultdict(list)
    for path in sorted(affected):
        if path.is_relative_to(scope) or path.is_relative_to(COMPASS) or is_check(path):
            by_dir[path.parent].append(path)
    plans = {}
    # A single generator check spans multiple acquisitions, including Prior
    # Revision which has no individual replay manifest. Keep the historical
    # commands and file closures independent of this newer implementation.
    if GENERATION_CHECK in affected:
        plans[GENERATION_CHECK.parent] = (
            None, ("(cd ../.. && python3 -B -m CAT_CAS.tools.check_compass_generation)",))
        by_dir.setdefault(GENERATION_CHECK.parent, [])
    for name, manifest in saved.items():
        case = CASES[name]
        hits = affected.intersection(frozen_files(manifest))
        if hits or case.entry in affected or case.alternative in affected:
            plans[case.entry.parent] = (name, case.checks)
            by_dir.setdefault(case.entry.parent, [])  # Include deleted inputs outside Compass.
    groups = []
    for folder, files in sorted(by_dir.items()):
        name, commands = plans.get(folder, (None, ()))
        if not commands:
            # An upstream edit can affect only the saved result in a newer
            # experiment. Offer its documented local checks without treating
            # every script named by the receipt as an affected file.
            local_scripts = {p for record in files for p in info.records.get(record, ())
                             if p.parent == folder and p.suffix == ".py"}
            candidates = [*files, *sorted(local_scripts)]
            commands = list(dict.fromkeys(c for p in candidates for c in info.instructions.get(p, ())))
        groups.append(dict(directory=str(folder), case=name, affected=[p.name for p in files],
                           tests=[p.name for p in files if is_check(p)], commands=list(commands)))
    return groups


def report(groups):
    print(f"{len(groups)} affected directories. Static leads only. No tests executed.")
    print(f"./ is relative to {COMPASS}. Run checks from each listed directory.")
    for group in groups:
        root = Path(group["directory"])
        short = "./" + str(root.relative_to(COMPASS)) if root.is_relative_to(COMPASS) else str(root)
        checks = ", ".join(group["tests"])
        count = len(group["affected"])
        reason = f"{count} affected" if count else "replay comparison"
        print(f"{short} ({reason})" + (f"  {checks}" if checks else ""))
        for cmd in group["commands"]:
            print("    " + cmd)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("audit", help="verify saved coverage and Git revisions")
    check.add_argument("case", nargs="?", choices=CASES)
    check.add_argument("--mode", choices=("history", "current", "both"), default="both",
                       help="compare with original Git blobs, the live checkout, or both (default)")
    check.add_argument("--details", action="store_true", help="show individual case outcomes and differences")
    emit = commands.add_parser("snapshot", help="print a Git-verified manifest to stdout for review")
    emit.add_argument("case", choices=CASES)
    plan = commands.add_parser("impact", help="find affected Compass experiments and checks")
    plan.add_argument("files", nargs="+")
    plan.add_argument("--json", action="store_true")
    inspect = commands.add_parser("inspect", help="compare a Compass entry with its JSON evidence")
    inspect.add_argument("entry")
    inspect.add_argument("records", nargs="+")
    for parser in (plan, inspect):
        parser.add_argument("--scope", help="also scan this Lab-relative directory, or . for all Lab")
    args = cli.parse_args(argv)
    try:
        if args.command == "audit":
            info = None if args.mode == "history" else live()
            return 0 if audit(info, [args.case] if args.case else CASES, args.mode, args.details) else 1
        scope = getattr(args, "scope", None) or COMPASS
        scope = Path(".") if scope == "." else local(scope)
        if not (graph.ROOT / LAB / physical(scope)).is_dir():
            raise ValueError(f"Unknown Lab directory: {scope}")
        info = live(scope)
        if args.command == "snapshot":
            data = snapshot(info, CASES[args.case])
            verify_revision(data)
            print(json.dumps(data, indent=2))
        elif args.command == "inspect":
            scripts, evidence = info.coverage(local(args.entry), list(map(local, args.records)))
            print(f"{len(scripts & evidence)}/{len(scripts)} Python files match linked evidence")
            for p in sorted(scripts - evidence):
                print(f"  absent from evidence: {p}")
            return int(bool(scripts - evidence))
        else:
            saved = {name: read_manifest(name) for name in CASES}
            known = set(info.sha)
            for baseline in saved.values():
                known.update(frozen_files(baseline))
            targets = set(map(local, args.files))
            if targets - known:
                raise ValueError("Outside scan or unknown: " + ", ".join(map(str, sorted(targets - known))))
            groups = effects(info, targets, saved, scope)
            if args.json:
                print(json.dumps(groups, indent=2))
            else:
                report(groups)
                for hint in graph.impact_hints(LAB / p for p in targets):
                    print(hint)
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())

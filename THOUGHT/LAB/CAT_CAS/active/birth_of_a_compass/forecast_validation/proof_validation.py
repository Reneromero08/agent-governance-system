"""Bind the geometric identities, class counts and measurement charges to Lean and FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from validation_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "Validation.lean": "a5122cc26ab559726ea3d9c087b7fda5d4a6fe2ad261238d7984671d0db50dab",
    "audit.json": "293e23a4d2e5a9558aa423663f10996f6caa6c0b3a66514e5b4500e609c47298",
    "teams.json": "edab6c042ba9945b5e7058ede29fe30406fa27ff93144ca14c4381ae3be35312",
    "packet_lock.json": "b772e58adbdc0b38c5dd6e927220d63d3dfc1c28f7d8ba4e21feede52435126b",
    "../repair_geometry/scores.json": "08dc6154303fae50a94b7ea21ab8ddc33d8ccb0702f4170f07235a02b323bbdc",
}
NAMES = ("gainIdentity orderedThreshold cubeBound oneError productOrder nested budget "
         "correctedMean phaseCancellation cycleEdges anchoredCounts classCount packetBits equalBudgets matchingCost judgments").split()


def concrete():
    yield f"""def row : List Int := {read("../repair_geometry/scores.json")["gram"][0]}"""
    codes = read("packet_lock.json")
    yield f"def patterns : Nat := {codes['words']}"
    yield f"def classes : Nat := {sum(codes['sizes'].values())}"
    yield f"def small : Nat := {codes['sizes']['22']}"
    yield f"def large : Nat := {codes['sizes']['44']}"
    teams = read("teams.json")
    ordered = [teams["scores"][key] for key in ("8", "16", "32")]
    yield f"def charges : List Nat := {[v['total_trials'] for v in ordered]}"
    yield f"def costs : List Nat := {[v['sensor_bits'] for v in ordered]}"
    yield f"def correct : Nat := {teams['correct']}"
    yield f"def trials : Nat := {ordered[-1]['events']}"
    stats = ordered[-1]["arms"]["shared"]["paired_equal"]
    for k in ("wins", "losses"):
        yield f"def {k} : Nat := {stats[k]}"


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'ValidationStudy\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        allow = {"propext", "Quot.sound"}
        if row[1] == "cubeBound":
            allow.add("Classical.choice")
        check(set(deps[row[1]]) <= allow, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["symmetries"] == 44, "Symmetry audit")
    path = HOME/"Validation.lean"
    source = path.read_text()
    check(all(source.count(t) == 1 for t in concrete()), "Table binding")
    check(not audit_lean_certificate(source), "FormalGen source audit")
    _, lock = extract_locked_skeleton(source)
    compiler = find_lean_binary()
    check(compiler, "Need Lean")
    version = subprocess.check_output([compiler, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Different compiler")
    direct = subprocess.run([compiler, str(path)], capture_output=True, text=True, timeout=90)
    check(direct.returncode == 0 and not direct.stderr, direct.stdout+direct.stderr)
    deps = dependencies(direct.stdout)
    if full:
        root = Path(os.environ["TMPDIR"]).resolve()
        fs = subprocess.check_output(["findmnt", "-T", root, "-no", "FSTYPE"], text=True).split()
        check(root.is_dir() and os.access(root, os.W_OK) and fs and
              not {"tmpfs", "ramfs"}.intersection(fs), "Writable managed disk Scratch required")
        tempfile.tempdir = str(root)
        cert = certify_lean_source(source, timeout_seconds=90)
        check(cert.passed and cert.status == "lean_kernel_verified", str(cert))
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Validation.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_validation.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

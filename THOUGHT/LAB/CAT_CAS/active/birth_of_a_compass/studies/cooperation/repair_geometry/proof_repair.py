"""Bind the phase witnesses, error bounds and measurement prices to Lean and FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from repair_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "audit.json": "3965489afc47640c5df608792f89245a41a75964f2bd5149659c5ac436f0c554",
    "geometry.json": "4870921fbc7082c7f082c2d459d3a48044077ac537b74511256a246b7da99573",
    "calibrated.json": "6e17e13eb5f08d7a0ae3ed9c71cff0700c1a04f2a0334634fbee237e1c77651b",
    "Repair.lean": "a7f891e5abfd526144dccef19dcc33cabd8c70247be73f18b44e4b6ab6a05446",
}
NAMES = ("commutes propagation everyEdge interval parameterCount isolating singleRecovery "
         "sumOnly erased firstStop sensorBounds cost missBounds coverage").split()


def concrete():
    data = read("geometry.json")
    for name, key in (("candidates", "maps_after"), ("input", "probe"), ("rank", "rank"),
                      ("dimension", "dimension"), ("vertices", "vertices")):
        yield f"def {name} : Nat := {data[key]}"
    cells = data["example"]["isolating_cells"]
    check([(i, v) for i, _, v in cells] == [(j, 1) for j in range(11)], "Wrong isolating signs")
    yield f"def outputs : List Nat := {[v for _, v, _ in cells]}"
    yield f"def balanced : List Int := {data['example']['balance']}"
    cal = read("calibrated.json")
    for name, key in (("calibration", "calibration"), ("single", "single"), ("six", "shared_six")):
        yield f"def {name} : Nat := {cal[key]}"
    for name, key in (("bad", "false"), ("missingPairs", "missing_pairs"),
                      ("missingTriple", "missing_triple")):
        yield f"def {name} : Nat := {cal['bound'][key]}"


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'RepairStudy\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["actions"] == 1254, "Intervention audit")
    path = HOME/"Repair.lean"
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Repair.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_repair.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

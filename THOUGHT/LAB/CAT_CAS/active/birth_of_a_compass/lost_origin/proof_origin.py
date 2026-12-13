"""Bind the cell census, stopping guarantees and partial forecasts to Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from fractions import Fraction

from origin_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "audit.json": "b3b04e16cebeb4b341c4d6d4d0ee31a5e612a519a6fb3d9d2b33be381414b03f",
    "minimum.json": "47ed3ae1a8d783bc6dcb95d8d793750b3b1bc56dcd048753c6fee86addb3bf42",
    "transfer.json": "f1e2d8316cfae2dfbb08bf1e9aeec4d78bbfc4ea76f432008b750ce96f333105",
    "partial_scores.json": "4c354100af1c73196f97d634f3193c6b0a8937599b564d134f22811f65d398ce",
    "Origin.lean": "0f0cf36f9830f5d542242e581bc6d177c3656f44f84a6114e80c7373f2d1a77f",
}
NAMES = "samePair allOldPlans garbling fourthCell anyThree changesJoint prefixBound twoGates forecastBounds survivingSignal".split()


def concrete():
    data = read("minimum.json")
    for key, label in (("same", "same"), ("distinct", "different"), ("broken", "free")):
        yield f"def {label} : List Nat := {data['pair'][key]}"
    row = data["cases"][1]
    yield f"def hidden : List Nat := {row['hidden_counts']}"
    q = Fraction(row["excess"])
    gain = read("transfer.json")
    counts = read("partial_scores.json")
    old, new = (counts[k]["C"]["answers"] for k in ("two", "three"))
    for name, v in (("deltaNum", q.numerator), ("deltaDen", q.denominator),
                    ("cntLo", gain["count"][0]), ("cntHi", gain["count"][1]),
                    ("arrLo", gain["arrangement"][0]), ("arrHi", gain["arrangement"][1]),
                    ("oldFull", old["R"]), ("newFull", new["R"]), ("newCount", new["C"])):
        yield f"def {name} : Nat := {v}"


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'OriginStudy\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["cases"] == 4224, "Path audit")
    path = HOME/"Origin.lean"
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Origin.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_origin.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

"""Check the anchored geometry and six-bit witnesses in Lean and FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from fractions import Fraction

from stride_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "audit.json": "32e557a8b1b444fb6361ee9414afe06067a15cbd78db02300f4714a29299e348",
    "population.json": "ff0f6eef9e53b205046bd1d95f150cffc1f0a67a64e077e816d6cfc50c0950d8",
    "translation.json": "b233b7d9b7d1ac4128f7a2592b4b5278dd2d88733a691dea6e39f2011c29c617",
    "Stride.lean": "b6d19e794e133da5cf27fc788cee1b2e52e34b0f8db6c20684285e90eaec8f78",
}
NAMES = ("fixedMid uniqueMid recoverSum cancelMid byTwo affineMid regularAction strideCells "
         "turnCells strideFive turnFive lowerDistinct counterexample heldOut").split()


def concrete():
    data = read("population.json")
    for key in ("stride", "turn"):
        hist = data[key]
        for j, label in enumerate(("Left", "Right")):
            yield f"def {key}{label} : List Nat := {hist['masses'][j]}"
            yield f"def {key}Den{label[0]} : Nat := {hist['totals'][j]}"
        delta = Fraction(hist["latent"])
        yield f"def {key}Diff : Nat := {delta.numerator}"
        yield f"def {key}Scale : Nat := {delta.denominator}"
    record = read("translation.json")
    for field, name in (("planned", "tests"), ("correct", "solved"), ("held_out", "translated")):
        yield f"def {name} : Nat := {record[field]}"


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'StrideStudy\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["pricing"]["actions"] == 475200, "Intervention audit")
    path = HOME/"Stride.lean"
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Stride.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_stride.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

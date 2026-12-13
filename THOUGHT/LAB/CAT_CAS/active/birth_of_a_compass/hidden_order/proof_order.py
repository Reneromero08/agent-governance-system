"""Bind the audited prices to the constructive lower bound and verify the lag identities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from fractions import Fraction

from order_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "audit.json": "7dd2b569881a9ab7f6bd04342c9bca3108293b6bf093bab707fb3e644ce3e777",
    "Order.lean": "3a7d4fe7098880e522bbe77e8b26874137173a1f92b6d3f75aa9bd1370a3d0fc",
}
NAMES = ("indistinguishable tripleContrast contrastCount sensorGap undoThree lagTwoParity fourLinks "
         "remaining blindEvenPerfect dominated menuBound distinctQuotes "
         "removeOne countDistinct minimumMessages").split()


def concrete():
    data = read("shapes.json")
    check(data["twice_returns"] == [22, 29, 35], "Price order")
    rows = []
    for profile in data["profiles"]:
        integers = [int(Fraction(v)*10**9) for v in profile["exact"]]
        check(integers == profile["floor_billionths"], "Rounding")
        rows.append("("+", ".join(map(str, integers))+")")
    return "def quotes : List Quote :=\n  ["+",\n   ".join(rows)+"]"


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'OrderStudy\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["profiles"] == 26, "Profile count")
    path = HOME/"Order.lean"
    source = path.read_text()
    check(source.count(concrete()) == 1, "Table binding")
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Order.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_order.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

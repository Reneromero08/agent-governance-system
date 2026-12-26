"""Verify the alarm inequality, invisible timestamps and intervention with direct Lean and FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from elapsed import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "audit.json": "f391a3aca02f7e50cc97a1a4df4ec743e813b883e9b84d0be34ebe0bf5dbd725",
    "laws.json": "d945d7f1d1771f3c83c08a89b514ee3c24ce154ee9cae3f065bbb5c1a87b364a",
    "Ticks.lean": "10c9281aed9ee3f5d1db67d2a257c75ce1bc4d7f2f88465fe5b18511d9726883",
}
NAMES = ("neighborMiss hitHigh hitLow price overhang sound rejection onePercent "
         "merged caseOne cannotDate likelihoodStep permute periodA aliasEvery aliasPrimitive differentIntervention").split()


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'Ticks\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["examples"]["single"]["gap"] == 29, "Gap index")
    alias = read("laws.json")["alias"]
    check(alias["single_numerators"] == [1618, 246] and alias["denominator"] == 8978,
          "Different odds")
    path = HOME/"Ticks.lean"
    source = path.read_text()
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Ticks.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_ticks.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

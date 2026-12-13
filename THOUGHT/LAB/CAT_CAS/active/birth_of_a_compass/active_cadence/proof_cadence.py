"""Verify passive bounds and decision certificates through FormalGen and direct Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from cert_tables import concrete
from cadence_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "audit.json": "b10e42f949f153bdf9457bbaceaf262339172827ca5a79132aa7e1b18cfd5886",
    "deadlines.json": "3cb6c4ed2c59a06bc56d1c7bf543b5ea5ff3f2e3f042d9fe515bdae6903b5680",
    "rule.json": "73df2777216413e56048cadb228804ebda58e0015dca948259ce3dfbb72f1da9",
    "cert_tables.py": "69b9f38e4e610fbfec7f171e16d0866df014ec94b8e5809bf66070943e447883",
    "Cadence.lean": "8a72d72646590b3ba3f2c17b51e02caa55f181ebf75d8d51981e312692f0e49f",
}
NAMES = ("price profitable passiveIdentity passiveBound breakEven anyMixture "
         "splitControl profitableGaps feedbackBoundary revisitExample").split()


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'Cadence\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["strict"]["must_even_first_histories"] == 132, "Revisit count")
    path = HOME/"Cadence.lean"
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Cadence.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_cadence.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

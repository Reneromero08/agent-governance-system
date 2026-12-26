"""Verify the finite probability arguments with direct Lean and a locked FormalGen certificate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from sensor import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "audit.json": "1fd5d7543d495799301c0014da972dcc6d993efb28b6282afa09b8160a52d338",
    "Trust.lean": "da21ec53ddf8e02f9e250b2f96b2e96dd1baa2a71b2fb1eaf8cf2e01e0bf054f",
}
NAMES = "flat erase lawValue discover conservation groups average bound risk five firstFailure common coherent".split()


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'Trust\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["levels"] == [read("summary.json")["cutoff"],
                                         read("heldout.json")["threshold"]], "Different levels")
    path = HOME/"Trust.lean"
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Trust.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_trust.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

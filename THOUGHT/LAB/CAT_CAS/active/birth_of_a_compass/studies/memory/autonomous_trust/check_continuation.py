"""Bind the twenty-prior challenge to independently executable Lean certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
import os
from pathlib import Path
import subprocess
import tempfile

import continuation
from trust_source import HOME, LAB, check, digest, read, seal, source_hashes
from proof_trust import (audit_lean_certificate, certify_lean_source,
                         extract_locked_skeleton, find_lean_binary)

LOCK = {
    "Continuation.lean": "ddb3d5f0b06e576f26b2dc9dad6ccddc19a1ac0cbdac9f0c516aee581806e435",
    "continuation.json": "4b072f764a5f9b85dcaafd9b3ade0da2eb971524716a225b3b6af3ddb8a2f372",
    "proofs.json": "669aaed218035f417a25d25303823f3276f7651ae7b0a92fe31b59a0c6060548",
}
NAMES = ("sameMass", "lateMoment", "lateProjection", "sensitivity")


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Witness or mode")
    continuation.run()
    path = HOME/"Continuation.lean"
    source = path.read_text()
    for bit, word in enumerate(("even", "odd")):
        values = [int(x*672*2**19) for x in continuation.parity(bit)]
        check(f"def {word} : List Nat := {values}\n" in source, "Parity values")
    check(not audit_lean_certificate(source), "Audit rejected continuation")
    _, locked = extract_locked_skeleton(source)
    compiler = find_lean_binary()
    version = subprocess.check_output([compiler, "--version"], text=True).strip()
    check(version == read("proofs.json")["version"], "Different compiler")
    direct = subprocess.run([compiler, str(path)], capture_output=True, text=True, timeout=120)
    expected = [f"'Continuation.{t}' does not depend on any axioms" for t in NAMES]
    check(direct.returncode == 0 and not direct.stderr and direct.stdout.splitlines() == expected,
          direct.stdout+direct.stderr)
    if full:
        root = Path(os.environ["TMPDIR"]).resolve()
        fs = subprocess.check_output(["findmnt", "-T", root, "-no", "FSTYPE"], text=True).split()
        check(root.is_dir() and os.access(root, os.W_OK) and fs and
              not {"tmpfs", "ramfs"}.intersection(fs), "Writable managed disk Scratch required")
        tempfile.tempdir = str(root)
        cert = certify_lean_source(source, timeout_seconds=120)
        check(cert.passed and cert.status == "lean_kernel_verified", str(cert)[:900])
        check((cert.lock_sha256, cert.certificate_sha256) == (locked, LOCK[path.name]),
              "Continuation lock mismatch")
        check(cert.compiler_output.splitlines() == expected, "Compiler disagreement")
    out = dict(hashes=source_hashes(HOME, [*LOCK, "check_continuation.py"]), version=version,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               dependencies={k: [] for k in NAMES}, lock=locked,
               generation="FormalGen kernel verification and direct Lean")
    seal("certified.json", out, write)
    print("Verified continuation", digest("certified.json"), flush=True)


if __name__ == "__main__":
    run()

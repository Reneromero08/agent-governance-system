"""Bind the exact tables and verify the noise, phase and message certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from fractions import Fraction

from link_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "boundary.json": "670f389934d4770b4d99f09d838d7fe316a09f0d8ef665aa7dab24424d6b671e",
    "messages.json": "55d5b5d39109eadbc7f07ef9d5deca71dbb5089c41697c95ca8e505e35a5a3c3",
    "Link.lean": "c7ffde156ae637d602fd6360b18577371a7b235f03520a463bb30e7cc9d702b0",
}
NAMES = ("blind directMaximum opposite split uniqueFirst mixture boundary "
         "cutoff rarerFirst distinctQuotes removeOne countDistinct minimumJoint minimumHidden").split()


def table(items):
    return "["+",\n   ".join("("+", ".join(map(str, r))+")" for r in items)+"]"


def concrete():
    data = read("boundary.json")
    q = Fraction(data["cutoff"])
    yield "def num : Int := "+str(q.numerator)+"\ndef den : Int := "+str(q.denominator)
    yield "def endpoints : List Row :=\n  "+table(data["pairs"])
    starts = data["example_starts"]
    yield "def starts : List (Nat \u00d7 Int) :=\n  "+table(starts)
    yield "def winner : Int := "+str(dict(starts)[88])
    witness = []
    for item in read("messages.json")["codes"]:
        v = [int(Fraction(item["exact"][i])*10**9) for i in (0, 1, 2, 4)]
        check(item["witness"] == v, "Quote rounding")
        witness.append(v)
    yield "def quotes : List Quote :=\n  "+table(witness)
    new = list(dict.fromkeys(v[3] for v in witness))
    yield "def hidden : List Nat :=\n  ["+", ".join(map(str, new))+"]"


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'LinkStudy\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("messages.json")["messages"] == [26, 19, 36], "Message count")
    path = HOME/"Link.lean"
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Link.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_link.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

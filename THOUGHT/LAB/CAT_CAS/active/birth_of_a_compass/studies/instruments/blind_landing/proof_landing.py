"""Bind measured bounds and check comparison, stopping and one-use claims.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from fractions import Fraction

from landing_source import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

from use_landing import COEFS

LOCK = {
    "audit.json": "907c225909a29519f68003c3a20b62e8dfb292ddf65947129ab42013997d5642",
    "earliest.json": "4f3b62df92d7d1fca96b1294279e66aae1c9cc84122563930422752b14277557",
    "stopping.json": "e8b69bd79d5ac68df525360d8530cb800978e4f721fd13288411cb230f7bd301",
    "population.json": "a952b8220cff050cb067586a52c1e78feedfdd7e280a2ba23e5909cba590e644",
    "Landing.lean": "c8be34f9fe37ffc4a80738faaa087b1827b7845e36523737ab4572916334ed32",
}
NAMES = ("fixedWorks fixedLower adaptiveWorks adaptiveLower sameMargins "
         "positivePrefix initialBounds pricingMonotone stop oneUsePrices declineSingle").split()


def table(items):
    return "["+",\n   ".join("("+", ".join(map(str, r))+")" for r in items)+"]"


def item(v, k):
    q = Fraction(v)
    a, c, _ = COEFS[k]
    return [q.numerator, q.denominator, -a, c]


def concrete():
    p = read("population.json")["motion"]["panel"]
    yield "def panel : List Question :=\n  "+table(p)
    e = read("earliest.json")
    upper = [item(v, k) for k, v in enumerate(e["upper"])]
    yield "def limits : List Price :=\n  "+table(upper)
    yield "def triple : List Price :=\n  "+table([item(e["witness"], 3)])
    one = read("stopping.json")["single"]
    for name, k in (("matching", "matching"), ("blockFee", "block"), ("ceiling", "top")):
        yield "def "+name+" : Int := "+str(one[k])


def dependencies(output):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch(r"'LandingStudy\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(read("audit.json")["actions"] == 22*11*2048, "Action table")
    path = HOME/"Landing.lean"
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Landing.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_landing.py"]), version=version,
               lock=lock, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

"""Bind the finite table to the case and verify every named Lean statement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
"""
from collections import Counter
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from family_maps import (ADJ, HOME, LAB, check, digest, read, seal, source_hashes, universe)

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "separation.json": "a3aa1e31cd24827b98d2d039c07dd79e47a4a0a014d376ee787557f1d97c1690",
    "Calibration.lean": "5b02a194c4ea623ba51284fdf19df75d50ff15b58365c68420240b82df7097cf",
}
NAMES = "invariant sound refuse passive repeated twoBad cardLaw census fork strict different".split()


def bind(source):
    rec = read("separation.json")
    data = rec["selected"]
    check((data["probe"], data["responses"]) == (7, [3, 11]), "Different fork")
    table, corners = universe()
    miss = sum((~ADJ[table[:, i], table[:, j]]).astype(np.int32) for i, j in data["shared"])
    rows = Counter()
    for i in np.flatnonzero(miss <= 1):
        d = table[i]
        a, b = (str(bool(ADJ[d[7], d[j]])).lower() for j in (3, 11))
        rows[(int(corners[i]), int(d[0]), int(miss[i]), a, b)] += 1
    values = [", ".join(map(str, (*key, n))) for key, n in sorted(rows.items())]
    block = source.split("def data : List Row := [", 1)[1].split("]", 1)[0]
    check(re.findall(r"\u27e8([^\n]+?)\u27e9", block) == values, "Mismatched Lean table")
    check(sum(rows.values()) == 52, "Unexpected size")
    for item in rec["prices"]:
        x, y = item["take"], item["wait"]
        check(f"{x} {'>' if x > y else '<'} {y}" in source, "Different price")
    aa, bb = rec["outcomes"]["action"]["groups"]
    for k in ("once", "twice"):
        check(f"{aa[k]} < {bb[k]}" in source, "Different forecast numerators")
    check(str(rec["denominator"]) in source and str(rec["repeat_denominator"]) in source,
          "Different forecast denominators")
    return values


def dependencies(output):
    deps = {}
    for line in output.strip().splitlines():
        row = re.fullmatch(r"'Calibration\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES, "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof input or mode")
    source = (HOME/"Calibration.lean").read_text()
    rows = bind(source)
    check(not audit_lean_certificate(source), "FormalGen audit")
    _, lock = extract_locked_skeleton(source)
    compiler = find_lean_binary()
    check(compiler, "Need Lean")
    version = subprocess.check_output([compiler, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Wrong version")
    direct = subprocess.run([compiler, str(HOME/"Calibration.lean")], capture_output=True,
                            text=True, timeout=90)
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
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK["Calibration.lean"]),
              "Lock mismatch")
        check(dependencies(cert.compiler_output) == deps, "FormalGen disagreement")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_calibration.py"]), version=version,
               lock=lock, aggregate_rows=rows, dependencies=deps,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

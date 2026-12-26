"""Run FormalGen and Lean, bind the numerical witnesses and inspect theorem dependencies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from basis import HOME, LAB, check, digest, read, seal, source_hashes

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary)

LOCK = {
    "relay.json": "9d954df5f8757d898c6ec8bec2ac34a46476a1f268a90a5bcc48e7d44068aea7",
    "Phase.lean": "d4f58a520694a507aeb0b1b61a0c85aa801e928e770afc794e7aed51d914167b",
    "Repeat.lean": "0625b0a396430af8bf720fd24be27f347961dff94dab5b07ab859975770f3a71",
}
NAMES = {
    "Phase": "quadrature relative tick closure generate continuation oneForecast identicalRays width",
    "Repeat": "polynomial missingMass forced tickMean ordered identify recover",
}


def bind(source):
    loop = read("loop.json")["witness"]
    future = read("forecasts.json")["witness"]["histories"]
    for rows in ([loop["a"], loop["b"]], future):
        for row in rows:
            price = row["offer"]
            x, y = price["take"], price["wait"]
            check(f"{x} {'>' if x > y else '<'} {y}" in source, "Wrong witness")
    n = max(read("book.json")["classes"])
    check(f"2 ^ 23 < {n}" in source and str(n)+" " in source, "Wrong width")


def dependencies(name, output):
    deps = {}
    for line in output.strip().splitlines():
        row = re.fullmatch(r"'"+name+r"\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        check(set(deps[row[1]]) <= {"propext", "Classical.choice", "Quot.sound"}, "Unexpected axiom")
    check(list(deps) == NAMES[name].split(), "Missing theorem")
    return deps


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Different results or statement")
    check(not write or full, "Generation requires the full FormalGen check")
    if full:
        root = Path(os.environ["TMPDIR"]).resolve()
        check(root.is_dir() and os.access(root, os.W_OK), "Need writable managed disk Scratch")
        fs = subprocess.check_output(["findmnt", "-T", root, "-no", "FSTYPE"], text=True).split()
        check(fs and not {"tmpfs", "ramfs"}.intersection(fs), "Disk Scratch required")
        tempfile.tempdir = str(root)
    compiler = find_lean_binary()
    check(compiler, "Lean 4.35.0 required")
    version = subprocess.check_output([compiler, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Wrong compiler")
    results = {}
    for name in NAMES:
        path = HOME/(name+".lean")
        source = path.read_text()
        if name == "Phase":
            bind(source)
        check(not audit_lean_certificate(source), "FormalGen source audit")
        _, lock = extract_locked_skeleton(source)
        direct = subprocess.run([compiler, str(path)], capture_output=True, text=True, timeout=90)
        check(direct.returncode == 0 and not direct.stderr, direct.stdout+direct.stderr)
        deps = dependencies(name, direct.stdout)
        if full:
            cert = certify_lean_source(source, timeout_seconds=90)
            check(cert.passed and cert.status == "lean_kernel_verified", str(cert))
            check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK[path.name]), "Lock mismatch")
            check(dependencies(name, cert.compiler_output) == deps, "FormalGen disagreement")
        results[name] = dict(lock=lock, dependencies=deps)
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "phase_proof.py"]), version=version, reports=results,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec

"""Bind the exceptional supports and check the formal statements and their dependencies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
import ast
import re
import subprocess
import sys

from possibilities import HOME, LAB, check, digest, encode, read, seal, source_hashes
from edges import EVEN, ODD, POPS

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import audit_lean_certificate, extract_locked_skeleton, find_lean_binary

PIN = "b14d128d53ce12cbcd7b7b7778332c9398a669af2fe6967de56a17fa97cf0cff"
NAMES = "redundant oneSlot twoRecords neighbors opposite parity half mixture originControl".split()


def dependencies(output):
    result = {}
    for line in output.splitlines():
        m = re.fullmatch(r"'Timing\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(m and m[1] not in result, "Unexpected Lean output "+line)
        deps = m[2].split(", ") if m[2] else []
        check(set(deps) <= {"propext", "Classical.choice", "Quot.sound"}, "Unexpected dependency")
        result[m[1]] = deps
    check(list(result) == NAMES, "Wrong statements")
    return result


def report(write=False):
    check(digest("edge_check.json") == PIN, "Changed enumeration")
    path = HOME/"Timing.lean"
    source = path.read_text()
    hard = [sorted(POPS[j]) for j in read("edges.json")["difficult"]]
    for key, value in (("hard", hard), ("even", sorted(POPS[EVEN])), ("odd", sorted(POPS[ODD]))):
        match = re.search(r"def "+key+r" : .* := (\[.*\])", source)
        check(match and ast.literal_eval(match[1]) == value, "Wrong populations")
    errors = audit_lean_certificate(source)
    check(not errors, str(errors))
    _, lock = extract_locked_skeleton(source)
    lean = find_lean_binary()
    check(lean, "Lean 4.35.0 is required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Different compiler")
    out = subprocess.run([lean, str(path)], text=True, capture_output=True, timeout=120)
    check(out.returncode == 0 and not out.stderr, out.stderr+out.stdout)
    check(path.read_bytes() == source.encode(), "Source changed")
    hashes = source_hashes(HOME, ["Timing.lean", "timing_proof.py", "edge_check.json"])
    record = dict(hashes=hashes, version=version, lock=lock, dependencies=dependencies(out.stdout),
                  method="FormalGen static audit and lock extraction, direct Lean kernel",
                  auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"))
    seal("proofs.json", encode(record), write)
    print("Lean statements", len(NAMES), digest("proofs.json"))

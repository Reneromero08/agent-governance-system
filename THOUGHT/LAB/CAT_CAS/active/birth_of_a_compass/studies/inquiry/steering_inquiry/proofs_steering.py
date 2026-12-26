"""Bind the eight-row witness to the simulated panels and check all four Lean files.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
import re
import subprocess
import sys

from bank import HOME, check, digest, encode, lines, public, read, seal, source_hashes

LAB = HOME.parents[3]
sys.path.insert(0, str(LAB/"FORMALGEN"))
from formalgen import audit_lean_certificate, extract_locked_skeleton, find_lean_binary

EXPECTED = {
    "Paths": "deadline unique_path never always bounded union_bound prefix_count one_route total_bound first_split overflow",
    "Limit": "red_eval blue_eval opposite shared sharp randomized",
    "Relax": "member upper policy_bound relax certificate",
    "Partners": "involution different reverse exchange paired never_single same_purchase",
}


def witness():
    data = read("two_futures.json")
    code = (HOME/"Limit.lean").read_text()
    actual = {key: list(map(int, xs.split(",")))
              for key, xs in re.findall(r"def (\w+) : List Nat := \[([0-9,]+)\]", code)}
    a, b = data["worlds"]
    positions = {(3400, 92): "first", (3400, 94): "last", (a, 93): "red", (b, 93): "blue"}
    expected = dict(zip(("redScores", "blueScores"), data["middle_values"], strict=True))
    for row in lines("fresh.jsonl"):
        key = positions.get((row["s"], row["i"]))
        if key:
            words = public(row)
            expected[key] = [sum(((words[h] >> j) & 1) << i for i, h in enumerate(data["chosen"]))
                             for j in range(16)]
    check(expected == actual, "Lean panel projection differs from the experiment")


def dependencies(name, lines):
    deps = {}
    for line in lines:
        m = re.fullmatch(r"'(\w+)\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(m and m[1] == name and m[2] not in deps, "Invalid dependency record "+line)
        values = m[3].split(", ") if m[3] else []
        check(set(values) <= {"propext", "Quot.sound", "Classical.choice"}, "Unexpected axiom")
        deps[m[2]] = values
    check(list(deps) == EXPECTED[name].split(), "Missing proof")
    return deps


def verify(write=False):
    witness()
    lean = find_lean_binary()
    check(lean, "Lean 4.35.0 required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Wrong Lean release")
    files = {}
    for name in EXPECTED:
        path = HOME/(name+".lean")
        source = path.read_text(encoding="utf-8")
        errors = audit_lean_certificate(source)
        check(not errors, str(errors))
        _, lock = extract_locked_skeleton(source)
        out = subprocess.run([lean, str(path)], text=True, capture_output=True, check=True, timeout=120)
        check(not out.stderr and source.encode() == path.read_bytes(), "Compiler warning or modified file")
        files[name] = dict(lock=lock, audit_errors=errors, dependencies=dependencies(name, out.stdout.splitlines()))
    hashes = source_hashes(HOME, ["two_futures.json", "proofs_steering.py", *(n+".lean" for n in EXPECTED)])
    record = dict(hashes=hashes, files=files, lean=version, check="FormalGen static audit and direct Lean",
                  auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"))
    seal("proofs.json", encode(record), write)
    print("FormalGen audit and direct Lean", sum(len(x["dependencies"]) for x in files.values()),
          digest("proofs.json"), flush=True)
